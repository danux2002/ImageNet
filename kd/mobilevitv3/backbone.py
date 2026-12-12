"""MobileViTv3 image encoder: (N,3,H,W) float RGB in [0,1] -> (N,C).  (plan §3, §4 backbone.py)

Routes (plan §3):
  route="vendor" (Route 2, default): kd/mobilevitv3/vendor, no cvnets needed. Strict-loads the
                  released checkpoint; verified numerically identical to Route 1.
  route="cvnets" (Route 1): ml-cvnets @ d38a116 with the MobileViTv3-v1 overlay, given by
                  cvnets_src=<path> (or env CVNETS_SRC). Used to cross-check the vendored copy.
  route="timm"   (Route 3, last resort): timm mobilevitv2_100. NOT v3: record as a deviation.

Preprocessing facts (verified against the pinned cvnets code AND the checkpoint, see
sanity_check.py): cvnets at d38a116 reads images with cv2.imread and never converts BGR->RGB,
and only divides by 255 (no mean/std). The released v3 checkpoints therefore expect **BGR in
[0,1]**. The student interface takes RGB (contract §3), so the encoder flips channels inside.
"""
import os
import sys
from pathlib import Path
from typing import List, Optional

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent

VARIANT_TO_MODE = {"S": "small_v3", "XS": "x_small_v3", "XXS": "xx_small_v3"}
VARIANT_TO_DIR = {"S": "mobilevitv3_S", "XS": "mobilevitv3_XS", "XXS": "mobilevitv3_XXS"}
VARIANT_TO_YAML = {"S": "mobilevitv3_small_oneserver.yaml", "XS": "mobilevitv3_x_small_oneserver.yaml",
                   "XXS": "mobilevitv3_xx_small_oneserver.yaml"}
DEFAULT_CHANNEL_ORDER = "bgr"


def load_state_dict_file(path: str) -> dict:
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        sd = torch.load(path, map_location="cpu", weights_only=False)  # trusted release file
    for k in ("state_dict", "model_state_dict", "model"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def find_checkpoint(root: str, variant: str = "S") -> str:
    """Locate checkpoint_ema_best.pt for a variant under `root` (unzipped release / Kaggle dataset).

    Layout of the v1.0.0 Models.zip (checked):
      Models/MobileViTv3-v1/results_classification/mobilevitv3_S_e300_7930/checkpoint_ema_best.pt
      Models/MobileViTv3-v1/results_classification/mobilevitv3_XS_e300_7671/...
      Models/MobileViTv3-v1/results_classification/mobilevitv3_XXS_e300_7098/...
    (the *_L2_* folders, detection/segmentation and MobileViTv3-v2 checkpoints are NOT used).
    A folder that directly contains checkpoint_ema_best.pt is also accepted.
    """
    import re
    root = Path(root)
    if root.is_file():
        return str(root)
    if (root / "checkpoint_ema_best.pt").is_file():
        return str(root / "checkpoint_ema_best.pt")
    pat = re.compile(rf"^mobilevitv3_{variant.upper()}_e300_\d+$", re.IGNORECASE)
    hits = [p for p in root.rglob("checkpoint_ema_best.pt") if pat.match(p.parent.name)]
    if len(hits) != 1:
        all_hits = [str(p) for p in root.rglob("checkpoint_ema_best.pt")]
        raise FileNotFoundError(f"expected exactly one mobilevitv3_{variant}_e300_*/checkpoint_ema_best.pt "
                                f"under {root}, got {[str(h) for h in hits]}; all: {all_hits[:12]}")
    return str(hits[0])


# --------------------------------------------------------------------------------------
# network builders per route
# --------------------------------------------------------------------------------------
def _build_vendor(variant: str):
    from kd.mobilevitv3.vendor.mobilevitv3 import build_vendor_mobilevitv3
    net = build_vendor_mobilevitv3(variant)
    return net, net.out_channels


def _build_cvnets(variant: str, cvnets_src: Optional[str]):
    src = cvnets_src or os.environ.get("CVNETS_SRC")
    if not src or not Path(src).is_dir():
        raise FileNotFoundError("route=cvnets needs cvnets_src=<ml-cvnets@d38a116 + MobileViTv3-v1 overlay>")
    if src not in sys.path:
        sys.path.insert(0, src)
    from options.opts import get_training_arguments           # noqa: E402  (cvnets)
    from options.utils import load_config_file                 # noqa: E402
    from cvnets import get_model                               # noqa: E402
    yaml = Path(src) / "config" / "classification" / VARIANT_TO_YAML[variant.upper()]
    parser = get_training_arguments(parse_args=False)
    opts = parser.parse_args(["--common.config-file", str(yaml)])
    opts = load_config_file(opts)
    setattr(opts, "ddp.use_distributed", False)
    net = get_model(opts)
    return net, net.conv_1x1_exp.out_channels


class _TimmWrap(nn.Module):
    def __init__(self):
        super().__init__()
        import timm
        self.m = timm.create_model("mobilevitv2_100", pretrained=True)
        cfg = self.m.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg.get("mean", (0, 0, 0))).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg.get("std", (1, 1, 1))).view(1, 3, 1, 1))
        self.out_channels = self.m.num_features

    def stages(self):
        return [self.m.stem, *self.m.stages, self.m.final_conv]

    def extract_features(self, x):
        x = (x - self.mean) / self.std
        for s in self.stages():
            x = s(x)
        return x

    def forward(self, x):
        return self.m.forward_head(self.extract_features(x))


# --------------------------------------------------------------------------------------
# the encoder used by the student
# --------------------------------------------------------------------------------------
class MobileViTv3Encoder(nn.Module):
    """(N,3,H,W) RGB float in [0,1] -> (N,C) globally average-pooled features (no classifier)."""

    def __init__(self, net: nn.Module, out_dim: int, route: str, variant: str,
                 channel_order: str = DEFAULT_CHANNEL_ORDER):
        super().__init__()
        self.net = net
        self.out_dim = int(out_dim)
        self.route = route
        self.variant = variant
        self.channel_order = channel_order
        self.grad_checkpoint = False

    def stage_list(self) -> List[nn.Module]:
        return list(self.net.stages()) if hasattr(self.net, "stages") else [
            self.net.conv_1, self.net.layer_1, self.net.layer_2, self.net.layer_3,
            self.net.layer_4, self.net.layer_5, self.net.conv_1x1_exp]

    def late_stages(self) -> List[nn.Module]:
        """Unfrozen in phase 2a: layer4, layer5 and the final 1x1 expansion conv."""
        return self.stage_list()[-3:]

    def early_stages(self) -> List[nn.Module]:
        return self.stage_list()[:-3]

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        return x.flip(1) if self.channel_order == "bgr" else x

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        x = self._prep(x)
        for s in self.stage_list():
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                x = checkpoint(s, x, use_reentrant=False)
            else:
                x = s(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_map(x).mean(dim=(-2, -1))

    @torch.no_grad()
    def classify(self, x: torch.Tensor) -> torch.Tensor:
        """ImageNet logits (sanity check only; uses the original classifier head)."""
        if isinstance(self.net, _TimmWrap):
            return self.net(x)
        return self.net.classifier(self.feature_map(x))


def build_mobilevitv3(variant: str = "S", ckpt: Optional[str] = None, route: str = "vendor",
                      cvnets_src: Optional[str] = None, channel_order: Optional[str] = None,
                      verbose: bool = True) -> MobileViTv3Encoder:
    """Build the image encoder and (optionally) strict-load the ImageNet checkpoint.

    ckpt may be the .pt file or a folder containing the unzipped release (searched per variant).
    With ckpt=None the weights are random (use when a student checkpoint will overwrite them).
    """
    variant = variant.upper()
    route = route.lower()
    if route == "vendor":
        net, c = _build_vendor(variant)
    elif route == "cvnets":
        net, c = _build_cvnets(variant, cvnets_src)
    elif route == "timm":
        net = _TimmWrap()
        c = net.out_channels
        channel_order = channel_order or "rgb"
        if verbose:
            print("WARNING: Route 3 (timm mobilevitv2_100) is NOT MobileViTv3. Record it as a deviation.")
    else:
        raise ValueError(route)

    if ckpt and route != "timm":
        path = find_checkpoint(ckpt, variant)
        sd = load_state_dict_file(path)
        net.load_state_dict(sd, strict=True)  # raises on any missing/unexpected/mis-shaped key
        if verbose:
            n = sum(v.numel() for v in sd.values() if v.dtype.is_floating_point)
            print(f"[backbone] route={route} variant={variant}: strict load OK from {path} ({n/1e6:.2f} M floats)")
    enc = MobileViTv3Encoder(net, c, route, variant, channel_order or DEFAULT_CHANNEL_ORDER)
    if verbose:
        n_par = sum(p.numel() for p in enc.parameters())
        print(f"[backbone] C={c}  params(with classifier)={n_par/1e6:.2f} M  channel_order={enc.channel_order}")
    return enc
