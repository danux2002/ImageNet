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

Optional causal temporal shift (v2 student, `enable_temporal_shift`): before every block of
layer_2..layer_5 a 1/frac slice of the channels is mixed with the same channels of the PREVIOUS
frame through a learned per-channel gate (zero-initialised, so the pretrained network is
unchanged at the start). This is the online/uni-directional variant of TSM (Lin et al., 2019):
it gives the 2D encoder motion cues while staying strictly causal and streamable (one cached
activation slice per block). Shifting is placed on the residual branch only, so the identity
path keeps the current frame. The ImageNet checkpoint still strict-loads (the gates live in
`encoder.shifts`, outside `encoder.net`).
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
# causal temporal shift
# --------------------------------------------------------------------------------------
class CausalShift(nn.Module):
    """Gated uni-directional shift of the first C//frac channels from frame t-1 into frame t.

    clip mode   : x (B*T, C, H, W) with T given; frame 0 uses itself as "previous" (like the
                  teacher's first-frame padding), so the first frame is unchanged.
    stream mode : x (B, C, H, W), prev = the slice cached from the previous frame (None at t=0).
    Returns (y, a) where a is the slice to cache for the next frame.
    """

    def __init__(self, channels: int, frac: int = 8):
        super().__init__()
        self.n = max(1, channels // frac)
        self.gate = nn.Parameter(torch.zeros(self.n))

    def forward(self, x: torch.Tensor, T: Optional[int] = None, prev: Optional[torch.Tensor] = None):
        a = x[:, :self.n]
        if T is not None:
            a5 = a.unflatten(0, (-1, T))
            p = torch.cat([a5[:, :1], a5[:, :-1]], 1).flatten(0, 1)
        else:
            p = a if prev is None else prev
        g = self.gate.to(a.dtype).view(1, -1, 1, 1)
        return torch.cat([a + g * (p - a), x[:, self.n:]], 1), a


def _block_in_channels(blk: nn.Module) -> int:
    return next(m for m in blk.modules() if isinstance(m, nn.Conv2d)).in_channels


def _is_residual(blk: nn.Module) -> bool:
    from kd.mobilevitv3.vendor.mobilevitv3 import InvertedResidual, MobileViTv3Block
    return isinstance(blk, MobileViTv3Block) or (isinstance(blk, InvertedResidual) and blk.use_res_connect)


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
        self.shifts = None          # nn.ModuleDict {stage index: ModuleList[CausalShift per block]}
        self.shift_frac = 0

    # ---------------------------------------------------------------- temporal shift
    SHIFT_STAGES = (2, 3, 4, 5)     # layer_2 .. layer_5 (stage 0 = conv_1, 1 = layer_1, 6 = conv_1x1_exp)

    def enable_temporal_shift(self, frac: int = 8) -> int:
        """Insert zero-gated causal shifts before every block of layer_2..layer_5. Returns #modules."""
        if self.route != "vendor":
            raise ValueError("temporal shift is implemented for route=vendor only")
        stages = self.stage_list()
        self.shifts = nn.ModuleDict({
            str(i): nn.ModuleList([CausalShift(_block_in_channels(b), frac) for b in stages[i]])
            for i in self.SHIFT_STAGES})
        self.shift_frac = frac
        return sum(len(v) for v in self.shifts.values())

    def shift_modules(self) -> List[CausalShift]:
        return [] if self.shifts is None else [m for v in self.shifts.values() for m in v]

    def shift_params_of_stages(self, idxs) -> List[nn.Parameter]:
        if self.shifts is None:
            return []
        return [p for i in idxs if str(i) in self.shifts for p in self.shifts[str(i)].parameters()]

    def _run_shift_stage(self, stage, shifts, x, T, prevs, new_cache):
        for j, blk in enumerate(stage):
            xs, a = shifts[j](x, T, None if prevs is None else prevs[j])
            if new_cache is not None:
                new_cache.append(a)
            y = blk(xs)
            x = y + (x - xs) if _is_residual(blk) else y   # shift only on the residual branch
        return x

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

    def feature_map(self, x: torch.Tensor, T: Optional[int] = None, stream: bool = False,
                    cache: Optional[list] = None):
        """x (N,3,H,W). Shifts are active when T is given (N = B*T, clip mode) or stream=True
        (N = B, one frame; `cache` = list returned by the previous call, None at t=0).
        Returns the feature map, or (feature map, new cache) when stream=True."""
        x = self._prep(x)
        use_shift = self.shifts is not None and (T is not None or stream)
        new_cache = [] if stream else None
        k = 0
        for i, s in enumerate(self.stage_list()):
            if use_shift and str(i) in self.shifts:
                sh = self.shifts[str(i)]
                prevs = None
                if stream and cache is not None:
                    prevs = cache[k:k + len(sh)]
                k += len(sh)
                fn = (lambda inp, s=s, sh=sh, prevs=prevs:
                      self._run_shift_stage(s, sh, inp, None if stream else T, prevs, new_cache))
            else:
                fn = s
            if self.grad_checkpoint and self.training and torch.is_grad_enabled() and not stream:
                x = checkpoint(fn, x, use_reentrant=False)
            else:
                x = fn(x)
        return (x, new_cache) if stream else x

    def forward(self, x: torch.Tensor, T: Optional[int] = None) -> torch.Tensor:
        return self.feature_map(x, T=T).mean(dim=(-2, -1))

    @torch.no_grad()
    def forward_stream(self, x: torch.Tensor, cache: Optional[list] = None):
        """one frame (B,3,H,W) -> ((B,C) pooled features, new shift cache)."""
        fm, cache = self.feature_map(x, stream=True, cache=cache)
        return fm.mean(dim=(-2, -1)), cache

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
