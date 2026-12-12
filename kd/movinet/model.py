"""MoViNet student: causal MoViNet backbone -> per-frame features -> 768-d head.

Backbone: Atze00/MoViNet-pytorch (pip install git+https://github.com/Atze00/MoViNet-pytorch.git),
which ships Google's Kinetics-600 weights converted to PyTorch.

Facts about the port that this file relies on (read from movinets/models.py):
* Temporal stride is always 1 (tf_like raises otherwise), so the conv7 output has T' == T.
* causal=True keeps *stateful* buffers (ConvBlock3D.activation, TemporalCGAvgPool3D) that
  carry over between forward calls. Full-clip training must reset them before every clip
  batch (reset()); streaming must NOT reset between frames of the same video.
* Because of that state, do not use gradient checkpointing (recomputation would see
  modified buffers). Reduce the batch size instead.
* Pretrained causal weights use conv_type="2plus1d", tf_like=True, BatchNorm2d, Hardswish.
* tf_like average pooling requires square frames (H == W).
"""
import torch
import torch.nn as nn

from movinets import MoViNet
from movinets.config import _C
from movinets.models import TemporalCGAvgPool3D

VARIANTS = {  # name -> (config attribute, input size)
    "a0": ("MoViNetA0", 172),
    "a1": ("MoViNetA1", 172),
    "a2": ("MoViNetA2", 224),
}
KINETICS_MEAN = (0.43216, 0.394666, 0.37645)
KINETICS_STD = (0.22803, 0.22145, 0.216989)


class MoViNetStudent(nn.Module):
    """forward(frames uint8 (B,T,H,W,3)) -> (B,T,768) in teacher scale (causal)."""

    def __init__(self, variant="a0", pretrained=True, pool="frame", input_norm="unit",
                 hidden=768, out_dim=768, keep_classifier=False):
        super().__init__()
        cfg_name, self.size = VARIANTS[variant]
        cfg = getattr(_C.MODEL, cfg_name)
        if pretrained:
            self.backbone = MoViNet(cfg, causal=True, pretrained=True)
        else:  # same architecture as the pretrained stream model, random init
            self.backbone = MoViNet(cfg, causal=True, pretrained=False,
                                    conv_type="2plus1d", tf_like=True)
        if not keep_classifier:            # the Kinetics classifier is not used for KD
            self.backbone.classifier = nn.Identity()
        self.variant, self.pool, self.input_norm = variant, pool, input_norm
        self.channels = cfg.conv7.out_channels  # A0: 480, A1: 600, A2: 640
        in_dim = self.channels * (2 if pool == "both" else 1)
        # "both" = per-frame spatial mean ++ causal cumulative temporal mean (what the
        # Kinetics classifier sees). Both are causal.
        self.cum_pool = TemporalCGAvgPool3D() if pool == "both" else None
        self.head = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(),
                                  nn.Linear(hidden, out_dim))
        self.register_buffer("feat_mean", torch.zeros(out_dim))
        self.register_buffer("feat_std", torch.ones(out_dim))
        self.register_buffer("in_mean", torch.tensor(KINETICS_MEAN).view(1, 3, 1, 1, 1))
        self.register_buffer("in_std", torch.tensor(KINETICS_STD).view(1, 3, 1, 1, 1))

    # ------------------------------------------------------------------ config/state
    def config(self):
        return dict(variant=self.variant, pool=self.pool, input_norm=self.input_norm,
                    hidden=self.head[1].out_features, out_dim=self.head[3].out_features)

    def set_teacher_stats(self, mean, std):
        self.feat_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.feat_std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def reset(self):
        """Clear causal buffers. Call before every new video / clip batch."""
        self.backbone.clean_activation_buffers()
        if self.cum_pool is not None:
            self.cum_pool.reset_activation()

    def set_backbone_trainable(self, flag):
        for p in self.backbone.parameters():
            p.requires_grad_(flag)

    def set_bn_eval(self):
        for m in self.backbone.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()

    def param_groups(self, lr_backbone, lr_head, wd_backbone=0.01, wd_head=0.05):
        return [
            {"params": [p for p in self.backbone.parameters()], "lr": lr_backbone,
             "weight_decay": wd_backbone, "name": "backbone"},
            {"params": [p for p in self.head.parameters()], "lr": lr_head,
             "weight_decay": wd_head, "name": "head"},
        ]

    # ------------------------------------------------------------------ forward
    def preprocess(self, frames):
        """uint8 (B,T,H,W,3) -> float (B,3,T,H,W)."""
        x = frames.permute(0, 4, 1, 2, 3).float().div_(255.0)
        if self.input_norm == "kinetics":
            x = (x - self.in_mean) / self.in_std
        return x

    def backbone_features(self, x):
        """x float (B,3,T,H,W) -> (B,T,C') per-frame causal features."""
        b = self.backbone
        x = b.conv1(x)
        x = b.blocks(x)
        x = b.conv7(x)                         # (B,C,T,h,w), T unchanged
        f = x.mean(dim=(3, 4))                 # spatial mean -> (B,C,T)
        if self.cum_pool is not None:
            cum = self.cum_pool(f[..., None, None])[..., 0, 0]
            f = torch.cat([f, cum], dim=1)
        return f.transpose(1, 2)               # (B,T,C')

    def forward_norm(self, frames, reset=True):
        """Normalised-space output s_norm (B,T,768). Resets the causal buffers first."""
        if reset:
            self.reset()
        f = self.backbone_features(self.preprocess(frames))
        return self.head(f)

    def denorm(self, s_norm):
        return s_norm.float() * self.feat_std + self.feat_mean

    def forward(self, frames):
        return self.denorm(self.forward_norm(frames, reset=True))

    @torch.no_grad()
    def forward_stream(self, frame):
        """One new frame per call: uint8 (B,H,W,3) -> (B,768) teacher scale.
        Call reset() before the first frame of each video."""
        s_norm = self.forward_norm(frame.unsqueeze(1), reset=False)
        return self.denorm(s_norm)[:, 0]


def build_from_checkpoint(ckpt_path, map_location="cpu"):
    ck = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    cfg = ck["model_config"]
    m = MoViNetStudent(pretrained=False, **cfg)
    m.load_state_dict(ck["model"], strict=True)
    return m, ck
