"""MobileViTv3 student (plan §5 step 3, proposal Fig. 3).

frames uint8 (B,T,H,W,3) RGB -> float [0,1] -> (B*T,3,H,W) -> MobileViTv3 encoder -> GAP -> (B,T,C)
  -> Linear(C,512) -> GELU -> Dropout(0.1)
  -> temporal: LSTM(512,512,2 layers, unidirectional)          [main, causal by construction]
            or causal Transformer (2 layers, window 16, learned pos-emb)   [ablation]
  -> Linear(512,768) = s_norm ;  s = s_norm * std + mean  (teacher scale)

forward(frames) -> s (B,T,768) teacher scale (contract §6). forward(..., return_norm=True) -> (s, s_norm)
forward_stream(frame (B,H,W,3), state) -> (s (B,768), state): one encoder pass + one temporal step.
"""
from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn

from kd.mobilevitv3.backbone import MobileViTv3Encoder

FEAT_DIM = 768


class CausalWindowTransformer(nn.Module):
    """2-layer pre-norm transformer; frame t attends to frames t-window+1..t only."""

    def __init__(self, d: int = 512, n_layers: int = 2, n_heads: int = 8, window: int = 16,
                 max_len: int = 64, dropout: float = 0.1):
        super().__init__()
        self.window, self.max_len = window, max_len
        self.pos = nn.Parameter(torch.zeros(max_len, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=4 * d, dropout=dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)

    def _mask(self, T: int, device) -> torch.Tensor:
        i = torch.arange(T, device=device)
        allowed = (i[None, :] <= i[:, None]) & (i[None, :] > i[:, None] - self.window)
        return ~allowed  # True = masked

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # (B,T,d)
        T = x.shape[1]
        x = x + self.pos[torch.arange(T, device=x.device).clamp(max=self.max_len - 1)]
        m = self._mask(T, x.device)
        for layer in self.layers:
            x = layer(x, src_mask=m)
        return self.norm(x)

    def step(self, x_t: torch.Tensor, state):                    # x_t (B,d)
        """state = (t, [per-layer input buffers (B,<=window,d)])"""
        t, bufs = state if state is not None else (0, [None] * len(self.layers))
        x = (x_t + self.pos[min(t, self.max_len - 1)]).unsqueeze(1)
        new_bufs = []
        for layer, buf in zip(self.layers, bufs):
            buf = x if buf is None else torch.cat([buf, x], dim=1)[:, -self.window:]
            new_bufs.append(buf)
            x = layer(buf)[:, -1:]           # last token attends to the whole (<= window) buffer
        return self.norm(x[:, 0]), (t + 1, new_bufs)


class MobileViTv3Student(nn.Module):
    def __init__(self, encoder: MobileViTv3Encoder, hidden: int = 512, lstm_layers: int = 2,
                 dropout: float = 0.1, temporal: str = "lstm", window: int = 16,
                 mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None,
                 enc_chunk: int = 0):
        super().__init__()
        self.encoder = encoder
        self.temporal_type = temporal
        self.enc_chunk = enc_chunk  # >0: run the encoder on at most this many frames at a time
        C = encoder.out_dim
        self.proj = nn.Sequential(nn.Linear(C, hidden), nn.GELU(), nn.Dropout(dropout))
        if temporal == "lstm":
            self.temporal = nn.LSTM(hidden, hidden, num_layers=lstm_layers, batch_first=True,
                                    bidirectional=False)
        elif temporal == "tx":
            self.temporal = CausalWindowTransformer(hidden, n_layers=2, window=window, dropout=dropout)
        else:
            raise ValueError(temporal)
        self.head = nn.Linear(hidden, FEAT_DIM)
        nn.init.zeros_(self.head.bias)
        mean = np.zeros(FEAT_DIM, np.float32) if mean is None else mean
        std = np.ones(FEAT_DIM, np.float32) if std is None else std
        self.register_buffer("t_mean", torch.as_tensor(mean, dtype=torch.float32).clone())
        self.register_buffer("t_std", torch.as_tensor(std, dtype=torch.float32).clone())

    # ---------------------------------------------------------------- per-frame encoder
    @staticmethod
    def _to_float(frames: torch.Tensor) -> torch.Tensor:
        """(...,H,W,3) uint8 RGB -> (...,3,H,W) float [0,1]"""
        x = frames.movedim(-1, -3)
        return x.float().div_(255.0) if frames.dtype == torch.uint8 else x.float()

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """(B,T,H,W,3) uint8 -> (B,T,C)"""
        B, T = frames.shape[:2]
        x = self._to_float(frames.reshape(B * T, *frames.shape[2:]))
        if self.enc_chunk and x.shape[0] > self.enc_chunk:
            f = torch.cat([self.encoder(c) for c in x.split(self.enc_chunk)])
        else:
            f = self.encoder(x)
        return f.reshape(B, T, -1)

    # ---------------------------------------------------------------- temporal head
    def head_from_feats(self, feats: torch.Tensor) -> torch.Tensor:
        """(B,T,C) encoder features -> s_norm (B,T,768)"""
        z = self.proj(feats)
        z = self.temporal(z)[0] if self.temporal_type == "lstm" else self.temporal(z)
        return self.head(z)

    def denorm(self, s_norm: torch.Tensor) -> torch.Tensor:
        return s_norm.float() * self.t_std + self.t_mean

    def forward(self, frames: torch.Tensor, return_norm: bool = False, from_feats: bool = False):
        feats = frames if from_feats else self.encode(frames)
        s_norm = self.head_from_feats(feats)
        s = self.denorm(s_norm)
        return (s, s_norm) if return_norm else s

    # ---------------------------------------------------------------- streaming
    @torch.no_grad()
    def forward_stream(self, frame: torch.Tensor, state=None) -> Tuple[torch.Tensor, object]:
        """frame (B,H,W,3) uint8 RGB (or float [0,1]) -> s (B,768) teacher scale, new state."""
        f = self.encoder(self._to_float(frame))
        z = self.proj(f)
        if self.temporal_type == "lstm":
            out, state = self.temporal(z.unsqueeze(1), state)
            z = out[:, 0]
        else:
            z, state = self.temporal.step(z, state)
        return self.denorm(self.head(z)), state

    # ---------------------------------------------------------------- training helpers
    def head_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("encoder.")]

    def set_backbone_trainable(self, phase: str):
        """phase: 'frozen' | 'late' (layer4, layer5, conv_1x1_exp) | 'all'."""
        for p in self.encoder.parameters():
            p.requires_grad = False
        if phase == "late":
            for m in self.encoder.late_stages():
                for p in m.parameters():
                    p.requires_grad = True
        elif phase == "all":
            for m in self.encoder.stage_list():
                for p in m.parameters():
                    p.requires_grad = True
        # the ImageNet classifier head of the backbone is never trained
        if hasattr(self.encoder.net, "classifier"):
            for p in self.encoder.net.classifier.parameters():
                p.requires_grad = False
        self._phase = phase

    def train(self, mode: bool = True):
        """Backbone stays in eval mode while frozen; once unfrozen, BatchNorm statistics stay
        frozen (eval) because 2 clips x 50 correlated frames give poor batch statistics."""
        super().train(mode)
        if mode:
            phase = getattr(self, "_phase", "frozen")
            if phase == "frozen":
                self.encoder.eval()
            else:
                for m in self.encoder.modules():
                    if isinstance(m, nn.modules.batchnorm._BatchNorm):
                        m.eval()
        return self


# ------------------------------------------------------------------------------------------
# build / load helpers shared by train.py, export.py, profile_student.py, tests_causal.py
# ------------------------------------------------------------------------------------------
STUDENT_KEYS = ("variant", "route", "hidden", "lstm_layers", "dropout", "temporal", "window",
                "channel_order")


def build_student(cfg: dict, backbone_ckpt: Optional[str] = None, stats=None,
                  cvnets_src: Optional[str] = None, verbose: bool = True) -> MobileViTv3Student:
    from kd.mobilevitv3.backbone import build_mobilevitv3
    enc = build_mobilevitv3(cfg.get("variant", "S"), backbone_ckpt, route=cfg.get("route", "vendor"),
                            cvnets_src=cvnets_src, channel_order=cfg.get("channel_order"),
                            verbose=verbose)
    return MobileViTv3Student(
        enc, hidden=cfg.get("hidden", 512), lstm_layers=cfg.get("lstm_layers", 2),
        dropout=cfg.get("dropout", 0.1), temporal=cfg.get("temporal", "lstm"),
        window=cfg.get("window", 16),
        mean=None if stats is None else stats.mean, std=None if stats is None else stats.std)


def load_student(ckpt_path: str, map_location="cpu", verbose: bool = True):
    """Rebuild a trained student from best.pt / last.pt (weights incl. teacher stats buffers)."""
    ck = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    cfg = ck["student_cfg"]
    m = build_student(cfg, backbone_ckpt=None, verbose=verbose)
    m.load_state_dict(ck["model"], strict=True)
    m.eval()
    if verbose:
        print(f"[student] loaded {ckpt_path} (epoch {ck.get('epoch')}, best KD-val cos {ck.get('best_cos')})")
    return m, ck
