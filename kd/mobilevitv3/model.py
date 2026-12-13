"""MobileViTv3 student (plan §5 step 3, proposal Fig. 3).

frames uint8 (B,T,H,W,3) RGB -> float [0,1] -> (B*T,3,H,W) -> MobileViTv3 encoder -> GAP -> (B,T,C)
  [v2] encoder with gated causal temporal shift in layer_2..layer_5 (shift=8)
  [v2] LayerNorm(C) on the pooled features (feat_norm=1)
  [v2] input [f_t, f_t - f_{t-1}] (delta=1, f_{-1} = f_0)
  -> Linear(C or 2C, 512) -> GELU -> Dropout
  -> temporal: LSTM(512,512,2 layers, unidirectional, inter-layer dropout)  [main, causal]
            or causal Transformer (2 layers, window 16, learned pos-emb)    [ablation]
  [v2] + residual (z + LSTM(z))  (residual=1)
  -> Linear(512,768) = s_norm ;  s = s_norm * std + mean  (teacher scale)

v1 (the first Kaggle run) = shift 0, feat_norm 0, delta 0, residual 0, lstm_dropout 0, dropout 0.1.
Checkpoints store their student_cfg; missing keys default to v1, so old best.pt files still load.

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
                 enc_chunk: int = 0, feat_norm: bool = False, delta: bool = False,
                 residual: bool = False, lstm_dropout: float = 0.0):
        super().__init__()
        self.encoder = encoder
        self.temporal_type = temporal
        self.enc_chunk = enc_chunk  # >0: run the encoder on at most this many clips' frames at a time
        self.delta = bool(delta)
        self.residual = bool(residual)
        C = encoder.out_dim
        self.feat_norm = nn.LayerNorm(C) if feat_norm else nn.Identity()
        self.proj = nn.Sequential(nn.Linear(2 * C if delta else C, hidden), nn.GELU(), nn.Dropout(dropout))
        if temporal == "lstm":
            self.temporal = nn.LSTM(hidden, hidden, num_layers=lstm_layers, batch_first=True,
                                    bidirectional=False, dropout=lstm_dropout if lstm_layers > 1 else 0.0)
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
        """(B,T,H,W,3) uint8 -> (B,T,C). T is passed on so the causal shifts know the clip length."""
        B, T = frames.shape[:2]
        x = self._to_float(frames.reshape(B * T, *frames.shape[2:]))
        if self.enc_chunk and B > self.enc_chunk:          # chunk by whole clips (shift needs them)
            f = torch.cat([self.encoder(c, T=T) for c in x.split(self.enc_chunk * T)])
        else:
            f = self.encoder(x, T=T)
        return f.reshape(B, T, -1)

    # ---------------------------------------------------------------- temporal head
    def _head_input(self, feats: torch.Tensor, prev: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(B,T,C) -> proj input. prev: normalised feature of the frame before feats[:, 0] (stream)."""
        f = self.feat_norm(feats)
        if not self.delta:
            return f
        first = f[:, :1] if prev is None else prev.unsqueeze(1)
        d = f - torch.cat([first, f[:, :-1]], 1)
        return torch.cat([f, d], -1)

    def _temporal(self, z: torch.Tensor, state=None, step: bool = False):
        if self.temporal_type == "lstm":
            out, state = self.temporal(z, state)
        elif step:
            out, state = self.temporal.step(z[:, 0], state)
            out = out.unsqueeze(1)
        else:
            out = self.temporal(z)
        if self.residual:
            out = out + z
        return out, state

    def head_from_feats(self, feats: torch.Tensor) -> torch.Tensor:
        """(B,T,C) encoder features -> s_norm (B,T,768)"""
        z = self.proj(self._head_input(feats))
        return self.head(self._temporal(z)[0])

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
        """frame (B,H,W,3) uint8 RGB (or float [0,1]) -> s (B,768) teacher scale, new state.
        state (None for a new clip) = dict(temporal=LSTM/tx state, shift=encoder shift cache,
        prev=previous normalised pooled feature for the delta input)."""
        st = state or {"temporal": None, "shift": None, "prev": None}
        f, shift_cache = self.encoder.forward_stream(self._to_float(frame), st["shift"])
        f = f.unsqueeze(1)                                           # (B,1,C)
        z = self.proj(self._head_input(f, st["prev"]))
        out, tstate = self._temporal(z, st["temporal"], step=True)
        new = {"temporal": tstate, "shift": shift_cache, "prev": self.feat_norm(f)[:, 0]}
        return self.denorm(self.head(out[:, 0])), new

    # ---------------------------------------------------------------- training helpers
    def head_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("encoder.")]

    def shift_parameters(self):
        return [m.gate for m in self.encoder.shift_modules()]

    def set_backbone_trainable(self, phase: str):
        """phase: 'frozen' | 'late' (layer4, layer5, conv_1x1_exp) | 'all'.
        Shift gates train together with the stage they sit in (none while frozen, so phase 1
        never back-propagates into the encoder)."""
        for p in self.encoder.parameters():
            p.requires_grad = False
        n_st = len(self.encoder.stage_list())
        if phase == "late":
            for m in self.encoder.late_stages():
                for p in m.parameters():
                    p.requires_grad = True
            for p in self.encoder.shift_params_of_stages(range(n_st - 3, n_st)):
                p.requires_grad = True
        elif phase == "all":
            for m in self.encoder.stage_list():
                for p in m.parameters():
                    p.requires_grad = True
            for p in self.encoder.shift_params_of_stages(range(n_st)):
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
                "channel_order", "shift", "feat_norm", "delta", "residual", "lstm_dropout")

# defaults of the improved student (train.py uses these; build_student falls back to V1 for
# keys missing from an old checkpoint's student_cfg)
V1_CFG = dict(dropout=0.1, shift=0, feat_norm=0, delta=0, residual=0, lstm_dropout=0.0)
V2_CFG = dict(dropout=0.2, shift=8, feat_norm=1, delta=1, residual=1, lstm_dropout=0.2)


def build_student(cfg: dict, backbone_ckpt: Optional[str] = None, stats=None,
                  cvnets_src: Optional[str] = None, verbose: bool = True) -> MobileViTv3Student:
    from kd.mobilevitv3.backbone import build_mobilevitv3
    enc = build_mobilevitv3(cfg.get("variant", "S"), backbone_ckpt, route=cfg.get("route", "vendor"),
                            cvnets_src=cvnets_src, channel_order=cfg.get("channel_order"),
                            verbose=verbose)
    g = lambda k: cfg.get(k, V1_CFG[k])          # noqa: E731
    if g("shift"):
        n = enc.enable_temporal_shift(int(g("shift")))   # after the strict ImageNet load
        if verbose:
            print(f"[student] causal temporal shift: {n} gated modules (1/{int(g('shift'))} channels)")
    return MobileViTv3Student(
        enc, hidden=cfg.get("hidden", 512), lstm_layers=cfg.get("lstm_layers", 2),
        dropout=g("dropout"), temporal=cfg.get("temporal", "lstm"),
        window=cfg.get("window", 16),
        mean=None if stats is None else stats.mean, std=None if stats is None else stats.std,
        feat_norm=bool(g("feat_norm")), delta=bool(g("delta")), residual=bool(g("residual")),
        lstm_dropout=float(g("lstm_dropout")))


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
