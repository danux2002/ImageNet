"""Teacher normalisation and the KD loss (contract §5).

L = mean(1 - cos(s, t)) + lambda * MSE(s_norm, (t - mean) / std),  averaged over all B x 50 frames,
where s = s_norm * std + mean is the student output in teacher scale.
"""
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import torch
import torch.nn.functional as F


class TeacherStats:
    def __init__(self, mean: np.ndarray, std: np.ndarray, n_frames: int = 0):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.maximum(np.asarray(std, dtype=np.float32), 1e-6)
        self.n_frames = int(n_frames)

    @classmethod
    def compute(cls, npy_paths: Iterable[str]) -> "TeacherStats":
        """Per-dimension mean/std over ALL frames of the given clips (use kd_train only)."""
        s = s2 = None
        n = 0
        for p in npy_paths:
            a = np.load(p).astype(np.float64)
            if s is None:
                s, s2 = np.zeros(a.shape[1]), np.zeros(a.shape[1])
            s += a.sum(0)
            s2 += (a * a).sum(0)
            n += a.shape[0]
        mean = s / n
        var = np.maximum(s2 / n - mean ** 2, 0.0)
        return cls(mean, np.sqrt(var), n)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, std=self.std, n_frames=self.n_frames)

    @classmethod
    def load(cls, path: str) -> "TeacherStats":
        z = np.load(path)
        return cls(z["mean"], z["std"], int(z["n_frames"]) if "n_frames" in z.files else 0)


def kd_loss(s_norm: torch.Tensor, t: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
            lam: float = 1.0) -> Dict[str, torch.Tensor]:
    """s_norm, t: (B, T, 768). Computed in fp32 whatever the autocast state."""
    s_norm = s_norm.float()
    t = t.float()
    s = s_norm * std + mean
    cos = F.cosine_similarity(s, t, dim=-1, eps=1e-8)                 # (B, T)
    t_norm = (t - mean) / std
    mse_norm = F.mse_loss(s_norm, t_norm)
    loss = (1.0 - cos).mean() + lam * mse_norm
    return {"loss": loss, "cos": cos.mean().detach(), "mse_norm": mse_norm.detach()}


class KDMetrics:
    """Accumulates KD-val metrics: mean cosine, MSE (normalised and raw), cosine by frame index."""

    def __init__(self, n_frames: int = 50):
        self.n_frames = n_frames
        self.cos_sum = torch.zeros(n_frames, dtype=torch.float64)
        self.n_clips = 0
        self.se_norm = 0.0
        self.se_raw = 0.0
        self.n_el = 0

    @torch.no_grad()
    def update(self, s_norm: torch.Tensor, t: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
        s_norm, t = s_norm.float(), t.float()
        s = s_norm * std + mean
        cos = F.cosine_similarity(s, t, dim=-1)                          # (B, T)
        self.cos_sum += cos.sum(0).double().cpu()
        self.n_clips += cos.shape[0]
        self.se_norm += ((s_norm - (t - mean) / std) ** 2).sum().item()
        self.se_raw += ((s - t) ** 2).sum().item()
        self.n_el += t.numel()

    def result(self) -> Dict:
        by_frame = (self.cos_sum / max(self.n_clips, 1)).numpy()
        return {"cos": float(by_frame.mean()), "mse_norm": self.se_norm / max(self.n_el, 1),
                "mse_raw": self.se_raw / max(self.n_el, 1), "cos_by_frame": by_frame}
