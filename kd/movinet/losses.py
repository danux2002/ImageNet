"""Teacher normalisation and the KD loss (contract §5).

    L = mean(1 - cos(s, t)) + lam * MSE(s_norm, (t - mean) / std)

s is the student output in teacher scale, s_norm its normalised version.
"""
import numpy as np
import torch
import torch.nn.functional as F


class TeacherStats:
    def __init__(self, mean, std):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.maximum(np.asarray(std, dtype=np.float32), 1e-6)

    @classmethod
    def compute(cls, feat_paths):
        s = s2 = None
        n = 0
        for p in feat_paths:
            a = np.load(p).astype(np.float64)
            s = a.sum(0) if s is None else s + a.sum(0)
            s2 = (a ** 2).sum(0) if s2 is None else s2 + (a ** 2).sum(0)
            n += a.shape[0]
        mean = s / n
        std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0))
        print(f"teacher stats over {n} frames: |mean| {np.abs(mean).mean():.4f}  "
              f"std mean {std.mean():.4f} (min {std.min():.2e}, max {std.max():.4f})")
        return cls(mean, std)

    def save(self, path):
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["mean"], z["std"])


def kd_loss(s_norm, t, mean, std, lam=1.0):
    """s_norm: (B,T,768) student output in normalised space; t: (B,T,768) teacher (raw).
    mean/std: (768,) tensors on the same device. Computed in fp32.
    Returns (loss, dict of floats)."""
    s_norm = s_norm.float()
    t = t.float()
    s = s_norm * std + mean
    cos = F.cosine_similarity(s, t, dim=-1)                  # (B,T)
    mse_norm = F.mse_loss(s_norm, (t - mean) / std)
    loss = (1.0 - cos).mean() + lam * mse_norm
    return loss, {"loss": loss.item(), "cos": cos.mean().item(), "mse_norm": mse_norm.item()}


@torch.no_grad()
def frame_metrics(s, t, mean, std):
    """Per-frame metrics in teacher scale. s, t: (B,T,768). Returns tensors (B,T)."""
    s, t = s.float(), t.float()
    cos = F.cosine_similarity(s, t, dim=-1)
    mse_raw = ((s - t) ** 2).mean(-1)
    mse_norm = ((((s - mean) / std) - ((t - mean) / std)) ** 2).mean(-1)
    return cos, mse_raw, mse_norm
