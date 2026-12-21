#!/usr/bin/env python
"""How hard is the KD target? Reference cosines on KD-val computed from the teacher features alone
(no GPU, ~1 min). They put the student's KD-val cosine in context:

  global mean       predict the kd_train mean feature for every frame          (trivial floor)
  clip mean (oracle) predict the clip's own mean teacher feature, all frames   (static content only,
                     NOT causal: it uses the future; a student that only "recognises the scene"
                     cannot beat this much)
  frame-0 copy       predict t_0 for every frame (oracle, causal)
  prev-frame copy    predict t_{t-1} for frame t (oracle, causal): how smooth the teacher is
  causal run. mean   predict mean(t_0..t_{t-1})   (oracle, causal)
  student            optional: an exported student feature folder (--student_root)

All numbers are mean cosine in teacher scale (as in KD-val), with the per-frame curves saved to
<out>/teacher_diag.csv and a plot. Also reports the per-clip temporal variability of the teacher
(how much of the per-dimension variance is within-clip vs between-clip).

  python kd/mobilevitv3/diagnose_teacher.py --feat_root <teacher> --split_dir kd_splits \
      [--student_root /kaggle/working/kd_mobilevitv3/feat_S] --out /kaggle/working/kd_mobilevitv3/diag
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402

from kd.mobilevitv3.data import read_split, teacher_npy  # noqa: E402


def cos_rows(a, b):
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_root", required=True)
    ap.add_argument("--split_dir", default=str(Path(__file__).resolve().parents[2] / "kd_splits"))
    ap.add_argument("--student_root", default="", help="exported student features (same tree)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    tr = read_split(os.path.join(a.split_dir, "kd_train.txt"))
    va = read_split(os.path.join(a.split_dir, "kd_val.txt"))
    load = lambda root, k: np.load(teacher_npy(root, k)).astype(np.float64)   # noqa: E731  (tree or flat)

    s = None
    n = 0
    for k in tr:
        x = load(a.feat_root, k)
        s = x.sum(0) if s is None else s + x.sum(0)
        n += x.shape[0]
    g_mean = s / n

    V = np.stack([load(a.feat_root, k) for k in va])           # (N, T, D)
    N, T, D = V.shape
    preds = {
        "global mean": np.broadcast_to(g_mean, V.shape),
        "clip mean (oracle, non-causal)": np.broadcast_to(V.mean(1, keepdims=True), V.shape),
        "frame-0 copy (oracle)": np.broadcast_to(V[:, :1], V.shape),
        "prev-frame copy (oracle)": np.concatenate([V[:, :1], V[:, :-1]], 1),
        "causal running mean (oracle)": np.concatenate(
            [V[:, :1], np.cumsum(V, 1)[:, :-1] / np.arange(1, T)[None, :, None]], 1),
    }
    if a.student_root:
        try:
            preds["student export"] = np.stack([load(a.student_root, k) for k in va])
        except FileNotFoundError as e:
            print(f"student export not found ({e}); skipped")

    rows = {}
    print(f"KD-val: {N} clips x {T} frames (teacher mean over {n} kd_train frames)\n")
    print(f"{'reference':34s} {'mean cos':>9s} {'t=0':>7s} {'t=1-15':>7s} {'t=16-49':>8s}")
    for name, p in preds.items():
        c = cos_rows(p, V)                                     # (N, T)
        bf = c.mean(0)
        rows[name] = bf
        print(f"{name:34s} {c.mean():9.4f} {bf[0]:7.3f} {bf[1:16].mean():7.3f} {bf[16:].mean():8.3f}")

    # variance decomposition per dimension: within-clip (temporal) vs between-clip
    within = V.var(1).mean(0)                                  # (D,)
    total = V.reshape(-1, D).var(0)
    frac = float(within.sum() / total.sum())
    step = np.linalg.norm(V[:, 1:] - V[:, :-1], axis=-1).mean() / np.linalg.norm(V, axis=-1).mean()
    print(f"\nwithin-clip share of the teacher variance: {frac:.3f}  (the rest is clip identity)")
    print(f"mean |t_t - t_(t-1)| / |t| : {step:.3f}")
    pos = [i for i, k in enumerate(va) if "/positive/" in k]
    neg = [i for i, k in enumerate(va) if "/negative/" in k]
    if "student export" in preds:
        c = cos_rows(preds["student export"], V)
        print(f"student export cos: positive {c[pos].mean():.4f}  negative {c[neg].mean():.4f}")

    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "teacher_diag.csv"), "w") as f:
            f.write("reference," + ",".join(f"t{t}" for t in range(T)) + "\n")
            for name, bf in rows.items():
                f.write(f"\"{name}\"," + ",".join(f"{v:.5f}" for v in bf) + "\n")
        Path(a.out, "teacher_diag.json").write_text(json.dumps(
            {"mean_cos": {k: float(v.mean()) for k, v in rows.items()}, "within_clip_var_share": frac,
             "rel_step": float(step), "n_val": N}, indent=1))
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 4))
            for name, bf in rows.items():
                ax.plot(bf, label=f"{name} ({bf.mean():.3f})")
            ax.set_xlabel("frame t")
            ax.set_ylabel("cosine with teacher (KD-val)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(os.path.join(a.out, "teacher_diag.png"), dpi=110)
        except Exception:
            pass
        print(f"\nwrote {a.out}/teacher_diag.csv/.json/.png")


if __name__ == "__main__":
    main()
