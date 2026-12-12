"""Expand the manifest into per-frame TTA targets and check them by eye.

This is the step that catches labeling bugs before they cost a training run, and
it produces the figures and the imbalance number for the write-up.

Outputs (to --out_dir):
    tta_hist.png      distribution of targets, accident vs non-accident frames
    tta_curves.png    per-frame countdown for a few random accident clips
    tta_weights.png   the three weighting modes over one accident clip

Usage
-----
    python tools/plot_tta_labels.py --manifest labels_nexar/nexar_tta_manifest.csv
    python tools/plot_tta_labels.py --horizon 2.0 --out_dir figs_H2
"""

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tta_labels import tta_targets, tta_weights  # noqa: E402


def load_manifest(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"])
        r["n_frames"] = int(r["n_frames"])
        r["fps"] = float(r["fps"])
        r["toa_frame"] = int(r["toa_frame"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="labels_nexar/nexar_tta_manifest.csv")
    ap.add_argument("--out_dir", default="labels_nexar/figs")
    ap.add_argument("--horizon", type=float, default=5.0)
    ap.add_argument("--w_max", type=float, default=5.0)
    ap.add_argument("--censor", type=int, default=1)
    ap.add_argument("--split", default="training", choices=["training", "testing", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_plots", action="store_true", help="stats only")
    args = ap.parse_args()

    if not os.path.isfile(args.manifest):
        sys.exit(f"error: manifest not found: {args.manifest}\n"
                 f"run tools/make_nexar_tta_manifest.py first")

    rows = load_manifest(args.manifest)
    if args.split != "all":
        rows = [r for r in rows if r["split"] == args.split]
    H = args.horizon
    censor = bool(args.censor)

    pos_y, neg_y = [], []
    for r in rows:
        y = tta_targets(r["n_frames"], r["toa_frame"], r["label"],
                        r["fps"], H, censor)
        (pos_y if r["label"] else neg_y).append(y)
    pos = np.concatenate(pos_y) if pos_y else np.array([])
    neg = np.concatenate(neg_y) if neg_y else np.array([])
    allf = np.concatenate([pos, neg])

    # --- the numbers that justify the weighting ---------------------------
    print(f"=== TTA targets: split={args.split}  H={H}  censor={censor} ===")
    print(f"clips           : {len(rows)}  "
          f"({len(pos_y)} accident / {len(neg_y)} non-accident)")
    print(f"frames total    : {allf.size}")
    print(f"target range    : [{allf.min():.2f}, {allf.max():.2f}]\n")

    print(f"{'':16s} {'frames':>9s} {'mean':>7s} {'min':>6s} {'max':>6s}")
    print("-" * 48)
    for name, arr in (("accident", pos), ("non-accident", neg)):
        if arr.size:
            print(f"{name:16s} {arr.size:>9d} {arr.mean():>7.3f} "
                  f"{arr.min():>6.2f} {arr.max():>6.2f}")
    print("-" * 48)

    # "urgent" = inside the last second before impact
    urgent = float((allf < 1.0).sum())
    safe = float((allf >= H - 1e-6).sum())
    print(f"\nframes with y < 1.0 s (urgent) : {urgent:>8.0f}  "
          f"({100*urgent/allf.size:.2f}%)")
    print(f"frames at the horizon  (safe)  : {safe:>8.0f}  "
          f"({100*safe/allf.size:.2f}%)")
    if urgent:
        print(f"safe : urgent ratio            : {safe/urgent:.1f} : 1")
    print("\nThis imbalance is why the loss is weighted: an unweighted objective")
    print("is minimised by predicting the safe value everywhere and never warning.")

    # --- structural assertions --------------------------------------------
    print("\n=== Checks ===")
    ok = True
    for r, y in zip([r for r in rows if r["label"]], pos_y):
        if not np.isclose(y[-1], 0.0):
            print(f"  FAIL {r['clip_id']}: last frame is {y[-1]}, expected 0.0")
            ok = False
            break
        d = np.diff(y)
        if not np.all(d <= 1e-6):
            print(f"  FAIL {r['clip_id']}: target is not monotonically decreasing")
            ok = False
            break
    if ok:
        print("  OK  every accident clip ends at 0.0 and counts down monotonically")
    if neg_y and all(np.allclose(y, H if censor else 0.0) for y in neg_y):
        print(f"  OK  every non-accident clip is constant at "
              f"{H if censor else 0.0}")
    plateau = pos.size and np.isclose(pos, H).sum()
    print(f"  {'note' if plateau else 'OK  '} accident frames sitting exactly at H: "
          f"{int(plateau)}"
          + ("  (H is binding -- censoring active)" if plateau
             else "  (H never binds at this horizon)"))

    if args.no_plots:
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping plots "
              "(stats above are the important part)")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # 1. distribution
    fig, ax = plt.subplots(figsize=(9, 4))
    bins = np.linspace(0, H, 60)
    ax.hist(pos, bins=bins, alpha=.75, label=f"accident ({len(pos_y)} clips)")
    ax.hist(neg, bins=bins, alpha=.75, label=f"non-accident ({len(neg_y)} clips)")
    ax.set_yscale("log")
    ax.set_xlabel("TTA target y_t (seconds)")
    ax.set_ylabel("frames (log)")
    ax.set_title(f"TTA target distribution — {args.split}, H={H}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "tta_hist.png"), dpi=130)
    plt.close(fig)

    # 2. countdown curves
    pos_rows = [r for r in rows if r["label"]]
    fig, ax = plt.subplots(figsize=(9, 4))
    for i in rng.choice(len(pos_rows), size=min(5, len(pos_rows)), replace=False):
        r = pos_rows[i]
        y = tta_targets(r["n_frames"], r["toa_frame"], 1, r["fps"], H, censor)
        ax.plot(y, marker="o", ms=2.5, lw=1, label=r["clip_id"])
    if neg_y:
        ax.plot(neg_y[0], "k--", lw=1.5, label="non-accident (all clips)")
    ax.set_xlabel("frame index")
    ax.set_ylabel("y_t (seconds to accident)")
    ax.set_title(f"Per-frame countdown — H={H}")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "tta_curves.png"), dpi=130)
    plt.close(fig)

    # 3. weighting modes
    r = pos_rows[0]
    y = tta_targets(r["n_frames"], r["toa_frame"], 1, r["fps"], H, censor)
    fig, ax = plt.subplots(figsize=(9, 4))
    for mode in ("linear", "step", "exp", "none"):
        ax.plot(tta_weights(y, H, args.w_max, mode), lw=1.5, label=mode)
    ax.set_xlabel("frame index")
    ax.set_ylabel("loss weight")
    ax.set_title(f"Weighting modes over one accident clip — w_max={args.w_max}")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "tta_weights.png"), dpi=130)
    plt.close(fig)

    print(f"\nwrote 3 figures to {args.out_dir}/")


if __name__ == "__main__":
    main()
