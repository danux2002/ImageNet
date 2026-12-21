"""Re-score saved test predictions with the REAL crash time of each test clip.

Why: Nexar cut every test accident video 0.5, 1.0 or 1.5 s *before* the crash
(the value is in hidden_toa_test.csv, from the Kaggle dataset's hidden_toa_test/
folder). The labels used in training assume the crash is on the last frame, so
every test accident label is too small by that amount. This script rebuilds the
labels with the real crash frame and recomputes the metrics. No retraining.

    corrected label = min(old label + tte_s, H)      e.g. last frame: 0.0 -> 0.5 s
    crash frame     = 49 + tte_s * fps               e.g. 0.5 s -> frame 54

Nothing in the repo is changed. Run from the repo root:
    python docs/results/nexar_tta/rescore_corrected_labels.py
"""
import argparse
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
from tta_labels import tta_targets  # noqa: E402  (same label function training uses)


def regression_metrics(pred, target, labels, H):
    """Same definition as tta_regression_metrics in train_nexar.py (lines 146-161):
    accident-clip frames whose target is below H, plus behaviour on safe clips."""
    m = (labels[:, None] == 1) & (target < H - 1e-6)
    err, yt = (pred - target)[m], target[m]
    out = {"frames": int(m.sum()),
           "mae": float(np.abs(err).mean()),
           "rmse": float(np.sqrt((err ** 2).mean())),
           "r2": float(1 - (err ** 2).sum() / max(((yt - yt.mean()) ** 2).sum(), 1e-9))}
    for name, lo, hi in (("0-1s", 0, 1), ("1-2s", 1, 2), ("2-Hs", 2, H + 1e-6)):
        r = m & (target >= lo) & (target < hi)
        out["mae_" + name] = float(np.abs(pred - target)[r].mean()) if r.any() else float("nan")
    return out


def ap_mtta(scores, labels, fps):
    """AP and mTTA exactly as training prints them (eval_utils.evaluation).
    mTTA is measured to the END OF THE CLIP, as in the training logs."""
    from eval_utils import evaluation
    toa = [50 if l else 51 for l in labels]          # what dataset_nexar.py passes
    with contextlib.redirect_stdout(io.StringIO()):  # evaluation() prints; keep output clean
        ap, mtta, _ = evaluation(scores, labels, toa, fps)
    return 100 * ap, mtta


def rescore(npz_path, tte_map, H, fps):
    z = np.load(npz_path)
    names, labels = z["file_names"].astype(str), z["labels"]
    pred, old, scores = z["tta_pred"], z["tta_true"], z["probs"]
    n_frames = pred.shape[1]

    # 1) the stored labels must be the "crash on the last frame" labels
    trim = np.stack([tta_targets(n_frames, n_frames - 1, l, fps, H) for l in labels])
    assert np.allclose(old, trim, atol=1e-5), "stored labels are not the trim-convention labels"

    # 2) corrected labels: crash frame moved tte_s seconds past the last frame
    tte = np.array([tte_map.get(n, np.nan) if l == 1 else np.nan for n, l in zip(names, labels)])
    missing = [n for n, l, t in zip(names, labels, tte) if l == 1 and np.isnan(t)]
    assert not missing, f"no tte_s for {len(missing)} accident clips, e.g. {missing[:5]}"
    new = np.stack([tta_targets(n_frames, n_frames - 1 + int(round(t * fps)), 1, fps, H)
                    if l == 1 else o for l, t, o in zip(labels, tte, old)])

    rows = []
    neg = labels == 0
    for group in ("all", 0.5, 1.0, 1.5):
        pos = (labels == 1) if group == "all" else (tte == group)
        keep = pos | neg                                  # each group is scored against all safe clips
        ap, mtta = ap_mtta(scores[keep], labels[keep], fps)
        for which, y in (("old", old), ("corrected", new)):
            r = regression_metrics(pred[keep], y[keep], labels[keep], H)
            rows.append({"group": group, "labels": which, "clips": int(pos.sum()), **r,
                         "ap": ap, "mtta_to_clip_end": mtta,
                         "mtta_to_crash": mtta + group if group != "all" else np.nan,
                         "last_frame_pred_mean": float(pred[pos, -1].mean()),
                         "last_frame_pred_median": float(np.median(pred[pos, -1])),
                         "last_frame_true": 0.0 if which == "old" else
                         (group if group != "all" else float(np.nanmean(tte)))})
    df = pd.DataFrame(rows)
    nexar_ap = df[(df.group != "all") & (df.labels == "corrected")]["ap"].mean()
    return df, nexar_ap, dict(names=names, labels=labels, pred=pred, old=old, new=new, tte=tte)


def plot_groups(d, out_png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TEXT, TEXT2, GRID, BLUE, BAND = "#191919", "#666666", "#e6e6e6", "#257de0", "#b6d5f8"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "legend.frameon": False})
    t = np.arange(d["pred"].shape[1]) / 10.0
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    for ax, g in zip(axes, (0.5, 1.0, 1.5)):
        sel = d["tte"] == g
        p = d["pred"][sel]
        ax.fill_between(t, np.percentile(p, 25, 0), np.percentile(p, 75, 0), color=BAND,
                        linewidth=0, label="middle 50% of clips")
        ax.plot(t, np.median(p, 0), color=BLUE, linewidth=2, label="model prediction (median clip)")
        ax.plot(t, d["new"][sel][0], color=TEXT, linewidth=2, label="corrected label (real crash)")
        ax.plot(t, d["old"][sel][0], color=TEXT2, linewidth=1.5, linestyle="--",
                label="old label (crash at last frame)")
        ax.set_title(f"clips that end {g} s before the crash ({sel.sum()} clips)",
                     loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("time in clip (s)")
    axes[0].set_ylabel("time to accident (s)")
    axes[0].set_ylim(0, 5.3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, y=0.905, x=0.01, ha="left", fontsize=11, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", nargs="+", default=[os.path.join(HERE, "preds_20ep_epoch4.npz"),
                                                 os.path.join(HERE, "preds_1ep_epoch0.npz")])
    ap.add_argument("--toa_csv", default=os.path.join(HERE, "hidden_toa_test.csv"))
    ap.add_argument("--horizon", type=float, default=5.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--out_csv", default=os.path.join(HERE, "rescore_summary.csv"))
    args = ap.parse_args()

    toa = pd.read_csv(args.toa_csv, dtype={"clip_id": str})
    tte_map = dict(zip(toa.clip_id.str.zfill(5), toa.tte_s.astype(float)))
    print(f"{args.toa_csv}: {len(tte_map)} clips, "
          + ", ".join(f"{k} s: {v}" for k, v in toa.tte_s.value_counts().sort_index().items()))

    all_rows = []
    for path in args.npz:
        run = os.path.splitext(os.path.basename(path))[0].replace("preds_", "")
        df, nexar_ap, d = rescore(path, tte_map, args.horizon, args.fps)
        df.insert(0, "run", run)
        all_rows.append(df)
        pd.set_option("display.width", 250)
        cols = ["group", "labels", "clips", "frames", "mae", "rmse", "r2", "mae_0-1s", "mae_1-2s",
                "mae_2-Hs", "ap", "mtta_to_clip_end", "mtta_to_crash", "last_frame_pred_mean",
                "last_frame_pred_median", "last_frame_true"]
        print(f"\n===== {run} =====")
        print(df[cols].round(3).to_string(index=False))
        print(f"Nexar-style score (mean AP of the 0.5 / 1.0 / 1.5 s groups): {nexar_ap:.2f}")
        png = os.path.join(HERE, f"fig4_corrected_labels_{run}.png")
        plot_groups(d, png, f"{run.replace('_', ', ')}: predicted time to accident vs labels, test accident clips")
        print("wrote", png)
    pd.concat(all_rows).round(4).to_csv(args.out_csv, index=False)
    print("wrote", args.out_csv)


if __name__ == "__main__":
    main()
