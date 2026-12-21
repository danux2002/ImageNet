"""Draw the figures used in RESULTS_ANALYSIS.md from the three results CSVs.

Run from anywhere:  python docs/results/nexar_tta/make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# Reference palette, light mode (validated: 3 slots pass all-pairs CVD checks).
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
RUNS = [  # (file, label, color, marker)
    ("run_1ep.csv", "1-epoch run", "#257de0", "o"),
    ("run_10ep.csv", "10-epoch run", "#f47230", "s"),
    ("run_20ep.csv", "20-epoch run", "#00b894", "^"),
]
BLUES = {"0-1s": "#0e3d7e", "1-2s": "#2370cd", "2-Hs": "#84b9f3"}  # ordinal: near impact = darkest

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "figure.facecolor": "white",
})

data = [(pd.read_csv(os.path.join(HERE, f)), lab, c, m) for f, lab, c, m in RUNS]


def style_epoch_axis(ax):
    ax.set_xlim(-0.6, 19.6)
    ax.set_xticks(range(0, 20, 2))
    ax.set_xlabel("epoch")


# ---- Figure 1: the four headline metrics by epoch, one panel each (no dual axes) --------------
panels = [("test_ap", "Test AP (%)  - higher is better", None),
          ("test_mTTA", "mTTA (s)  - higher is earlier warning", None),
          ("mae", "MAE on accident frames (s)  - lower is better", 1.25),
          ("r2", "R²  - 0 = no better than always guessing 2.45 s", 0.0)]
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, (col, title, ref) in zip(axes.ravel(), panels):
    for d, lab, c, m in data:
        ax.plot(d["epoch"], d[col], color=c, marker=m, markersize=5, linewidth=2, label=lab,
                markeredgecolor="white", markeredgewidth=1)
    if ref is not None:
        ax.axhline(ref, color=TEXT2, linewidth=1, linestyle="--")
        if col == "mae":  # the R² panel's title already explains its zero line
            ax.annotate("guess 2.45 s for every frame", xy=(19.4, ref), xytext=(0, -3),
                        textcoords="offset points", ha="right", va="top", fontsize=8, color=TEXT2)
    ax.set_title(title, loc="left")
    style_epoch_axis(ax)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(HERE, "fig1_metrics_by_epoch.png"), dpi=150)
plt.close(fig)

# ---- Figure 2: error by distance to impact, 20-epoch run -------------------------------------
d20 = data[2][0]
fig, ax = plt.subplots(figsize=(9, 4.5))
names = {"0-1s": "0-1 s before impact", "1-2s": "1-2 s before impact", "2-Hs": "2-5 s before impact"}
for key, color in BLUES.items():
    col = "mae_" + key
    ax.plot(d20["epoch"], d20[col], color=color, linewidth=2, marker="o", markersize=4,
            markeredgecolor="white", markeredgewidth=1)
    ax.annotate(names[key], xy=(19, d20[col].iloc[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=9, color=TEXT)
ax.set_title("Test MAE by distance to impact (20-epoch run): errors are largest near the crash",
             loc="left")
ax.set_ylabel("MAE (s)")
style_epoch_axis(ax)
ax.set_xlim(-0.6, 23.5)
ax.set_ylim(0, 3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig2_mae_by_range.png"), dpi=150)
plt.close(fig)

# ---- Figure 3: the bias trade-off across all 31 evaluated epochs ------------------------------
allr = pd.concat([d.assign(run=lab) for d, lab, _, _ in data], ignore_index=True)
r = allr["neg_frac_below_1s"].corr(allr["mae"])
fig, ax = plt.subplots(figsize=(7.5, 5))
for d, lab, c, m in data:
    ax.scatter(100 * d["neg_frac_below_1s"], d["mae"], s=55, color=c, marker=m, label=lab,
               edgecolors="white", linewidths=1.5, zorder=3)
ax.set_xlabel("false-alarm frames: % of safe-clip frames predicted < 1 s")
ax.set_ylabel("MAE on accident frames (s)")
ax.set_title(f"Fewer false alarms come with larger accident errors (r = {r:.2f})", loc="left")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig3_bias_tradeoff.png"), dpi=150)
plt.close(fig)

print("wrote fig1_metrics_by_epoch.png, fig2_mae_by_range.png, fig3_bias_tradeoff.png")
