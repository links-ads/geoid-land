"""Seasonal-gap heatmap for the paper: train season x test season macro F1 of single-season models.

One panel per backbone (RN50, ConvNeXt-L, SegFormer-B5), shared colour scale. Rows: training season
(WI, SP, SU, AU) plus the random-season (RSS) model for comparison; columns: test season (WI..AU),
then ALL and ALL with seasonal TTA. Values are means over the 3 seeds from results/summary_f1.tsv.
The in-domain diagonal is outlined.

    python tools/plot_ss_heatmap.py [--tsv results/summary_f1.tsv] [--out ss_heatmap.pdf]
"""

import argparse
import statistics as st
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Rectangle

COLS = ["roads", "urban", "bare", "wetlands", "water", "grassl.", "agric.", "broadl.", "conif.", "shrubs", "avg."]
MODELS = [("RN50 (UperNet)", "RN50 (UperNet)"), ("ConvNeXt-L (UperNet)", "ConvNeXt-L (UperNet)"),
          ("SegFormer MiT-B5", "SegFormer MiT-B5")]
SEASONS = ["WI", "SP", "SU", "AU"]
ROWS = SEASONS + ["ALL"]                    # source keys; "ALL" = random-season (RSS) model
ROW_LABELS = SEASONS + ["RSS"]
TARGETS = SEASONS + ["ALL", "ALL (TTA)"]
COL_LABELS = SEASONS + ["ALL", "TTA"]
# single-hue sequential ramp (light -> dark blue), monotonic in lightness: readable in grayscale
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def load(tsv):
    """mean macro F1 (%) over seeds, only for (model, source, target) with all 3 seeds."""
    data = defaultdict(dict)
    model = seed = None
    for line in open(tsv):
        p = line.rstrip("\n").split("\t")
        if len(p) > 1 and p[1] == "model:":
            model, seed = p[2], (p[3][5:] if p[3].startswith("seed ") else None)
        elif seed and len(p) == len(COLS) + 2 and p[0] != "source" and all(p[2:]):
            data[(model, p[0], p[1])][seed] = float(p[-1]) * 100
    return {k: st.mean(v.values()) for k, v in data.items() if len(v) == 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default="results/summary_f1.tsv")
    ap.add_argument("--out", default="ss_heatmap.pdf")
    args = ap.parse_args()
    f1 = load(args.tsv)

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.5,
                         "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42})
    cmap = LinearSegmentedColormap.from_list("seq_blue", RAMP)
    mats = {m: np.array([[f1.get((m, r, t), np.nan) for t in TARGETS] for r in ROWS]) for m, _ in MODELS}
    vmin = np.floor(np.nanmin([np.nanmin(a) for a in mats.values()]) / 5) * 5
    vmax = np.ceil(np.nanmax([np.nanmax(a) for a in mats.values()]) / 5) * 5
    # gamma > 1 spreads the upper range (50-67), where most cells lie, over more of the ramp
    norm = PowerNorm(gamma=1.6, vmin=vmin, vmax=vmax)

    # cell positions: a gap before the ALL/TTA columns and before the RSS row
    xs = np.array([0, 1, 2, 3, 4.25, 5.25])
    ys = np.array([0, 1, 2, 3, 4.25])
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.1), sharey=True)
    for ax, (m, title) in zip(axes, MODELS):
        a = mats[m]
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                v = a[i, j]
                if np.isnan(v):
                    continue
                c = cmap(norm(v))
                ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=c, edgecolor="white", linewidth=1.0))
                lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
                ax.text(x, y, f"{v:.1f}", ha="center", va="center", fontsize=6.0,
                        color="white" if lum < 0.45 else "#1a1a1a")
            if i < 4:  # outline the in-domain cell
                ax.add_patch(Rectangle((xs[i] - 0.5, y - 0.5), 1, 1, fill=False, edgecolor="#1a1a1a", linewidth=1.1))
        ax.set_xlim(-0.6, xs[-1] + 0.6)
        ax.set_ylim(ys[-1] + 0.6, -0.6)
        ax.set_xticks(xs, COL_LABELS, fontsize=6.8)
        ax.set_yticks(ys, ROW_LABELS, fontsize=7)
        ax.xaxis.tick_top()
        ax.set_title(title, fontsize=8, pad=12)
        ax.set_aspect("equal")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Training season")
    axes[1].set_xlabel("Test season", labelpad=2)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.015, shrink=0.8)
    cb.set_label("Macro F1 (%)", fontsize=7)
    cb.set_ticks([30, 40, 50, 55, 60, 65, 70])
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(size=2, width=0.5)
    fig.savefig(args.out, bbox_inches="tight", dpi=300)
    print(f"Wrote {args.out} (colour scale {vmin:.0f}-{vmax:.0f})")


if __name__ == "__main__":
    main()
