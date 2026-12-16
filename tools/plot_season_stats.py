"""Dataset figures of the paper: season occurrence per split and number of seasons per tile (figures/)."""
from pathlib import Path
from collections import defaultdict, Counter

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.transforms import blended_transform_factory
import numpy as np

ROOT = Path(__file__).parent.parent / "data/geoid-land"
IMG_DIR = "s2l2a"
SEASONS = ["WI", "SP", "SU", "AU"]
SEASON_LABELS = ["Winter", "Spring", "Summer", "Autumn"]
SUBSETS = ["train", "val", "test"]
SUBSET_LABELS = ["Train", "Val", "Test"]

# ── Collect stats ────────────────────────────────────────────────────────────
season_pct = {}
n_seasons_dist = {}
n_tiles = {}
n_images = {}

for subset in SUBSETS:
    subset_dir = ROOT / subset / IMG_DIR
    tile_seasons = defaultdict(list)
    for p in sorted(subset_dir.glob("*.tif")):
        parts = p.stem.split("_")
        tile_seasons["_".join(parts[:-1])].append(parts[-1])

    n_tiles[subset] = len(tile_seasons)
    total = sum(len(v) for v in tile_seasons.values())
    n_images[subset] = total
    dist = Counter(len(v) for v in tile_seasons.values())
    occ = Counter(s for seasons in tile_seasons.values() for s in seasons)

    season_pct[subset] = {s: 100 * occ[s] / total for s in SEASONS}
    n_seasons_dist[subset] = {
        k: 100 * dist.get(k, 0) / n_tiles[subset] for k in [1, 2, 3, 4]
    }

# ── Shared style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SUBSET_COLORS = ["#1565C0", "#F9A825", "#C62828"]  # blue, yellow, red
width = 0.25

def make_legend_handles(counts):
    return [
        mpatches.Patch(color=SUBSET_COLORS[i], alpha=0.88,
                       label=f"{label} (n={counts[s]})")
        for i, (s, label) in enumerate(zip(SUBSETS, SUBSET_LABELS))
    ]

# Figure 1 is "% of images" -> image counts; Figure 2 is "% of tiles" -> tile counts.
legend_handles_images = make_legend_handles(n_images)
legend_handles_tiles = make_legend_handles(n_tiles)

DOCS = Path(__file__).parent.parent / "figures"
DOCS.mkdir(exist_ok=True)

# ── Figure 1: season occurrence ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.5, 3.0))
x = np.arange(len(SEASONS))
for i, (subset, label) in enumerate(zip(SUBSETS, SUBSET_LABELS)):
    vals = [season_pct[subset][s] for s in SEASONS]
    ax.bar(x + (i - 1) * width, vals, width=width,
           color=SUBSET_COLORS[i], alpha=0.88, label=label, zorder=3)

ax.axhline(25, color="gray", lw=0.9, ls="--", zorder=2)
ax.text(1.02, 25, "balanced\n(25%)", ha="left", va="center",
        fontsize=7, color="gray", clip_on=False,
        transform=blended_transform_factory(ax.transAxes, ax.transData))
ax.set_xticks(x)
ax.set_xticklabels(SEASON_LABELS)
ax.set_ylabel("% of images")
ax.set_ylim(0, 32)
ax.yaxis.grid(True, lw=0.4, alpha=0.5, zorder=0)
ax.set_axisbelow(True)
fig.legend(handles=legend_handles_images, loc="lower center", ncol=3,
           frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(pad=1.2, rect=[0, 0.1, 1, 1])
for ext in ("pdf", "png"):
    out = DOCS / f"season_occurrence.{ext}"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print(f"Saved → {out}")

# ── Figure 2: seasons-per-tile completeness ───────────────────────────────────
fig, ax = plt.subplots(figsize=(5.5, 3.0))
x = np.arange(1, 5)
for i, (subset, label) in enumerate(zip(SUBSETS, SUBSET_LABELS)):
    vals = [n_seasons_dist[subset].get(k, 0) for k in [1, 2, 3, 4]]
    ax.bar(x + (i - 1) * width, vals, width=width,
           color=SUBSET_COLORS[i], alpha=0.88, label=label, zorder=3)

ax.set_xticks(x)
ax.set_xticklabels(["1", "2", "3", "4"])
ax.set_xlabel("Number of seasons per tile")
ax.set_ylabel("% of tiles")
ax.yaxis.grid(True, lw=0.4, alpha=0.5, zorder=0)
ax.set_axisbelow(True)
fig.legend(handles=legend_handles_tiles, loc="lower center", ncol=3,
           frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(pad=1.2, rect=[0, 0.1, 1, 1])
for ext in ("pdf", "png"):
    out = DOCS / f"season_completeness.{ext}"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print(f"Saved → {out}")
