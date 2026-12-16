"""Qualitative figure for the paper: one backbone, per-season predictions of three training strategies.

Landscape layout: rows are the S2 RGB input, the summer-trained model, random season selection (RSS)
and SeCo (location pairing); columns are the test seasons (WI, SP, SU, AU), with the two tiles side by
side. The ground truth (season-invariant label, per-pixel min over seasons as in the TTA protocol) is
shown once per tile, after its season columns. Predictions come from scripts/predict_qualitatives.sh
(<exp>/predictions/<season>/), coloured from the class-index rasters so they match the legend;
pixels that are nodata in the input are shown as "Ignored".

    python tools/plot_qualitatives_seasons.py --backbone convnext --out qual_convnext.jpg
    python tools/plot_qualitatives_seasons.py --backbone all --out qual_all.jpg   # paper figure
"""

import argparse
import glob
import os

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.gridspec import GridSpec

DATA = "data/geoid-land/test"
TILES = [("PL007L2_SZCZECIN_32633_1", "Szczecin (PL)"), ("RS003L1_NIS_32634_0", "Niš (RS)")]
SEASONS = [("WI", "Winter"), ("SP", "Spring"), ("SU", "Summer"), ("AU", "Autumn")]
# seed-42 runs shown in the paper. Glob patterns over outputs/: the most recent matching
# experiment is used (predictions from scripts/predict_qualitatives.sh).
EXPS = {
    "convnext": ("ConvNeXt-L (UPerNet)", [
        "water_upernet_convnext_l_10ch_pre_weights_ss_su_*_seed42",
        "water_upernet_convnext_l_10ch_pre_weights_rndseason_*_seed42",
        "water_upernet_convnext_l_pre_weights_biphase_*_location_seed42"]),
    "segformer": ("SegFormer MiT-B5", [
        "water_segformer_b5_pre_weights_ss_su_*_seed42",
        "water_segformer_b5_pre_weights_rndseason_*_seed42",
        "water_segformer_b5_pre_weights_biphase_*_location_seed42"]),
    "rn50": ("ResNet-50 (UPerNet)", [
        "water_upernet_rn50_pre_weights_ss_su_*_seed42",
        "water_upernet_rn50_pre_weights_rndseason_*_seed42",
        "water_upernet_rn50_pre_weights_biphase_*_location_seed42"]),
}
MODEL_TITLES = ["Summer-trained", "RSS", "SeCo"]

# class colours and names, as in assets/geoid_land_palette.qml
COLOR_MAP = {
    0: (0xf9, 0x58, 0x49), 1: (0xd6, 0x3a, 0x3d), 2: (0x9a, 0x9a, 0x9a), 3: (0x96, 0x6b, 0xc4),
    4: (0x2b, 0x50, 0xc6), 5: (0xf9, 0x9f, 0x27), 6: (0xfd, 0xd3, 0x27), 7: (0x24, 0x98, 0x01),
    8: (0x08, 0x62, 0x00), 9: (0x8d, 0x8c, 0x00), 255: (0x2c, 0x2c, 0x2c),
}
CLASS_NAMES = {0: "Roads", 1: "Urban", 2: "Bare", 3: "Wetlands", 4: "Water", 5: "Grassland",
               6: "Agricultural", 7: "Broadleaves", 8: "Coniferous", 9: "Shrubs", 255: "Ignored"}


def colorize(band):
    lut = np.zeros((256, 3), dtype=np.float32)
    for v, c in COLOR_MAP.items():
        lut[v] = np.array(c, dtype=np.float32) / 255.0
    return lut[band]


def read_s2(tile, season):
    """RGB (bands 3,2,1) with a 2-98 percentile stretch, and the nodata mask (all bands zero)."""
    with rasterio.open(f"{DATA}/s2l2a/{tile}_{season}.tif") as f:
        bands = f.read().astype(np.float32)
    nodata = (bands == 0).all(axis=0)
    rgb = np.moveaxis(bands[[2, 1, 0]], 0, -1)
    valid = rgb[~nodata]
    if valid.size:
        p2, p98 = np.percentile(valid, [2, 98])
        rgb = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)
    rgb[nodata] = 0
    return rgb, nodata


def read_gt(tile):
    """Season-invariant label: per-pixel min over the available seasons (removes 255 padding)."""
    labels = []
    for s, _ in SEASONS:
        p = f"{DATA}/labels/{tile}_{s}.tif"
        if os.path.exists(p):
            with rasterio.open(p) as f:
                labels.append(f.read(1))
    return np.min(np.stack(labels), axis=0)


def resolve_exp(pattern):
    matches = sorted(glob.glob(f"outputs/{pattern}"))
    if not matches:
        raise FileNotFoundError(f"no experiment matches outputs/{pattern}")
    return os.path.basename(matches[-1])


def read_pred(exp, season, tile):
    folder = f"outputs/{resolve_exp(exp)}/version_0/predictions/{season}"
    files = [f for f in glob.glob(f"{folder}/{tile}*.tif") if not f.endswith("_rgb.tif")]
    if len(files) != 1:
        raise FileNotFoundError(f"expected one prediction for {tile} in {folder}, found {files}"
                                " (run scripts/predict_qualitatives.sh)")
    with rasterio.open(files[0]) as f:
        return f.read(1)


def crop(a, box):
    if box is None:
        return a
    y, x, s = box
    return a[y:y + s, x:x + s]


SHORT = {"convnext": "ConvNeXt-L", "segformer": "SegFormer MiT-B5", "rn50": "ResNet-50"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=sorted(EXPS) + ["all"], required=True,
                    help="one backbone, or 'all' for a single figure with the three backbones stacked")
    ap.add_argument("--out", required=True)
    ap.add_argument("--crop", type=int, nargs=3, metavar=("Y", "X", "SIZE"), default=None,
                    help="optional square crop applied to every panel (pixels)")
    ap.add_argument("--title", action="store_true", help="print the backbone name above the figure")
    args = ap.parse_args()
    merged = args.backbone == "all"
    backbones = ["convnext", "segformer", "rn50"] if merged else [args.backbone]

    plt.rcParams.update({"font.family": "serif", "font.size": 7})
    # rows: S2 input, then (summer-trained, RSS, SeCo) for each backbone, with a small gap between
    # backbone groups; columns: test seasons, the two tiles side by side, each block followed by its
    # ground truth (shown once), with a narrow spacer between the blocks
    rows = [("S2 RGB", None, None)]               # (row title, experiment, backbone key)
    heights = [1.0]
    for bi, b in enumerate(backbones):
        if merged:
            rows.append((None, None, None)); heights.append(0.12)   # spacer row
        for mt, e in zip(MODEL_TITLES, EXPS[b][1]):
            rows.append((mt, e, b)); heights.append(1.0)
    n_s = len(SEASONS)
    # each tile block: season columns, [merged: a narrow gap], ground truth
    gt_gap = 0.14 if merged else None
    blk = [1] * n_s + ([gt_gap] if merged else []) + [1]
    block = len(blk)
    gt_col = block - 1                            # ground-truth column index inside a block
    ratios = (blk + [0.18]) * (len(TILES) - 1) + blk
    W = 7.16                                      # IEEE double-column text width (inches)
    left = 0.80 if merged else 0.62               # room for the row (and backbone) titles
    right = 0.05
    panel = (W - left - right) / (sum(ratios) * 1.04)
    top_pad, bottom_pad = 0.42, 0.42              # tile + season titles; legend
    H = sum(heights) * panel * 1.06 + top_pad + bottom_pad
    fig = plt.figure(figsize=(W, H))
    gs = GridSpec(len(rows), len(ratios), figure=fig, width_ratios=ratios, height_ratios=heights,
                  wspace=0.04, hspace=0.06, left=left / W, right=1 - right / W,
                  top=1 - top_pad / H, bottom=bottom_pad / H)

    def show(ax, img):
        ax.imshow(img, interpolation="antialiased", interpolation_stage="rgba")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.3)

    for ti, (tile, tile_label) in enumerate(TILES):
        c0 = ti * (block + 1)
        for si, (season, season_label) in enumerate(SEASONS):
            s2, nodata = read_s2(tile, season)
            s2, nodata = crop(s2, args.crop), crop(nodata, args.crop)
            for r, (rt, e, _) in enumerate(rows):
                if rt is None:
                    continue
                img = s2 if e is None else colorize(np.where(nodata, 255, crop(read_pred(e, season, tile), args.crop)))
                ax = fig.add_subplot(gs[r, c0 + si])
                show(ax, img)
                if r == 0:
                    ax.set_title(season_label, fontsize=7, pad=2)
                if ti == 0 and si == 0:
                    ax.set_ylabel(rt, fontsize=7)
        gt_img = colorize(crop(read_gt(tile), args.crop))
        if merged:
            # ground truth repeated in every row, next to each prediction row
            for r, (rt, _, _) in enumerate(rows):
                if rt is None:
                    continue
                ax = fig.add_subplot(gs[r, c0 + gt_col])
                show(ax, gt_img)
                if r == 0:
                    ax.set_title("Ground truth", fontsize=7, pad=2)
        else:
            # ground truth once per tile, in the middle rows of the block's last column
            ax = fig.add_subplot(gs[1:3, c0 + gt_col])
            show(ax, gt_img)
            ax.set_title("Ground truth", fontsize=7, pad=2)
        # tile name centred above its block
        x0 = gs[0, c0].get_position(fig).x0
        x1 = gs[0, c0 + gt_col].get_position(fig).x1
        fig.text((x0 + x1) / 2, 1 - 0.1 / H, tile_label, ha="center", va="top", fontsize=8, fontweight="bold")

    if merged:  # backbone name, rotated, to the left of each group of three rows
        for b in backbones:
            idx = [r for r, (_, _, rb) in enumerate(rows) if rb == b]
            y0 = gs[idx[-1], 0].get_position(fig).y0
            y1 = gs[idx[0], 0].get_position(fig).y1
            fig.text((left - 0.42) / W, (y0 + y1) / 2, SHORT[b], rotation=90, ha="center", va="center",
                     fontsize=8, fontweight="bold")

    keys = [k for k in sorted(COLOR_MAP) if k != 255] + [255]
    handles = [mpatches.Patch(facecolor=np.array(COLOR_MAP[k]) / 255.0, edgecolor="gray", linewidth=0.4,
                              label=CLASS_NAMES[k]) for k in keys]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=6.5, frameon=False,
               bbox_to_anchor=(0.5 + left / W / 2, 0.0), handlelength=1.2, columnspacing=1.0,
               labelspacing=0.3)
    if args.title and not merged:
        fig.suptitle(EXPS[args.backbone][0], fontsize=9, y=1.0)
    # JPEG keeps the file small; quality 90 avoids visible artefacts on the class maps
    kw = {"pil_kwargs": {"quality": 90}} if args.out.lower().endswith((".jpg", ".jpeg")) else {}
    fig.savefig(args.out, dpi=300, bbox_inches="tight", **kw)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
