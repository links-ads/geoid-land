# GEOID-Land: a Pan-European Dataset and Benchmark for Season-Robust Land Cover Mapping

Official code for the paper **"GEOID-Land: a Pan-European Dataset and Benchmark for Season-Robust Land Cover Mapping"**
(L. Barco, M. Galatola, A. Bragagnolo, G. Chiriaco, C. Rossi, E. Arnaudo, P. Garza).

**Dataset:** [huggingface.co/datasets/links-ads/geoid-land](https://huggingface.co/datasets/links-ads/geoid-land) ·
**Code:** [github.com/links-ads/geoid-land](https://github.com/links-ads/geoid-land)

GEOID-Land is a Sentinel-2 dataset for land cover segmentation under **seasonal shift**. It covers 749 European
cities. Each area has four cloud-free seasonal mosaics (winter, spring, summer, autumn 2018) paired over the same
ground, with dense 10-class labels derived from Urban Atlas 2018 and the Copernicus High Resolution Layers.
This repository holds everything needed to reproduce the experiments of the paper:

| Family | What it tests | Runs |
|---|---|---|
| **Single-season** training | the *seasonal gap*: train on one season, test on every season | 3 backbones × 4 seasons × 3 seeds = 36 |
| **Seasonal experts** (test only) | the four single-season models together, each image routed to the model of its season | 9 tests |
| **Random season selection (RSS)** | train on all seasons, one random season per sample, same budget as single-season | 4 architectures × 3 seeds = 12 |
| **Multi-temporal fusion** | early / late (features or logits; mean or attention) fusion of all seasons of a tile | 3 × 5 variants × 3 seeds = 45 |
| **Native multi-temporal** | U-TAE, TSViT, Galileo-Tiny, Prithvi-EO-2.0 100M / 300M on the seasonal sequence of a tile | 5 models × 3 seeds = 15 |
| **SeCo** | dense seasonal contrastive loss (location or class pairing) on the decoder features | 3 × 2 pairings × 3 seeds = 18 |
| **Seasonal TTA** | sum of the per-season logits at test time, applied to every single-date model | test protocol |

The per-class test F1 and IoU of every run behind the paper tables are in [`results/`](results/).

---

## Contents

- [Installation](#installation)
- [Dataset](#dataset)
- [Repository structure](#repository-structure)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Evaluation protocols](#evaluation-protocols)
- [Experimental settings](#experimental-settings)
- [Results](#results)
- [Figures](#figures)
- [Citation](#citation)
- [License and acknowledgements](#license-and-acknowledgements)

---

## Installation

Python ≥ 3.11 and a CUDA GPU are required. The pinned versions in `pyproject.toml` are the ones used for the paper.

```console
$ git clone https://github.com/links-ads/geoid-land.git && cd geoid-land
$ python -m venv .venv && source .venv/bin/activate
$ pip install -e .
```

PyTorch is pinned to `torch==2.10.0`. If you need a build for a specific CUDA version, install it from the
[PyTorch index](https://pytorch.org/get-started/locally/) first, e.g.
`pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128`.

The ImageNet weights of the encoders are downloaded automatically by `segmentation-models-pytorch` / `timm`
the first time a model is built.

The [native multi-temporal models](#native-multi-temporal-architectures) need two extra steps. Prithvi-EO-2.0
is built with [TerraTorch](https://github.com/IBM/terratorch), an optional dependency, and the two foundation
models need their released weights:

```console
$ pip install -e ".[prithvi]"               # terratorch==1.2.1, only for the Prithvi-EO-2.0 configs
$ python tools/download_pretrained.py       # Galileo-Tiny + Prithvi-EO-2.0 100M-TL / 300M-TL -> pretrained/
```

U-TAE and TSViT are trained from scratch and need neither step.

---

## Dataset

The dataset is hosted on the Hugging Face Hub: **[`links-ads/geoid-land`](https://huggingface.co/datasets/links-ads/geoid-land)**
(see its dataset card for a full description). It is stored as WebDataset tar shards of GeoTIFFs (at most 1 GB each,
per split and layer). `tools/download_dataset.py` downloads them, checks their sha256 and unpacks them into
`data/geoid-land`, the `data.root` of every config:

```console
$ python tools/download_dataset.py                                # full dataset, 350 GB
$ python tools/download_dataset.py --split test                   # test split only, 105 GB (e.g. to evaluate released models)
$ python tools/download_dataset.py --split train val --season SU  # summer images of train and val only
$ python tools/download_dataset.py --tile PL007L2_SZCZECIN_32633_1   # one tile, all its seasons
$ python tools/download_dataset.py --list                         # what would be downloaded, and its size
```

With `--season` or `--tile`, only the selected files are read out of the shards by byte range. Otherwise whole shards
are downloaded (peak disk usage: the selection plus `--workers` × 1 GB) and deleted once unpacked. Downloads resume if
interrupted. To keep the data elsewhere, pass `--dest /path/to/parent` (the data goes to `<parent>/geoid-land`) and
either symlink it to `data/geoid-land` or change `root` in `configs/datasets/*.py` and `configs/multi_temporal/base_*.py`.

Layout:

```
data/geoid-land/
├── train/
│   ├── s2l2a/    <TILE>_<SEASON>.tif   Sentinel-2 L2A, 10 bands, int16, 2048 × 2048 px at 10 m
│   └── labels/   <TILE>_<SEASON>.tif   class map, 0-9 = classes, 255 = ignore
├── val/
├── test/
└── metadata/     tiles.csv, images.csv, class_stats.csv, classes.json, QGIS palette
```

`<TILE>` is `<FUA code>_<CITY>_<UTM EPSG>_<tile index>` (e.g. `PL007L2_SZCZECIN_32633_1`) and `<SEASON>` is one of
`WI`, `SP`, `SU`, `AU`. Not every tile has all four seasons (winter is missing most often).

| Split | Cities | Tiles | Images | WI | SP | SU | AU |
|---|---|---|---|---|---|---|---|
| train | 425 | 792 | 3,025 | 671 | 787 | 789 | 778 |
| val | 123 | 202 | 756 | 155 | 200 | 199 | 202 |
| test | 201 | 424 | 1,620 | 357 | 420 | 420 | 423 |

**Raster bands** (in file order): B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12. The configs feed them to the
model in the order `bands=[3, 2, 1, 4, 5, 6, 7, 8, 9, 10]` (R, G, B first, so the RGB filters of the ImageNet
stem line up with the right bands). Pixels are scaled to reflectance (`DN / 10000`) and clipped to [0, 1];
no per-band standardisation is applied.

**Classes** (index: name): 0 roads, 1 urban, 2 bare, 3 wetlands, 4 water, 5 grassland, 6 agricultural,
7 broadleaves, 8 coniferous, 9 shrubs; 255 = ignored (unlabelled, excluded classes, or nodata in that season).
The labels describe the season-invariant land cover: the label files of a tile differ only in their
per-season nodata pixels.

---

## Repository structure

```
geoid-land/
├── configs/
│   ├── models/            encoder/decoder definitions (UPerNet RN50, UPerNet ConvNeXt-L, SegFormer MiT-B5, UNet RN50)
│   ├── datasets/          data settings: all seasons, one season (wi/sp/su/au), or all seasons per sample (seasonal)
│   ├── single_season/     <backbone>_<season>.py          single-season baselines
│   ├── random_season/     <backbone>.py                   random season selection (RSS)
│   ├── multi_temporal/    <backbone>_mt_<variant>.py      multi-temporal fusion (base_<backbone>.py holds the shared settings)
│   ├── multi_temporal_native/  <model>.py                 U-TAE, TSViT, Galileo-Tiny, Prithvi-EO-2.0 100M / 300M
│   └── seco/              <backbone>_<location|class>.py  seasonal contrastive learning
├── src/geoid_land/
│   ├── datasets.py        single-date, seasonal (all seasons of a tile) crop and full-image datasets
│   ├── datamodules.py     Lightning data module: augmentations, samplers, collate
│   ├── samplers/          random valid-crop, random-season and sequential grid samplers
│   ├── models/            model builder (smp + native models), SeCo head (heads/seco.py)
│   │   ├── utae.py, tsvit.py      U-TAE and TSViT
│   │   ├── temporal_fm.py         Galileo / Prithvi-EO-2.0 encoders + feature pyramid + UPerNet
│   │   └── galileo_single_file.py Galileo encoder (from the official repository)
│   ├── modules/
│   │   ├── segmentation.py    single-date model: CE training, SeCo loss, seasonal TTA test
│   │   ├── multi_temporal.py  early/late fusion and native multi-temporal models
│   │   └── season_experts.py  test-time routing to the single-season models
│   └── tiling/            smooth sliding-window inference for full-tile predictions
├── tools/
│   ├── launch.py              train / resume / test / test-experts
│   ├── download_dataset.py    dataset download from the Hugging Face Hub (WebDataset shards -> data/geoid-land)
│   ├── make_shards.py         builds the Hub shards from a local copy of the dataset (maintainers only)
│   ├── download_pretrained.py Galileo-Tiny and Prithvi-EO-2.0 weights from the Hugging Face Hub
│   ├── extract_results.py     test logs -> per-class TSV tables (results/)
│   ├── plot_ss_heatmap.py     seasonal-gap heatmap
│   ├── plot_qualitatives_seasons.py   qualitative figure
│   ├── plot_season_stats.py   dataset season statistics figures
│   └── compute_class_weights.py       class weights of the CE loss
├── scripts/               one script per experiment family (train + all tests)
├── results/               summary_f1.tsv, summary_iou.tsv, mt_native_results.csv: the numbers of the paper
└── assets/                QGIS palette of the classes
```

---

## Reproducing the experiments

All commands run from the repository root. Each `scripts/*.sh` trains every configuration of a family with the
three seeds of the paper (42, 127, 17), then tests the **last (epoch-19) checkpoint** with the protocols below.
Training logs and test logs go to `logs/`, experiments to `outputs/`.

```console
$ bash scripts/single_season.sh          # 36 runs
$ bash scripts/season_experts.sh         # 9 tests, needs the single-season runs
$ bash scripts/random_season.sh          # 12 runs
$ bash scripts/multi_temporal.sh         # 45 runs
$ bash scripts/seco.sh                   # 18 runs
$ bash scripts/multi_temporal_native.sh  # 15 runs
```

The scripts take the backbones as arguments and a few environment variables, so you can split the work, e.g.
across the jobs of a cluster:

```console
$ SEEDS=42 bash scripts/single_season.sh upernet_rn50                 # one backbone, one seed
$ SEASONS="su wi" bash scripts/single_season.sh segformer_b5
$ VARIANTS="early late_features_attention" bash scripts/multi_temporal.sh upernet_convnext_l
$ MODES=location bash scripts/seco.sh upernet_rn50
$ SKIP_TRAIN=1 bash scripts/random_season.sh                          # re-run only the tests of existing runs
$ TEST_BS=2 bash scripts/random_season.sh                             # smaller test batch (metrics do not change)
```

Backbone names: `upernet_rn50`, `upernet_convnext_l`, `segformer_b5` (plus `unet_rn50` for `random_season.sh`).
Multi-temporal variants: `early`, `early_sdrop`, `late_logits_mean`, `late_features_mean`, `late_features_attention`.
Native models (arguments of `multi_temporal_native.sh`): `utae`, `tsvit`, `galileo_tiny`, `prithvi_eo_v2_100`,
`prithvi_eo_v2_300`.

### Running a single experiment by hand

```console
# train: creates outputs/<name>_<timestamp>[_<pairing>]_seed<seed>/version_0/{config.py,weights/,tensorboard logs}
$ python tools/launch.py train -c configs/random_season/upernet_convnext_l.py --seed 42

# test the epoch-19 checkpoint
$ EXP=outputs/water_upernet_convnext_l_10ch_pre_weights_rndseason_<timestamp>_seed42/version_0
$ python tools/launch.py test -e $EXP -c $EXP/weights/model-epoch=19-*.ckpt --sssuite    # WI, SP, SU, AU, ALL
$ python tools/launch.py test -e $EXP -c $EXP/weights/model-epoch=19-*.ckpt --seasonal   # ALL (TTA)
$ python tools/launch.py test -e $EXP -c $EXP/weights/model-epoch=19-*.ckpt -s WI        # one season

# seasonal experts: four single-season experiments of the same backbone and seed
$ python tools/launch.py test-experts --sp <exp_sp> --su <exp_su> --au <exp_au> --wi <exp_wi>

# resume an interrupted training from its last checkpoint
$ python tools/launch.py resume -e $EXP
```

The `water_..._pre_weights_...` experiment names come from the configs and are parsed by `tools/extract_results.py`;
keep them if you want to aggregate the results automatically.

### Predictions

`--predict` writes GeoTIFF class maps (same georeference as the input) instead of computing metrics, using
smooth sliding-window inference over the full 2048 × 2048 tiles:

```console
$ python tools/launch.py test -e $EXP -c <ckpt> --predict -s SU -t PL007L2_SZCZECIN_32633_1      # <EXP>/predictions/SU/
$ python tools/launch.py test -e $EXP -c <ckpt> --predict --seasonal-preds --save-rgb            # every season, + RGB rendering
$ python tools/launch.py test -e $EXP -c <ckpt> --predict --seasonal                              # one map per tile (TTA or fusion)
```

### Aggregating the results

```console
$ python tools/extract_results.py -o summary_f1.tsv --provenance
$ python tools/extract_results.py --metric iou -o summary_iou.tsv
```

This parses the test logs in `logs/` and writes one block per backbone and seed, plus the mean over seeds,
with rows `source → target` and the per-class and macro scores, in the same format as `results/`.
`--provenance` prints the log every number comes from.

### Hardware and run time

The paper runs used one NVIDIA A100 per run (a full card or a 40 GB MIG slice); the RN50 single-season and
random-season models fit on an 11 GB RTX 2080 Ti for training. The seasonal TTA test of RN50 needs a smaller
test batch on 11 GB cards (`TEST_BS=2` or `--batch-size-eval 2`). Training is fp32, except SeCo, TSViT, Galileo and Prithvi (`16-mixed`);
tests run in fp16.

---

## Evaluation protocols

All metrics are computed with `torchmetrics` over the whole test set (10 classes, ignore index 255): macro F1
(the main metric), macro IoU, precision, recall, and per-class F1 and IoU. Test images are covered with a
non-overlapping grid of 512 × 512 crops.

| Target | Command | Input | Reference |
|---|---|---|---|
| **WI / SP / SU / AU** | `test --sssuite` (or `-s <SEASON>`) | images of that season only, each on its own | its label |
| **ALL** | `test --sssuite` (or `-s '*'`) | every tile-season image, each on its own | its label |
| **ALL (TTA)** | `test --seasonal` | all available seasons of a tile | season-invariant label |
| **SS experts, ALL** | `test-experts` | every image, sent to the single-season model of its season | its label |

**Seasonal TTA.** For single-date models (single-season, RSS, SeCo) each season of a tile is predicted on its own;
the logits are summed over the available seasons (padded seasons and nodata pixels contribute zero) and the
argmax gives one map per tile. For **multi-temporal** models the same flag runs the model's own learned fusion
over all seasons, and `--sssuite` measures robustness to missing seasons (a single season as input; for early
fusion the other slots are zero and flagged as unavailable). The season-invariant reference is the per-pixel
minimum over the label files of the tile, which removes the per-season 255 padding.

**Seasonal experts + TTA** (`test-experts --tta`) is implemented but not reported: it would mix seasonal
specialisation with a four-network ensemble.

---

## Experimental settings

### Common to all experiments

| Item | Value |
|---|---|
| Input | 10 Sentinel-2 bands, reflectance / 10000 clipped to [0, 1] |
| Training crops | 512 × 512, top-left corner sampled inside the labelled area of the tile |
| Augmentation | horizontal flip, vertical flip (p = 0.5), shift-scale-rotate (rotation ±180°, p = 0.5) |
| Loss | cross-entropy, ignore index 255, class weights `[4.94, 2.59, 5.43, 7.03, 3.63, 3.01, 1.0, 2.2, 2.53, 2.51]` (`tools/compute_class_weights.py`) |
| Optimiser | AdamW, lr 1e-4, weight decay 1e-4, constant learning rate |
| Epochs | 20; the **last checkpoint (epoch 19)** is tested (no model selection on validation) |
| Decoder normalisation | every BatchNorm of the decoder replaced by GroupNorm(32) |
| Encoders | ImageNet-pretrained, stem adapted to 10 channels by `segmentation-models-pytorch` / `timm` |
| Seeds | 42, 127, 17 (`--seed`); results are reported as the mean over seeds |

### Architectures

| Config | Encoder | Decoder | Parameters |
|---|---|---|---|
| `configs/models/upernet_rn50_smp.py` | ResNet-50 | UPerNet | 30.0 M |
| `configs/models/upernet_convnext_l_10ch.py` | ConvNeXt-Large (`tu-convnext_large`) | UPerNet | 200.5 M |
| `configs/models/segformer_mit-b5_10ch_smp.py` | MiT-B5 | SegFormer MLP head | 82.0 M |
| `configs/models/unet_rn50_smp.py` | ResNet-50 | UNet (RSS only) | 32.5 M |

### Per family

| | Single-season | RSS | Multi-temporal | SeCo |
|---|---|---|---|---|
| Training data | one season | all seasons, one random season per sample | all seasons of a tile jointly | all seasons of a tile jointly |
| Samples per epoch | grid crops of that season's training images | 792 tiles × 16 = 12,672 crops (single-season budget) | 12,672 multi-season samples | 12,672 multi-season samples |
| Validation | same season | all seasons, each on its own | all seasons (fused) | all seasons, each on its own |
| Batch | 8 crops | 8 crops | 2 tiles (× up to 4 seasons) | 4 tiles (× up to 4 seasons), gradient accumulation 4 |
| Same augmentation for all seasons | — | — | yes | yes |
| Extra | — | `RandomSeasonValidTiledSampler` | fusion (below) | λ · InfoNCE, λ = 0.2 with 2-epoch linear warm-up |
| Precision | fp32 | fp32 | fp32 | 16-mixed, gradient clipping 1.0 |

### Multi-temporal architectures

Implemented in `src/geoid_land/modules/multi_temporal.py` (`MultiTemporalModule`), configured by
`configs/multi_temporal/base_<backbone>.py` and the per-variant configs `<backbone>_mt_<variant>.py`.
Unlike the other families, these models take **all available seasons of a tile at once** and produce
**a single segmentation map** per tile.

**Input and target.** Each sample is a 512 × 512 crop with all of its seasons, `x` of shape `[B, S, 10, H, W]`.
`S` is padded to 4 slots, and a mask `season_mask [B, S]` flags the real slots. A pixel is **valid** in a season
if that season is present and the pixel is not nodata (not 0 in all bands). The same random augmentation is
applied to every season of the crop (`aligned_seasons=True`), so pixels stay in correspondence. The target is the
season-invariant label, the per-pixel minimum over the seasons' label files. It is the same reference as the
seasonal-TTA test, so fused models and TTA are scored against identical labels.

**Fusion variants.** All variants share the backbones, loss and schedule of the other experiments. Only the point
where the seasons are combined changes:

| Variant | Where seasons are fused | How |
|---|---|---|
| `early` | input | The seasons go into **fixed slots by season identity** (WI, SP, SU, AU) and are concatenated on the channel axis (4 × 10 = 40 channels). Four **availability channels** follow, one per slot: the pixel-validity map of that season. That gives **44 input channels**. Missing seasons and nodata pixels are zero-filled. The encoder stem is built for 44 channels and initialised from ImageNet as in the single-date models. |
| `early_sdrop` | input | As `early`, plus **season dropout** during training: each available season is removed (zeroed, availability 0) with p = 0.3, and at least one season is always kept per tile. This simulates missing acquisitions and makes the model robust to them. |
| `late_logits_mean` | output logits | One **shared single-date network** (weights shared across seasons) runs on every real season. The per-season **logits** are averaged at each pixel over the seasons valid there. This is the trained counterpart of seasonal TTA, which sums the logits of a model trained on single dates. |
| `late_features_mean` | decoder features | The shared encoder and decoder run on every season. The **decoder features** (at 1/4 resolution, before the segmentation head) are averaged over the valid seasons, and a single segmentation head maps the pooled features to the classes. The validity mask is downsampled to the feature resolution with max pooling. |
| `late_features_attention` | decoder features | As `late_features_mean`, but the pooling is **per-pixel softmax attention over seasons**. A 1 × 1 convolution scores each season's features, a **learned per-season bias** (one scalar for each of WI, SP, SU, AU) is added, invalid seasons are masked out, and the softmax weights over the seasons combine the features. |

Only real (non-padded, not dropped) seasons are passed through the network in the late variants, so their cost
grows with the number of available seasons. The early variants process one 44-channel image per tile.

**Inference.** `test --seasonal` gives the **fused** prediction from all the seasons available for each test tile:
the "ALL (TTA)" target in `results/`, reported as *multi-season* in the paper. `test --sssuite` feeds a **single
season** at a time (S = 1), which measures robustness to missing seasons and gives the WI / SP / SU / AU / ALL
targets. In early fusion the other three slots are then zero and flagged as unavailable. In late fusion,
pooling over one season reduces to that season's prediction. `--predict --seasonal` writes the fused full-tile
maps with sliding-window inference.

**Configuration.** The fusion is selected by the `multi_temporal` dict of the config:

```python
module = "multi_temporal"
multi_temporal = dict(
    fusion="early",              # "early" | "late"
    fusion_level="logits",       # late only: "logits" | "features"
    pooling="mean",              # late only: "mean" | "attention" ("max" is also implemented, not used in the paper)
    availability_channels=True,  # early only: append the 4 per-season validity channels
    season_dropout=0.0,          # early_sdrop: 0.3
)
```

Batches hold 2 tiles (× up to 4 seasons) and there is one multi-season sample per tile crop
(792 tiles × 16 = 12,672 per epoch). Each epoch therefore processes up to four times as many images as a
single-season or RSS epoch.

### Seasonal contrastive learning

**SeCo** (`src/geoid_land/models/heads/seco.py`): a dense adaptation of MoCo v2 / Seasonal Contrast. The decoder
features of all seasons of a tile (one shared forward pass) go through a 2-layer projector (D → D → 128,
L2-normalised); the key projector is a momentum copy (m = 0.999). For each pair of valid seasons, the query at a
pixel in one season is contrasted with the key at the same pixel in the other season (positive) and a queue of
16,224 past keys (negatives), with InfoNCE at τ = 0.07 over up to 16,224 pixels per pair.
In `location` mode every labelled pixel forms a positive pair; in `class` mode positives must have the same
ground-truth class in both seasons, and negatives are queue entries of a different class. The head is
discarded at test time.

### Native multi-temporal architectures

Five architectures designed for image time series serve as a reference for the fusion variants:
[U-TAE](https://github.com/VSainteuf/utae-paps), [TSViT](https://github.com/michaeltrs/DeepSatModels),
[Galileo-Tiny](https://github.com/nasaharvest/galileo) and
[Prithvi-EO-2.0](https://huggingface.co/ibm-nasa-geospatial) 100M-TL and 300M-TL. They run through the same
`MultiTemporalModule`, with configs in `configs/multi_temporal_native/` and the models in
`src/geoid_land/models/` (`utae.py`, `tsvit.py`, `temporal_fm.py`).

They use the same data, crop sampling, augmentations, loss, optimiser, batch of 2 tiles, 20 epochs and test
protocols as the fusion variants. Only the model and, where stated, the learning rate change.

- **Temporal input.** The seasons of a tile go into four fixed chronological slots (WI, SP, SU, AU), each with a
  nominal day of year: 15, 105, 196 and 288. Missing or entirely nodata seasons are zero-filled and excluded from
  the temporal attention. No season dropout is applied. In the single-image protocols (`--sssuite`), the sequence
  contains only the season under test.
- **U-TAE and TSViT** have no pretrained weights for this input. They are trained from scratch with the
  hyperparameters of their reference PASTIS implementations, lr 1e-3. TSViT warms the learning rate up over the
  first 2 epochs (12,672 steps, 10% of training, as in the reference). TSViT processes one temporal sequence per
  patch, so each 512 × 512 crop is split into 64 × 64 windows with 4 × 4 patches (instead of the 24 × 24 inputs
  with 2 × 2 patches of the reference), with gradient checkpointing to keep memory tractable.
- **Galileo-Tiny** is fine-tuned from its released weights at lr 1e-4. The Sentinel-2 bands are grouped into its
  RGB, red-edge, NIR and SWIR inputs, plus NDVI. All other modalities are masked, and each season is given as the
  month of its nominal day of year. The encoder runs on 64 × 64 windows with 8 × 8 patches, which are stitched
  back to the full crop.
- **Prithvi-EO-2.0** (the `-TL` variants, with temporal and location encodings) is fine-tuned at lr 1e-4. It
  receives the year (2018) and the nominal day of year of each season. The patch embedding of its six pretrained
  bands (B02, B03, B04, B8A, B11, B12) is initialised from the released weights, and that of the other four bands
  (B05–B07, B08) from scratch.
- **Foundation-model decoder.** For Galileo and Prithvi, the features of four encoder blocks are averaged over
  dates (and, for Galileo, over band groups), turned into a multi-scale pyramid and decoded by UPerNet, as for the
  convolutional baselines.
- **Precision.** TSViT, Galileo-Tiny and Prithvi-EO-2.0 train in 16-bit mixed precision; U-TAE in fp32.

The `multi_temporal` dict selects the temporal input: `fusion="temporal"` (fixed slots, used by TSViT, Galileo
and Prithvi) or `fusion="utae"`. With `"utae"`, the available seasons are passed in batch order with their day of
year and a padding mask. U-TAE's attention is order-invariant, so this is equivalent to the fixed slots. The
optional keys `lr` and `warmup_steps` override the learning rate and add a linear warm-up.

Some of the original runs used `num_workers=0`; all configs here use 8 data-loading workers, which only affects
speed.

---

## Results

`results/summary_f1.tsv` and `results/summary_iou.tsv` hold the per-class and macro test scores of every run
(one block per backbone and seed, plus the mean over seeds), as produced by `tools/extract_results.py`.
Rows are `source → target`: source `SP/SU/AU/WI` = single-season model trained on that season, `ALL` = RSS,
`SS experts`, `SeCo location/class`, `MT <variant>`.

Macro F1 (%), mean over three seeds, for a selection of rows:

| Backbone | Training | WI | SU | ALL | ALL (TTA) |
|---|---|---|---|---|---|
| UPerNet RN50 | Summer only | 31.3 | 65.2 | 49.5 | 55.6 |
| | RSS | 58.9 | 63.9 | 62.0 | 64.6 |
| | Seasonal experts | – | – | 64.2 | – |
| | SeCo (location) | 60.9 | 65.7 | 64.0 | 65.6 |
| | MT late feat. mean | 49.7 | 60.9 | 56.6 | 65.2 |
| UPerNet ConvNeXt-L | Summer only | 37.9 | 66.7 | 54.9 | 61.9 |
| | RSS | 63.6 | 66.4 | 65.4 | 67.3 |
| | Seasonal experts | – | – | 65.5 | – |
| | SeCo (location) | 64.7 | 67.0 | 66.1 | 67.5 |
| | MT early + season dropout | 61.9 | 66.2 | 64.6 | 67.5 |
| SegFormer MiT-B5 | Summer only | 40.6 | 66.8 | 56.1 | 63.2 |
| | RSS | 64.0 | 66.8 | 65.8 | 67.5 |
| | Seasonal experts | – | – | 65.6 | – |
| | SeCo (location) | 64.2 | 66.8 | 65.8 | 67.2 |
| | MT late feat. mean | 55.7 | 64.7 | 61.6 | 68.1 |

For multi-temporal models, WI / SU / ALL use a single season as input and ALL (TTA) is the learned fusion of all seasons.

Native multi-temporal architectures (`results/mt_native_results.csv`, per-class F1 and IoU of every seed and
target), macro F1 (%), mean over three seeds:

| Model | WI | SU | ALL | ALL (TTA) |
|---|---|---|---|---|
| U-TAE | 32.9 | 49.5 | 44.9 | 62.1 |
| TSViT | 35.2 | 44.9 | 42.3 | 63.0 |
| Galileo-Tiny | 45.6 | 58.8 | 53.8 | 66.4 |
| Prithvi-EO-2.0 100M-TL | 39.0 | 54.2 | 50.0 | 64.3 |
| Prithvi-EO-2.0 300M-TL | 40.3 | 54.6 | 50.5 | 64.6 |

`tools/extract_results.py` aggregates their logs in the same TSV format as the other families (rows `MT U-TAE`,
`MT TSViT`, `MT Galileo`, `MT Prithvi`; Galileo and Prithvi are told apart by the backbone).

Training is not bit-wise deterministic on GPU, so retrained models differ from these numbers by a few tenths of
a point; the standard deviations over seeds are in the paper.

---

## Figures

```console
$ python tools/plot_season_stats.py                                        # season occurrence / completeness -> figures/
$ python tools/plot_ss_heatmap.py --tsv results/summary_f1.tsv --out ss_heatmap.pdf
$ bash scripts/predict_qualitatives.sh                                     # seed-42 predictions on two test tiles
$ python tools/plot_qualitatives_seasons.py --backbone all --out qual_all.jpg
```

`assets/geoid_land_palette.qml` is a QGIS style for the label and prediction rasters.

---

## Citation

If you use the dataset or the code, please cite:

```bibtex
@article{barco2026geoidland,
  title   = {{GEOID-Land}: A Pan-European Dataset and Benchmark for Season-Robust Land Cover Mapping},
  author  = {Barco, Luca and Galatola, Marco and Arnaudo, Edoardo and Bragagnolo, Andrea and
             Chiriaco, Gaetano and Rossi, Claudio and Garza, Paolo},
  journal = {IEEE Access},
  year    = {2026}
}
```

## License and acknowledgements

The code is released under the MIT License (see [LICENSE](LICENSE)). The dataset is distributed separately; see
its dataset card for its license and the attribution required by the Copernicus data it derives from
(Sentinel-2, Urban Atlas 2018, High Resolution Layers).

Third-party code: `models/utae.py` is adapted from [utae-paps](https://github.com/VSainteuf/utae-paps)
(MIT), `models/tsvit.py` from [DeepSatModels](https://github.com/michaeltrs/DeepSatModels) (Apache-2.0), and
`models/galileo_single_file.py` from [Galileo](https://github.com/nasaharvest/galileo) (MIT). Prithvi-EO-2.0 is
built with [TerraTorch](https://github.com/IBM/terratorch) (Apache-2.0). The pretrained weights keep the licenses
of their releases.

This work has been carried out in the context of the Horizon Europe projects FUTUREFOR (G.A. 101180278),
TWINVERSE (G.A. 101270783) and REHUBS (G.A. 101214051).
