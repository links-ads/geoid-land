from collections import defaultdict
from pathlib import Path
from typing import Callable, List

import numpy as np
import torch
from rasterio.coords import BoundingBox
from rasterio.windows import Window
from torch.utils.data import Dataset
from tqdm import tqdm

from geoid_land.io import read_raster, read_raster_profile
from geoid_land.samplers.utils import IndexedBounds

SEASON_TO_IDX = {"WI": 0, "SP": 1, "SU": 2, "AU": 3}


def seasonal_collate_fn(batch: list) -> dict:
    """Collate for SeasonalCropDataset.

    Pads each item to S=4 season slots (images 0, masks 255) and builds a
    boolean season_mask ([B, S]) marking real vs padded slots.
    """
    S = 4
    B = len(batch)
    C, H, W = batch[0]["image"].shape[1:]

    images = torch.zeros(B, S, C, H, W)
    masks = torch.full((B, S, H, W), 255, dtype=torch.int64)
    season_mask = torch.zeros(B, S, dtype=torch.bool)
    season_ids = torch.zeros(B, S, dtype=torch.long)

    for i, item in enumerate(batch):
        s = item["image"].shape[0]
        images[i, :s] = item["image"]
        masks[i, :s] = item["mask"]
        season_mask[i, :s] = True
        if "season_ids" in item:
            season_ids[i, :s] = item["season_ids"]

    return {
        "image": images,
        "mask": masks,
        "season_mask": season_mask,
        "season_ids": season_ids,
        "metadata": [item["metadata"] for item in batch],
    }

class ImageDataset(Dataset):
    """GEOID-Land dataset, one sample per (tile, season) image. Expected layout:

    root
    ├── train
    │   ├── labels
    |   |   ├── AL005L0_VLORE_32634_0_AU.tif
    |   |   ├── ...
    |   |   ├── XK001L1_PRISTINA_32634_2_SU.tif
    |   |
    |   ├── s2l2a
    |   |   ├── AL005L0_VLORE_32634_0_AU.tif
    |   |   ├── ...
    |   |   ├── XK001L1_PRISTINA_32634_2_SU.tif
    |
    ├── val
    ├── test

    """

    classes = {
        0: "roads",
        1: "urban",
        2: "bare",
        3: "wetlands",
        4: "water",
        5: "grassland",
        6: "agricultural",
        7: "broadleaves",
        8: "coniferous",
        9: "shrubs",
        255: "ignored",
    }

    palette = {
        0: (249, 88, 73),
        1: (214, 58, 61),
        2: (154, 154, 154),
        3: (150, 107, 196),
        4: (43, 80, 198),
        5: (249, 159, 39),
        6: (253, 211, 39),
        7: (36, 152, 1),
        8: (8, 98, 0),
        9: (141, 140, 0),
        255: (44, 44, 44),
    }

    def __init__(self, root: Path, subset: str, bands: List, img_dir: str, gt_dir: str, transform: Callable = None, season: str = "*", tile_filter: List[str] | None = None):
        self.root = Path(root)

        assert self.root.exists(), f"root {self.root} does not exist"
        assert subset in ["train", "val", "test"], f"subset must be one of train, val, test, got {subset}"
        assert season in ["*", "WI", "SP", "SU", "AU"], f"season must be one of *, WI, SP, SU, AU, got {season}"

        self.subset = subset
        self.img_dir = img_dir
        self.gt_dir = gt_dir
        self.transform = transform
        self.bands = bands
        self.season = season
        self.tile_filter = set(tile_filter) if tile_filter else None

        self.samples = self._get_samples()

    def _get_samples(self) -> List[dict]:
        samples = []

        for img_path in sorted((self.root / self.subset / self.img_dir).glob(f"*_{self.season}.tif")):
            if self.tile_filter is not None:
                tile_name = "_".join(img_path.stem.split("_")[:-1])
                if tile_name not in self.tile_filter:
                    continue

            mask_path = self.root / self.subset / self.gt_dir / img_path.name

            sample = dict()
            sample["image"] = img_path
            sample["mask"] = mask_path

            samples.append(sample)

        return samples

    def image_shapes(self) -> list[tuple[int, int]]:
        """Get the shapes of all the images in the dataset."""
        shapes = []
        for sample in self.samples:
            profile = read_raster_profile(sample["image"])
            shapes.append((profile["width"], profile["height"]))
        return shapes

    def valid_boxes(self, tile_size, verbose=True) -> list[BoundingBox]:
        """Get the valid top-left corner boxes of all the images in the dataset."""
        boxes = []
        for sample in tqdm(self.samples, disable=not verbose):
            data = read_raster(sample["mask"]).squeeze()

            y, x = np.nonzero(data != 255)
            tl_xl, xr = x.min(initial=data.shape[1] - tile_size), x.max(initial=0)
            tl_yl, yr = y.min(initial=data.shape[0] - tile_size), y.max(initial=0)
            tl_xr = max(xr - tile_size, tl_xl + 1)
            tl_yr = max(yr - tile_size, tl_yl + 1)

            boxes.append(BoundingBox(tl_xl, tl_yr, tl_xr, tl_yl))
        return boxes

    def __len__(self) -> int:
        return len(self.samples)

    def _preprocess(self, sample: dict) -> dict:
        # reflectance = DN / 10000 (clipped to [0, 1] in _postprocess), no per-band standardisation
        sample["image"] = sample["image"].astype(np.float32) / 10000
        sample["image"] = sample["image"].transpose(1, 2, 0)
        sample["mask"] = sample["mask"].squeeze().astype(np.uint8)
        return sample

    def _postprocess(self, sample: dict) -> dict:
        sample["image"] = torch.clip(sample["image"].to(torch.float32), 0.0, 1.0)
        sample["mask"] = sample["mask"].to(torch.int64)
        return sample

    def __getitem__(self, idx: int) -> dict:
        sample = {}
        metadata = dict(idx=idx)

        image_path = self.samples[idx]["image"]
        mask_path = self.samples[idx]["mask"]

        sample["image"] = read_raster(image_path, bands=self.bands)
        metadata["image"] = str(image_path)

        sample["mask"] = read_raster(mask_path)
        metadata["mask"] = str(mask_path)

        if self.transform:
            transformed = self._postprocess(self.transform(**self._preprocess(sample)))
            sample["image"] = transformed["image"]
            sample["mask"] = transformed["mask"]
        sample["metadata"] = metadata
        season_code = image_path.stem.split("_")[-1]
        if season_code in SEASON_TO_IDX:
            sample["season_id"] = torch.tensor(SEASON_TO_IDX[season_code], dtype=torch.long)
        return sample


class SeasonalImageDataset(ImageDataset):
    """Full-image dataset that groups all available seasons per tile for seasonal TTA.

    Each item returns all seasons stacked as [S, C, H, W] along with season_ids [S].
    Metadata references the first season's file for reading the spatial profile.
    """

    def __init__(self, root: Path, subset: str, bands: List, img_dir: str, gt_dir: str, transform: Callable = None, tile_filter: List[str] | None = None):
        super().__init__(root, subset, bands, img_dir, gt_dir, transform=transform, season="*", tile_filter=tile_filter)
        self.tiles = self._group_seasons()

    def _group_seasons(self) -> list:
        tile_indexes: dict = defaultdict(list)
        for i, sample in enumerate(self.samples):
            *tile_name_parts, _ = sample["image"].stem.split("_")
            tile_indexes["_".join(tile_name_parts)].append(i)
        return list(tile_indexes.values())

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, idx: int) -> dict:
        season_indices = self.tiles[idx]
        images, masks = [], []

        for i in season_indices:
            image_path = self.samples[i]["image"]
            mask_path = self.samples[i]["mask"]
            sample = {
                "image": read_raster(image_path, bands=self.bands),
                "mask": read_raster(mask_path),
            }
            if self.transform:
                sample = self._postprocess(self.transform(**self._preprocess(sample)))
            else:
                sample = self._postprocess(self._preprocess(sample))
            images.append(sample["image"])
            masks.append(sample["mask"])

        ref_path = self.samples[season_indices[0]]["image"]
        season_ids = torch.tensor(
            [SEASON_TO_IDX[self.samples[i]["image"].stem.split("_")[-1]] for i in season_indices],
            dtype=torch.long,
        )
        tile_name = "_".join(ref_path.stem.split("_")[:-1])
        return {
            "image": torch.stack(images),   # [S, C, H, W]
            "mask": torch.stack(masks),      # [S, H, W]
            "season_ids": season_ids,         # [S]
            "metadata": {
                "image": str(ref_path),
                "mask": str(self.samples[season_indices[0]]["mask"]),
                "tile_name": tile_name,
            },
        }


class CropDataset(ImageDataset):
    def __getitem__(self, bounds: IndexedBounds) -> dict:
        idx, coords = bounds.index, bounds.coords
        sample = {}
        metadata = dict(idx=idx, coords=coords)

        image_path = self.samples[idx]["image"]
        mask_path = self.samples[idx]["mask"]

        sample["image"] = read_raster(image_path, window=Window(*coords), bands=self.bands)
        metadata["image"] = str(image_path)

        sample["mask"] = read_raster(mask_path, window=Window(*coords))
        metadata["mask"] = str(mask_path)

        if self.transform:
            transformed = self._postprocess(self.transform(**self._preprocess(sample)))
            sample["image"] = transformed["image"]
            sample["mask"] = transformed["mask"]
        sample["metadata"] = metadata
        season_code = image_path.stem.split("_")[-1]
        sample["season_id"] = torch.tensor(SEASON_TO_IDX[season_code], dtype=torch.long)
        return sample

class SeasonalCropDataset(ImageDataset):
    """Each item returns all available seasons for a tile as [S, C, H, W].

    S varies per tile; seasonal_collate_fn pads to the batch-max and produces
    a season_mask ([B, S]) marking real vs padded slots.

    With aligned=False (legacy behaviour) the transform is sampled independently
    per season, so geometric augmentations break the pixel correspondence between
    seasons. With aligned=True the same random transform is applied to every season.
    """

    def __init__(self, root: Path, subset: str, bands: List, img_dir: str, gt_dir: str, transform: Callable = None, tile_filter: List[str] | None = None, aligned: bool = False):
        super().__init__(root, subset, bands, img_dir, gt_dir, transform=transform, season="*", tile_filter=tile_filter)
        self.tiles = self._group_seasons()
        self.aligned = aligned
        if aligned and transform is not None:
            # register extra targets so that one transform call covers all seasons
            transform.add_targets({f"image{k}": "image" for k in range(1, 4)} | {f"mask{k}": "mask" for k in range(1, 4)})

    def _aligned_transform(self, samples: list[dict]) -> list[dict]:
        """Apply the same random transform to every season sample."""
        inputs = {}
        for k, sample in enumerate(samples):
            sample = self._preprocess(sample)
            inputs["image" if k == 0 else f"image{k}"] = sample["image"]
            inputs["mask" if k == 0 else f"mask{k}"] = sample["mask"]
        out = self.transform(**inputs)
        return [
            self._postprocess({"image": out["image" if k == 0 else f"image{k}"], "mask": out["mask" if k == 0 else f"mask{k}"]})
            for k in range(len(samples))
        ]

    def _group_seasons(self) -> list:
        tile_indexes: dict = defaultdict(list)
        for i, sample in enumerate(self.samples):
            *tile_name_parts, _ = sample["image"].stem.split("_")
            tile_indexes["_".join(tile_name_parts)].append(i)
        return list(tile_indexes.values())

    def image_shapes(self) -> list:
        return [
            (read_raster_profile(self.samples[idx[0]]["image"])["width"],
             read_raster_profile(self.samples[idx[0]]["image"])["height"])
            for idx in self.tiles
        ]

    def valid_boxes(self, tile_size, verbose=True) -> list:
        boxes = []
        for tile_indices in tqdm(self.tiles, disable=not verbose):
            data = read_raster(self.samples[tile_indices[0]]["mask"]).squeeze()
            y, x = np.nonzero(data != 255)
            tl_xl, xr = x.min(initial=data.shape[1] - tile_size), x.max(initial=0)
            tl_yl, yr = y.min(initial=data.shape[0] - tile_size), y.max(initial=0)
            tl_xr = max(xr - tile_size, tl_xl + 1)
            tl_yr = max(yr - tile_size, tl_yl + 1)
            boxes.append(BoundingBox(tl_xl, tl_yr, tl_xr, tl_yl))
        return boxes

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, bounds: IndexedBounds) -> dict:
        tile_idx, coords = bounds.index, bounds.coords
        season_indices = self.tiles[tile_idx]

        raw, metadatas = [], []
        for i in season_indices:
            image_path = self.samples[i]["image"]
            mask_path = self.samples[i]["mask"]
            raw.append({
                "image": read_raster(image_path, window=Window(*coords), bands=self.bands),
                "mask": read_raster(mask_path, window=Window(*coords)),
            })
            metadatas.append({"idx": i, "coords": coords, "image": str(image_path), "mask": str(mask_path)})

        if self.transform and self.aligned:
            samples = self._aligned_transform(raw)
        elif self.transform:
            samples = [self._postprocess(self.transform(**self._preprocess(sample))) for sample in raw]
        else:
            samples = [self._postprocess(self._preprocess(sample)) for sample in raw]
        images = [sample["image"] for sample in samples]
        masks = [sample["mask"] for sample in samples]

        season_ids = torch.tensor(
            [SEASON_TO_IDX[self.samples[i]["image"].stem.split("_")[-1]] for i in season_indices],
            dtype=torch.long,
        )
        return {
            "image": torch.stack(images),  # [S, C, H, W]  S = actual seasons
            "mask": torch.stack(masks),    # [S, H, W]
            "season_ids": season_ids,      # [S]
            "metadata": metadatas,
        }
