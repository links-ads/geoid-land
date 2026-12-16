from abc import ABC
from pathlib import Path

import numpy as np
from loguru import logger as log
from torch.utils.data import Dataset, Sampler

from geoid_land.samplers.utils import IndexedBounds


class FullImageSampler(Sampler):
    def __init__(
        self,
        dataset: Dataset,
    ) -> None:
        assert hasattr(
            dataset, "image_shapes"
        ), "To use samplers, the dataset must have an `image_shapes` method implementation."
        self.dataset = dataset
        self.shapes = dataset.image_shapes()

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        for i, image_size in enumerate(self.shapes):
            yield IndexedBounds(i, (0, 0, *image_size))


class TiledSampler(Sampler, ABC):
    def __init__(
        self,
        dataset: Dataset,
        tile_size: int,
        length: int = None,
    ):
        assert hasattr(
            dataset, "image_shapes"
        ), "To use samplers, the dataset must have an `image_shapes` method implementation."
        self.dataset = dataset
        self.shapes = dataset.image_shapes()
        self.tile_size = tile_size
        self.length = length

    def __len__(self):
        if self.length:
            return self.length
        total = 0
        for w, h in self.shapes:
            num_horizontal = w // self.tile_size + int(w % self.tile_size != 0)
            num_vertical = h // self.tile_size + int(h % self.tile_size != 0)
            total += num_horizontal * num_vertical
        self.length = total
        return total


class SequentialTiledSampler(TiledSampler):
    def __iter__(self):
        for i, image_size in enumerate(self.shapes):
            width, height = image_size
            num_horizontal = width // self.tile_size + int(width % self.tile_size != 0)
            num_vertical = height // self.tile_size + int(height % self.tile_size != 0)

            for j in range(num_horizontal):
                for k in range(num_vertical):
                    x = j * self.tile_size
                    y = k * self.tile_size
                    yield IndexedBounds(i, (x, y, self.tile_size, self.tile_size))


class RandomTiledSampler(TiledSampler):
    def __init__(
        self,
        dataset: Dataset,
        tile_size: int,
        length: int = None,
    ):
        super().__init__(dataset, tile_size, length=length)
        self.indices = np.random.choice(len(self.dataset), len(self), replace=True)

    def __iter__(self):
        # sample a random image, then sample a random tile from that image
        for i in self.indices:
            width, height = self.shapes[i]
            x = np.random.randint(0, width - self.tile_size + 1)
            y = np.random.randint(0, height - self.tile_size + 1)
            yield IndexedBounds(i, (x, y, self.tile_size, self.tile_size))


class RandomValidTiledSampler(TiledSampler):
    def __init__(self, dataset: Dataset, tile_size: int, length: int = None, verbose: bool = True):
        super().__init__(dataset, tile_size, length=length)
        assert hasattr(
            dataset, "valid_boxes"
        ), "To use RandomValidTiledSampler, the dataset must have a `valid_boxes` method implementation."
        if verbose:
            log.info("Computing valid boxes...")
        self.valid_boxes = dataset.valid_boxes(tile_size, verbose=verbose)
        self.indices = np.random.choice(len(self.dataset), len(self), replace=True)

    def __iter__(self):
        # sample a random image, then sample a random tile from that image with the top left corner inside the valid box
        for i in self.indices:
            valid_box = self.valid_boxes[i]
            x = np.random.randint(valid_box.left, valid_box.right)
            y = np.random.randint(valid_box.top, valid_box.bottom)
            yield IndexedBounds(i, (x, y, self.tile_size, self.tile_size))


class RandomSeasonValidTiledSampler(TiledSampler):
    """Random crops where each draw uses ONE randomly picked season of a tile.

    The dataset holds one sample per (tile, season) image (season="*"). Unlike
    RandomValidTiledSampler, which samples among all tile-season images (so every
    season is seen and the epoch is ~4x a single-season epoch), this sampler
    draws a tile, then one of its available seasons uniformly at random, then a
    crop inside that season's valid box. The epoch length is computed per tile
    (one season's worth of crops), i.e. the same budget as a single-season run;
    only the season diversity differs. Tiles are drawn once (as in
    RandomValidTiledSampler), seasons and crop positions are redrawn every epoch.
    """

    def __init__(self, dataset: Dataset, tile_size: int, length: int = None, verbose: bool = True):
        super().__init__(dataset, tile_size, length=length)
        assert hasattr(dataset, "valid_boxes"), "The dataset must implement `valid_boxes`."
        assert hasattr(dataset, "samples"), "The dataset must expose `samples` (one per tile-season image)."
        # group image indices by tile (file stem without the trailing _<SEASON>)
        groups: dict[str, list[int]] = {}
        for i, sample in enumerate(dataset.samples):
            tile = Path(sample["image"]).stem.rsplit("_", 1)[0]
            groups.setdefault(tile, []).append(i)
        self.tiles = list(groups.values())
        if verbose:
            log.info(f"Random-season sampling over {len(self.tiles)} tiles ({len(dataset)} tile-season images)")
            log.info("Computing valid boxes...")
        self.valid_boxes = dataset.valid_boxes(tile_size, verbose=verbose)
        if self.length is None:
            # one season's worth of crops per tile (seasons of a tile share the grid)
            total = 0
            for seasons in self.tiles:
                w, h = self.shapes[seasons[0]]
                total += (w // tile_size + int(w % tile_size != 0)) * (h // tile_size + int(h % tile_size != 0))
            self.length = total
        self.tile_indices = np.random.choice(len(self.tiles), self.length, replace=True)

    def __iter__(self):
        for t in self.tile_indices:
            i = self.tiles[t][np.random.randint(len(self.tiles[t]))]
            valid_box = self.valid_boxes[i]
            x = np.random.randint(valid_box.left, valid_box.right)
            y = np.random.randint(valid_box.top, valid_box.bottom)
            yield IndexedBounds(i, (x, y, self.tile_size, self.tile_size))
