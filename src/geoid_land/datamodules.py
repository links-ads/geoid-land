from pathlib import Path
from typing import List

import albumentations as A
from albumentations.pytorch import ToTensorV2
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader

from geoid_land.datasets import (
    CropDataset,
    ImageDataset,
    SeasonalCropDataset,
    SeasonalImageDataset,
    seasonal_collate_fn,
)
from geoid_land.samplers import RandomSeasonValidTiledSampler, RandomValidTiledSampler, SequentialTiledSampler


class GeoidLandDataModule(LightningDataModule):

    def __init__(
        self,
        root: Path,
        patch_size: int = 512,
        batch_size_train: int = 8,
        batch_size_eval: int = 16,
        num_workers: int = 4,
        bands: List[int] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        img_dir: str = "s2l2a",
        gt_dir: str = "labels",
        season: str = "*",
        seasonal: bool = False,
        tile_filter: List[str] | None = None,
        aligned_seasons: bool = False,
        random_season: bool = False,
    ) -> None:
        super().__init__()
        # train on all seasons, but each crop draws ONE random season of its tile
        # (epoch budget of a single-season run). Validation/test are unaffected.
        self.random_season = random_season
        self.root = root
        self.patch_size = patch_size
        self.batch_size_train = batch_size_train
        self.batch_size_eval = batch_size_eval
        self.num_workers = num_workers
        self.train_transform = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.ShiftScaleRotate(rotate_limit=180, value=0, mask_value=255, p=0.5),
                ToTensorV2(),
            ]
        )
        self.eval_transform = A.Compose([ToTensorV2()])
        self.bands = bands
        self.img_dir = img_dir
        self.gt_dir = gt_dir
        self.season = season
        self.seasonal = seasonal
        self.tile_filter = tile_filter
        # apply the same random augmentation to all seasons of a tile (seasonal mode only)
        self.aligned_seasons = aligned_seasons

    def setup(self, stage=None):
        if stage == "fit":
            if self.seasonal:
                self.train_set = SeasonalCropDataset(
                    root=self.root, subset="train", bands=self.bands,
                    img_dir=self.img_dir, gt_dir=self.gt_dir, transform=self.train_transform,
                    aligned=self.aligned_seasons,
                )
                self.val_set = SeasonalCropDataset(
                    root=self.root, subset="val", bands=self.bands,
                    img_dir=self.img_dir, gt_dir=self.gt_dir, transform=self.eval_transform,
                    aligned=self.aligned_seasons,
                )
            else:
                self.train_set = CropDataset(
                    root=self.root, subset="train", bands=self.bands,
                    img_dir=self.img_dir, gt_dir=self.gt_dir, transform=self.train_transform, season=self.season,
                )
                self.val_set = CropDataset(
                    root=self.root, subset="val", bands=self.bands,
                    img_dir=self.img_dir, gt_dir=self.gt_dir, transform=self.eval_transform, season=self.season,
                )
        elif stage == "test":
            if self.seasonal:
                self.test_set = SeasonalCropDataset(
                    root=self.root, subset="test", bands=self.bands, img_dir=self.img_dir, gt_dir=self.gt_dir, transform=self.eval_transform, tile_filter=self.tile_filter,
                    aligned=self.aligned_seasons)
            else:
                self.test_set = CropDataset(
                    root=self.root, subset="test", bands=self.bands, img_dir=self.img_dir, gt_dir=self.gt_dir, transform=self.eval_transform, season=self.season, tile_filter=self.tile_filter,
                )
        elif stage == "predict":
            if self.seasonal:
                self.pred_set = SeasonalImageDataset(
                    root=self.root, subset="test", bands=self.bands,
                    img_dir=self.img_dir, gt_dir=self.gt_dir, transform=self.eval_transform,
                    tile_filter=self.tile_filter,
                )
            else:
                self.pred_set = ImageDataset(
                    root=self.root, subset="test", bands=self.bands,
                    img_dir=self.img_dir, gt_dir=self.gt_dir, transform=self.eval_transform,
                    season=self.season, tile_filter=self.tile_filter,
                )

    def train_dataloader(self):
        assert not (self.random_season and (self.seasonal or self.season != "*")), \
            "random_season requires season='*' and seasonal=False"
        return DataLoader(
            self.train_set,
            sampler=(RandomSeasonValidTiledSampler if self.random_season else RandomValidTiledSampler)(
                self.train_set, tile_size=self.patch_size
            ),
            batch_size=self.batch_size_train,
            drop_last=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0 and not self.seasonal,
            collate_fn=seasonal_collate_fn if self.seasonal else None,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            sampler=SequentialTiledSampler(
                self.val_set,
                tile_size=self.patch_size,
            ),
            batch_size=self.batch_size_eval,
            num_workers=self.num_workers,
            pin_memory=False,
            persistent_workers=self.num_workers > 0 and not self.seasonal,
            collate_fn=seasonal_collate_fn if self.seasonal else None,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_set,
            sampler=SequentialTiledSampler(
                self.test_set,
                tile_size=self.patch_size,
            ),
            batch_size=self.batch_size_eval,
            num_workers=0 if self.seasonal else self.num_workers,
            pin_memory=False,
            persistent_workers=self.num_workers > 0 and not self.seasonal,
            collate_fn=seasonal_collate_fn if self.seasonal else None,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.pred_set,
            shuffle=False,
            batch_size=1,
            num_workers=self.num_workers,
            pin_memory=False,
            persistent_workers=self.num_workers > 0,
        )
