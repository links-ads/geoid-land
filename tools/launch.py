"""Entry point for training and testing every experiment of the paper.

    python tools/launch.py train  -c <config> [--seed 42]
    python tools/launch.py resume -e outputs/<exp>/version_0 [-c <ckpt>]
    python tools/launch.py test   -e outputs/<exp>/version_0 -c <ckpt> [--sssuite | --seasonal | -s SU] [--predict ...]
    python tools/launch.py test-experts --sp <exp> --su <exp> --au <exp> --wi <exp>

See README.md for the full protocol.
"""

import xml.etree.ElementTree as ET
from functools import partial
from pathlib import Path

import torch
import torch.multiprocessing
from argdantic import ArgField, ArgParser
from loguru import logger as log
from mmengine import Config
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import Callback, ModelCheckpoint, TQDMProgressBar
from pytorch_lightning.loggers import TensorBoardLogger

# "file_descriptor" sharing keeps dataloader shared-memory segments unlinked right after
# they are opened, which is robust to /dev/shm cleanups on shared (e.g. SLURM) nodes.
torch.multiprocessing.set_sharing_strategy("file_descriptor")

from geoid_land.datamodules import GeoidLandDataModule  # noqa: E402
from geoid_land.io import read_raster_profile, write_raster  # noqa: E402
from geoid_land.modules import MultiTemporalModule, SeasonExpertsModule, SegmentationModule  # noqa: E402
from geoid_land.tiling import SmoothTiler  # noqa: E402
from geoid_land.utils import exp_name_timestamp, find_best_checkpoint, find_last_checkpoint  # noqa: E402


class LogCallback(Callback):
    def __init__(self, log_every_n_steps: int = 50):
        self.log_every_n_steps = log_every_n_steps

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if (trainer.global_step + 1) % self.log_every_n_steps == 0:
            metrics = {k: f"{v:.4f}" for k, v in trainer.callback_metrics.items() if "loss" in k}
            log.info(f"epoch={trainer.current_epoch} step={trainer.global_step} {metrics}")

    def on_validation_epoch_end(self, trainer, pl_module):
        metrics = {k: f"{v:.4f}" for k, v in trainer.callback_metrics.items()}
        log.info(f"[val] epoch={trainer.current_epoch} {metrics}")


class ForcedProgressBar(TQDMProgressBar):
    def is_enabled(self) -> bool:
        return True


cli = ArgParser()


def build_datamodule(config: Config) -> GeoidLandDataModule:
    """Data module for training: seasonal (all seasons of a tile per sample) or single-date."""
    data = dict(config["data"])
    seasonal = data.pop("seasonal", False) or config.get("module", "segmentation") == "multi_temporal"
    return GeoidLandDataModule(**data, seasonal=seasonal)


def build_module(config: Config):
    """Lightning module for training, from the experiment config."""
    model_config = config["model"]
    common = dict(
        loss=config.get("loss", "ce"),
        class_weights=config.get("class_weights"),
        class_labels=config.get("class_labels"),
    )
    if config.get("module", "segmentation") == "multi_temporal":
        return MultiTemporalModule(model_config, **common, **config.get("multi_temporal", {}))
    return SegmentationModule(
        model_config,
        **common,
        seasonal=config["data"].get("seasonal", False),
        use_seco=model_config.get("use_seco", False),
        seco_config=model_config.get("seco_config", None),
        lambda_contrastive=model_config.get("lambda_contrastive", 0.1),
        lambda_warmup_epochs=model_config.get("lambda_warmup_epochs", 0),
        seco_pretrain_epochs=model_config.get("seco_pretrain_epochs", 0),
    )


def checkpoint_callback(weights_dir: Path) -> ModelCheckpoint:
    # keep the last 3 epochs; the paper always tests the last (epoch 19) checkpoint
    return ModelCheckpoint(
        dirpath=weights_dir,
        monitor="epoch",
        mode="max",
        filename="model-{epoch:02d}-{val_loss:.2f}",
        save_top_k=3,
        every_n_epochs=1,
    )


@cli.command()
def train(
    cfg_path: Path = ArgField("-c", description="Path to the config file."),
    keep_name: bool = ArgField(
        "-k", default=False, description="Keep the experiment name as specified in the config file."
    ),
    seed: int = ArgField("-s", default=42, description="Random seed for reproducibility."),
):
    seed_everything(seed, workers=True)
    log.info(f"Loading config from: {cfg_path}")
    config = Config.fromfile(cfg_path)
    # experiment name: <name>_<timestamp>[_<seco pairing mode>]_seed<seed>
    assert "name" in config, "Experiment name not specified in config."
    exp_name = exp_name_timestamp(config["name"]) if not keep_name else config["name"]
    if config["model"].get("use_seco"):
        exp_name = f"{exp_name}_{config['model']['seco_config']['pairing_mode']}"
    exp_name = f"{exp_name}_seed{seed}"
    config["name"] = exp_name
    config["seed"] = seed
    log.info(f"Experiment name: {exp_name}")

    log.info("Preparing the model...")
    module = build_module(config)
    log.info("Preparing the data module...")
    datamodule = build_datamodule(config)

    log.info("Preparing the trainer...")
    logger = TensorBoardLogger(save_dir="outputs", name=exp_name)
    config_dir = Path(logger.log_dir)
    config_dir.mkdir(parents=True, exist_ok=True)
    config.dump(config_dir / "config.py")
    callbacks = [
        LogCallback(log_every_n_steps=50),
        checkpoint_callback(Path(logger.log_dir) / "weights"),
        ForcedProgressBar(refresh_rate=10),
    ]
    trainer = Trainer(**config["trainer"], callbacks=callbacks, logger=logger)

    log.info("Starting the training...")
    trainer.fit(module, datamodule=datamodule)


@cli.command()
def resume(
    exp_path: Path = ArgField("-e", description="Path to the experiment version folder (e.g. outputs/<name>/version_0)."),
    checkpoint: Path = ArgField("-c", default=None, description="Checkpoint to resume from. Defaults to the last checkpoint by epoch."),
):
    config_path = exp_path / "config.py"
    assert exp_path.exists(), "Experiment folder does not exist."
    assert config_path.exists(), f"Config file not found in: {config_path}"

    config = Config.fromfile(config_path)
    seed_everything(config.get("seed", 42), workers=True)
    log.info(f"Resuming experiment: {config['name']}")

    if checkpoint is None:
        checkpoint = find_last_checkpoint(exp_path / "weights")
    assert checkpoint.exists(), f"Checkpoint not found: {checkpoint}"
    log.info(f"Resuming from checkpoint: {checkpoint}")

    module = build_module(config)
    datamodule = build_datamodule(config)

    version = int(exp_path.name.split("_")[-1])
    logger = TensorBoardLogger(save_dir="outputs", name=exp_path.parent.name, version=version)
    callbacks = [
        LogCallback(log_every_n_steps=50),
        checkpoint_callback(exp_path / "weights"),
        ForcedProgressBar(refresh_rate=10),
    ]
    trainer = Trainer(**config["trainer"], callbacks=callbacks, logger=logger)

    log.info("Starting the training...")
    trainer.fit(module, datamodule=datamodule, ckpt_path=checkpoint)


@cli.command()
def test(
    exp_path: Path = ArgField("-e", description="Path to the experiment folder (outputs/<name>/version_0)."),
    checkpoint: Path = ArgField(
        "-c",
        default=None,
        description="Path to the checkpoint file. The paper uses the last (epoch 19) checkpoint. "
        "If not specified, the checkpoint with the lowest val_loss is used.",
    ),
    config_path: Path = ArgField(
        "-cfg",
        default=None,
        description="Path to the config file. If not specified, <exp_path>/config.py is used.",
    ),
    season: str = ArgField(
        "-s",
        default=None,
        description="Season to test (WI, SP, SU, AU, *). None to use the config value.",
    ),
    predict: bool = ArgField(default=False, description="Write prediction rasters instead of computing metrics."),
    seasonal: bool = ArgField(
        default=False,
        description="Multi-season test: seasonal TTA (logits summed over all seasons of a tile) for single-date "
        "models, learned fusion for multi-temporal models.",
    ),
    sssuite: bool = ArgField(default=False, description="Run the WI, SP, SU, AU and * (ALL) single-date tests sequentially."),
    seasonal_preds: bool = ArgField(default=False, description="Predict each season separately (WI, SP, SU, AU), saving to predictions/<season>/. Requires --predict."),
    tiles: list[str] | None = ArgField(
        "-t",
        default=None,
        description="Tile names to filter (e.g. PL007L2_SZCZECIN_32633_1). Can be repeated. None runs all tiles.",
    ),
    save_rgb: bool = ArgField(default=False, description="Also save an RGB visualization GeoTIFF using the QML palette."),
    qml: Path = ArgField(
        default=Path("assets/geoid_land_palette.qml"),
        description="QGIS QML style file used for --save-rgb.",
    ),
    batch_size_eval: int = ArgField(
        default=None,
        description="Override data.batch_size_eval (e.g. to fit TTA on small GPUs). Metrics do not depend on it.",
    ),
):
    log.info(f"Loading experiment from: {exp_path}")
    config_path = config_path or exp_path / "config.py"
    if checkpoint is None:
        checkpoint = find_best_checkpoint(exp_path / "weights", "val_loss", "min")
    assert exp_path.exists(), "Experiment folder does not exist."
    assert config_path.exists(), f"Config file not found in: {config_path}"
    assert checkpoint.exists(), f"Checkpoint file not found in: {checkpoint}"
    assert season in [None, "WI", "SP", "SU", "AU", "*"], "Season must be one of: WI, SP, SU, AU, *"
    assert not (sssuite and season), "--sssuite and -s are mutually exclusive."
    assert not (seasonal_preds and not predict), "--seasonal-preds requires --predict."
    assert not (seasonal_preds and season), "--seasonal-preds and -s are mutually exclusive."
    config = Config.fromfile(config_path)
    if batch_size_eval is not None:
        log.info(f"Overriding batch_size_eval: {config['data']['batch_size_eval']} -> {batch_size_eval}")
        config["data"]["batch_size_eval"] = batch_size_eval

    # prepare the model (loaded once, reused across seasons)
    log.info(f"Using checkpoint: {checkpoint}")
    module_opts = dict(config=config["model"], loss=config.get("loss", "ce"), seasonal=seasonal, gn_decoder=True)
    palette = None
    if predict:
        palette = parse_qml_palette(qml) if save_rgb else None
        tiler = SmoothTiler(
            tile_size=config["data"]["patch_size"],
            batch_size=config["data"]["batch_size_eval"],
            channels_first=True,
            mirrored=False,
        )
        module_opts.update(tiler=tiler, predict_callback=partial(process_inference, output_path=None, palette=palette))

    log.info("Preparing the model...")
    module_cls = SegmentationModule
    if config.get("module", "segmentation") == "multi_temporal":
        module_cls = MultiTemporalModule
        module_opts.update(config.get("multi_temporal", {}))
    module = module_cls.load_from_checkpoint(
        checkpoint,
        **module_opts,
        strict=False,  # the SeCo head is not instantiated at test time
        weights_only=False,
        class_labels=config.get("class_labels"),
        average=config.get("average", "macro"),
    )

    if sssuite:
        seasons_to_run = ["WI", "SP", "SU", "AU", "*"]
    elif seasonal_preds:
        seasons_to_run = ["WI", "SP", "SU", "AU"]
    else:
        seasons_to_run = [season]

    for s in seasons_to_run:
        data_kwargs = dict(config["data"])
        if s:
            data_kwargs["season"] = s
        data_kwargs["seasonal"] = seasonal
        if tiles:
            data_kwargs["tile_filter"] = tiles

        # with --seasonal the test set is SeasonalCropDataset, which always uses all
        # seasons of each tile (season="*") regardless of the config/-s season
        season_label = "* (seasonal TTA, all seasons per tile)" if seasonal else (s or data_kwargs.get("season", "*"))
        log.info(f"Preparing data module for season: {season_label}")
        datamodule = GeoidLandDataModule(**data_kwargs)

        version = f"{exp_path.stem}_{s}" if sssuite else exp_path.stem
        logger = TensorBoardLogger(save_dir="outputs", name=config["name"], version=version)

        if predict:
            output_path = exp_path / "predictions" / (s or "all")
            output_path.mkdir(parents=True, exist_ok=True)
            module.predict_callback = partial(process_inference, output_path=output_path, palette=palette)
            log.info(f"Generating predictions for season: {s}")
            trainer = Trainer(**config["evaluation"], logger=False)
            trainer.predict(module, datamodule=datamodule, return_predictions=False)
        else:
            trainer = Trainer(**config["evaluation"], logger=logger)
            log.info(f"Testing season: {season_label}")
            trainer.test(module, datamodule=datamodule)


@cli.command()
def test_experts(
    sp: Path = ArgField(description="Experiment folder (.../version_0) of the model trained on SP."),
    su: Path = ArgField(description="Experiment folder of the model trained on SU."),
    au: Path = ArgField(description="Experiment folder of the model trained on AU."),
    wi: Path = ArgField(description="Experiment folder of the model trained on WI."),
    epoch: int = ArgField(default=19, description="Epoch of the checkpoint to load in every experiment."),
    batch_size_eval: int = ArgField(default=None, description="Override data.batch_size_eval. Metrics do not depend on it."),
    tta: bool = ArgField(default=False, description="Also run ALL (TTA). Off by default and not reported: it mixes specialisation with a 4-model ensemble."),
):
    """Seasonal-experts baseline: route each test image to the single-season model of its season.

    Runs the ALL test (every season image through its own expert). With --tta it also runs
    ALL (TTA) (all seasons of a tile, each through its own expert, logits summed).
    """
    import re

    exp_paths = {"SP": sp, "SU": su, "AU": au, "WI": wi}
    # the four experts must be the same backbone and seed, each trained on its own season
    exp_re = re.compile(r"^(?P<prefix>water_.+_pre_weights)_ss_(?P<season>sp|su|au|wi)_\d{8}_\d{6}_seed(?P<seed>\d+)$")
    parsed = {}
    for season, path in exp_paths.items():
        assert path.exists(), f"Experiment folder does not exist: {path}"
        m = exp_re.match(path.parent.name if path.name.startswith("version_") else path.name)
        assert m, f"Not a single-season experiment: {path}"
        assert m.group("season").upper() == season, f"--{season.lower()} points to a {m.group('season').upper()} model: {path}"
        parsed[season] = (m.group("prefix"), m.group("seed"))
    assert len(set(parsed.values())) == 1, f"Experts differ in backbone or seed: {parsed}"
    prefix, seed = parsed["SP"]
    # synthetic experiment name, parsed by tools/extract_results.py (source "SS experts")
    exp_name = f"{prefix}_experts_seed{seed}"

    experts, configs = {}, {}
    for season, path in exp_paths.items():
        config = Config.fromfile(path / "config.py")
        assert not config["data"].get("seasonal"), f"Not a plain single-season model: {path}"
        ckpts = sorted((path / "weights").glob(f"model-epoch={epoch:02d}*.ckpt"))
        assert len(ckpts) == 1, f"Expected one epoch-{epoch} checkpoint in {path / 'weights'}, found {ckpts}"
        checkpoint = ckpts[0]
        log.info(f"Expert {season}: {checkpoint}")
        experts[season] = SegmentationModule.load_from_checkpoint(
            checkpoint,
            config=config["model"],
            loss=config.get("loss", "ce"),
            seasonal=False,
            gn_decoder=True,
            class_labels=config.get("class_labels"),
            average=config.get("average", "macro"),
            strict=False,
            weights_only=False,
        )
        configs[season] = config

    # data/eval settings are identical across the four configs except data.season (overridden below)
    def shared_settings(cfg):
        data = {k: v for k, v in cfg["data"].items() if k != "season"}
        return data, cfg["evaluation"], cfg.get("class_labels"), cfg.get("class_weights")

    config = configs["SP"]
    for season, other in configs.items():
        assert shared_settings(other) == shared_settings(config), f"Data/eval settings of the {season} expert differ from SP's"
    data_kwargs = dict(config["data"])
    data_kwargs.pop("seasonal", None)
    if batch_size_eval is not None:
        log.info(f"Overriding batch_size_eval: {data_kwargs['batch_size_eval']} -> {batch_size_eval}")
        data_kwargs["batch_size_eval"] = batch_size_eval
    data_kwargs["season"] = "*"

    log.info(f"Loading experiment from: outputs/{exp_name}/version_0")
    for seasonal in (False, True) if tta else (False,):
        module = SeasonExpertsModule(
            experts,
            seasonal=seasonal,
            class_labels=config.get("class_labels"),
            average=config.get("average", "macro"),
        )
        datamodule = GeoidLandDataModule(**data_kwargs, seasonal=seasonal)
        season_label = "* (seasonal TTA, all seasons per tile, seasonal experts)" if seasonal else "* (seasonal experts)"
        trainer = Trainer(**config["evaluation"], logger=False)
        log.info(f"Testing season: {season_label}")
        trainer.test(module, datamodule=datamodule)


def parse_qml_palette(qml_path: Path) -> dict[int, tuple[int, int, int]]:
    """Parse a QGIS paletted-raster QML file into a {value: (R, G, B)} dict."""
    tree = ET.parse(qml_path)
    palette = {}
    for entry in tree.findall(".//paletteEntry"):
        value = int(entry.attrib["value"])
        hex_color = entry.attrib["color"].lstrip("#")
        palette[value] = (int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16))
    return palette


def process_inference(
    batch: dict,
    output_path: Path,
    palette: dict[int, tuple[int, int, int]] | None = None,
):
    import numpy as np

    assert output_path.exists(), f"Output path does not exist: {output_path}"
    prediction = batch["pred"].int().cpu().numpy()
    image_path = Path(batch["metadata"]["image"][0])
    input_profile = read_raster_profile(image_path)
    output_profile = input_profile.copy()
    output_profile.update(dtype="uint8", count=1)
    tile_name_entry = batch["metadata"].get("tile_name")
    stem = tile_name_entry[0] if tile_name_entry else image_path.stem
    write_raster(path=output_path / f"{stem}.tif", data=prediction, profile=output_profile)

    if palette is not None:
        h, w = prediction.shape[-2], prediction.shape[-1]
        rgb = np.zeros((3, h, w), dtype=np.uint8)
        for value, (r, g, b) in palette.items():
            mask = prediction[0] == value
            rgb[0, mask], rgb[1, mask], rgb[2, mask] = r, g, b
        rgb_profile = input_profile.copy()
        rgb_profile.update(dtype="uint8", count=3)
        write_raster(path=output_path / f"{stem}_rgb.tif", data=rgb, profile=rgb_profile)


if __name__ == "__main__":
    cli()
