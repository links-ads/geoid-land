import segmentation_models_pytorch as smp

from geoid_land.models.temporal_fm import build_galileo, build_prithvi
from geoid_land.models.tsvit import build_tsvit
from geoid_land.models.utae import build_utae


def _build_smp_model(cfg: dict):
    """segmentation_models_pytorch model: ``type`` (e.g. "UPerNet", "Segformer", "Unet"), ``backbone.type``
    (encoder name), ``backbone.pretrained`` (encoder weights), ``backbone.in_channels``, ``decode_head.num_classes``."""
    model_class = getattr(smp, cfg["type"])
    return model_class(
        encoder_name=cfg["backbone"]["type"],
        encoder_weights=cfg["backbone"]["pretrained"],
        in_channels=cfg["backbone"]["in_channels"],
        classes=cfg["decode_head"]["num_classes"],
    )


def build_model(cfg: dict):
    """Build the network of a config from its ``source``.

    - ``smp``: single-date segmentation models (all single-date experiments and the fusion baselines)
    - ``utae``, ``tsvit``, ``prithvi``, ``galileo``: natively multi-temporal models, which take
      ``x [B, T, C, H, W]``, the day of year ``[B, T]`` and a padding mask ``[B, T]``
    """
    source = cfg.get("source", "smp")
    match source:
        case "smp":
            return _build_smp_model(cfg)
        case "utae":
            return build_utae(cfg)
        case "tsvit":
            return build_tsvit(cfg)
        case "prithvi":
            return build_prithvi(cfg)
        case "galileo":
            return build_galileo(cfg)
        case _:
            raise NotImplementedError(f"No implementation for the given source: {source}")
