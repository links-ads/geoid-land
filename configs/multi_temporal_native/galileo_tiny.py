# Natively multi-temporal foundation model: Galileo-Tiny (Tseng et al., ICML 2025; vendored encoder
# src/geoid_land/models/galileo_single_file.py, wrapper src/geoid_land/models/temporal_fm.py), fine-tuned from its
# released weights (python tools/download_pretrained.py). Tokens are (8x8 patch, date, band group) for the S2
# groups (RGB, red edge, NIR 10 m, NIR 20 m, SWIR) and NDVI; all other Galileo modalities are masked, as are missing
# seasons. The encoder runs on 64x64 windows (8x8 patches x 4 dates x 6 groups = 1536 tokens) stitched back to the
# full crop; features of 4 blocks are averaged over dates and groups -> simple feature pyramid -> UPerNet.
# Same data, batch, schedule and test protocols as the fusion baselines; fine-tuning lr 1e-4 like them.
_base_ = ["../multi_temporal/base_upernet_rn50.py"]
model = dict(
    _delete_=True,
    source='galileo',
    type='GalileoSeg',
    backbone=dict(in_channels=10, pretrained='galileo_tiny', type='galileo'),
    decode_head=dict(num_classes=10, type='UPerNet'),
    galileo=dict(
        weights='pretrained/galileo/tiny',  # huggingface.co/nasaharvest/galileo, models/tiny (tools/download_pretrained.py)
        patch_size=8,  # largest pretraining patch size
        window=64,
        band_names=['B04', 'B03', 'B02', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12'],  # data.bands order
        grad_checkpointing=True,
    ),
)
multi_temporal = dict(fusion='temporal', lr=1e-4)
trainer = dict(precision='16-mixed')
name = 'water_galileo_tiny_pre_weights_mt_galileo'
