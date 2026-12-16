# Natively multi-temporal foundation model: Prithvi-EO-2.0-300M-TL (Szwarcman et al., 2024; terratorch backbone,
# wrapper src/geoid_land/models/temporal_fm.py), fine-tuned from its released weights
# (python tools/download_pretrained.py). Pre-trained on 4-frame HLS time series, matching the 4 seasonal slots
# (WI, SP, SU, AU), with year and day-of-year encodings. The patch embedding of the 6 HLS bands (B02, B03, B04,
# B8A, B11, B12) is loaded from the checkpoint; B05-B07 and B08 start from scratch. Decoder: mean over dates of the
# tokens of 4 blocks -> simple feature pyramid -> UPerNet. Same data, batch, schedule and test protocols as the
# fusion baselines; fine-tuning lr 1e-4 like them.
_base_ = ["../multi_temporal/base_upernet_rn50.py"]
model = dict(
    _delete_=True,
    source='prithvi',
    type='PrithviSeg',
    backbone=dict(in_channels=10, pretrained='prithvi_eo_v2_300_tl', type='prithvi'),
    decode_head=dict(num_classes=10, type='UPerNet'),
    prithvi=dict(
        variant='prithvi_eo_v2_300_tl',
        ckpt_path='pretrained/Prithvi_EO_V2_300M_TL.pt',  # huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL
        num_frames=4,
        img_size=512,
        year=2018,
        band_names=['B04', 'B03', 'B02', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12'],  # data.bands order
        grad_checkpointing=True,
    ),
)
multi_temporal = dict(fusion='temporal', lr=1e-4)
trainer = dict(precision='16-mixed')
name = 'water_prithvi_eo_v2_300_tl_pre_weights_mt_prithvi'
