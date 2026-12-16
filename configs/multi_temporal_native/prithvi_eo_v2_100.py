# Prithvi-EO-2.0-100M-TL: the smaller variant of prithvi_eo_v2_300.py (everything else identical).
_base_ = ["./prithvi_eo_v2_300.py"]
model = dict(
    backbone=dict(pretrained='prithvi_eo_v2_100_tl'),
    prithvi=dict(
        variant='prithvi_eo_v2_100_tl',
        ckpt_path='pretrained/Prithvi_EO_V2_100M_TL.pt',  # huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL
        grad_checkpointing=False,
    ),
)
name = 'water_prithvi_eo_v2_100_tl_pre_weights_mt_prithvi'
