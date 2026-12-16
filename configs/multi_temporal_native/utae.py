# Natively multi-temporal model: U-TAE (Garnot & Landrieu, ICCV 2021; src/geoid_land/models/utae.py, ported from
# github.com/VSainteuf/utae-paps). Same data, batch, schedule and test protocols as the fusion baselines
# (../multi_temporal/base_upernet_rn50.py); only the model and the learning rate change. No pretrained weights
# exist for this input: trained from scratch with the reference PASTIS hyper-parameters and learning rate (1e-3).
# The seasons are given with their day of year; padded and fully-nodata seasons are masked in the L-TAE attention.
_base_ = ["../multi_temporal/base_upernet_rn50.py"]
model = dict(
    _delete_=True,
    source='utae',
    type='UTAE',
    backbone=dict(in_channels=10, pretrained=None, type='utae'),  # per-season input channels
    decode_head=dict(num_classes=10, type='UTAE'),
    # reference U-TAE hyper-parameters (PASTIS semantic segmentation)
    utae=dict(
        encoder_widths=[64, 64, 64, 128],
        decoder_widths=[32, 32, 64, 128],
        out_conv_width=32,
        str_conv_k=4,
        str_conv_s=2,
        str_conv_p=1,
        agg_mode='att_group',
        encoder_norm='group',
        n_head=16,
        d_model=256,
        d_k=4,
        T=1000,
        padding_mode='reflect',
    ),
)
multi_temporal = dict(fusion='utae', lr=1e-3)
name = 'water_utae_pre_weights_mt_utae'
