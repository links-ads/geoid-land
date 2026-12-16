# Natively multi-temporal model: TSViT (Tarasiou et al., CVPR 2023; src/geoid_land/models/tsvit.py, ported from
# github.com/michaeltrs/DeepSatModels). Same data, batch, schedule and test protocols as the fusion baselines;
# only the model, the learning rate and a warm-up change. Trained from scratch with the reference PASTIS
# hyper-parameters (dim 128, depth 4+4, 4 heads x 32, lr 1e-3, warm-up over 10% of training), except the window:
# the reference uses 24x24 crops with 2x2 patches; here each 512x512 crop is split into 64x64 windows with 4x4
# patches (16x16 tokens per window), since 2x2 patches would need ~4x the memory.
_base_ = ["../multi_temporal/base_upernet_rn50.py"]
model = dict(
    _delete_=True,
    source='tsvit',
    type='TSViT',
    backbone=dict(in_channels=10, pretrained=None, type='tsvit'),  # per-season input channels
    decode_head=dict(num_classes=10, type='TSViT'),
    tsvit=dict(
        img_res=64,  # window size; the 512x512 crops are split into 8x8 windows
        patch_size=4,
        dim=128,
        temporal_depth=4,
        spatial_depth=4,
        heads=4,
        dim_head=32,
        scale_dim=4,
        dropout=0.0,
        emb_dropout=0.0,
        grad_checkpointing=True,  # one temporal sequence per 4x4 patch: ~460k tokens per batch
    ),
)
# warm-up over 2 of the 20 epochs (6336 steps per epoch), the reference 10% of training
multi_temporal = dict(fusion='temporal', lr=1e-3, warmup_steps=12672)
# 16-bit mixed precision (without gradient checkpointing TSViT does not fit in memory even in fp16)
trainer = dict(precision='16-mixed')
name = 'water_tsvit_pre_weights_mt_tsvit'
