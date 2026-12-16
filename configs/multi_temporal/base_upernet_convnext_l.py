# Multi-temporal fusion baseline (UPerNet ConvNeXt-L): every sample holds all seasons of a
# tile; the fusion strategy is set by `multi_temporal` below and overridden by the variant configs.
class_labels = [
    'roads',
    'urban',
    'bare',
    'wetlands',
    'water',
    'grassland',
    'agricultural',
    'broadleaves',
    'coniferous',
    'shrubs',
]
class_weights = [4.94, 2.59, 5.43, 7.03, 3.63, 3.01, 1.0, 2.2, 2.53, 2.51]
data = dict(
    bands=[3, 2, 1, 4, 5, 6, 7, 8, 9, 10],
    batch_size_eval=2,
    batch_size_train=2,  # tiles per batch (x4 seasons), as in the SeCo runs
    gt_dir='labels',
    img_dir='s2l2a',
    num_workers=8,
    patch_size=512,
    root='data/geoid-land',
    season='*',
    seasonal=True,
    aligned_seasons=True,  # same random augmentation for all seasons of a tile
)
evaluation = dict(accelerator='gpu', devices=1, precision=16, strategy='auto')
loss = 'ce'
model = dict(
    # per-season input channels; early fusion expands them automatically
    backbone=dict(in_channels=10, pretrained='imagenet', type='tu-convnext_large'),
    decode_head=dict(num_classes=10, type='UPerNet'),
    source='smp',
    type='UPerNet',
)
module = 'multi_temporal'
multi_temporal = dict(
    fusion='early',             # 'early' | 'late'
    fusion_level='logits',      # late only: 'logits' | 'features'
    pooling='mean',             # late only: 'mean' | 'max' | 'attention'
    availability_channels=True, # early only: append per-season validity channels
    season_dropout=0.0,         # prob. of dropping each season during training (>=1 kept)
)
name = 'water_upernet_convnext_l_10ch_pre_weights_mt'
norm_cfg = dict(requires_grad=True, type='SyncBN')
trainer = dict(accelerator='gpu', devices=1, max_epochs=20, strategy='auto')
