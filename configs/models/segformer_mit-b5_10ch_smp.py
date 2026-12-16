# model settings
norm_cfg = dict(type="SyncBN", requires_grad=True)
model = dict(
    source="smp",
    type="Segformer",
    backbone=dict(
        type="mit_b5",
        pretrained="imagenet",
        in_channels=10,
    ),
    decode_head=dict(
        type="Segformer",
        num_classes=10,
    ),
)