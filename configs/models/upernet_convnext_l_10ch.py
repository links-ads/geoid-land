# model settings
norm_cfg = dict(type="SyncBN", requires_grad=True)
model = dict(
    source="smp",
    type="UPerNet",
    backbone=dict(
        type="tu-convnext_large",
        pretrained="imagenet",
        in_channels=10,
    ),
    decode_head=dict(
        type="UPerNet",
        num_classes=10,
    ),
)
