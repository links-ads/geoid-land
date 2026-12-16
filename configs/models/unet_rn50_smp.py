# model settings
norm_cfg = dict(type="SyncBN", requires_grad=True)
model = dict(
    source="smp",
    type="Unet",
    backbone=dict(
        type="resnet50",
        pretrained="imagenet",
        in_channels=10,
    ),
    decode_head=dict(
        type="Unet",
        num_classes=10,
    ),
)
