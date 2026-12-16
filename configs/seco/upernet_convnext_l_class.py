# SeCo: dense seasonal contrastive loss (InfoNCE, MoCo-style momentum projector and queue) on the
# decoder features, added to the segmentation CE (lambda=0.2, linear warm-up over 2 epochs).
# Pairing mode 'class': positives are the same pixel in two seasons with the same GT class; negatives with a different class.
# Single-date model at test time: --sssuite and --seasonal (TTA).
_base_ = [
    "../models/upernet_convnext_l_10ch.py",
    "../datasets/geoid_land_seasonal.py",
]
name = "water_upernet_convnext_l_pre_weights_biphase"
trainer = dict(
    max_epochs=20,
    accelerator="gpu",
    strategy="auto",
    devices=1,
    accumulate_grad_batches=4,
    gradient_clip_val=1.0,
    precision="16-mixed"
)
loss = "ce"
class_weights = [4.94, 2.59, 5.43, 7.03, 3.63, 3.01, 1.0, 2.2, 2.53, 2.51]
evaluation = dict(
    precision=16,
    accelerator="gpu",
    strategy="auto",
    devices=1,
)
model = dict(
    use_seco=True,
    lambda_contrastive=0.2,
    lambda_warmup_epochs=2,
    seco_pretrain_epochs=0,
    seco_config=dict(
        temperature=0.07,
        projection_dim=128,
        n_pixels=16224,
        use_projection=True,
        pairing_mode="class",
        momentum=0.999,
        queue_size=16224,
    )
)
data = dict(
    aligned_seasons=True,  # same random augmentation for all seasons (pixel correspondence)
    batch_size_train=4,  # tiles per batch (x up to 4 seasons)
    batch_size_eval=4,
)
