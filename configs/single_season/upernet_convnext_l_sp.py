# Single-season baseline (seasonal gap): train and validate on SP images only.
# Test on every season with --sssuite (WI, SP, SU, AU, ALL) and --seasonal (ALL with TTA).
_base_ = [
    "../models/upernet_convnext_l_10ch.py",
    "../datasets/geoid_land_sp.py",
]
name = "water_upernet_convnext_l_10ch_pre_weights_ss_sp"
trainer = dict(
    max_epochs=20,
    accelerator="gpu",
    strategy="auto",
    devices=1,
)
loss = "ce"
class_weights = [4.94, 2.59, 5.43, 7.03, 3.63, 3.01, 1.0, 2.2, 2.53, 2.51]
evaluation = dict(
    precision=16,
    accelerator="gpu",
    strategy="auto",
    devices=1,
)
