# Random season selection (RSS): train on all seasons, but each crop uses ONE randomly
# picked season of its tile (RandomSeasonValidTiledSampler), so the epoch budget matches a
# single-season run. Validation on all seasons. Test with --sssuite and --seasonal (TTA).
_base_ = [
    "../models/upernet_convnext_l_10ch.py",
    "../datasets/geoid_land.py",
]
name = "water_upernet_convnext_l_10ch_pre_weights_rndseason"
data = dict(random_season=True)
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
