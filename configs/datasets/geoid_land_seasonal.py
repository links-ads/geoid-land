data = dict(
    root="data/geoid-land",
    patch_size=512,
    batch_size_train=8,
    batch_size_eval=8,
    num_workers=8,
    bands=[3, 2, 1, 4, 5, 6, 7, 8, 9, 10],
    img_dir="s2l2a",
    gt_dir="labels",
    season="*",
    seasonal=True,
)

class_labels = [
    "roads",
    "urban",
    "bare",
    "wetlands",
    "water",
    "grassland",
    "agricultural",
    "broadleaves",
    "coniferous",
    "shrubs",
]
