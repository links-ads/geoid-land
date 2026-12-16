import argparse
import logging
from glob import glob
from pathlib import Path

import numpy as np
import rasterio
from tqdm import tqdm

LOG = logging.getLogger(__name__)

def compute_class_weights(data: np.ndarray,
                          smoothing: float = 0.15,
                          clip: float = 10.0):
    assert smoothing >= 0 and smoothing <= 1, "Smoothing factor out of range"
    # the larger the smooth factor, the bigger the quantities to sum to the remaining counts (additive smoothing)
    smoothed_maxval = data.max() * smoothing
    data += smoothed_maxval
    # retrieve the (new) max value, divide by counts, round to 2 digits and clip to the given value
    # max / value allows to keep the majority class' weights to 1, while the others will be >= 1 and <= clip
    majority = data.max()
    return ((majority / data).round(2)).clip(0, clip)


def compute_annotations_statistics(ann_dir: str, num_classes: int = 11):
    """Computes the statistics on the current dataset.
    """
    LOG.info("Computing dataset class weights...")

    ann_dir = Path(ann_dir)
    mask_paths = sorted(list(glob(str(ann_dir / "*.tif"))))

    class_dist = np.zeros(num_classes - 1, dtype=np.float32)

    # iterate on tiles
    for mask_path in tqdm(mask_paths):

        with rasterio.open(mask_path) as ann_dst:
            mask = ann_dst.read(1)

        mask = mask.flatten()
        class_dist += np.bincount(
            mask, minlength=num_classes - 1)[:num_classes - 1]

    # compute class probabilities
    class_p = class_dist / class_dist.sum()

    # print stats
    print("class distribution:", class_dist)
    print("class probabilities: ", class_p)
    print("class weights: ", compute_class_weights(class_dist))


def main():
    parser = argparse.ArgumentParser(description='Class distribution and weights')
    parser.add_argument(
        "-ann_dir",
        type=str,
        help="Annotations directory path",
        default='data/geoid-land/train/labels')
    parser.add_argument(
        "-num_classes", type=int, help="Number of classes (with ignored class)", default=11)

    args = parser.parse_args()
    compute_annotations_statistics(ann_dir=args.ann_dir, num_classes=args.num_classes)

if __name__ == "__main__":
    main()
