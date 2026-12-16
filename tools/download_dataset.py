"""Download GEOID-Land from the Hugging Face Hub into the layout expected by the configs.

    python tools/download_dataset.py                              # everything (~390 GB) -> data/geoid-land
    python tools/download_dataset.py --splits test               # only the test split
    python tools/download_dataset.py --splits train val --seasons SU   # summer images only
    python tools/download_dataset.py --metadata-only              # dataset card + metadata tables

Resulting layout (the `data.root` of every config):

    data/geoid-land/
    ├── train/{s2l2a,labels}/<tile>_<SEASON>.tif
    ├── val/...
    ├── test/...
    └── metadata/

Interrupted downloads resume where they stopped. Set HF_TOKEN (or run `hf auth login`) if the
dataset repository requires authentication.
"""

import argparse

from huggingface_hub import snapshot_download

REPO_ID = "links-ads/geoid-land"
SPLITS = ["train", "val", "test"]
SEASONS = ["WI", "SP", "SU", "AU"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", default=REPO_ID, help=f"Hugging Face dataset repository (default: {REPO_ID})")
    ap.add_argument("--revision", default=None, help="branch, tag or commit of the dataset repository")
    ap.add_argument("--out", default="data/geoid-land", help="local dataset root (default: data/geoid-land)")
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    ap.add_argument("--seasons", nargs="+", choices=SEASONS, default=SEASONS)
    ap.add_argument("--metadata-only", action="store_true", help="only the dataset card and metadata/")
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads")
    args = ap.parse_args()

    patterns = ["README.md", "metadata/*"]
    if not args.metadata_only:
        patterns += [f"{split}/{kind}/*_{season}.tif" for split in args.splits for kind in ("s2l2a", "labels") for season in args.seasons]

    path = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        revision=args.revision,
        local_dir=args.out,
        allow_patterns=patterns,
        max_workers=args.workers,
    )
    print(f"GEOID-Land ready in {path}")


if __name__ == "__main__":
    main()
