"""Download the pretrained weights of the foundation models used by configs/multi_temporal_native/.

    python tools/download_pretrained.py                  # Galileo-Tiny + Prithvi-EO-2.0 100M-TL and 300M-TL
    python tools/download_pretrained.py galileo_tiny     # only one model

Files are written where the configs expect them:

    pretrained/galileo/tiny/{config.json,encoder.pt}   huggingface.co/nasaharvest/galileo (models/tiny)
    pretrained/Prithvi_EO_V2_100M_TL.pt                 huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL
    pretrained/Prithvi_EO_V2_300M_TL.pt                 huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL

These are the exact files used for the paper. The other models need no download: the ImageNet encoders are
fetched by segmentation-models-pytorch / timm, and U-TAE and TSViT are trained from scratch.
"""

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

MODELS = {  # name -> [(repo, file in the repo, local destination)]
    "galileo_tiny": [
        ("nasaharvest/galileo", "models/tiny/config.json", "pretrained/galileo/tiny/config.json"),
        ("nasaharvest/galileo", "models/tiny/encoder.pt", "pretrained/galileo/tiny/encoder.pt"),
    ],
    "prithvi_eo_v2_100": [
        ("ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL", "Prithvi_EO_V2_100M_TL.pt", "pretrained/Prithvi_EO_V2_100M_TL.pt"),
    ],
    "prithvi_eo_v2_300": [
        ("ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL", "Prithvi_EO_V2_300M_TL.pt", "pretrained/Prithvi_EO_V2_300M_TL.pt"),
    ],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", choices=sorted(MODELS), default=sorted(MODELS))
    args = ap.parse_args()
    for name in args.models:
        for repo, filename, dest in MODELS[name]:
            dest = Path(dest)
            if dest.exists():
                print(f"{dest} already exists, skipping")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            cached = hf_hub_download(repo_id=repo, filename=filename)
            shutil.copyfile(cached, dest)
            print(f"{repo}/{filename} -> {dest}")


if __name__ == "__main__":
    main()
