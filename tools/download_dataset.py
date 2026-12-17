#!/usr/bin/env python
"""Download GEOID-Land from the Hugging Face Hub and unpack it into the layout the configs read.

The dataset is published as WebDataset tar shards (huggingface.co/datasets/links-ads/geoid-land):

    geoid-land/shards/<split>/<layer>/<split>-<layer>-NNNNN-of-NNNNN.tar     layer = s2l2a | labels

Whole shards are downloaded, checked against their sha256, unpacked and deleted. With --season or --tile, only the
selected files are read out of the shards by byte range (no staging disk). The result is

    data/geoid-land/
    ├── train/{s2l2a,labels}/<TILE>_<SEASON>.tif
    ├── val/...
    ├── test/...
    └── metadata/

    python tools/download_dataset.py                                   # everything, 350 GB
    python tools/download_dataset.py --split test                      # test split only
    python tools/download_dataset.py --split train val --season SU     # summer images of train and val
    python tools/download_dataset.py --tile PL007L2_SZCZECIN_32633_1   # one tile, all its seasons
    python tools/download_dataset.py --list --split val                # preview, no download

Interrupted downloads resume. Set HF_TOKEN (or run `hf auth login`) if the repository requires authentication.
Adapted from get_data.py of GEOID-Flood (github.com/links-ads/geoid-flood).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import shutil
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
from huggingface_hub import hf_hub_download, hf_hub_url
from huggingface_hub.errors import RevisionNotFoundError
from huggingface_hub.utils import build_hf_headers, disable_progress_bars, get_session
from tqdm import tqdm

REPO = "links-ads/geoid-land"
REVISION = "v1.0"  # dataset tag this code release reads
TREE = "geoid-land"
SPLITS = ("train", "val", "test")
LAYERS = ("s2l2a", "labels")
SEASONS = ("WI", "SP", "SU", "AU")
METADATA = ("tiles.csv", "images.csv", "class_stats.csv", "classes.json", "geoid_land_palette.qml")
STAGING = ".geoid_land_staging"
STATE = ".geoid_land_done"
STATE_REVISION = ".geoid_land_revision"
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
SHARD_RE = re.compile(r"^(?P<tree>[^/]+)/shards/(?P<split>[^/]+)/(?P<layer>[^/]+)/[^/]+\.tar$")
NAME_RE = re.compile(r"^(?P<tile>.+)_(?P<season>WI|SP|SU|AU)\.tif$")


def _safe_dest(root: Path, name: str) -> Path:
    root = root.resolve()
    dest = (root / name).resolve()
    try:
        dest.relative_to(root)
    except ValueError:
        raise ValueError(f"member escapes destination: {name}")
    return dest


class TransientRangeError(Exception):
    pass


def select_shards(index: dict, splits, layers) -> list[dict]:
    out = []
    for shard in index["shards"]:
        m = SHARD_RE.match(shard["path"])
        if m and m["tree"] == TREE and m["split"] in splits and m["layer"] in layers:
            out.append(shard)
    return out


def select_members(index: dict, splits, layers, seasons, tiles) -> list[dict]:
    out, found = [], set()
    for shard in select_shards(index, splits, layers):
        if len(shard["members"]) != len(shard["member_index"]):
            sys.exit(f"{shard['path']}: the index lists {len(shard['members'])} files "
                     f"but {len(shard['member_index'])} byte ranges")
        for rel, (offset, size, sha256) in zip(shard["members"], shard["member_index"]):
            m = NAME_RE.match(rel.rsplit("/", 1)[-1])
            if not m or m["season"] not in seasons or (tiles and m["tile"] not in tiles):
                continue
            found.add(m["tile"])
            out.append({"shard": shard["path"], "rel": rel, "offset": offset, "size": size, "sha256": sha256})
    if tiles and found != set(tiles):
        sys.exit(f"no files found for tile(s) {sorted(set(tiles) - found)} with the selected --split/--layer/--season")
    return out


def fetch_range(repo: str, path: str, revision: str, offset: int, size: int, token: str | None) -> bytes:
    last = offset + size - 1
    headers = {**build_hf_headers(token=token), "Range": f"bytes={offset}-{last}", "Accept-Encoding": "identity"}
    url = hf_hub_url(repo, path, repo_type="dataset", revision=revision)
    chunks, received = [], 0
    with get_session().stream("GET", url, headers=headers, follow_redirects=True) as response:
        if response.status_code in RETRYABLE_STATUS:
            raise TransientRangeError(f"range request for {path} returned {response.status_code}")
        content_range = response.headers.get("Content-Range", "")
        if response.status_code != 206 or not content_range.startswith(f"bytes {offset}-{last}/"):
            raise ValueError(f"range request for {path} returned {response.status_code} "
                             f"{content_range!r}, expected bytes {offset}-{last}")
        for chunk in response.iter_bytes():
            chunks.append(chunk)
            received += len(chunk)
            if received > size:
                break
    if received != size:
        raise ValueError(f"range request for {path} returned {received} of {size} bytes")
    return b"".join(chunks)


def with_retries(call, attempts: int = 3):
    for attempt in range(attempts):
        try:
            return call()
        except (httpx.TransportError, TransientRangeError):
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)


def fetch_member(args, member: dict) -> None:
    target = _safe_dest(args.dest / TREE, member["rel"])
    if target.is_file() and target.stat().st_size == member["size"]:
        return
    data = with_retries(lambda: fetch_range(args.repo, member["shard"], args.revision,
                                            member["offset"], member["size"], args.token))
    if hashlib.sha256(data).hexdigest() != member["sha256"]:
        raise ValueError(f"sha256 mismatch for {member['rel']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(target)


def check_revision(dest: Path, revision: str) -> None:
    """Refuse to mix two dataset revisions in one destination: file names repeat across versions."""
    marker = dest / STATE_REVISION
    if marker.exists() and (recorded := marker.read_text().strip()) != revision:
        sys.exit(f"{dest} holds GEOID-Land {recorded}, not {revision}. "
                 f"Download into a new --dest, or pass --revision {recorded} to resume.")
    marker.write_text(revision + "\n")


def run_parallel(fn, items, workers: int, desc: str, total_bytes: int, size_of) -> list[tuple[str, str]]:
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool, \
            tqdm(total=total_bytes, unit="B", unit_scale=True, unit_divisor=1000, desc=desc) as bar:
        futures = {pool.submit(fn, item): item for item in items}
        try:
            for future in as_completed(futures):
                item = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    failures.append((item.get("rel") or item["path"], f"{type(exc).__name__}: {exc}"))
                bar.update(size_of(item))
        except KeyboardInterrupt:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return failures


def download_members(args, index: dict) -> list[tuple[str, str]]:
    members = select_members(index, args.split, args.layer, args.season, args.tile)
    total = sum(m["size"] for m in members)
    print(f"GEOID-Land {args.revision}: {len(members)} files from {len({m['shard'] for m in members})} "
          f"shards, {total / 1e9:.2f} GB")
    if args.list:
        for m in members:
            print(f"  {TREE}/{m['rel']:60} {m['size']:>13,} B")
        return []
    return run_parallel(lambda m: fetch_member(args, m), members, args.workers, "files", total, lambda m: m["size"])


def download_shards(args, index: dict) -> list[tuple[str, str]]:
    selected = select_shards(index, args.split, args.layer)
    total = sum(s["size"] for s in selected)
    print(f"GEOID-Land {args.revision}: {len(selected)} shards, {total / 1e9:.1f} GB")
    if args.list:
        by = {}
        for s in selected:
            m = SHARD_RE.match(s["path"])
            n, b = by.get((m["split"], m["layer"]), (0, 0))
            by[(m["split"], m["layer"])] = (n + 1, b + s["size"])
        for (split, layer), (n, b) in sorted(by.items()):
            print(f"  {split + '/' + layer:20} {n:4d} shards  {b / 1e9:8.2f} GB")
        return []

    state = args.dest / STATE
    done = set(state.read_text().split()) if state.exists() else set()
    todo = [s for s in selected if s["path"] not in done]
    if todo:
        need = sum(s["size"] for s in todo) + args.workers * max(s["size"] for s in todo)
        free = shutil.disk_usage(args.dest).free
        if free < need and not args.force:
            sys.exit(f"not enough space at {args.dest}: {free / 1e9:.1f} GB free, need ~{need / 1e9:.1f} GB "
                     f"(data plus {args.workers} shards in flight). Narrow the selection or pass --force.")
    staging = args.dest / STAGING
    shutil.rmtree(staging, ignore_errors=True)  # a killed run leaves tars behind
    staging.mkdir(parents=True)

    def process(shard: dict) -> None:
        tar_path = Path(hf_hub_download(repo_id=args.repo, filename=shard["path"], repo_type="dataset",
                                        revision=args.revision, local_dir=staging, token=args.token))
        try:
            h = hashlib.sha256()
            with open(tar_path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != shard["sha256"]:
                raise ValueError(f"sha256 mismatch for {tar_path.name}")
            unpack_shard(tar_path, args.dest / TREE)
        finally:
            tar_path.unlink(missing_ok=True)
        with open(state, "a") as fh:
            fh.write(shard["path"] + "\n")

    disable_progress_bars()
    failures = run_parallel(process, todo, args.workers, f"{len(selected)} shards",
                            sum(s["size"] for s in todo), lambda s: s["size"])
    shutil.rmtree(staging, ignore_errors=True)
    return failures


def unpack_shard(tar_path: Path, out_root: Path) -> None:
    """Extract a shard into out_root, writing via .part so an interrupted run leaves no partial files."""
    with tarfile.open(tar_path, mode="r") as tar:
        for info in tar:
            if not info.isreg():
                raise ValueError(f"unexpected member type in shard: {info.name}")
            dest = _safe_dest(out_root, info.name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            with tar.extractfile(info) as src, open(tmp, "wb") as fh:
                shutil.copyfileobj(src, fh, 1 << 20)
            tmp.replace(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--revision", default=REVISION, help=f"dataset tag, branch or commit (default {REVISION})")
    ap.add_argument("--dest", default="data", type=Path, help=f"parent directory; {TREE}/ is created under it")
    ap.add_argument("--split", "--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    ap.add_argument("--layer", nargs="+", choices=LAYERS, default=list(LAYERS))
    ap.add_argument("--season", "--seasons", nargs="+", choices=SEASONS, default=list(SEASONS),
                    help="only these seasons (files are read by byte range instead of whole shards)")
    ap.add_argument("--tile", nargs="+", metavar="TILE_ID",
                    help="only these tiles, e.g. PL007L2_SZCZECIN_32633_1 (read by byte range)")
    ap.add_argument("--workers", type=int, default=4,
                    help="shards (or, by byte range, files) downloaded concurrently; each shard in flight "
                         "needs up to 1 GB of staging disk")
    ap.add_argument("--force", action="store_true", help="skip the free-space check")
    ap.add_argument("--list", action="store_true", help="print the selection and exit")
    ap.add_argument("--token", default=None)
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be at least 1")

    try:
        index_path = hf_hub_download(repo_id=args.repo, filename="shard_index.json.gz", repo_type="dataset",
                                     revision=args.revision, token=args.token)
    except RevisionNotFoundError:
        sys.exit(f"revision {args.revision!r} not found in {args.repo}; pass --revision main for the latest files")
    with gzip.open(index_path, "rt") as fh:
        index = json.load(fh)

    if not args.list:
        args.dest.mkdir(parents=True, exist_ok=True)
        check_revision(args.dest, args.revision)
        for name in METADATA:
            hf_hub_download(repo_id=args.repo, filename=f"{TREE}/metadata/{name}", repo_type="dataset",
                            revision=args.revision, local_dir=args.dest, token=args.token)

    by_range = bool(args.tile) or set(args.season) != set(SEASONS)
    failures = download_members(args, index) if by_range else download_shards(args, index)
    if failures:
        print(f"\n{len(failures)} item(s) failed; re-run to retry them:", file=sys.stderr)
        for name, err in failures:
            print(f"  {name}: {err}", file=sys.stderr)
        sys.exit(1)
    if args.list:
        return
    print(f"done -> {args.dest / TREE}/")
    if args.dest.resolve() != Path("data").resolve():
        print(f"the configs read data/{TREE}; link it with:  ln -s {(args.dest / TREE).resolve()} data/{TREE}")


if __name__ == "__main__":
    main()
