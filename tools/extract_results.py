"""Extract per-class test metrics from `launch.py test` logs into spreadsheet-ready TSV.

Rows are `source  target  roads ... shrubs  avg`, with classes in the order of the
paper tables (NOT the alphabetical order Lightning prints) and values at the full
precision printed in the log. One block per (model, seed), plus a mean-over-seeds
block per model.

    source  = training setting:
              SP/SU/AU/WI  single-season runs (configs/single_season)
              ALL          random-season runs (configs/random_season)
              SS experts   the four single-season models of a seed, each test image routed to
                           the model of its season (launch.py test-experts; ALL only)
              SeCo class / SeCo location   SeCo biphase runs (class or location pairing)
              MT <variant> multi-temporal fusion baselines (configs/multi_temporal) and natively
                           multi-temporal models (configs/multi_temporal_native)
    target  = test season: SP, SU, AU, WI, ALL (no TTA) and ALL (TTA) (--seasonal).
              For MT runs, SP..WI/ALL are single-date inputs (--sssuite) and ALL (TTA)
              is the fused test with all seasons of each tile.

The experiment of each test is taken from the "Loading experiment from:" line, so any
log of `launch.py test` works, whatever job produced it. The same (experiment, target)
is often tested more than once (end-of-training test + reruns): the copies are checked
for agreement, and all no-TTA rows of a run are taken from ONE test log that covers
them all (earliest by default, --prefer latest). Runs with no such log are reported
as MIXED. Use --provenance to see which log every row comes from.

Usage:
    python tools/extract_results.py                       # F1, default logs
    python tools/extract_results.py --provenance          # + source log of every row
    python tools/extract_results.py --metric iou -o results_iou.tsv
    python tools/extract_results.py --logs "logs/single-season-*.txt" --no-mean

Paper numbers: results/summary_f1.tsv and results/summary_iou.tsv; the natively multi-temporal models
are in results/mt_native_results.csv.

Experiments listed in EXCLUDE (or passed with --exclude) are skipped entirely.
"""

import argparse
import glob
import re
import sys
from collections import defaultdict
from statistics import mean

CLASSES = ["roads", "urban", "bare", "wetlands", "water", "grassland", "agricultural", "broadleaves", "coniferous", "shrubs"]
HEADER = ["roads", "urban", "bare", "wetlands", "water", "grassl.", "agric.", "broadl.", "conif.", "shrubs", "avg."]
MT_VARIANTS = {  # experiment-name variant -> source label
    "early": "MT early",
    "early_sdrop": "MT early+sdrop",
    "late_logits_mean": "MT late logits mean",
    "late_features_mean": "MT late feat. mean",
    "late_features_attn": "MT late feat. attn",
    # natively multi-temporal models (configs/multi_temporal_native/)
    "utae": "MT U-TAE",
    "tsvit": "MT TSViT",
    "prithvi": "MT Prithvi",
    "galileo": "MT Galileo",
}
SOURCES = ["SP", "SU", "AU", "WI", "ALL", "SS experts", "SeCo class", "SeCo location"] + list(MT_VARIANTS.values())
TARGETS = ["SP", "SU", "AU", "WI", "ALL", "ALL (TTA)"]
MODELS = {  # experiment-name model part -> display name (block order = dict order)
    "upernet_convnext_l_10ch": "ConvNeXt-L (UperNet)",
    "segformer_b5": "SegFormer MiT-B5",
    "upernet_rn50": "RN50 (UperNet)",
    "unet_rn50": "RN50 (UNet)",
    "utae": "U-TAE",
    "tsvit": "TSViT",
    "galileo_tiny": "Galileo-Tiny",
    "prithvi_eo_v2_100_tl": "Prithvi-EO-2.0 100M-TL",
    "prithvi_eo_v2_300_tl": "Prithvi-EO-2.0 300M-TL",
}
MODEL_ALIASES = {"upernet_convnext_l": "upernet_convnext_l_10ch"}  # SeCo runs name the same ConvNeXt-L model without "_10ch"
SEED_ORDER = [42, 127, 17]
# every `launch.py test` / `test-experts` log written by scripts/*.sh. A log whose file name
# contains "tta" is read as the multi-season test (seasonal TTA, or learned fusion for MT models).
DEFAULT_LOGS = ["logs/*.txt"]
# experiment names (outputs/<name>) to skip, e.g. superseded or crashed runs
EXCLUDE: set[str] = set()

EXP_RE = re.compile(
    r"water_(?P<model>.+?)_pre_weights_"
    r"(?:ss_(?P<src>sp|su|au|wi)|(?P<rnd>rndseason)|mt_(?P<mt>[a-z_]+?)|(?P<seco>biphase)|(?P<experts>experts))"
    r"(?:_\d{8}_\d{6})?(?:_(?P<pair>class|location))?_seed(?P<seed>\d+)"
)
TTA_BANNER_RE = re.compile(r"^#+ *(?P<no>NO )?TTA *#+\s*$")  # "#### TTA ####" / "### NO TTA ###" in older test jobs
LOAD_RE = re.compile(r"^(?P<ts>\S+ \S+) .*Loading experiment from: (?P<exp>\S+)")
SEASON_RE = re.compile(r"^(?P<ts>\S+ \S+) .*Testing season: (?P<season>.+?)\s*$")
METRIC_RE = re.compile(r"│\s+test_(?P<metric>f1|iou)(?:_(?P<cls>\w+))?\s+│\s+(?P<val>[0-9.eE+-]+|nan)\s+│")
SEASON_TO_TARGET = {"SP": "SP", "SU": "SU", "AU": "AU", "WI": "WI", "*": "ALL"}


def parse_log(path, metric):
    """Yield (exp_name, target, timestamp, {class|avg: value_str}) for every complete test table."""
    exp = season = ts = None
    tta_file = "tta" in path.rsplit("/", 1)[-1].lower()
    tta_banner = False  # inside a "#### TTA ####" section of an older test job (fused test, unlabeled season)
    table = {}

    def flush():
        if exp and season and len(table) == len(CLASSES) + 1:
            if tta_file or tta_banner or "seasonal TTA" in season:
                target = "ALL (TTA)"
            else:
                target = SEASON_TO_TARGET.get(season.split()[0])
            if target:
                yield exp, target, ts, dict(table)

    with open(path, errors="replace") as fh:
        for raw in fh:
            for line in raw.split("\r"):
                if m := TTA_BANNER_RE.match(line):
                    yield from flush()
                    table, season, tta_banner = {}, None, not m.group("no")
                elif m := LOAD_RE.search(line):
                    yield from flush()
                    table, season = {}, None
                    parts = m.group("exp").rstrip("/").split("/")  # outputs/<exp>/version_N
                    exp = parts[-2] if parts[-1].startswith("version_") else parts[-1]
                elif m := SEASON_RE.search(line):
                    yield from flush()
                    table, season, ts = {}, m.group("season"), m.group("ts")
                elif (m := METRIC_RE.search(line)) and m.group("metric") == metric and season:
                    table[m.group("cls") or "avg"] = m.group("val")
    yield from flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", nargs="+", default=DEFAULT_LOGS, help="log files or glob patterns")
    ap.add_argument("--metric", choices=["f1", "iou"], default="f1")
    ap.add_argument("-o", "--out", help="write the TSV here (default: stdout)")
    ap.add_argument("--no-mean", action="store_true", help="skip the mean-over-seeds blocks")
    ap.add_argument("--tol", type=float, default=1e-4, help="max abs difference tolerated between repeated tests")
    ap.add_argument("--prefer", choices=["earliest", "latest"], default="earliest",
                    help="which complete test log to use when a run was tested more than once")
    ap.add_argument("--provenance", action="store_true", help="print the log used for every row (to stderr)")
    ap.add_argument("--exclude", nargs="*", default=[], help="extra experiment names to skip (added to EXCLUDE)")
    args = ap.parse_args()

    files = sorted({f for pattern in args.logs for f in glob.glob(pattern)})
    if not files:
        sys.exit(f"No log files match {args.logs}")

    # (model, seed, source, target) -> list of (timestamp, values, file)
    exclude = EXCLUDE | set(args.exclude)
    found = defaultdict(list)
    exps_of = defaultdict(set)  # (model, seed, source) -> experiment names
    for f in files:
        for exp, target, ts, values in parse_log(f, args.metric):
            m = EXP_RE.search(exp)
            if not m or exp in exclude:
                continue
            model = MODEL_ALIASES.get(m.group("model"), m.group("model"))
            if model not in MODELS:
                continue
            if m.group("rnd"):
                source = "ALL"
            elif m.group("experts"):
                if target == "ALL (TTA)":
                    continue  # experts + TTA = 4-model ensemble, not reported (see README)
                source = "SS experts"
            elif m.group("src"):
                source = m.group("src").upper()
            elif m.group("mt"):
                if m.group("mt") not in MT_VARIANTS:
                    continue
                source = MT_VARIANTS[m.group("mt")]
            elif m.group("seco") and m.group("pair"):
                source = f"SeCo {m.group('pair')}"
            else:
                continue  # e.g. early biphase runs without pairing/seed in the name
            found[(model, int(m.group("seed")), source, target)].append((ts, values, f))
            exps_of[(model, int(m.group("seed")), source)].add(exp)

    # two different trainings in the same row would be silently averaged/mixed: flag them
    for key, exps in exps_of.items():
        if len(exps) > 1:
            print(f"WARNING {key}: tests of {len(exps)} different experiments {sorted(exps)}; add the unused ones to EXCLUDE", file=sys.stderr)

    # warn if repeated tests of the same (run, target) disagree beyond --tol
    for key, copies in found.items():
        for ts, values, f in copies[1:]:
            ref = copies[0]
            diff = max(abs(float(values[k]) - float(ref[1][k])) for k in values if values[k] != "nan" and ref[1][k] != "nan")
            if diff > args.tol:
                print(f"WARNING {key}: {f} differs from {ref[2]} by {diff:.2e}", file=sys.stderr)

    # Pick ONE test log per run for the no-TTA rows (SP/SU/AU/WI/ALL), so a run's rows
    # never mix tests (e.g. end-of-training test on RTX + partial reruns on A100):
    # among the logs covering every no-TTA target tested for that run, take the earliest
    # (or the latest with --prefer latest). If no single log covers them all, fall back
    # to per-target picks and report the run as MIXED. ALL (TTA) is always a separate
    # `--seasonal` test, picked the same way among its copies.
    results, provenance = {}, {}
    runs = defaultdict(dict)  # (model, seed, source) -> {target: copies}
    for (model, seed, src, tgt), copies in found.items():
        runs[(model, seed, src)][tgt] = copies
    pick = (lambda cs: min(cs, key=lambda c: c[0])) if args.prefer == "earliest" else (lambda cs: max(cs, key=lambda c: c[0]))
    for run, by_target in runs.items():
        no_tta = [t for t in by_target if t != "ALL (TTA)"]
        per_file = defaultdict(dict)  # file -> {target: (ts, values, file)}
        for t in no_tta:
            for c in by_target[t]:
                per_file[c[2]][t] = c
        complete = [f for f, ts in per_file.items() if set(ts) == set(no_tta)]
        if complete:
            chosen = pick([(min(c[0] for c in per_file[f].values()), None, f) for f in complete])[2]
            for t in no_tta:
                results[run + (t,)] = per_file[chosen][t][1]
                provenance[run + (t,)] = chosen
        else:
            print(f"MIXED {run}: no single log has all of {no_tta}; rows come from different tests", file=sys.stderr)
            for t in no_tta:
                c = pick(by_target[t])
                results[run + (t,)], provenance[run + (t,)] = c[1], c[2] + " (MIXED)"
        if "ALL (TTA)" in by_target:
            c = pick(by_target["ALL (TTA)"])
            results[run + ("ALL (TTA)",)], provenance[run + ("ALL (TTA)",)] = c[1], c[2]

    if args.provenance:
        print("model\tseed\tsource\ttarget\tlog", file=sys.stderr)
        for key in sorted(provenance, key=lambda k: (list(MODELS).index(k[0]), k[1], SOURCES.index(k[2]), TARGETS.index(k[3]))):
            print("\t".join(map(str, key)) + "\t" + provenance[key], file=sys.stderr)

    lines, missing = [], []
    label = "test F1" if args.metric == "f1" else "test IoU"
    for model, name in MODELS.items():
        seeds = sorted({k[1] for k in results if k[0] == model}, key=lambda s: (SEED_ORDER.index(s) if s in SEED_ORDER else len(SEED_ORDER), s))
        sources = [s for s in SOURCES if any(k[0] == model and k[2] == s for k in results)]
        # targets tested for at least one seed of (model, source); e.g. no TTA for random-season runs
        targets = {src: [t for t in TARGETS if any(k[0] == model and k[2] == src and k[3] == t for k in results)] for src in sources}
        if not seeds:
            continue
        blocks = [(f"seed {s}", s) for s in seeds] + ([] if args.no_mean else [(f"mean over seeds {seeds}", None)])
        for block_name, seed in blocks:
            lines.append("\t".join([label, "model:", name, block_name]))
            lines.append("\t".join(["source", "target"] + HEADER))
            for src in sources:
                for tgt in targets[src]:
                    keys = CLASSES + ["avg"]
                    if seed is not None:
                        vals = results.get((model, seed, src, tgt))
                        if vals is None:
                            missing.append(f"{name} seed {seed} {src}->{tgt}")
                            row = [""] * len(keys)
                        else:
                            row = [vals[k] for k in keys]
                    else:
                        per_seed = [results.get((model, s, src, tgt)) for s in seeds]
                        per_seed = [v for v in per_seed if v is not None]
                        if not per_seed:
                            row = [""] * len(keys)
                        else:
                            row = [repr(mean(float(v[k]) for v in per_seed)) for k in keys]
                            if len(per_seed) < len(seeds):
                                row[-1] += f" (n={len(per_seed)})"
                    lines.append("\t".join([src, tgt] + row))
            lines.append("")

    text = "\n".join(lines)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
        print(f"Wrote {args.out}", file=sys.stderr)
    else:
        print(text)
    print(f"{len(files)} log files, {len(results)} results.", file=sys.stderr)
    if missing:
        print(f"Missing ({len(missing)}): " + "; ".join(missing), file=sys.stderr)


if __name__ == "__main__":
    main()
