#!/bin/bash
# Shared helpers for the experiment scripts. Source it from the repository root.
#
# Environment variables (all optional):
#   SEEDS        seeds to run (default: "42 127 17", the three seeds of the paper)
#   TEST_BS      override the evaluation batch size of the tests (metrics do not depend on it)
#   SKIP_TRAIN=1 only run the tests, on the latest existing experiment of each (config, seed)
set -euo pipefail

SEEDS=${SEEDS:-"42 127 17"}
LAST_EPOCH=19 # every config trains for 20 epochs; the paper tests the last checkpoint
mkdir -p logs outputs

# latest experiment folder whose name matches outputs/<pattern>
latest_exp() {
    local match
    match=$(ls -d outputs/$1 2>/dev/null | sort | tail -n1 || true)
    if [[ -n "${match}" ]]; then echo "${match}/version_0"; fi
}

# epoch-19 checkpoint of an experiment folder
last_ckpt() {
    ls "$1"/weights/model-epoch=${LAST_EPOCH}*.ckpt 2>/dev/null | head -n1 || true
}

# train_and_test <config> <seed> <log prefix> <experiment-name glob for SKIP_TRAIN>
#   logs/<prefix>-seed<seed>.txt               training log
#   logs/<prefix>-seed<seed>-test-sssuite.txt  WI, SP, SU, AU, ALL (single-date inputs)
#   logs/<prefix>-seed<seed>-test-tta.txt      ALL (TTA): seasonal TTA, or learned fusion (multi-temporal)
train_and_test() {
    local cfg=$1 seed=$2 prefix=$3 glob=$4
    local log="logs/${prefix}-seed${seed}.txt" exp_dir ckpt
    echo "################ ${cfg} | seed ${seed} ################"
    if [[ "${SKIP_TRAIN:-0}" != 1 ]]; then
        python tools/launch.py train -c "${cfg}" --seed "${seed}" 2>&1 | tee "${log}"
        exp_dir="outputs/$(grep -oP '(?<=Experiment name: ).*' "${log}" | tail -n1)/version_0"
    else
        exp_dir=$(latest_exp "${glob}")
    fi
    ckpt=$(last_ckpt "${exp_dir}")
    if [[ -z "${ckpt}" ]]; then
        echo "No epoch-${LAST_EPOCH} checkpoint in '${exp_dir}', skipping the tests." >&2
        return 1
    fi
    local bs=()
    [[ -n "${TEST_BS:-}" ]] && bs=(--batch-size-eval "${TEST_BS}")
    echo "Testing ${exp_dir} (${ckpt})"
    python tools/launch.py test -e "${exp_dir}" -c "${ckpt}" --sssuite "${bs[@]}" > "logs/${prefix}-seed${seed}-test-sssuite.txt" 2>&1
    python tools/launch.py test -e "${exp_dir}" -c "${ckpt}" --seasonal "${bs[@]}" > "logs/${prefix}-seed${seed}-test-tta.txt" 2>&1
}
