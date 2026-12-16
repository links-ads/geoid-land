#!/bin/bash
# Seasonal experts (test only): for each backbone and seed, the four single-season models of
# scripts/single_season.sh are used together, each test image going to the model trained on
# its own season (ALL protocol). 3 backbones x 3 seeds = 9 tests. Run single_season.sh first.
#
#   bash scripts/season_experts.sh [upernet_rn50 upernet_convnext_l segformer_b5]
source "$(dirname "$0")/common.sh"

BACKBONES=${*:-"upernet_rn50 upernet_convnext_l segformer_b5"}
declare -A EXP_MODEL=([upernet_rn50]=upernet_rn50 [upernet_convnext_l]=upernet_convnext_l_10ch [segformer_b5]=segformer_b5)

for backbone in ${BACKBONES}; do
    for seed in ${SEEDS}; do
        args=()
        for season in sp su au wi; do
            exp=$(latest_exp "water_${EXP_MODEL[$backbone]}_pre_weights_ss_${season}_20*_seed${seed}")
            [[ -z "${exp}" ]] && { echo "Missing ${season^^} model for ${backbone} seed ${seed}" >&2; exit 1; }
            args+=(--${season} "${exp}")
        done
        bs=()
        [[ -n "${TEST_BS:-}" ]] && bs=(--batch-size-eval "${TEST_BS}")
        echo "################ seasonal experts | ${backbone} | seed ${seed} ################"
        # the log name must not contain "tta" (tools/extract_results.py would read it as a TTA test)
        python tools/launch.py test-experts "${args[@]}" "${bs[@]}" > "logs/season-experts-${backbone}-seed${seed}.txt" 2>&1
    done
done
