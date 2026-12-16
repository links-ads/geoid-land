#!/bin/bash
# Single-season baselines (seasonal gap): 3 backbones x 4 training seasons x 3 seeds = 36 runs.
# Each run is tested on every season and ALL (--sssuite) and with seasonal TTA (--seasonal).
#
#   bash scripts/single_season.sh                          # everything
#   bash scripts/single_season.sh upernet_rn50             # one backbone
#   SEASONS="su" SEEDS=42 bash scripts/single_season.sh segformer_b5
source "$(dirname "$0")/common.sh"

BACKBONES=${*:-"upernet_rn50 upernet_convnext_l segformer_b5"}
SEASONS=${SEASONS:-"sp su au wi"}
declare -A EXP_MODEL=([upernet_rn50]=upernet_rn50 [upernet_convnext_l]=upernet_convnext_l_10ch [segformer_b5]=segformer_b5)

for backbone in ${BACKBONES}; do
    for season in ${SEASONS}; do
        for seed in ${SEEDS}; do
            train_and_test "configs/single_season/${backbone}_${season}.py" "${seed}" \
                "single-season-${backbone}-${season}" \
                "water_${EXP_MODEL[$backbone]}_pre_weights_ss_${season}_20*_seed${seed}"
        done
    done
done
