#!/bin/bash
# SeCo (dense seasonal contrastive loss): 3 backbones x 2 pairing modes x 3 seeds = 18 runs.
# Single-date models at test time: --sssuite and --seasonal (TTA).
#
#   bash scripts/seco.sh [upernet_rn50 upernet_convnext_l segformer_b5]
#   MODES="location" SEEDS=42 bash scripts/seco.sh upernet_convnext_l
source "$(dirname "$0")/common.sh"

BACKBONES=${*:-"upernet_rn50 upernet_convnext_l segformer_b5"}
MODES=${MODES:-"location class"}

for backbone in ${BACKBONES}; do
    for mode in ${MODES}; do
        for seed in ${SEEDS}; do
            train_and_test "configs/seco/${backbone}_${mode}.py" "${seed}" \
                "seco-${backbone}-${mode}" \
                "water_${backbone}_pre_weights_biphase_20*_${mode}_seed${seed}"
        done
    done
done
