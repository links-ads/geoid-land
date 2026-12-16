#!/bin/bash
# Random season selection (RSS): 4 architectures x 3 seeds = 12 runs (UNet RN50 only here).
# Tested with --sssuite (WI, SP, SU, AU, ALL) and --seasonal (ALL with TTA).
#
#   bash scripts/random_season.sh [upernet_rn50 upernet_convnext_l segformer_b5 unet_rn50]
source "$(dirname "$0")/common.sh"

BACKBONES=${*:-"upernet_rn50 upernet_convnext_l segformer_b5 unet_rn50"}
declare -A EXP_MODEL=([upernet_rn50]=upernet_rn50 [upernet_convnext_l]=upernet_convnext_l_10ch [segformer_b5]=segformer_b5 [unet_rn50]=unet_rn50)

for backbone in ${BACKBONES}; do
    for seed in ${SEEDS}; do
        train_and_test "configs/random_season/${backbone}.py" "${seed}" \
            "random-season-${backbone}" \
            "water_${EXP_MODEL[$backbone]}_pre_weights_rndseason_20*_seed${seed}"
    done
done
