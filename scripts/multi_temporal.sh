#!/bin/bash
# Multi-temporal fusion baselines: 3 backbones x 5 fusion variants x 3 seeds = 45 runs.
# --seasonal gives the fused prediction from all available seasons ("ALL (TTA)" row of the
# results), --sssuite feeds a single season (missing-season robustness).
#
#   bash scripts/multi_temporal.sh [upernet_rn50 upernet_convnext_l segformer_b5]
#   VARIANTS="late_logits_mean" SEEDS=42 bash scripts/multi_temporal.sh upernet_rn50
source "$(dirname "$0")/common.sh"

BACKBONES=${*:-"upernet_rn50 upernet_convnext_l segformer_b5"}
VARIANTS=${VARIANTS:-"early early_sdrop late_logits_mean late_features_mean late_features_attention"}
declare -A EXP_MODEL=([upernet_rn50]=upernet_rn50 [upernet_convnext_l]=upernet_convnext_l_10ch [segformer_b5]=segformer_b5)
declare -A EXP_VARIANT=([early]=early [early_sdrop]=early_sdrop [late_logits_mean]=late_logits_mean \
    [late_features_mean]=late_features_mean [late_features_attention]=late_features_attn)

for backbone in ${BACKBONES}; do
    for variant in ${VARIANTS}; do
        for seed in ${SEEDS}; do
            train_and_test "configs/multi_temporal/${backbone}_mt_${variant}.py" "${seed}" \
                "mt-fusion-${backbone}-${EXP_VARIANT[$variant]//_/-}" \
                "water_${EXP_MODEL[$backbone]}_pre_weights_mt_${EXP_VARIANT[$variant]}_20*_seed${seed}"
        done
    done
done
