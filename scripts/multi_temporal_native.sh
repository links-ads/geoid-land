#!/bin/bash
# Natively multi-temporal architectures: U-TAE, TSViT, Galileo-Tiny, Prithvi-EO-2.0 100M-TL and 300M-TL,
# 5 models x 3 seeds = 15 runs. Same tests as the fusion baselines: --seasonal gives the prediction from all
# available seasons ("ALL (TTA)" row of the results), --sssuite feeds a single season.
# Galileo and Prithvi need their pretrained weights first: python tools/download_pretrained.py
#
#   bash scripts/multi_temporal_native.sh [utae tsvit galileo_tiny prithvi_eo_v2_100 prithvi_eo_v2_300]
source "$(dirname "$0")/common.sh"

MODELS=${*:-"utae tsvit galileo_tiny prithvi_eo_v2_100 prithvi_eo_v2_300"}
declare -A EXP_NAME=([utae]=utae_pre_weights_mt_utae [tsvit]=tsvit_pre_weights_mt_tsvit \
    [galileo_tiny]=galileo_tiny_pre_weights_mt_galileo \
    [prithvi_eo_v2_100]=prithvi_eo_v2_100_tl_pre_weights_mt_prithvi \
    [prithvi_eo_v2_300]=prithvi_eo_v2_300_tl_pre_weights_mt_prithvi)

for model in ${MODELS}; do
    for seed in ${SEEDS}; do
        train_and_test "configs/multi_temporal_native/${model}.py" "${seed}" \
            "mt-native-${model//_/-}" \
            "water_${EXP_NAME[$model]}_20*_seed${seed}"
    done
done
