#!/bin/bash
# Per-season predictions for the qualitative figure of the paper (tools/plot_qualitatives_seasons.py):
# two test tiles, every season predicted on its own, by the summer-trained, RSS and SeCo (location)
# models of each backbone (seed 42, epoch-19 checkpoints). Written to <exp>/predictions/<season>/.
source "$(dirname "$0")/common.sh"

TILES=(-t PL007L2_SZCZECIN_32633_1 -t RS003L1_NIS_32634_0)
EXPS=(
    "water_upernet_convnext_l_10ch_pre_weights_ss_su_20*_seed42"
    "water_upernet_convnext_l_10ch_pre_weights_rndseason_20*_seed42"
    "water_upernet_convnext_l_pre_weights_biphase_20*_location_seed42"
    "water_segformer_b5_pre_weights_ss_su_20*_seed42"
    "water_segformer_b5_pre_weights_rndseason_20*_seed42"
    "water_segformer_b5_pre_weights_biphase_20*_location_seed42"
    "water_upernet_rn50_pre_weights_ss_su_20*_seed42"
    "water_upernet_rn50_pre_weights_rndseason_20*_seed42"
    "water_upernet_rn50_pre_weights_biphase_20*_location_seed42"
)

for pattern in "${EXPS[@]}"; do
    exp_dir=$(latest_exp "${pattern}")
    [[ -z "${exp_dir}" ]] && { echo "No experiment matches outputs/${pattern}" >&2; exit 1; }
    ckpt=$(last_ckpt "${exp_dir}")
    echo "################ predictions | ${exp_dir} ################"
    python tools/launch.py test -e "${exp_dir}" -c "${ckpt}" --predict --seasonal-preds "${TILES[@]}" --save-rgb
done
