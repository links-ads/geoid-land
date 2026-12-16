_base_ = ["./base_upernet_convnext_l.py"]
name = 'water_upernet_convnext_l_10ch_pre_weights_mt_early_sdrop'
multi_temporal = dict(fusion='early', season_dropout=0.3)
