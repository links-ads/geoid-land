_base_ = ["./base_upernet_rn50.py"]
name = 'water_upernet_rn50_pre_weights_mt_early'
multi_temporal = dict(fusion='early')
