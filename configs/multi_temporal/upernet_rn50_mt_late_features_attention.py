_base_ = ["./base_upernet_rn50.py"]
name = 'water_upernet_rn50_pre_weights_mt_late_features_attn'
multi_temporal = dict(fusion='late', fusion_level='features', pooling='attention')
