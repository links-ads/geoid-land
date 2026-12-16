_base_ = ["./base_upernet_convnext_l.py"]
name = 'water_upernet_convnext_l_10ch_pre_weights_mt_late_features_attn'
multi_temporal = dict(fusion='late', fusion_level='features', pooling='attention')
