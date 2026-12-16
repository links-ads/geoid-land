_base_ = ["./base_segformer_b5.py"]
name = 'water_segformer_b5_pre_weights_mt_late_features_attn'
multi_temporal = dict(fusion='late', fusion_level='features', pooling='attention')
