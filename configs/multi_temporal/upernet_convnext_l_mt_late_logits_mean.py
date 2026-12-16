_base_ = ["./base_upernet_convnext_l.py"]
name = 'water_upernet_convnext_l_10ch_pre_weights_mt_late_logits_mean'
multi_temporal = dict(fusion='late', fusion_level='logits', pooling='mean')
