_base_ = ["./base_segformer_b5.py"]
name = 'water_segformer_b5_pre_weights_mt_late_logits_mean'
multi_temporal = dict(fusion='late', fusion_level='logits', pooling='mean')
