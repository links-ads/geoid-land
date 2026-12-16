_base_ = ["./base_segformer_b5.py"]
name = 'water_segformer_b5_pre_weights_mt_early'
multi_temporal = dict(fusion='early')
