"""OPV2V, stage 3 base: joint fine-tuning of detector, tracker and motion head (cooperative LiDAR + camera), 3 epochs.

Inherits the stage-2 config and trains perception as well: the detector loss is added, the per-agent encoders stay
frozen (`freeze_trunk`), and the cross-agent fusion, the detection head and the tracker get reduced learning rates.
`load_from`: stage-2 checkpoint. Base of assoctrack_range140_q4_motr_coop_lc_stage3_map_reale2e.py."""
_base_ = ['./assoctrack_range140_q4_motr_coop_lc_stage2_map_indepcam.py']
model = dict(
    freeze_perception=False,  # the detector runs with gradients and is trained
    det_loss_weight=1.0,  # weight of the detector loss
    # freeze_trunk: the per-agent encoders (LiDAR, camera, fuser) stay frozen;
    # checkpoint_layers: gradient checkpointing in the cross-agent fusion (saves memory)
    bevfusion=dict(freeze_trunk=True,
                   coop_fusion=dict(checkpoint_layers=True)),
)
# stage-2 checkpoint (detector, tracker and motion head)
load_from = 'checkpoints/training_chain/opv2v/stage2_motion.pth'
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=1e-4, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2),
    # 'bevfusion' also keeps decay_mult=0.0 from the stage-1 config (no weight decay on the detector)
    paramwise_cfg=dict(custom_keys={
        'bevfusion': dict(lr_mult=0.05),
        'decoder': dict(lr_mult=0.1),
        'det_proj': dict(lr_mult=0.1),
        'bev_proj': dict(lr_mult=0.1),
        'qim': dict(lr_mult=0.1),
    }))
max_epochs = 3
train_cfg = dict(by_epoch=True, max_epochs=max_epochs)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, begin=0, end=500, by_epoch=False),
    dict(type='CosineAnnealingLR', T_max=max_epochs, begin=0, end=max_epochs,
         by_epoch=True, eta_min_ratio=0.05),
]
default_hooks = dict(
    logger=dict(type='LoggerHook', interval=50),
    checkpoint=dict(type='CheckpointHook', by_epoch=True, interval=1,
                    max_keep_ckpts=-1, save_last=True))
