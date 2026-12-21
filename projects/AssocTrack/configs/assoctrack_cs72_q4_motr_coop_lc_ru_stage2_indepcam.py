"""CooperScene, stage 2: motion head on the frozen cooperative LiDAR + camera detector and tracker, 6 epochs.

Inherits assoctrack_cs72_q4_motr_coop_lc_ru_stage1_indepcam.py and adds the motion head (K = 6 modes, 50 steps, BEV
attention, no lane input) with a curvature loss; only the motion head is trained.
Expects: stage-1 checkpoint (`load_from`), history cache written by that tracker on the training split
(`motion_hist_cache`), initial motion-head weights (`motion_checkpoint`) and trajectory anchors (`anchor_path`)."""
_base_ = ['./assoctrack_cs72_q4_motr_coop_lc_ru_stage1_indepcam.py']
model = dict(
    freeze_perception=True,
    use_motion=True,
    motion_fut_steps=50,  # 5 s at 10 Hz
    motion_pos_hist_len=11,  # current position and 10 past steps (1 s)
    motion_loss_weight=1.0,
    motion_curv_weight=20.0,  # weight of the curvature loss on the closest mode
    motion_hist_mode='cache',  # position histories are read from motion_hist_cache
    # written by running the stage-1 tracker on the training split
    motion_hist_cache='work_dirs/assoctrack/hist_cache_motr_cs72_coop_lc_ru_train.pkl',
    motion_checkpoint='checkpoints/training_chain/cooperscene/motion_head_init.pth',  # initial motion-head weights
    motion=dict(
        num_modes=6, fut_steps=50, delta_clamp=3.0,
        anchor_path='projects/AssocTrack/configs/cooperscene_anchors_k6.npy',
        use_map=False, agent_frame=True, refine=False,
        use_decoder=False, use_interaction=False,
        use_bev_attn=True, bev_kdim=128, bev_attn_mode='deform'),
)
# stage-1 checkpoint (detector and tracker)
load_from = 'checkpoints/training_chain/cooperscene/stage1_tracker.pth'
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=2e-4, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2),
    # zero learning rate for the detector and the tracker modules: only the motion head is trained
    paramwise_cfg=dict(custom_keys={
        'bevfusion': dict(lr_mult=0.0), 'decoder': dict(lr_mult=0.0), 'det_proj': dict(lr_mult=0.0),
        'bev_proj': dict(lr_mult=0.0), 'qim': dict(lr_mult=0.0)}))
max_epochs = 6
train_cfg = dict(by_epoch=True, max_epochs=max_epochs)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, begin=0, end=300, by_epoch=False),
    dict(type='CosineAnnealingLR', T_max=max_epochs, begin=0, end=max_epochs, by_epoch=True, eta_min_ratio=0.05),
]
default_hooks = dict(
    logger=dict(type='LoggerHook', interval=50),
    checkpoint=dict(type='CheckpointHook', by_epoch=True, interval=1, max_keep_ckpts=-1, save_last=True))
