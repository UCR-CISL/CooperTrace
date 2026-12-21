"""V2X-Seq, stage 2: motion head on the frozen cooperative LiDAR + camera detector and tracker, 4 epochs.

Inherits assoctrack_v2xseq_motr_coop_lc_stage1_indepcam.py and adds the motion head (K = 6 modes, 50 steps, lane
tokens, BEV attention) with lane losses; only the motion head is trained. Expects: stage-1 checkpoint (`load_from`),
history cache written by that tracker on the training split (`motion_hist_cache`), initial motion-head weights
(`motion_checkpoint`), lane labels (`map_labels_path`), anchors (`anchor_path`). Use it for evaluation as well."""
_base_ = ['./assoctrack_v2xseq_motr_coop_lc_stage1_indepcam.py']
model = dict(
    freeze_perception=True,
    use_motion=True,
    motion_fut_steps=50,  # 5 s at 10 Hz
    motion_pos_hist_len=11,  # current position and 10 past steps (1 s)
    motion_loss_weight=1.0,
    motion_hist_mode='cache',  # position histories are read from motion_hist_cache
    # written by running the stage-1 tracker on the training split
    motion_hist_cache='work_dirs/assoctrack/hist_cache_motr_v2xseq_coop_lc_indepcam_train.pkl',
    # initial motion-head weights (the checkpoint that the OPV2V stage-2 config uses)
    motion_checkpoint='checkpoints/training_chain/opv2v/motion_head_init.pth',
    motion_warmstart_skip=('_anchor_bias',),  # tensors not copied from motion_checkpoint
    motion_use_map_data=True,
    map_labels_path='data/v2xseq/v2xseq_map_labels_all.pkl',
    map_lines_k=8,  # nearest lane polylines given to each track
    map_radius=30.0,  # m; polylines farther from the track are masked
    map_dropout=0.1,  # training probability of hiding a lane polyline from a track
    motion_lane_weight=0.5,  # weight of the lane-following loss on the closest mode
    motion_offroad_weight=0.3,  # weight of the off-lane hinge loss on all modes
    motion_offroad_margin=2.5,  # m; distance to the nearest lane point beyond which that loss applies
    motion=dict(
        num_modes=6, fut_steps=50, delta_clamp=3.0,
        anchor_path='projects/AssocTrack/configs/v2xseq_anchors_k6.npy',
        use_map=True, agent_frame=True, refine=True,
        use_decoder=True, use_interaction=True, dec_layers=2, dec_heads=4,
        use_bev_attn=True, bev_kdim=128, bev_attn_mode='deform'),
)
# stage-1 checkpoint (detector and tracker)
load_from = 'checkpoints/training_chain/v2xseq/stage1_tracker.pth'
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=2e-4, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2),
    # zero learning rate for the detector and the tracker modules: only the motion head is trained
    paramwise_cfg=dict(custom_keys={
        'bevfusion': dict(lr_mult=0.0), 'decoder': dict(lr_mult=0.0), 'det_proj': dict(lr_mult=0.0),
        'bev_proj': dict(lr_mult=0.0), 'qim': dict(lr_mult=0.0)}))
max_epochs = 4
train_cfg = dict(by_epoch=True, max_epochs=max_epochs)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, begin=0, end=300, by_epoch=False),
    dict(type='CosineAnnealingLR', T_max=max_epochs, begin=0, end=max_epochs, by_epoch=True, eta_min_ratio=0.05),
]
default_hooks = dict(
    logger=dict(type='LoggerHook', interval=50),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=-1))
