"""OPV2V, stage 2 on the cooperative LiDAR + camera detector; base of the OPV2V stage-2 and stage-3 configs.

Inherits the LiDAR + camera stage-1 config and adds the motion head (K = 6 modes, 50 steps, lane tokens, BEV
attention) with lane losses. Detector and tracker are frozen; only the motion head is trained, for 8 epochs.
Expects: stage-1 checkpoint (`load_from`), history cache written by that tracker (`motion_hist_cache`), initial
motion-head weights (`motion_checkpoint`), lane labels (`map_labels_path`) and trajectory anchors (`anchor_path`)."""
_base_ = ['./assoctrack_range140_q4_motr_coop_lc_stage1.py']

model = dict(
    freeze_perception=True,
    use_motion=True,
    motion_fut_steps=50,  # 5 s at 10 Hz
    motion_pos_hist_len=11,  # current position and 10 past steps (1 s)
    motion_loss_weight=1.0,
    # position histories come from a cache written by running the stage-1 tracker on the training split
    motion_hist_mode='cache',
    motion_hist_cache=(
        'work_dirs/assoctrack/hist_cache_motr_coop_lc_train.pkl'),
    # initial motion-head weights: tensors with the same name and shape are copied from this checkpoint
    motion_checkpoint=('checkpoints/training_chain/opv2v/motion_head_init.pth'),
    motion=dict(
        # delta_clamp: bound in m per step on history displacements and regressed steps
        num_modes=6, fut_steps=50, delta_clamp=3.0,
        anchor_path=('projects/AssocTrack/configs/'
                     'motion_anchors_b_k6_agent.npy'),
        use_map=True, agent_frame=True, refine=True,
        use_decoder=True, use_interaction=True, dec_layers=2, dec_heads=4,
        use_bev_attn=True, bev_kdim=128, bev_attn_mode='deform'),
    # lane map input and lane losses
    motion_use_map_data=True,
    map_labels_path='data/opv2v/map_labels_plain.pkl',
    map_lines_k=8,  # nearest lane polylines given to each track
    map_radius=30.0,  # m; polylines farther from the track are masked
    map_dropout=0.1,  # training probability of hiding a lane polyline from a track
    motion_lane_weight=0.5,  # weight of the lane-following loss on the closest mode
    motion_offroad_weight=0.3,  # weight of the off-lane hinge loss on all modes
    motion_offroad_margin=2.5,  # m; distance to the nearest lane point beyond which that loss applies
)

# stage-1 checkpoint (detector and tracker)
load_from = 'work_dirs/assoctrack/range140_q4_motr_coop_lc_stage1/epoch_8.pth'

# zero learning rate for the detector and the tracker modules: only the motion head is trained
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=2e-4, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2),
    paramwise_cfg=dict(custom_keys={
        'bevfusion': dict(lr_mult=0.0),
        'decoder': dict(lr_mult=0.0),
        'det_proj': dict(lr_mult=0.0),
        'bev_proj': dict(lr_mult=0.0),
        'qim': dict(lr_mult=0.0),
    }))

max_epochs = 8
train_cfg = dict(by_epoch=True, max_epochs=max_epochs)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, begin=0, end=300, by_epoch=False),
    dict(type='CosineAnnealingLR', T_max=max_epochs, begin=0, end=max_epochs,
         by_epoch=True, eta_min_ratio=0.05),
]
default_hooks = dict(
    logger=dict(type='LoggerHook', interval=50),
    checkpoint=dict(type='CheckpointHook', by_epoch=True, interval=1,
                    max_keep_ckpts=-1, save_last=True))
