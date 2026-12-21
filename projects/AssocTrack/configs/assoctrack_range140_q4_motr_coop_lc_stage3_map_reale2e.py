"""OPV2V, stage 3: joint end-to-end fine-tuning of the cooperative LiDAR + camera model, 2 epochs.

Inherits assoctrack_range140_q4_motr_coop_lc_stage3_map_indepcam.py (stage-2 checkpoint in `load_from`, same input
files) and changes: the forecast is anchored at the tracker's predicted box center, so the motion loss reaches the
tracker and the detector (`motion_live_pos`); the track query enters the motion head through a learned gate with
query dropout; the motion head trains at 0.1x the base learning rate; a checkpoint is saved every 2000 iterations."""
_base_ = ['./assoctrack_range140_q4_motr_coop_lc_stage3_map_indepcam.py']
# query_gate_bias: the gate starts almost open; query_dropout: training probability of closing it
model = dict(motion_live_pos=True, motion=dict(query_fusion='gated', query_gate_bias=5.0, query_dropout=0.3))
# merged with the multipliers of the base config; the longest matching key applies, so the gate
# (motion.q_gate) trains at 10x the base learning rate and the rest of the motion head at 0.1x
optim_wrapper = dict(paramwise_cfg=dict(custom_keys={'motion': dict(lr_mult=0.1), 'motion.q_gate': dict(lr_mult=10.0)}))
max_epochs = 2
train_cfg = dict(by_epoch=True, max_epochs=max_epochs)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, begin=0, end=500, by_epoch=False),
    dict(type='CosineAnnealingLR', T_max=max_epochs, begin=0, end=max_epochs, by_epoch=True, eta_min_ratio=0.05),
]
default_hooks = dict(checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=2000, max_keep_ckpts=-1, save_last=True))
