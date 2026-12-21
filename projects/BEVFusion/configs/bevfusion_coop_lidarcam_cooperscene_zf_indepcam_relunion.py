"""Cooperative LiDAR + camera detector on CooperScene, trained for 10 epochs on the union labels of the release.

Inherits bevfusion_coop_lidarcam_cooperscene_zf_indepcam.py (frozen LiDAR detector, ego camera only) and replaces
the training and validation info files (`_TRAIN`, `_VAL`) and the number of epochs.
`load_from` (inherited): merged checkpoint of the cooperative LiDAR detector and a trained camera branch."""
_base_ = ['./bevfusion_coop_lidarcam_cooperscene_zf_indepcam.py']
# info files with the union labels of the release; the test split keeps the file of the base config
_TRAIN = 'cs_train_union_port.pkl'
_VAL = 'cs_val_union_port.pkl'
train_dataloader = dict(dataset=dict(ann_file=_TRAIN))
val_dataloader = dict(dataset=dict(ann_file=_VAL))
val_evaluator = dict(ann_file='data/cooperscene_benchmark/' + _VAL)
# param_scheduler is inherited unchanged: its cosine period is still 30 epochs
train_cfg = dict(by_epoch=True, max_epochs=10, val_interval=1)
