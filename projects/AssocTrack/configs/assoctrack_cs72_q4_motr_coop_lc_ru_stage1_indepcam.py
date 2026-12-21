"""CooperScene, stage 1: tracker on the frozen cooperative LiDAR + camera detector, 8 epochs.

Inherits assoctrack_cs72_q4_motr_coop_lc_stage1_indepcam.py and changes the detector checkpoint
(`model.bevfusion_checkpoint`, trained with bevfusion_coop_lidarcam_cooperscene_zf_indepcam_relunion.py) and the
pose convention of the dataset. Also expects the motion info file (`ann_file`, inherited)."""
_base_ = ['./assoctrack_cs72_q4_motr_coop_lc_stage1_indepcam.py']
model = dict(bevfusion_checkpoint='checkpoints/training_chain/cooperscene/detector_coop_lidarcam.pth')
# 'naive' is the pose convention of the motion info files; the default of the dataset class flips
# the sign of roll and pitch. The evaluation tools build their dataset from this entry as well.
train_dataloader = dict(dataset=dict(coop_pose_convention='naive'))
