"""CooperTrace on CooperScene: the released end-to-end model (Table 2 of the paper), for evaluation.

Same settings as cooperscene/stage3_joint.py. The checkpoints that initialise a training run are switched off,
because `coopertrace_cooperscene.pth` holds the weights of the whole model (detector, tracker, motion head)."""
_base_ = './cooperscene/stage3_joint.py'
model = dict(bevfusion_checkpoint=None, motion_checkpoint=None)
load_from = None
