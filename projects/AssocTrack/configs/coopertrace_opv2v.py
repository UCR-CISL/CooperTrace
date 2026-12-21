"""CooperTrace on OPV2V: the released end-to-end model (Table 2 of the paper), for evaluation.

Same settings as assoctrack_range140_q4_motr_coop_lc_stage3_map_reale2e.py (stage 3, joint fine-tuning). The three checkpoints that
initialise a training run are switched off here, because the released checkpoint
`coopertrace_opv2v.pth` holds the weights of the whole model (detector, tracker, motion head)."""
_base_ = './assoctrack_range140_q4_motr_coop_lc_stage3_map_reale2e.py'
model = dict(bevfusion_checkpoint=None, motion_checkpoint=None)
load_from = None
