#!/bin/bash
# Evaluate a released CooperTrace model under the unified protocol.
# Usage: bash tools/eval_coopertrace.sh <opv2v|cooperscene|v2xseq> [extra arguments of eval_motion_pipeline.py]
set -e
ds=${1:-}; [ $# -gt 0 ] && shift
case $ds in
  opv2v)       pkl=data/opv2v/opv2v_coop_motion_infos_cmp_test.pkl ;;
  cooperscene) pkl=data/cooperscene/cooperscene_motion_infos_test.pkl ;;
  v2xseq)      pkl=data/v2xseq/v2xseq_motion_infos_val_full.pkl ;;
  *) echo "usage: $0 <opv2v|cooperscene|v2xseq> [extra arguments]"; exit 1 ;;
esac
python tools/eval_motion_pipeline.py \
    --cfg projects/CooperTrace/configs/coopertrace_$ds.py \
    --ckpt checkpoints/coopertrace_$ds/coopertrace_$ds.pth \
    --test-pkl $pkl \
    --hist-source tracker --allow-coast 3 --min-hits-hist 3 --pos-hist-len 11 \
    --emit-det-boxes --freeze-perception "$@"
