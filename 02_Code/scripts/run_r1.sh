#!/bin/bash
# Runs the CPU part (biomed) or the CLIP part (clip) of R1_REVISION_PLAN.md. Finished files are skipped.
cd "$(dirname "$0")/.." || exit 1
O=../04_Outputs/results/r1
go() { local K=$1 F=$2 N=$3; shift 3; [ -f $O/$N.csv ] && { echo "skip $N"; return; }
  TRUSTFED_K=$K python scripts/r1_run.py --features features/$F.npz --out $O/$N.csv "$@" || { echo "FAILED $N"; exit 1; }; }
sets() { local tag=$1; shift; go 8 fedisic_$ENC ${tag}_fi "$@"; go 2 camelyon_$ENC ${tag}_ca "$@"; go 2 tcga_$ENC ${tag}_tc "$@"; }
if [ "$1" = biomed ]; then
  ENC=biomedclip
  sets main --eps 1 4 --baselines; go 2 tcga_stad_biomedclip main_st --eps 1 4 --baselines
  for s in 13 14 15 16 17; do sets seed202610$s --proj-seed 202610$s; go 2 tcga_stad_biomedclip seed202610${s}_st --proj-seed 202610$s; done
  for d in 16 32 128; do sets d$d --d $d; go 2 tcga_stad_biomedclip d${d}_st --d $d; done
else
  ENC=clipl14
  for w in camelyon tcga; do [ -f features/${w}_clipl14.npz ] || python scripts/r1_extract_clip.py $w || { echo "FAILED extract $w"; exit 1; }; done
  sets clip
fi
echo "R1_COMPLETE $1"
