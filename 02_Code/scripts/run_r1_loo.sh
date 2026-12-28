#!/bin/bash
# Addendum A runs. Finished files are skipped.
cd "$(dirname "$0")/.." || exit 1
O=../04_Outputs/results/r1
go() { local K=$1 F=$2 N=$3; shift 3; [ -f $O/loo_$N.csv ] && { echo "skip $N"; return; }
  TRUSTFED_K=$K python scripts/r1_loo.py --features features/$F.npz --out $O/loo_$N.csv "$@" || { echo "FAILED $N"; exit 1; }; }
sets() { local tag=$1 enc=$2; shift 2; go 8 fedisic_$enc ${tag}_fi "$@"; go 2 camelyon_$enc ${tag}_ca "$@"; go 2 tcga_$enc ${tag}_tc "$@"
  [ $enc = biomedclip ] && go 2 tcga_stad_biomedclip ${tag}_st "$@"; return 0; }
sets main biomedclip --eps 1 4 --pft
sets clip clipl14
for d in 16 32 128; do sets d$d biomedclip --d $d; done
for s in 13 14 15 16 17; do sets seed202610$s biomedclip --proj-seed 202610$s; done
echo LOO_COMPLETE
