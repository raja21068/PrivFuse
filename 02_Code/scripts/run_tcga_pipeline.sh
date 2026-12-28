#!/bin/bash
# TCGA-CRC-DX pipeline (v7 plan item E): wait for download, extract features, single frozen-v7 test run, analysis.
cd "$(dirname "$0")/.."
until grep -q ALLDONE ../02_Code/data/tcga-crc-dx/download.log; do sleep 30; done
HF_HUB_OFFLINE=1 python scripts/v7_extract_tcga.py --out ../02_Code/features/tcga_biomedclip.npz > ../04_Outputs/results/v7/test/log_tcga_extract.txt 2>&1 || exit 1
export TRUSTFED_K=2 OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12
python scripts/v7_run.py --frozen ../04_Outputs/results/v7/frozen_design.json --pos-class 1 --save-preds \
  --features ../02_Code/features/tcga_biomedclip.npz --out ../04_Outputs/results/v7/test/tcga.csv > ../04_Outputs/results/v7/test/log_tcga.txt 2>&1 || exit 1
unset TRUSTFED_K
python scripts/v7_analyze_test.py > ../04_Outputs/results/v7/analysis/v7_test_log.txt 2>&1
echo PIPELINE_DONE >> ../04_Outputs/results/v7/test/log_tcga.txt
