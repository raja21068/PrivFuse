#!/bin/bash
# V11 external validation orchestrator: waits for MD5-verified downloads, then runs the frozen pipeline.
# Every step logs to results/v11/status.log; a failing step stops the pipeline (no silent fixes).
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd $ROOT/02_Code
O=$ROOT/04_Outputs/results/v11
mkdir -p $O
S=$O/status.log
log() { echo "$(date '+%F %T') $*" | tee -a $S; }

log "waiting for download"
until grep -q -E "ALL_DOWNLOADED|CHECKSUM_FAILURE" $ROOT/02_Code/data/tcga-stad/pdownload.log 2>/dev/null; do sleep 60; done
if grep -q CHECKSUM_FAILURE $ROOT/02_Code/data/tcga-stad/pdownload.log; then log "STOP: checksum failure"; exit 1; fi
log "download verified"

# hashes must match the frozen ones
cd "$ROOT/03_Evidence/protocol/frozen_v11"
if ! sha256sum -c --quiet <(grep -v '^#' ../V11_FROZEN_HASHES.txt) >> $S 2>&1; then log "STOP: frozen code changed"; exit 1; fi
cd $ROOT/02_Code
log "frozen hashes OK"

F=$ROOT/02_Code/features/tcga_stad_biomedclip.npz
if [ ! -f $F ]; then
  python scripts/v11_extract_stad.py --data ../02_Code/data/tcga-stad --out $F > $O/log_extract.txt 2>&1 || { log "STOP: extraction failed"; exit 1; }
fi
log "features extracted: $(tail -1 $O/log_extract.txt | cut -c1-300)"

export TRUSTFED_K=2
run() { local name=$1; shift; if [ -f $O/$name.csv ]; then log "skip $name (exists)"; return 0; fi
  log "start $name"; "$@" > $O/log_$name.txt 2>&1 || { log "STOP: $name failed"; exit 1; }; log "done $name"; }
run v6  python scripts/v6_run_experiments.py --features $F --out $O/v6.csv --eps 1 --budgets 16 64
run v7  python scripts/v7_run.py --features $F --out $O/v7.csv --eps 1 --budgets 16 64 --frozen ../04_Outputs/results/v7/frozen_design.json --pos-class 1
run eb  python scripts/kbs_eb_baseline.py $F $O/eb.csv
run patient python scripts/v11_patient_level.py $F $O/patient.csv
run ext python scripts/v6_extended.py --features $F --out $O/ext.csv --eps 1 --budgets 16 64 --fed
run nc  python scripts/kbs_nc_budget.py $F $O/nc.csv
log "start analysis"
python scripts/v11_analysis.py $F > $O/log_analysis.txt 2>&1 || { log "STOP: analysis failed"; exit 1; }
log "V11_COMPLETE"
