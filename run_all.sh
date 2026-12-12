#!/bin/bash
# Runs the full benchmark on all three surveys, then the evaluation.
# Usage (from the safs_bench folder):   bash run_all.sh
# Safe to re-run: finished (seed, experiment) runs are skipped.
cd "$(dirname "$0")"
R="$(cd .. && pwd -P)"          # the Research folder
export PROJECT_DIR="$(pwd -P)" N_SEEDS=${N_SEEDS:-5}

run () {   # $1 = dataset, $2 = data folder
  echo "===== $1 started $(date)" | tee -a run_all_log.txt
  DATASET=$1 DATA_DIR="$2" jupyter nbconvert --to notebook --execute nb6_benchmark.ipynb \
      --output nb6_$1_done.ipynb --ExecutePreprocessor.timeout=-1 >> run_all_log.txt 2>&1
  echo "===== $1 finished (exit $?) $(date)" | tee -a run_all_log.txt
}

run nhis  "$R/nhis_project/data"
MAX_TRAIN=150000 run brfss "$R/brfss_project/data"
run nsduh "$R/nsduh_project/data"

echo "===== evaluation started $(date)" | tee -a run_all_log.txt
jupyter nbconvert --to notebook --execute nb7_evaluate.ipynb --output nb7_done.ipynb \
    --ExecutePreprocessor.timeout=-1 >> run_all_log.txt 2>&1
echo "===== ALL DONE (exit $?) $(date)" | tee -a run_all_log.txt
