#!/bin/bash
# Steps 16-22: single-PSU diagnostic, rerun with collapsed strata, fixed-game bill bootstrap, conformal risk control,
# refitting experiment with fractional bootstrap weights, reference-bill bootstrap, capacity analysis.
# Usage (from this folder, after run_all.sh and run_final.sh):   bash run_review2.sh   (safe to re-run; checkpoints)
cd "$(dirname "$0")"
export PROJECT_DIR="$(pwd -P)"
LOG=run_review2_log.txt
for nb in nb26_singleton_check nb27_review2_rerun nb28_bill_bootstrap_fixed nb29_conformal_risk_control nb30_refit_pipeline_corrected nb31_reference_bill_bootstrap nb32_capacity_workload; do
  echo "===== $nb started $(date)" | tee -a $LOG
  jupyter nbconvert --to notebook --execute $nb.ipynb --output ${nb}_done.ipynb --ExecutePreprocessor.timeout=-1 >> $LOG 2>&1
  echo "===== $nb finished (exit $?) $(date)" | tee -a $LOG
done
