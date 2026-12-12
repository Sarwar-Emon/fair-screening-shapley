#!/bin/bash
# Final round: extra baselines, BRFSS without access items, 5 test splits, then all key analyses again.
# Usage (from the safs_bench folder):   bash run_final.sh       (safe to re-run; finished parts are skipped)
cd "$(dirname "$0")"
R="$(cd .. && pwd -P)"
export PROJECT_DIR="$(pwd -P)"
LOG=run_final_log.txt
SKIP_HEAVY="Stacking (w),XGB tuned (w),ExpGrad,ThresholdOptimizer,SAFS - survey weights,SAFS - cross-fitting,SAFS - fairness reweighting,SAFS - views,SAFS - age term,SAFS fair=age only"

nb () {   # $1 = notebook, $2 = output name
  echo "===== $2 started $(date)" | tee -a $LOG
  jupyter nbconvert --to notebook --execute "$1" --output "$2" --ExecutePreprocessor.timeout=-1 >> $LOG 2>&1
  echo "===== $2 finished (exit $?) $(date)" | tee -a $LOG
}

# 1. add MLP, linear SVM, voting to the existing runs
nb nb12_add_models.ipynb nb12_done.ipynb

# 2. BRFSS without access-to-care items (sensitivity analysis)
DATASET=brfss_noaccess DATA_DIR="$R/brfss_project/data" MAX_TRAIN=150000 SKIP_MODELS="$SKIP_HEAVY" \
  nb nb6_benchmark.ipynb nb6_brfss_noaccess_done.ipynb

# 3. experiment A with 5 different random test splits (1 seed each)
for ds in nhis nsduh brfss; do
  case $ds in nhis) dd="$R/nhis_project/data";; nsduh) dd="$R/nsduh_project/data";; brfss) dd="$R/brfss_project/data";; esac
  DATASET=$ds DATA_DIR="$dd" EXP_MODE=splits OUT_SUFFIX=_splits N_SEEDS=1 MAX_TRAIN=150000 SKIP_MODELS="$SKIP_HEAVY" \
    nb nb6_benchmark.ipynb nb6_${ds}_splits_done.ipynb
done

# 4. main comparison table with the new models, then the guarantee analyses on everything
OUT_NAME=outputs_nb7b_final nb nb7b_group_thresholds.ipynb nb7b_final_done.ipynb
nb nb10_guaranteed_screening.ipynb nb10_final_done.ipynb
nb nb11_deployment_aware.ipynb nb11_final_done.ipynb
echo "===== ALL DONE $(date)" | tee -a $LOG
