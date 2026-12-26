# The Cost of Fair Depression Screening — code

Code for the paper **"The Cost of Fair Depression Screening: Survey-Weighted Sensitivity Floors and Shapley
Attribution of the Extra False Alarms"** (Sayem Sarwar, Xiaoli Huan, Majharul Islam Shanto and Bernard Chen, Troy University; manuscript in preparation).

The paper asks two questions:

1. **Who pays?** If a screening rule must find at least 70% of depressed adults in *every* group, it flags more
   people who are not depressed. We split these extra false alarms among the group floors with the Shapley value,
   and among families of intersectional floors (age×sex, race×sex) with the Owen value.
2. **Do the floors hold?** Each group's threshold comes from a one-sided Clopper–Pearson bound at the group's
   survey (Kish) effective size. We measure how often the floors really hold in a design-based simulation where
   the population truth is known.

Data: three US national health surveys (NSDUH 2021–2025, NHIS 2019/2022/2025, BRFSS 2024–2025), with their survey
weights, strata and PSUs.

---

## 1. What is in this repository

| File | What it is |
|---|---|
| `safsbench.py` | Shared module: data loaders (outcomes, predictors, groups, splits), all models including SAFS, metrics, survey bootstrap, linearised variance, Holm correction. Every notebook imports it. |
| `nb6_*.ipynb` … `nb32_*.ipynb` | The analysis notebooks, in run order (Section 4). `nb6b_fairgbm_colab` is an optional FairGBM baseline for Google Colab (not used in the paper). |
| `run_all.sh` | Step 1: trains all models on the three surveys and evaluates them. |
| `run_final.sh` | Step 2: extra baselines, BRFSS without access items, extra random splits, held-out floor checks. |
| `run_review2.sh` | Steps 16–22: single-PSU diagnostic, rerun with collapsed strata, bill bootstrap, conformal risk control, refitting experiment, reference-bill bootstrap, capacity analysis. |
| `requirements.txt`, `versions.txt` | Python packages and the exact versions used. |
| `results/` | The small result tables (CSV, JSON) written by the notebooks, in folders named as the notebooks name them (`results/outputs_nb31/` holds the output of `nb31`, and so on). |
| `figures/` | The six figures of the paper and supplement (PNG). |
| `make_figures.py` | Draws every figure in `figures/` from the tables in `results/`. |

The survey data files are **not** included (see Section 2). The notebooks write their results to `outputs_nbXX/` folders;
the small result tables from these folders are included in `results/`, while large files (saved predictions, checkpoints)
are not.

---

## 2. Data (public-use files; download them yourself)

| Survey | Files used | Released by |
|---|---|---|
| NSDUH | `NSDUH-2021_2024-DS0001-bndl-data-tsv_v1.zip`, `NSDUH-2025-DS0001-bndl-data-tsv_v1.zip` | SAMHSA |
| NHIS | `adult19csv.zip`, `adult22csv.zip`, `adult25csv.zip` | NCHS / CDC |
| BRFSS | `LLCP2024XPT.zip`, `LLCP2025XPT.zip` | CDC |

Put the files in these folders, next to this repository folder:

```
Research/
├── fair-screening-shapley/      <- this repository
├── nsduh_project/data/
├── nhis_project/data/
└── brfss_project/data/
```

or set `DATA_DIR` when you run `nb6_benchmark`. All files are de-identified public-use files; please follow each
agency's terms of use. Outcomes: NSDUH past-year major depressive episode; NHIS PHQ-8 ≥ 10; BRFSS "ever told you
had a depressive disorder". Variable names and cleaning rules are in the supplement (S1–S4) and in `safsbench.py`.

---

## 3. Environment

Python 3 with numpy, pandas, scipy, scikit-learn, xgboost, lightgbm, joblib, jupyter/nbconvert
(`pip install -r requirements.txt`). `fairlearn` is only needed for two label-output baselines in `nb6`.
The versions used for the paper are in `versions.txt` (macOS, Python 3.12).

Every notebook is run from this folder with:

```bash
PROJECT_DIR="$(pwd -P)" jupyter nbconvert --to notebook --execute NB.ipynb --output NB_done.ipynb --ExecutePreprocessor.timeout=-1
```

- `FAST=1` runs a small smoke test (writes to separate `*_fast` folders where available).
- `DATASETS=nsduh,nhis` restricts a notebook to some surveys.
- Most notebooks save checkpoints, so a stopped run continues where it stopped.
- Long runs on a laptop: `nb27` took about 26 hours and `nb29` about 5 hours (mostly BRFSS); most others take
  minutes to a few hours.

---

## 4. Run order and where each result appears

Steps 1–2 must run first: they train the models and save the predictions (5 seeds × 2 experiments) that every
later notebook reads. All later notebooks keep the model scores fixed, except `nb23` (reweighting rounds) and `nb30` (coverage with the model refitted in every replicate), which refit SAFS.

| Step | Notebook | What it does → where it appears in the paper / supplement |
|---|---|---|
| 1 | `nb6_benchmark` (×3 surveys, via `run_all.sh`) | Trains SAFS and all comparison models; saves predictions. Models and SAFS specification: S5. |
| 1 | `nb7_evaluate` | First evaluation of all models (early version of the model comparison). |
| 2 | `run_final.sh` → `nb12_add_models`, `nb6` (BRFSS without access items; extra random splits), `nb7b_group_thresholds`, `nb10_guaranteed_screening`, `nb11_deployment_aware` | Extra baselines (MLP, linear SVM, voting); held-out checks of rules V0–V3 (checks F1, F2; Table 3, held-out column); deployment-aware tightening DAT (checks T1–T3). |
| 3 | `nb8_review_analyses`, `nb9_shrinkage` | Uncertainty-aware and shrinkage thresholds (extensions that failed; Table S24). |
| 4 | `nb13_cost_curve` | Cost curves for τ = 0.50–0.85 and matched sensitivity (Figure S2). |
| 5 | `nb14_guarantee_aware`, `nb15_price_explanation_expert` | Guarantee-aware stacking and a specialist model (checks G1–G3, E1–E2; failed extensions, Table S24); "who is missed" (S15). |
| 6 | `nb16_shapley_price` | The Shapley bill (Section 5.4, Figure 1; checks C1, C2, H1, H2) and the standalone-cost split into base rate / ranking / remainder (S13, Figure S1). |
| 7 | `nb17_reviewer_checks` | First coverage simulation, DAT order and convergence (S7), Shapley convergence (S12). |
| 8 | `nb18_owen_bootstrap` | Owen bill with intersectional floors (Section 5.5, Figure 2, S14; checks I1, I2). |
| 9 | `nb19_robustness` | Six ways to organise the groups (S14, check R1); synthetic check of the base-rate / ranking split (S13, check R2). |
| 10 | `nb20_uncertifiable` | First version of the uncertifiable-group analysis (now in nb27). |
| 11 | `nb21_paired_mc` | First version of the paired cost split (now in nb27). |
| 12 | `nb22_review_fixed_scores` | Data description (S1–S4); screening metrics (Table 2, Tables S20–S22); SAFS ablations (Table S8); monotone reference bill and five DAT orders (Tables S18–S19, checks M1, M2). |
| 13 | `nb23_review_refit` | Reweighting rounds (Table S9). Its Part P (model refitted in every replicate) is superseded by `nb30`. |
| 14 | `nb24_access_items` | BRFSS with vs without access-to-care predictors (Table S2). |
| 15 | `nb25_nsduh_one_psu` | First version of the NSDUH one-PSU-per-stratum design (now in nb27). |
| 16 | `nb26_singleton_check` | Read-only diagnostic: share of single-PSU strata in every split; naive vs Rao–Wu vs linearised standard errors; Korn–Graubard size with and without merged strata (S4). |
| 17 | `nb27_review2_rerun` | **Rerun of everything that uses a design-based variance or the simulation**, with single-PSU strata merged: all coverage results (Table 3, Table 4, Tables S12–S13, S11, Table S16; checks P1, P2, R3, K1–K3); Korn–Graubard code check with unequal weights (S9); DAT-split with the skip rule (S7); matched coverage (Table S14); exact reference bill (S12, Table S19); own-floor counts (Table S6); paired model comparisons (Table S23; checks F3, T2, T3). |
| 18 | `nb28_bill_bootstrap_fixed` | Bootstrap of the bill with a fixed game (same floors and effective sizes in every replicate): intervals, check B1, Monte Carlo vs sampling error (Section 5.4, S12, Table S17). |
| 19 | `nb29_conformal_risk_control` | Group-wise conformal risk control (unweighted, as published) and a weighted analogue, on the same draws as Table 3 and on the held-out sets (Table 3, Table 1, S9). |
| 20 | `nb30_refit_pipeline_corrected` | Coverage with the model refitted in every replicate (Table S15, check PIPE), using the merged-strata Rao–Wu bootstrap with its fractional multipliers kept as training weights. |
| 21 | `nb31_reference_bill_bootstrap` | Survey-bootstrap intervals for the exact reference bill, on the same 400 replicates as `nb28`. In each replicate the overall and V3 thresholds are refitted and the exact allocation is recomputed; the result is compared with the DAT bill (Section 5.4, S16, Table S25, Figure S3; checks B2–B4, printed as R1–R3 in the notebook). |
| 22 | `nb32_capacity_workload` | Workload and sensitivity for τ = 0.50–0.90, and the three rules (overall floor only, V3, DAT) under a fixed outreach capacity of 20%, 30% or 40%, with τ chosen on validation data only (Section 5.1, S16, Table S26, Figure S4; checks W1–W3, printed as C1–C3 in the notebook). |

**Which results are current.** Every result in the paper that uses a survey bootstrap, a design-based variance or
the coverage simulation comes from `nb27`–`nb31`. The earlier notebooks `nb17`, `nb19` (coverage part), `nb20`,
`nb21`, `nb22` (simulation part), `nb23` (Part P) and `nb25` computed the same kinds of results with the original bootstrap and are
kept so that every step is visible.

The pre-specified success criteria of each analysis are written in the first cell of its notebook. All checks and
their outcomes are listed in Table S10 of the supplement.

**Saved results and figures.** The results behind the paper's tables and figures can be checked against the tables in
`results/` without running the notebooks: the table above names the notebook behind each result, and
`results/outputs_nbXX/` holds that notebook's output (the `outputs_nb27_fast` smoke-test output is not included). A few
numbers quoted only in the text are printed by the notebooks rather than saved as tables. The figures are drawn from these
tables by `make_figures.py` (`python make_figures.py`; needs only pandas, numpy and matplotlib; the PNG files were drawn
with matplotlib 3.11):

| Figure | File in `figures/` | Drawn from |
|---|---|---|
| Figure 1 | `fig1_shapley_bill.png` | `results/outputs_nb16/shapley_bill.csv` |
| Figure 2 | `fig2_owen_bill.png` | `results/outputs_nb18/team_bill.csv` |
| Figure S1 | `figS1_standalone_cost_split.png` | `results/outputs_nb16/why_decomposition.csv` |
| Figure S2 | `figS2_cost_vs_worst_group.png` | `results/outputs_nb13/cost_curve.csv` |
| Figure S3 | `figS3_reference_vs_dat.png` | `results/outputs_nb31/R_reference_vs_dat.csv` (also drawn by `nb31`) |
| Figure S4 | `figS4_sensitivity_vs_invitation.png` | `results/outputs_nb32/S_partA_targets.csv` (also drawn by `nb32`) |

---

## 5. Survey design: single-PSU strata

The data are split at random over PSUs (not stratified). NSDUH has two PSUs per stratum, so after a split most
strata keep only one PSU in a given part (87–93% of the strata in the NSDUH validation sets; `nb26`). A single-PSU
stratum adds no variance to a within-stratum bootstrap or a linearised variance, so the standard errors would be
too small.

`safsbench.py` therefore provides:

- `collapse_strata(stratum, cluster)`: merges each single-PSU stratum with the next stratum (collapsed strata);
- `lin_var_ratio(num_w, den_w, stratum, cluster)`: Taylor-linearised PSU-within-stratum variance of a weighted
  ratio, computed over the whole sample with zeros for non-members (domain estimation);
- `ClusterBootstrap(D, idx, seed)`: Rao–Wu rescaling bootstrap on collapsed strata (the default). In each stratum,
  n_h − 1 PSUs are drawn with replacement and weighted by n_h / (n_h − 1).

`ClusterBootstrap(..., method='naive')`, or the environment variable `SAFS_BOOT=naive`, gives the original version
(n_h PSUs drawn within the original strata). It is kept only so that the saved outputs of `nb7`–`nb23` can be
reproduced exactly; it should not be used for new analyses.

Rao–Wu multipliers are fractional (for example n_h/(n_h − 1) = 1.5 in a stratum with three PSUs), so they must not be
rounded. To refit a model on a bootstrap replicate, pass them as training weights: `SAFS(seed).fit(D, idx, wmult=m)`,
where `idx` are the rows with a positive multiplier and `m` their multipliers (`nb30`).

---

## 6. Key definitions used in the code

- **τ = 0.70**: the sensitivity floor; **δ = 0.05**: the error level of the one-sided bound.
- **V0–V3**: threshold rules. V0 equal point estimates; V1 empirical floor (no bound); V2 bound at the raw count;
  V3 bound at the Kish effective size (the paper's rule); V3s uses δ/K for all groups at once.
- **CRC**: group-wise conformal risk control (unweighted, as published); **CRC-w**: an exploratory weighted analogue.
- **DAT**: deployment-aware tightening under union deployment (a person is flagged at the lowest threshold of
  their groups). DAT-full: V3 tightened by DAT; DAT-simul: V3s tightened by DAT; DAT-split: split start on half A,
  adaptive correction on half B.
- **Own floor**: a group gets its own floor only if it has at least 10 depressed validation members.
- **Shapley bill**: v(S) = false alarms per 10,000 adults on a test set when the floors in S (plus one overall floor)
  are fitted on validation data. Estimated with antithetic permutations; the monotone reference game (fixed V3
  thresholds) is also computed exactly, with survey-bootstrap intervals in `nb31`.
- **Capacity**: the largest share of adults a program can invite. For each rule, τ is the highest value on a grid
  from 0.50 to 0.90 whose invitation rate on validation data stays within the capacity (`nb32`).

---

## 7. Citation

If you use this code, please cite the paper (citation will be added after publication).

## 8. License

MIT License (see `LICENSE`).
