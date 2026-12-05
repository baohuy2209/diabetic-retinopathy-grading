# 08 · Evaluation Metrics, Statistical Procedures, and Aggregation Integrity

**Status**: `IMPLEMENTED` / `TESTED`  
**Primary Evidence**: [`experiments/mlwa/evaluator.py`](../../../experiments/mlwa/evaluator.py), [`experiments/mlwa/decoders.py`](../../../experiments/mlwa/decoders.py), [`experiments/mlwa/probes.py`](../../../experiments/mlwa/probes.py), [`evaluation/metrics.py`](../../../evaluation/metrics.py), [`evaluation/paired_bootstrap.py`](../../../evaluation/paired_bootstrap.py), [`evaluation/camera_ready.py`](../../../evaluation/camera_ready.py)

---

## 1. Decision & Posterior Evaluation Metrics (`experiments/mlwa/evaluator.py`)

### 1.1 Discrete Decision Metrics (`compute_decision_metrics`, lines 16–67)
Given $y_i \in \{0..4\}$ and $\hat{y}_i \in \{0..4\}$ ($N$ images), constructing $5 \times 5$ confusion matrix $C_{r,c}$:
- **Accuracy**: $\frac{1}{N}\sum_i \mathbb{I}[y_i = \hat{y}_i]$.
- **Within-1 Accuracy (`within1`)**: $\frac{1}{N}\sum_i \mathbb{I}[|y_i - \hat{y}_i| \le 1]$.
- **Mean Absolute Error (`mae`)**: $\frac{1}{N}\sum_i |y_i - \hat{y}_i|$.
- **Per-Grade Recall (`recall_g0..4`) & Precision (`precision_g0..4`)**: $C_{k,k} / \sum_c C_{k,c}$ (`NaN` if `support_gk == 0`), $C_{k,k} / \sum_r C_{r,k}$ (`NaN` if `pred_k == 0`), tracked with boolean `*_defined` flags.
- **Macro Recall (`macro_recall`)**: $\frac{1}{5}\sum_{k=0}^4 \mathrm{recall}_{g_k}$, defined (`macro_recall_defined=True`) **only when all 5 grades have positive support** (else `NaN`). *(Contrast: legacy `evaluation/metrics.py:84` returned `0.0` on missing class support.)*
- **Quadratic Weighted Kappa (`qwk`)**: `sklearn.metrics.cohen_kappa_score(y, p, labels=[0,1,2,3,4], weights="quadratic")`.
- **Grade 3 Destination Accounting**: `g3_to_2_count` (still referable), `g3_to_01_count` (missed RDR), `g3_to_4_count`, and `predicted_true_g3_ratio`.

### 1.2 Posterior & Screening Metrics (`compute_posterior_metrics`, lines 70–143)
- **Mean NLL (`nll_mean`)**: $-\frac{1}{N}\sum_{i=1}^N \log\max(p_{i, y_i}, 10^{-12})$.
- **Ranked Probability Score**: Over 4 cumulative thresholds ($k = 0..3$), $F_{i,k} = \sum_{j=0}^k p_{i,j}$ and $T_{i,k} = \mathbb{I}[y_i \le k]$:
  $$\mathrm{rps\_mean\_4} = \frac{1}{4N}\sum_{i=1}^N \sum_{k=0}^3 (F_{i,k} - T_{i,k})^2, \qquad \mathrm{rps\_sum\_4} = 4 \cdot \mathrm{rps\_mean\_4}$$
- **15-Bin ECE (`ece_15`)**: Bins top confidence $\max_k p_{i,k}$ into 15 equal-width bins on $[0, 1]$ vs. top-1 accuracy $\mathbb{I}[\arg\max_k p_{i,k} = y_i]$, weighted by bin fraction.
- **Referable DR (`y >= 2`) AUROC & Calibrated Screening**: Risk score $r_i = p_{i,2} + p_{i,3} + p_{i,4}$. `calibrate_rdr_threshold` selects the threshold achieving `specificity >= 0.95` on `source_val` ROC (`max tpr`, tie-break `-fpr`, `threshold`) and evaluates frozen sensitivity/specificity on `target`.

---

## 2. Decision Layer (`E0` / CIBD) & Tie Conventions (`decoders.py`)

- **Deterministic Lower-Grade Tie Rule (`TIE_TOL = 1e-12`)**: `decode_cibd` chooses $\arg\min_k$ within `min_risk + 1e-12`, ensuring canonical Bayes decisions:
  - `argmax`: $(\alpha=0, \tau=0, q=1)$
  - `posterior_median`: $(\alpha=1, \tau=0, q=1)$
  - `rounded_expectation_bayes`: $(\alpha=1, \tau=0, q=2)$ — exact Bayes minimum squared-error risk (breaks half-integer ties downward; kept distinct from `native_legacy_round` PyTorch `rint` round-to-even).
- **Versioned `source_val` Selectors (`select_cibd`)**:
  - `legacy_within1_1pp_v1`: `within1 >= base - 0.01` (`qwk_guardrail_met` logged only).
  - `journal_dual_guardrail_v1`: requires BOTH `within1 >= base - 0.01` AND `qwk >= base - 0.01`.
  - `journal_within1_05pp_v1`: stricter `within1 >= base - 0.005`.
- **Target Pareto Grids**: Marked `EXPLORATORY` and prohibited from operating-point selection.

---

## 3. Hierarchical Aggregation, Contrasts & Uncertainty

### 3.1 Cohort × Seed Aggregation (`aggregate_cohort_seed_metrics`, `evaluator.py#L146-L207`)
1. **Per-Cohort Summary**: Within each `(config_id, decoder, fold_id, cohort)`, computes `mean` and sample SD (`ddof=1`) across `seed_train in {0, 1, 2}`.
2. **Primary Equal-Cohort Summary (`equal_cohort_mean_of_seed_means`)**: First averages across all `6` cohorts **within each `seed_train`** (yielding `NaN` if any of the 6 cohorts is missing/non-finite), then computes `mean` and sample SD (`ddof=1`) across the **3 seed-level equal-cohort means**. This avoids treating `18` `(cohort × seed)` cells as independent replicates and avoids averaging per-cohort SDs.
3. **Factorial Contrasts (`compute_factorial_contrasts`, lines 210–283)**: Computes `head_main`, `loss_main`, `interaction`, and 4 simple effects **within each `(fold_id, cohort, seed_train)` before any rounding**, reporting both raw fraction and percentage points (`× 100`).

### 3.2 Bootstrap & Non-Parametric Tests (`evaluator.py#L286-L373`, `decoders.py#L224-L267`)
- **Paired Bootstrap (`paired_bootstrap_ci`, `reps=2000, seed=42`)**:
  - `unit="patient_cluster"`: **Refuses estimation (`status="NOT_ESTIMABLE"`)** unless `patient_identity_status == "verified"` for every image!
  - `unit="grouping_key"`: Resamples `patient_key` clusters when keys are `legacy_unverified`.
  - `unit="image"`: Conditional image-level resampling (also used in `evaluation/paired_bootstrap.py` for camera-ready archival checks).
  - Rejects any CI with `< 95%` finite bootstrap replicates (`INSUFFICIENT_VALID_REPS`).
- **Selector Stability (`bootstrap_cibd_selector_stability`, `reps=1000, seed=42`)**: Resamples `source_val` grouping keys while holding `source_train` prior fixed.
- **Wilcoxon Signed-Rank (`n = 6` domains)**: Supporting non-parametric check across the 6 domain means (`min two-sided p = 0.03125`); never treats `18` `(cohort × seed)` observations as `n = 18` independent domains.

### 3.3 Identified Pseudoreplication, Leakage, and Aggregation Risks
1. **Unverified Patient Keys (`35,474` inventory / `34,787` target)**: Heuristic IDs (`legacy_unverified`) could miss multi-visit/cross-file patient duplicates inside a cohort; mitigated by keeping `patient_cluster` CIs `NOT_ESTIMABLE` and labeling `grouping_key` CIs explicitly.
2. **Pseudoreplication Guard**: `NB11`/`evaluator.py` prevents treating `6 × 3 = 18` cells as independent in Wilcoxon or averaging SDs across cohorts; however, `NB15` (`reporting.py`) currently reads legacy `E0`/`E1` CSVs and scans `COMPLETE.json` — multi-seed statistical tables reside in `NB11`.
3. **Zero Target Leakage**: `select_cibd`, `calibrate_rdr_threshold`, `run_source_selected_probe` (`StandardScaler` on `source_train`, `C` on `source_val`), and `train_single_unit` strictly block `target` rows during fitting/selection.
