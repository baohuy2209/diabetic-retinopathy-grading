# MLWA Journal Extension — Experimental Coverage Audit Report

**Audit Date**: `2026-12-05`  
**Repository**: `D:\Github\diabetic-retinopathy-grading`  
**Policy Reference**: `G-12.10.26.pdf` (§4.3, §6, §7, §9, Appendix B) & [analysis_plan.md](file:///d:/Github/diabetic-retinopathy-grading/docs/mlwa/analysis_plan.md) (`status: DRAFT`, `analysis_plan.lock.json` absent)

---

## 1. Executive Summary & Readiness Verdict

- **Completed Historical Thesis Artifacts (`00`–`05`, `result/`)**: Read-only and fully accounted for, with exact reconciliations across P0 replay (`INFERENCE_COMPLETE`, `G0_STATUS=DIAGNOSTIC`), single-seed E0 (`REQUESTED_SCOPE_ANALYSIS_COMPLETE`), single-seed E1 (`REQUESTED_SCOPE_ANALYSIS_COMPLETE`), Section 4.3 supplementary checks `A`–`G`, and the paired Within-1 transition decomposition (`54,883` target images).
- **Pre-GPU Journal Readiness Verdict**: **`READY_FOR_GPU_BENCHMARKING_PENDING_SUPERVISOR_SIGN_OFF`**. All standalone notebooks `06`–`15` implement offline smoke verification, preflight audits, `list_jobs`, draft-plan `resource_benchmark` profiling, and frozen-plan `production` guards. Actual GPU compute hours and USD budget estimates remain **`PENDING_GPU_BENCHMARK`** until real CUDA hardware runs complete.
- **Hard Protocol Blockers Before Production GPU Allocation**:
  1. [analysis_plan.md](file:///d:/Github/diabetic-retinopathy-grading/docs/mlwa/analysis_plan.md) is currently `DRAFT` (`analysis_plan.lock.json` must be frozen via `python -m experiments.mlwa.plan freeze ...` before any `production` run).
  2. Supervisor decision required on E4 Softmax vs. Appendix B V3 ambiguity (see [e4_ambiguity_and_approval_checklist.md](file:///d:/Github/diabetic-retinopathy-grading/docs/mlwa/e4_ambiguity_and_approval_checklist.md)).
  3. Stelter et al. (NLDL 2026) `exp_MSE` is quarantined as **`BLOCKED_BY_REFERENCE`** pending primary equation/code verification.
  4. Pooled 5-head historical completion (`NB10`) remains **`PENDING_ASSETS`** because local checkpoints are `epoch=1` smoke files.

---

## 2. Completed Thesis & Section 4.3 Diagnostic Coverage

### 2.1 Completed Run Status (`result/`, Strictly Read-Only)
| Directory | Execution Status | G0 / Gate Status | Anchored Baseline / Notes |
| --- | --- | --- | --- |
| [result/p0_fp32_main_lodo_v1](file:///d:/Github/diabetic-retinopathy-grading/result/p0_fp32_main_lodo_v1) | `INFERENCE_COMPLETE` | `G0_STATUS = DIAGNOSTIC` (`reference_sha256`: `92c0c7ac...`) | `36/36` shards complete; `118 PASS / 74 DISCREPANCY` of `192` metric checks (`g0_comparison.csv`); per-image agreement `NOT_ESTIMABLE` (archived NPZs lack image IDs). |
| [result/p0_fp32_main_lodo_v1_e0_resume_v2](file:///d:/Github/diabetic-retinopathy-grading/result/p0_fp32_main_lodo_v1_e0_resume_v2) | `REQUESTED_SCOPE_ANALYSIS_COMPLETE` | `p0_g0 = DIAGNOSTIC` | Anchored to `pred_native` replay (`plan_sha256`: `0fd996e6...`, `code_sha256`: `e71d402a...`); single seed (`seed=42`). |
| [result/p0_fp32_main_lodo_v1_e1_resume_v2](file:///d:/Github/diabetic-retinopathy-grading/result/p0_fp32_main_lodo_v1_e1_resume_v2) | `REQUESTED_SCOPE_ANALYSIS_COMPLETE` | `p0_g0 = DIAGNOSTIC` | Anchored to `pred_native` replay (`code_sha256`: `3405a3c9...`); `s_v3 = 54.09% > z_v3 = 51.09%`, keeping E3 `H3` gate closed. |
| [result/thesis_supplementary_v1](file:///d:/Github/diabetic-retinopathy-grading/result/thesis_supplementary_v1) | Analyses `A,B,D,E,F,G = COMPLETE`; `C = PARTIAL` | Diagnostic Post-Hoc | Covers all Section 4.3 verification checks cleanly (`analysis_status.csv`). |
| [result/thesis_within1_decomposition_v1](file:///d:/Github/diabetic-retinopathy-grading/result/thesis_within1_decomposition_v1) | `COMPLETE` | Post-Hoc CPU | Exact `image_key` join over `54,883` target images; max reconciliation error `8.22e-15 pp` (`equal_cohort_summary.csv`). |
| [result/thesis_figures_v2](file:///d:/Github/diabetic-retinopathy-grading/result/thesis_figures_v2) | `COMPLETE` | Visual & Data Verified | Reconciled Overleaf figures (`tradeoff.pdf`, `latent-regions.pdf`, `decoding.pdf`, `decoding-05pp.pdf`, `operating-points.pdf`, etc.). |

### 2.2 Verification of `G-12.10.26.pdf` Section 4.3 Checks
1. **Image-Count / Support Reproducibility & `source_val` G3 Drop (Analysis C)**:
   - Verified 100% cohort support across all `24` variant-fold-split cells (`source_val` `n = 41,907`; `target` `n = 54,883`; `Messidor-2` target `1,057` vs `1,744` inventory).
   - `source_val` G3 correct count discrepancy between archived DMIP reference and FP32 P0 replay:
     - **`V2`**: archived `915` vs replay `910` (`-5`, equal-cohort `62.32% -> 61.89%`); held-out `target` `650 -> 648` (`-2`, `43.84% -> 43.63%`).
     - **`V3`**: archived `475` vs replay `461` (`-14`, equal-cohort `31.73% -> 30.88%`); held-out `target` `420 -> 422` (`+2`, `31.86% -> 32.22%`).
   - Sample-wise agreement (`n_same_prediction`, `n_changed_prediction`, `wrong->right`) remains explicitly **`NOT_ESTIMABLE`** because archived `.npz` arrays lack `image_id` keys and row-order pairing is prohibited.
2. **Six-Fold V3 Latent & Cutpoint Alignment (Analysis D)**:
   - Float64 cloglog latent grids verified across all `6/6` V3 folds (`analysis_d_v3_latent_regions_summary.csv`):
     - `max p3` bounded in `[0.2428, 0.4816]` (mean `0.3168`, identical range on real target images `[0.2428, 0.4816]`).
     - Upward boundary shift at both endpoints occurred in **`6/6` folds** (`n_folds_touching_grid_edge = 0`).
     - `overlap / cutpoint_length` ranged from `22.17%` to `63.02%` (mean `37.64%`; IDRiD = `46.79%`).
3. **Paired Within-1, Grouping-Key Bootstrap & Figure-Table Reconciliation (Analyses B, E, F, G, NB05)**:
   - `V3 CIBD (1.0 pp)` vs `native V3`: `ΔG3 recall = +8.85 pp` (`95%` grouping-key CI `[+6.16, +11.64]`), `ΔWithin-1 = -1.16 pp` (`[-1.39, -0.90]`), pooled net `-984` Within-1 images (`+113` net from `2→3` transitions, `-1,097` net from non-`2→3` transitions).
   - `s3` probe vs `native V3`: `ΔG3 recall = +21.88 pp` (`[+18.74, +24.94]`), `ΔWithin-1 = -0.88 pp` (`[-1.22, -0.53]`).
   - `V3 CIBD (0.5 pp post hoc)` vs `native V3`: `ΔG3 recall = +6.56 pp` (`[+4.26, +9.06]`), `ΔWithin-1 = -0.71 pp` (`[-0.91, -0.49]`, `4/6` cohorts meeting `H_D` margins).
   - Primary patient-cluster CIs stay explicitly **`NOT_ESTIMABLE`** on `35,474` inventory (`34,787` target) `legacy_unverified` grouping keys.

---

## 3. Journal Campaign Implementation Status & Pre-GPU Gaps (`06`–`15`)

| Group / Component | Implementation State | Smoke State | Benchmark State | Remaining Pre-GPU / Protocol Gaps |
| --- | --- | --- | --- | --- |
| **NB06 Preflight & Unified Benchmarker** | Implemented (`5` modes + aliases) | CPU `smoke` Verified | Ready (`DRAFT` plan allowed) | Requires Colab/GPU hardware run against real `native_cropped.zip` & manifests. |
| **NB07 E2 Factorial (`72` Primary + `Fallback`)** | Implemented + Fallback Isolated | CPU `smoke` Verified | Ready | Needs frozen plan + GPU budget + choice of primary vs fallback (`Scenario D`). |
| **NB08 E2b Link Ablation (`18` runs)** | Implemented | CPU `smoke` Verified | Ready | Optional under Scenario A; included in Scenarios B/C. |
| **NB09 E4 Baselines (`36` Mandatory + Opt-In)** | Implemented + Opt-In Guarded | CPU `smoke` Verified | Ready (`exp_mse` blocked) | Pending supervisor decision on E4 Options A–D; `exp_mse` `BLOCKED_BY_REFERENCE`. |
| **NB10 Pooled 5-Head Completion** | Implemented | CPU `smoke` Verified | Ready | Blocked by **`PENDING_ASSETS`** (missing 25-epoch trained weights; local files are `epoch=1`). |
| **NB11 Journal E0 & E1** | Implemented | CPU `smoke` Verified | CPU Only | Awaits E2/E2b/E4 checkpoints & `z.npy` caches. |
| **NB12 E3 BRC (`H3` Gated)** | Implemented (`SKIPPED_GATE_NOT_MET`) | CPU `smoke` Verified | Conditional | Gate closed (`s_v3 > z_v3` on legacy); awaits journal multi-seed E1. |
| **NB13 E5 Prior Adaptation (Opt-In)** | Implemented (`ENABLE_E5=False`) | CPU `smoke` Verified | CPU Only | Opt-in; `TRANSDUCTIVE_ADAPTATION` outputs segregated from supervised E0/E2. |
| **NB14 E6 Generality (`G2` Gate)** | Implemented (`ENABLE_E6=False`) | CPU `smoke` Verified | Conditional | Remains `GATE_ONLY_AWAITING_SCIENTIFIC_SPEC`. |
| **NB15 Journal Reports** | Implemented | CPU `smoke` Verified | CPU Only | Emits `Scenario` summaries; separates confirmatory vs exploratory tables. |

---

## 4. Primary-Reference Verification of Optional Distance-Aware Baselines (§7.2, `T014`)

### 4.1 Galdran et al. (MICCAI 2020) — **VERIFIED & OPT-IN READY (`DISABLED BY DEFAULT`)**
- **Primary Reference**: Galdran et al., *"Cost-Sensitive Loss Functions for Ordinal Classification"*, MICCAI 2020 (`arXiv:2010.00291`), official repository `agaldran/cost_sensitive_loss_classification`.
- **Verified Formulation** ([objectives.py](file:///d:/Github/diabetic-retinopathy-grading/experiments/mlwa/objectives.py#L121-L196)):
  $$\mathcal{L}_{\mathrm{CSR}} = \mathcal{L}_{\mathrm{CE}}(\mathbf{f}(x), y) + \lambda \sum_{c=0}^{K-1} M_{y, c} \, p_c, \qquad M_{y, c} = |y - c|^p \quad (p \in \{1, 2\})$$
  with `galdran_normalize_cost: bool = False` (optional max-normalization $M / \max(M)$ when enabled) and strict `head_type="softmax"` enforcement in `ObjectiveSpec.validate()`.
- **Operational Posture**: Disabled by default (`BASELINES = ['cui_cb_ce', 'menon_logit_adj_ce']` in NB09); enabled only when explicitly opted in (`INCLUDE_OPTIONAL_BASELINES = True` or explicit `galdran_cost_sensitive_ce`), adding `18` runs (`6 folds × 3 seeds`) under isolated config ID `E4_galdran_csr_ce`.

### 4.2 Stelter et al. (NLDL 2026) `exp_MSE` — **`BLOCKED_BY_REFERENCE` (7 Missing Specification Details)**
- **Bibliographic Identity Verified**: Stelter et al., NLDL 2026 (*Proceedings of Machine Learning Research* Vol. 307, pp. 388–414); official repository `Trustworthy-AI-UU-NKI/Ordinal-DR-Grading` (`utils/losses.py`).
- **Why Quarantined (`NotImplementedError("BLOCKED_BY_REFERENCE ...")`)**: Neither the primary PMLR Vol. 307 full paper PDF/equation nor the raw `utils/losses.py` source code is present or verifiable in this offline workspace, and secondary literature table descriptions conflict. Inventing a loss function from the name `exp_MSE` is strictly prohibited.
- **Seven Missing Details Required Before Implementation Can Be Unlocked**:
  1. **Exact mathematical objective & target encoding**: Scalar continuous regression target vs. one-hot vs. cumulative ordinal target, and exact exponential/squared-error algebraic form.
  2. **Output head & domain space**: Expected model output representation (5-class logits, softmax probabilities, expected grade $\sum_k k p_k$, or raw scalar regression output).
  3. **Exponential base / temperature / scaling hyperparameter**: Whether $\exp(\cdot)$ uses Euler's $e$ or another base, and exact sign/multiplier/temperature constants inside the exponent.
  4. **Class-index scaling**: Raw integer grades $\{0,1,2,3,4\}$ vs. normalized $[0, 1]$ or $[-1, 1]$ grid before computing squared error and/or exponential weighting.
  5. **Hybrid vs. standalone loss**: Exact pairing coefficient if combined with categorical Cross-Entropy or KL/NLL, or pure standalone objective.
  6. **Gradient stabilization & clipping**: Clamping bounds, log-sum-exp stabilization, or FP32 upcasting used during training under AMP.
  7. **Verbatim `utils/losses.py` implementation & default hyperparameters**: Exact PyTorch signature and tested defaults from `Trustworthy-AI-UU-NKI/Ordinal-DR-Grading`.
