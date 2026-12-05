# 07 · Complete Experimental Design & Standardized Experiment Specifications

**Status**: `EXECUTED` (Legacy `P0`/`E0`/`E1`) / `IMPLEMENTED` (Journal `E2`–`E6`, `Fallback`, `NB10`) / `BLOCKED_BY_REFERENCE` (`exp_MSE`)  
**Primary Evidence**: [`docs/mlwa/analysis_plan.md`](../analysis_plan.md), [`experiments/mlwa/registry.py`](../../../experiments/mlwa/registry.py), [`docs/mlwa/experiment_registry.json`](../experiment_registry.json), [`docs/mlwa/job_matrix.csv`](../job_matrix.csv), [`docs/mlwa/e4_ambiguity_and_approval_checklist.md`](../e4_ambiguity_and_approval_checklist.md)

---

## 1. Master Experimental Matrix (`254` Rows in `docs/mlwa/job_matrix.csv`)

Counting unique training configurations via `experiments.mlwa.registry.build_expanded_job_matrix(include_fallback=True)`:

| Experiment | Config ID(s) | Priority | Arch Tier | Runs (`6 folds × seeds`) | Reuse Anchor | Current Status |
| --- | --- | --- | --- | ---: | --- | --- |
| `PILOT` | `E2_D_clm_cloglog_nll_qwk` (Folds `4, 1`, `seed=0`) | `mandatory_preflight` | `primary_dual_branch` | `2` (profile, non-unique) | — | `PLANNED` (`CPU smoke only`) |
| `E2` | `E2_A` (`softmax_ce`), `E2_B` (`softmax_ce_qwk`), `E2_C` (`clm_nll`), `E2_D` (`clm_nll_qwk`) | `mandatory` | `primary_dual_branch` | **`72`** (`4 × 6 × 3`) | Anchor for `E2b` & `E4` | `IMPLEMENTED` / `TESTED` (Smoke) |
| `E2b` | `E2b_clm_logit_nll_qwk` | `recommended` | `primary_dual_branch` | **`18`** (`1 × 6 × 3`) | Reuses `E2_D` (`18`) | `IMPLEMENTED` / `TESTED` (Smoke) |
| `E4` | `E4_cui_cb_ce`, `E4_menon_logit_adj_ce` | `mandatory` | `primary_dual_branch` | **`36`** (`2 × 6 × 3`) | Reuses `E2_A` (`18`) | `IMPLEMENTED` / `TESTED` (Smoke) |
| `E4_supp` (Opt-in) | `E4_galdran_csr_ce` | `recommended_optional` | `primary_dual_branch` | **`18`** (disabled by default) | Reuses `E2_A` | `IMPLEMENTED` (Opt-in) |
| `E4_supp` (Blocked) | `exp_mse` (Stelter et al. NLDL 2026) | `optional_blocked` | `primary_dual_branch` | `18` if unblocked (not in CSV) | — | **`UNKNOWN` / `BLOCKED_BY_REFERENCE`** |
| `E2_fallback` | `E2_FB_A..E2_FB_D` | `fallback` | `global_resnet50_v1` | **`72`** (`4 × 6 × 3`) | — | `IMPLEMENTED` / `TESTED` (Smoke) |
| `E2_fallback_confirm` | `E2_FB_CONFIRM_V2`, `E2_FB_CONFIRM_V3` | `fallback` | `primary_dual_branch` | **`24`** (`2` seeds) or **`36`** (`3` seeds) | Rejects `seed=42` | `IMPLEMENTED` / `TESTED` (Smoke) |

*(In `job_matrix.csv`, `2 + 72 + 18 + 36 + 18 + 72 + 36 = 254` rows.)*

---

## 2. Standardized 15-Field Experiment Specifications

### 2.1 `P0` — Historical Reproduction (`result/p0_fp32_main_lodo_v1/`)
1. **Scientific Objective**: Replay archived DMIP `V2`/`V3` LODO checkpoints in clean FP32 to produce paired `image_key`-aligned posteriors and `512-D` embeddings `z.npy`.
2. **RQ / Hypothesis**: Prerequisite integrity audit (`G0`).
3. **Status**: **`EXECUTED` (`INFERENCE_COMPLETE`, `G0_STATUS = DIAGNOSTIC`)**.
4. **Entry Point**: [`workflows/mlwa/00_P0_historical_reproduction.py`](../../../workflows/mlwa/00_P0_historical_reproduction.py), [`experiments/checkpoint_inference.py`](../../../experiments/checkpoint_inference.py).
5. **Architecture**: Frozen `checkpoint_reference.models.DualBranchMILModel` (`V2` Softmax_CE, `V3` CLM_QWK).
6. **Math**: Deterministic FP32 inference (`torch.inference_mode()`), `V3` `round(E[y])`.
7. **Inputs**: 12 DMIP `.pth` checkpoints (`seed=42`), 6 LODO test + val + quota train manifests, `native_cropped` images.
8. **Procedure**: Strict `state_dict` load, `eval_patch_chunk_size=48`, export `predictions.csv` + `z.npy`.
9. **Controls**: Checks manifest order, SHA-256, and `g0_comparison.csv` (`118 PASS / 74 DISCREPANCY` of `192` checks).
10. **Outputs**: `36/36` shards in `result/p0_fp32_main_lodo_v1/`.
11. **Metrics**: G0 tolerance vs. `lodo_summary_with_calibrated_screening.json`.
12. **Compute**: Already completed (read-only cache).
13. **Dependencies**: Feeds legacy `E0`, `E1`, `03`–`05`, and opt-in `E5`.
14. **Limitations**: Single seed (`seed=42`), `quota_balanced` training, `G0=DIAGNOSTIC`.
15. **Source Evidence**: `result/p0_fp32_main_lodo_v1/{G0_STATUS,execution_status}.json`.

### 2.2 `E0` — Decision-Level Analysis (Legacy + Journal `NB11`)
1. **Objective**: Quantify how much Grade 3 recall vs. Within-1 trade-off comes purely from the decision rule with fixed posteriors (`RQ1`).
2. **RQ / Hypothesis**: Source-selected CIBD improves Grade 3 recall `>= +3 pp` with `Within-1` drop `<= 1 pp`.
3. **Status**: Legacy `EXECUTED` (`result/p0_fp32_main_lodo_v1_e0_resume_v2/`); Journal `NB11` `IMPLEMENTED` / `TESTED`.
4. **Entry Point**: [`workflows/mlwa/01_E0_decision_optimization_resume_v2.py`](../../../workflows/mlwa/01_E0_decision_optimization_resume_v2.py), [`workflows/mlwa/11_journal_decoders_and_probes.py`](../../../workflows/mlwa/11_journal_decoders_and_probes.py), [`experiments/mlwa/decoders.py`](../../../experiments/mlwa/decoders.py).
5. **Architecture**: Post-hoc decision layer on `N × 5` probabilities `p0..p4` (no neural weights modified).
6. **Math**: `r_j = p_j * pi_j^(-tau) / Z`, `C_alpha(k,j) = alpha |k-j|^q + (1-alpha) I[k!=j]` over `alpha in {0..1}`, `tau in {0..1}`, `q in {1,2}`.
7. **Inputs**: `source_train` (for Laplace prior `smoothing=1.0`), `source_val` (for `select_cibd`), `target` (evaluated once).
8. **Procedure**: Evaluates `native`, `argmax`, `posterior_median`, `rounded_expectation_bayes`, `cutpoint_latent` (CLM), and `cibd_selected` under 3 selectors (`legacy_within1_1pp_v1`, `journal_dual_guardrail_v1`, `journal_within1_05pp_v1`).
9. **Controls**: Strict `source_val`-only selection; `1,000`-rep stability bootstrap; target Pareto grids marked `EXPLORATORY`.
10. **Outputs**: `e0_decision_metrics.csv`, `e0_cibd_selections.csv`, `e0_selector_stability.csv`, `e0_exploratory_target_grid.csv`.
11. **Metrics**: `recall_g3`, `within1`, `qwk`, `mae`, `macro_recall`, `g3_precision`, `g3_to_2`, `g3_to_01`.
12. **Compute**: CPU-only.
13. **Dependencies**: `P0` (legacy) or `E2`/`E2b`/`E4` (journal).
14. **Limitations**: Legacy `E0` is single-seed (`42`) and `legacy_unverified` patient keys.
15. **Source Evidence**: `experiments/mlwa/decoders.py#L39-L267`.

### 2.3 `E1` — Representation-Level Analysis (Legacy + Journal `NB11`)
1. **Objective**: Test whether `512-D` `z` retains Grade 3 discriminative signal lost by scalar CLM score `s` (`RQ3`).
2. **RQ / Hypothesis**: `H3`: paired `z_v3` probe > `s_v3` probe across cohorts.
3. **Status**: Legacy `EXECUTED` (`result/p0_fp32_main_lodo_v1_e1_resume_v2/`); Journal `NB11` `IMPLEMENTED`.
4. **Entry Point**: [`workflows/mlwa/02_E1_representation_probes_resume_v2.py`](../../../workflows/mlwa/02_E1_representation_probes_resume_v2.py), [`experiments/mlwa/probes.py`](../../../experiments/mlwa/probes.py).
5. **Architecture**: `StandardScaler` + multinomial `LogisticRegression(solver="lbfgs", max_iter=1000)` on frozen `z` `(N, 512)` and `s` `(N, 1)`.
6. **Math**: L2-penalized multinomial logistic regression over `C in {1e-4 .. 1000}`.
7. **Inputs**: Frozen `z.npy`, `s`, `y_true`, `cohort` aligned by `image_key`.
8. **Procedure**: Fit on `source_train`, tune `C` on `source_val` (`macro_recall` primary), evaluate frozen on `target`.
9. **Controls**: `within_source_cohort_permutation` negative control (`seed_probe_control in {0,1,2}`).
10. **Outputs**: `e1_probe_metrics.csv`, `e1_probe_candidates.csv`.
11. **Metrics**: `recall_g3`, `macro_recall`, `qwk`, `nll_mean`, convergence flags.
12. **Compute**: CPU-only.
13. **Dependencies**: `P0` or `E2`/`E2b`/`E4` cached `z.npy`; governs `E3` `H3` gate.
14. **Limitations**: Legacy `E1` gave `s_v3 = 54.09% > z_v3 = 51.09%`, keeping `E3` closed.
15. **Source Evidence**: `experiments/mlwa/probes.py#L31-L180`.

### 2.4 `E2` — Head × Objective 2×2 Factorial (`NB07`, `72` Primary Units)
1. **Objective**: Isolate causal effects of Head (`Softmax` vs. `CLM(cloglog)`) and Objective (`CE/NLL` vs. `+QWK`) (`RQ2`).
2. **RQ / Hypothesis**: Contrasts `head_main = 0.5*((C-A)+(D-B))`, `loss_main = 0.5*((B-A)+(D-C))`, `interaction = (D-C)-(B-A)`.
3. **Status**: `IMPLEMENTED` / `TESTED` (Smoke); **`PLANNED` (GPU Production)**.
4. **Entry Point**: [`workflows/mlwa/07_E2_factorial_training.py`](../../../workflows/mlwa/07_E2_factorial_training.py), [`experiments/mlwa/config.py#L261-L280`](../../../experiments/mlwa/config.py#L261-L280).
5. **Architecture**: `dual_branch_mil_v1` (Primary) OR `global_resnet50_v1` (Fallback `E2_FB_*`).
6. **Math**: `A`: `softmax_ce`; `B`: `softmax_ce_qwk`; `C`: `clm_nll`; `D`: `clm_nll_qwk`.
7. **Inputs**: Reconstructed `natural_source_train`, `source_val`, `target` across 6 LODO folds.
8. **Procedure**: 30 epochs, `AdamW(lr=1e-4, wd=1e-4)`, `CosineAnnealingLR`, `batch_size=12`, symmetric 15-ep QWK warmup `0->0.4`, `argmax` ckpt selection.
9. **Controls**: Shared encoder+fusion init SHA-256 across `A`–`D` per `(fold, seed)`; `seeds {0,1,2}`.
10. **Outputs**: Checkpoints, `source_val_epochs/`, `predictions.parquet`, `z.npy`, `COMPLETE.json`.
11. **Metrics**: Posterior (`nll_mean`, `rps_mean_4`, `ece_15`, `rdr_auroc`) + fixed `argmax` & sensitivity decoders.
12. **Compute**: `72` full GPU training runs (`PENDING_GPU_BENCHMARK`).
13. **Dependencies**: Frozen `analysis_plan.md`; feeds `E2b`, `E4`, `NB11`, `NB15`.
14. **Limitations**: Both Primary (`72`) and Fallback (`72 + 24/36`) supported in `NB07`; not yet run on GPU.
15. **Source Evidence**: `workflows/mlwa/07_E2_factorial_training.py#L8111-L8288`.

### 2.5 `E2b` — Link-Function Ablation (`NB08`, `18` New Units)
1. **Objective**: Compare symmetric `CLM(logit)` vs. asymmetric `CLM(cloglog)` (`E2-D`) under matched `NLL + QWK`.
2. **RQ / Hypothesis**: Tests asymmetric hazard inductive bias for skewed DR severity (`RQ2`).
3. **Status**: `IMPLEMENTED` / `TESTED` (Smoke); **`PLANNED` (GPU Production)**.
4. **Entry Point**: [`workflows/mlwa/08_E2b_link_ablation.py`](../../../workflows/mlwa/08_E2b_link_ablation.py).
5. **Architecture**: `dual_branch_mil_v1` + `JournalCLMHead(link="logit")`. *(Note: `NB08` does NOT support `global_resnet50_v1` fallback.)*
6. **Math**: $F(u) = \sigma(u)$ vs. $1 - \exp(-\exp(u))$; analytic median boundary $\theta_k$ vs. $\theta_k - \ln\ln 2$.
7. **Inputs**: Same 6 LODO `natural_source_train`/`val`/`target` folds, `seeds {0,1,2}`.
8. **Procedure**: Identical `TrainingSpec` and `clm_nll_qwk` objective to `E2-D`.
9. **Controls**: Shared initialization SHA-256 and `E2-D` reuse audit (`_audit_e2d_reuse`).
10. **Outputs**: `E2b_clm_logit_nll_qwk` unit directories + `z.npy`.
11. **Metrics**: Posterior quality + decoder decision metrics + decision region widths (`compute_clm_decision_regions`).
12. **Compute**: `18` GPU runs (`PENDING_GPU_BENCHMARK`).
13. **Dependencies**: Reuses `18` `E2-D` runs.
14. **Limitations**: Cannot execute on `global_resnet50_v1` fallback without updating `NB08`.
15. **Source Evidence**: `workflows/mlwa/08_E2b_link_ablation.py#L7800-L7930`.

### 2.6 `E4` — Class-Imbalance Baselines (`NB09`, `36` Mandatory + Optional)
1. **Objective**: Benchmark source-selected decision/post-hoc layers against training-time class-imbalance baselines (`RQ4`).
2. **RQ / Hypothesis**: Compare `cui_cb_ce` (`18`) and `menon_logit_adj_ce` (`18`) against `E2-A` (`Softmax+CE`) and `CLM`.
3. **Status**: `IMPLEMENTED` / `TESTED` (Smoke); `exp_MSE` **`UNKNOWN` / `BLOCKED_BY_REFERENCE`**.
4. **Entry Point**: [`workflows/mlwa/09_E4_imbalance_baselines.py`](../../../workflows/mlwa/09_E4_imbalance_baselines.py), [`experiments/mlwa/objectives.py`](../../../experiments/mlwa/objectives.py).
5. **Architecture**: `dual_branch_mil_v1` (`NB09` does NOT expose `global_resnet50_v1` fallback!).
6. **Math**: `Cui CB-CE` (`beta=0.9999`), `Menon Logit-Adj` (`tau_train=1.0`), opt-in `Galdran CSR` (`lambda=1, p=2`), optional CLM typed arms (`clm_cui_weighted_nll`, `clm_logprob_adjusted_nll`).
7. **Inputs**: `natural_source_train` counts $n_j$ and priors $\pi_j$.
8. **Procedure**: Same 30-epoch `TrainingSpec` and `argmax` selection.
9. **Controls**: Reuses `E2-A`; refuses double-rebalancing (`quota_balanced` + loss reweighting).
10. **Outputs**: Per-baseline unit directories + `e2a_baseline_reuse` audit.
11. **Metrics**: `recall_g3`, `within1`, `qwk`, `nll_mean`, `ece_15`.
12. **Compute**: `36` mandatory GPU runs (`+18` if Galdran opted in).
13. **Dependencies**: Reuses `18` `E2-A` runs.
14. **Limitations**: **E4 Softmax vs. Appendix B V3 ambiguity** requires supervisor decision (`APPR-E4-01`: Option A default vs. B/C/D); `NB09` lacks `global_resnet50_v1` fallback flag.
15. **Source Evidence**: `docs/mlwa/e4_ambiguity_and_approval_checklist.md`, `workflows/mlwa/09_E4_imbalance_baselines.py#L7867-L7950`.

### 2.7 `E3` — Bounded Residual Correction (`NB12`, `CONDITIONAL`)
- **Objective / Gate**: Only runs if multi-seed journal `E1` opens `H3` (`evaluate_h3_gate`: `evidence_type == "journal_multiseed"`, `>= 5/6` cohorts positive on both `delta_g3_pp` and `delta_macro_pp`, positive means). Currently **`SKIPPED_GATE_NOT_MET`**.
- **Architecture / Controls**: `BoundedResidualCorrectionHead` (`2,565` params) on frozen `z` vs. `7` required controls in [`experiments/mlwa/brc.py#L221-L355`](../../../experiments/mlwa/brc.py#L221-L355) (Base CLM, Temperature Scaling, Unbounded Residual, Scalar-only `s` logistic, BRC-from-`s`, BRC-from-`z` (`s` withheld), DFR-inspired 20% reweighted group split). `NB12` has **no `production` mode**; CPU/lightweight GPU on cached `z.npy`.

### 2.8 `E5` — Unlabelled Target Prior Adaptation (`NB13`, Opt-In CPU)
- **Objective / Status**: **`CONDITIONAL` (`ENABLE_E5 = False` default)**; implements Saerens EM (`estimate_prior_saerens_em`) and Lipton hard/soft BBSE (`estimate_prior_bbse` with rank `<5` and `cond > 1e4` identifiability guards) in [`experiments/mlwa/prior_shift.py`](../../../experiments/mlwa/prior_shift.py). Outputs strictly segregated as `TRANSDUCTIVE_ADAPTATION` and blocks double correction with CIBD `tau != 0`.

### 2.9 `E6` — External Generality & `G2` Gate (`NB14`, `CONDITIONAL`)
- **Objective / Status**: **`CONDITIONAL` (`GATE_ONLY_AWAITING_SCIENTIFIC_SPEC`, no `production` mode)**; evaluates `G2` allocation gate (`>= +5 pp` G3 recall, `>= 5/6` cohorts seed-consistent, `Within-1 >= -1 pp`, `QWK >= -0.01`, beats `E4`) and enforces `PretrainingExposureAudit` (blocking `retfound_cfp_v1` / `retfound_green_v1` on EyePACS/DDR overlap).

### 2.10 Historical Pooled Five-Head Benchmark (`NB10`, `PENDING_ASSETS`)
- **Objective / Status**: Audits & replays `Softmax_CE`, `Softmax_QWK`, `CORAL`, `CORN`, `CLM_QWK` (`PooledResNet50StemProjAdapter`) on pooled splits (`9,079 / 8,238 / 8,075`). Currently **`PENDING_ASSETS`**: local checkpoints in `checkpoints_head_ablation/` are `epoch=1` smoke weights (`strict_ok=False`), awaiting real 25-epoch checkpoints.
