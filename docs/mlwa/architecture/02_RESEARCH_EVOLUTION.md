# 02 · Research Evolution: DMIP -> Graduation Thesis -> MLWA Journal

**Status**: `IMPLEMENTED` / `EXECUTED` (Stages 1–2) / `PLANNED` (Stage 3 GPU Campaigns)  
**Primary Evidence**: [`README.md`](../../../README.md), [`README_MLWA_EXPERIMENTS.md`](../../../README_MLWA_EXPERIMENTS.md), [`docs/mlwa/journal_scope_addendum.md`](../journal_scope_addendum.md), [`docs/mlwa/implementation_audit.md`](../implementation_audit.md), [`docs/VERIFICATION.md`](../../VERIFICATION.md)

---

## 1. Three-Stage Research Progression

### 1.1 Stage 1 — Historical DMIP Experiments (`EXECUTED` Archived)
- **Goal**: Introduce a clinically motivated dual-branch architecture (`V0` -> `V1` -> `V2` -> `V3`) and evaluate 5 output heads on pooled vs. 6-cohort Leave-One-Dataset-Out (LODO) DR grading.
- **LODO Component Ablation (`V0`–`V3`)** ([`config.py`](../../../config.py#L212-L254), [`models/variants/`](../../../models/variants/__init__.py), [`workflows/dmip/05_lodo_component_analysis.py`](../../../workflows/dmip/05_lodo_component_analysis.py)):
  - **`V0` (`V0_Baseline_Softmax_GlobalOnly`)**: Global ResNet-50 + Fusion (`2048 -> 512`) + `Softmax_CE` (`24,824,389` params in modular code).
  - **`V1` (`V1_PlusLocalMIL_H1`)**: Adds `LocalMILBranch` (EfficientNet-B0 + Dual Pooling: 1D Max + Gated Attention, `2560-D`) -> `30,470,722` params + `Softmax_CE`.
  - **`V2` (`V2_PlusGlobalContext_H2`)**: Adds `NonLocalBlock2D`, `CBAM`, and `QuadrantTokenAggregator` (`4096-D` global + `2560-D` local -> `512-D`) + `Softmax_CE` (`74,022,564` params).
  - **`V3` (`V3_PlusOrdinalHead_H3_Champion`)**: Identical backbone to `V2`, replaces `Softmax_CE` with `CumulativeLinkModelQWKHead` (`CLM(cloglog) + NLL + QWK`, `74,020,515` params).
- **Historical Pooled Five-Head Comparison** ([`workflows/dmip/04_pooled_head_ablation.py`](../../../workflows/dmip/04_pooled_head_ablation.py), [`models/full_model.py`](../../../models/full_model.py#L162-L251)):
  - Standardized single-branch ResNet-50 (`ResNet50AblationModel`, `~24.56M` params) trained on pooled split (`9,079` train / `8,238` val / `8,075` test) across `Softmax_CE`, `Softmax_QWK`, `CORAL`, `CORN`, and `CLM_QWK`.
- **Archived Artifacts & Limitations**:
  - Single training seed (`seed = 42`), `quota_balanced` LODO training splits (`fold_{0..5}_{cohort}_train.csv`, `7,159–10,352` images), archived `raw_preds/` NPZs lacking `image_id` keys, and local `checkpoints_head_ablation/*.pth` files containing only `epoch=1` smoke weights (`POOLED_HEADS_STATUS.json`).

### 1.2 Stage 2 — Graduation Thesis Reproduction & Diagnostic Studies (`EXECUTED`, Read-Only)
All thesis runs reside strictly read-only under [`result/`](../../../result/README.md), orchestrated by [`workflows/mlwa/00_*`](../../../workflows/mlwa/00_P0_historical_reproduction.py)–[`05_*`](../../../workflows/mlwa/05_within1_transition_decomposition.py):
- **`P0` Historical LODO Replay (`result/p0_fp32_main_lodo_v1/`)**: Strict FP32 replay of the 12 historical `V2`/`V3` (`seed=42`) checkpoints (`36/36` shards `INFERENCE_COMPLETE`, `54,883` target + `41,907` `source_val` + `source_train` predictions + `512-D` `z.npy`). `G0_STATUS.json` = **`DIAGNOSTIC`** (`118 PASS / 74 DISCREPANCY` of `192` metric checks in `g0_comparison.csv`); pooled 5-head replay skipped (`PENDING_ASSETS`).
- **`E0` Decision-Level Analysis (`result/p0_fp32_main_lodo_v1_e0_resume_v2/`)**: Anchored to `pred_native` replay; evaluates `argmax`, `posterior_median`, `rounded_expectation`, `cutpoint_latent`, and `CIBD` (`select_cibd` on `source_val` with `within1 >= native - 1 pp`). Status: `REQUESTED_SCOPE_ANALYSIS_COMPLETE` (`seed=42` only).
- **`E1` Representation-Level Analysis (`result/p0_fp32_main_lodo_v1_e1_resume_v2/`)**: Fits frozen-input multinomial `LogisticRegression` probes (`StandardScaler` on `source_train`, `C` tuned on `source_val`) on `z_v2`, `z_v3`, and `s_v3` with permutation controls. Found equal-cohort target Grade 3 recall `s_v3 = 54.09% > z_v3 = 51.09%`, keeping the `E3` (`H3`) gate closed.
- **Supplementary (`03`), Figures (`04`), Within-1 Decomposition (`05`)**: Verified Section 4.3 checks `A`–`G`, `6/6` V3 latent boundary shift (`max p3 in [0.2428, 0.4816]`), `54,883`-image paired Within-1 transition accounting (`-984` net Within-1 for V3 CIBD `1.0 pp`), and Overleaf PDF/PNG figures (`result/thesis_figures_v2/`).

### 1.3 Stage 3 — MLWA Journal Extension (`IMPLEMENTED`, Pre-GPU)
Governed by [`docs/mlwa/journal_scope_addendum.md`](../journal_scope_addendum.md) and [`docs/mlwa/analysis_plan.md`](../analysis_plan.md) (`DRAFT`), implemented in [`experiments/mlwa/`](../../../experiments/mlwa/__init__.py) and [`workflows/mlwa/06..15`](../../../workflows/mlwa/06_journal_preflight_and_pilot.py):
- **Fixes Historical Confounds**:
  1. **Natural-Prevalence Training (`natural_source_train`)**: Reconstructs full 85% source pool (`16,791–46,010` images) instead of quota-balanced `fold_*_train.csv`.
  2. **2×2 Head × Objective Decoupling (`E2`, 72 runs)**: Separates head (`Softmax` vs. `CLM(cloglog)`) from objective (`CE/NLL` vs. `+QWK`) across `6 folds × 3 fresh seeds {0,1,2}` with identical symmetric `0.0 -> 0.4` QWK warmup (`15` epochs), shared encoder+fusion SHA-256 initialization, and `argmax` checkpoint selection.
  3. **Link Ablation (`E2b`, 18 new runs)**: `CLM(logit)` vs. `E2-D` (`CLM(cloglog)`).
  4. **Imbalance Baselines (`E4`, 36 mandatory + optional)**: `Cui CB-CE` + `Menon Logit-Adj CE` reusing `E2-A`; verified opt-in `Galdran CSR` (`+18`); quarantined `exp_MSE` (`BLOCKED_BY_REFERENCE`).
  5. **Computational Fallback (`Scenario D`)**: Explicit `global_resnet50_v1` factorial (`72` runs) + `V2`/`V3` confirmation (`24` or `36` runs); historical `seed=42` strictly rejected (`INCOMPATIBLE_WITH_CONFIRMATION_SEEDS`).
  6. **Refreshed & Conditional Studies**: `NB10` pooled 5-head completion (`PENDING_ASSETS`), `NB11` multi-seed `E0`+`E1`, `NB12` `E3` BRC (`CONDITIONAL` on `H3`), `NB13` opt-in `E5` (`Saerens EM` / `BBSE`, `TRANSDUCTIVE_ADAPTATION`), `NB14` `E6` generality (`CONDITIONAL` on `G2`), `NB15` reporting.

---

## 2. Research Evolution & Artifact Reuse Diagram

```mermaid
flowchart LR
    subgraph S1["Stage 1: Historical DMIP (Executed)"]
        DMIP_LODO["DMIP LODO V0-V3 (seed=42, quota_balanced)"]
        DMIP_POOL["DMIP Pooled 5-Head (epoch=1 locally)"]
    end

    subgraph S2["Stage 2: Graduation Thesis (Executed, Read-Only result/)"]
        P0["P0 FP32 Replay (V2/V3, G0=DIAGNOSTIC)"]
        E0_LEG["E0 Single-Seed CIBD & Decoders"]
        E1_LEG["E1 Single-Seed Probes (s_v3 > z_v3)"]
        SUPP["NB03-05 Supplementary, Decomp, Figures"]
    end

    subgraph S3["Stage 3: MLWA Journal Extension (Implemented, Pre-GPU)"]
        NB06["NB06 Preflight & Unified Benchmarker"]
        E2["NB07 E2 2x2 Factorial (72 runs, seeds 0..2, natural_source_train)"]
        FB["NB07 Fallback Global ResNet-50 (72) + Confirm (24/36)"]
        E2B["NB08 E2b CLM(logit) (18 runs, reuses E2-D)"]
        E4["NB09 E4 Cui & Menon (36 runs, reuses E2-A) + Galdran opt-in"]
        NB10["NB10 Pooled 5-Head Completion (PENDING_ASSETS)"]
        NB11["NB11 Multi-Seed E0 & E1"]
        NB12["NB12 E3 BRC (CONDITIONAL: H3 Closed)"]
        NB13["NB13 E5 EM/BBSE (Opt-In CPU)"]
        NB14["NB14 E6 Generality (CONDITIONAL: G2 Closed)"]
        NB15["NB15 Verified-Only Reports"]
    end

    DMIP_LODO -->|"48 .pth checkpoints"| P0
    DMIP_POOL -->|"PENDING_ASSETS"| NB10
    P0 -->|"pred_native & z.npy"| E0_LEG
    P0 -->|"z_v2, z_v3, s_v3"| E1_LEG
    E0_LEG --> SUPP
    E1_LEG -->|"keeps H3 closed"| NB12
    NB06 --> E2
    NB06 --> FB
    E2 -->|"reuses E2-D"| E2B
    E2 -->|"reuses E2-A"| E4
    E2 --> NB11
    FB --> NB11
    E2B --> NB11
    E4 --> NB11
    NB11 -->|"H3 check"| NB12
    E2 --> NB13
    NB11 -->|"G2 check"| NB14
    NB11 --> NB15
    NB12 --> NB15
    NB13 --> NB15
    NB14 --> NB15
```
