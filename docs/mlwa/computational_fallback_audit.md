# MLWA Journal Extension — Computational Fallback Implementation Audit (§7.3)

**Audit Date**: `2026-12-05`  
**References**: `G-12.10.26.pdf` §7.3, [docs/mlwa/analysis_plan.md](file:///d:/Github/diabetic-retinopathy-grading/docs/mlwa/analysis_plan.md) §2 & §3.1, [experiments/mlwa/registry.py](file:///d:/Github/diabetic-retinopathy-grading/experiments/mlwa/registry.py)

---

## 1. Fallback Scope & Confirmation Discrepancy (`72 + 24` vs. `72 + 36`)

When Colab GPU budget cannot accommodate the full `72`-run dual-branch `E2` factorial (or extended `126`/`162`-run campaigns), the documented computational fallback executes the 2×2 factorial on **`global_resnet50_v1`** (global ResNet-50 context stream only; `use_local_branch=False`) plus full-architecture `V2` / `V3` confirmation runs across the 6 LODO folds:

| Fallback Specification Source | Global ResNet-50 Factorial (`Cells A–D`) | Full Dual-Branch Confirmation (`V2`, `V3`) | Confirmation Seeds | Total Fallback GPU Runs | Status in `experiments/mlwa/registry.py` |
| --- | --- | --- | --- | --- | --- |
| **`G-12.10.26.pdf` §7.3** | `4 × 6 × 3 = 72` | `2 × 6 × 2 = 24` ("2 additional seeds") | `(0, 1)` | **`96`** | Supported via `build_expanded_job_matrix(include_fallback=True, confirm_seeds=(0, 1))` |
| **`docs/mlwa/analysis_plan.md` §3.1** | `4 × 6 × 3 = 72` | `2 × 6 × 3 = 36` (`seeds {0, 1, 2}`) | `(0, 1, 2)` | **`108`** | Default when calling `build_expanded_job_matrix(include_fallback=True)` |

- **Audit Conclusion**: Both `96` (`72 + 24`) and `108` (`72 + 36`) fallback configurations are cleanly parameterized in `build_expanded_job_matrix()` without mutating `docs/mlwa/analysis_plan.md`. Supervisor sign-off under `APPR-FB-SEEDS-05` selects `2` vs. `3` fresh confirmation seeds if Scenario D is chosen.

---

## 2. Formal Historical `seed=42` Compatibility Audit (`audit_historical_seed42_compatibility()`)

**Verdict**: **`INCOMPATIBLE_WITH_CONFIRMATION_SEEDS`** (`historical_seed42_reusable = False`)

Even if `2`-seed confirmation (`24` new runs) is selected per `G-12.10.26.pdf` §7.3, historical DMIP `seed=42` `V2`/`V3` checkpoints MUST NOT be treated as the third matched confirmation seed because of four verified implementation and protocol incompatibilities:

| # | Mismatch Axis | Historical DMIP (`seed=42`) | MLWA Journal Protocol (`seeds {0, 1, 2}`) | Consequence |
| --- | --- | --- | --- | --- |
| 1 | **Sampling Policy** | `quota_balanced` (`fold_{0..5}_{cohort}_train.csv` balanced subsets: `7,159–10,352` images) | `natural_source_train` (deterministic grouped 85/15 natural prevalence: `16,791–46,010` images) | Different effective training distributions and natural class priors $\pi_j$. |
| 2 | **CLM Numerics & QWK Schedule** | Legacy CLM `clamp(-10, 4)` + post-patched QWK weight (`1.2 -> 0.4`) | FP32 `-expm1(-exp(u))` cloglog + symmetric 15-epoch linear QWK warmup (`0.0 -> 0.4`) | Non-equivalent optimization trajectory and head gradient scaling. |
| 3 | **Per-Epoch `source_val` & G0 Status** | Lacks per-epoch `source_val` probability trajectories; P0 FP32 replay yields `G0_STATUS=DIAGNOSTIC` (`118 PASS / 74 DISCREPANCY` of `192` metric checks) | Saves `source_val_epochs/epoch_NNN.parquet` after every epoch under clean FP32 replay | Cannot enter paired within-seed factorial/epoch sensitivity comparisons cleanly. |
| 4 | **Architecture & Shared Init** | Legacy `fusion_layer` naming without verified cross-cell shared encoder+fusion initialization SHA-256 | `JournalDualBranchEncoder` with identical verified shared encoder+fusion SHA-256 across paired cells per `(fold_id, seed_train)` | Breaks the paired-initialization control guarantee. |

---

## 3. Architectural Isolation & Anti-Silent-Fallback Guardrails

1. **No Silent OOM Auto-Switching**: `DualBranchMILModel` (`primary_dual_branch`) never silently downgrades to `global_resnet50_v1` (`fallback_global_resnet50`) on `CUDA OOM`. Fallback execution requires explicitly setting `ARCH_TIER = "fallback_global_resnet50"` (or fallback confirmation mode) in Notebook `07`.
2. **Isolated Output Directories & Config IDs**:
   - In [07_E2_factorial_training.ipynb](file:///d:/Github/diabetic-retinopathy-grading/notebooks/mlwa/07_E2_factorial_training.ipynb), `ARCH_TIER = "fallback_global_resnet50"` persists strictly under `fallback_global_resnet50/` with config IDs `E2_FB_A_softmax_ce`, `E2_FB_B_softmax_ce_qwk`, `E2_FB_C_clm_cloglog_nll`, `E2_FB_D_clm_cloglog_nll_qwk`, and isolated confirmation IDs `E2_FB_CONFIRM_V2`, `E2_FB_CONFIRM_V3` — never overwriting or colliding with primary `E2_A..E2_D` outputs.
3. **Architecture Guardrail**: `ModelSpec.validate()` enforces `use_local_branch=False` whenever `architecture_id == "global_resnet50_v1"` and rejects any mismatched configuration loudly.
