# MLWA Journal Extension — E4 Scientific Ambiguity Audit & Supervisor Approval Checklist

**Date**: `2026-12-05`  
**References**: [docs/mlwa/analysis_plan.md](file:///d:/Github/diabetic-retinopathy-grading/docs/mlwa/analysis_plan.md) (§3.3, **`status: DRAFT`**), `G-12.10.26.pdf` (§5.5, §7.1–§7.5, §9, Appendix B Table 8), [experiments/mlwa/objectives.py](file:///d:/Github/diabetic-retinopathy-grading/experiments/mlwa/objectives.py), [experiments/mlwa/config.py](file:///d:/Github/diabetic-retinopathy-grading/experiments/mlwa/config.py)

---

## 1. Scientific Ambiguity Audit: Softmax E4 (`analysis_plan.md` §3.3) vs. `V3` Appendix B (`G-12.10.26.pdf`)

### 1.1 Exact Nature of the Discrepancy
- **`docs/mlwa/analysis_plan.md` §3.3 (`DRAFT`, Unfrozen)**:
  Specifies mandatory E4 as **Softmax-head imbalance baselines** (`cui_cb_ce`, `menon_logit_adj_ce`) across `6 folds × 3 seeds = 36` new runs, **reusing `E2-A` (`Softmax + CE`)** (`18` runs) as the unweighted nominal comparator.
- **`G-12.10.26.pdf` Appendix B Table 8**:
  Lists rows worded as `V3 + class-balanced CE` and `V3 + logit adjustment`.
- **Technical Architectural Conflict**:
  `V3` (`CLM(cloglog)`) outputs a **single scalar score** $s \in \mathbb{R}$ transformed through ordered cutpoints $\theta_0 < \theta_1 < \theta_2 < \theta_3$ into cumulative probabilities $P(y \le k) = 1 - \exp(-\exp(\theta_k - s))$, NOT a 5-dimensional unconstrained Softmax logit vector $\mathbf{f}(x) \in \mathbb{R}^5$. Therefore:
  - Applying Softmax CE or adding $+\tau \log \pi_j$ directly to unconstrained class logits **does not exist mathematically on `V3` without redefining the head/loss**.
  - `ObjectiveSpec.validate()` intentionally fails closed (`ValueError`) if anyone attempts to pair `cui_cb_ce` or `menon_logit_adj_ce` with `head_type="clm"`.
  - Accordingly, mandatory E4 stays **strictly Softmax (`36` new runs reusing `E2-A`)** unless the supervisor explicitly authorizes one of Options B–D below.

### 1.2 Supervisor Decision Options (A–D)
| Option | Scope | Mandatory E4 Modified? | New E4 GPU Runs (vs Current 36) | Scientific Trade-off & Reused Anchor |
| --- | --- | --- | --- | --- |
| **Option A (Current Default)** | Keep `analysis_plan.md` §3.3 exactly as written: Softmax `cui_cb_ce` (`18`) + Softmax `menon_logit_adj_ce` (`18`), reusing `E2-A`. | **No** | **`+0`** (36 mandatory total) | Cleanest apples-to-apples comparison of loss-based imbalance interventions against unweighted Softmax (`E2-A`) and against CLM (`E2-C`/`E2-D`) under matched architecture and natural priors. |
| **Option B** | Add CLM typed imbalance comparators (`clm_cui_weighted_nll` `18` + `clm_logprob_adjusted_nll` `18`) **on top of** Option A. | No (`+36` extra typed CLM arms) | **`+36`** (`72` E4 total) | Directly tests whether effective-number sample weighting and log-probability prior adjustment help the `CLM(cloglog)` head, reusing `E2-C` (`clm_nll`) cleanly. |
| **Option C** | Replace Softmax E4 with CLM typed baselines (`clm_cui_weighted_nll` `18` + `clm_logprob_adjusted_nll` `18`), reusing `E2-C`. | **Yes (requires rewriting `analysis_plan.md` §3.3)** | **`+36` CLM** replacing `+36` Softmax (`36` E4 total, diff `-0` net) | Answers Appendix B literally on `V3`, **but forfeits** standard literature Softmax baselines (`Cui` / `Menon`) vs `E2-A`. Not recommended over Option A or B. |
| **Option D** | Keep Option A (`36` Softmax) **plus** add `clm_cui_weighted_nll` (`18`) only. | No (`+18` extra CLM-Cui arm) | **`+18`** (`54` E4 total) | Half the compute overhead of Option B while directly testing Cui effective-number weighting on `V3` (`E2-C`), because Cui weighting requires no multi-logit assumption. |

---

## 2. Primary-Reference Notes for Optional Distance-Aware Baselines (§7.2, `T014`)

- **Galdran et al. (MICCAI 2020) Cost-Sensitive Regularization — VERIFIED & OPT-IN READY (`+18` runs if opted in)**:
  - Primary paper `arXiv:2010.00291` & official repo `agaldran/cost_sensitive_loss_classification`: $\mathcal{L}_{\mathrm{CE}}(\mathbf{f}(x), y) + \lambda \sum_c M_{y,c} p_c$, $M_{y,c} = |y-c|^p$ (`galdran_power in {1, 2}`, optional `galdran_normalize_cost: bool = False`). Strictly Softmax-only (`head_type="softmax"`), disabled by default in NB09 (`INCLUDE_OPTIONAL_BASELINES = False`).
- **Stelter et al. (NLDL 2026) `exp_MSE` — `BLOCKED_BY_REFERENCE` (`+18` runs currently blocked)**:
  - Bibliographic record verified: *PMLR Vol. 307*, pp. 388–414, `Trustworthy-AI-UU-NKI/Ordinal-DR-Grading` (`utils/losses.py`).
  - Blocked because **7 essential specification details** are missing in this offline environment (secondary summaries conflict): (1) exact equation & target encoding, (2) expected model output space (logits vs probs vs expected grade vs scalar), (3) exponential base/temperature/sign multiplier, (4) class-index scaling (`{0..4}` vs `[0,1]`), (5) standalone vs hybrid CE weight, (6) gradient clipping/stabilization, (7) verbatim `utils/losses.py` source.

---

## 3. Consolidated Supervisor Approval Checklist (`APPR-E4-01` .. `APPR-G2-E6-07`)

| Approval ID | Decision Needed Before Production GPU Run | Default in Code Now | Unblocks / Impact | Supervisor Choice (`[ ]` Circle One) |
| --- | --- | --- | --- | --- |
| **`APPR-E4-01`** | Resolve E4 Softmax vs. Appendix B V3 ambiguity | **Option A** (`36` Softmax runs) | E4 config scope & `+0`/`+18`/`+36` GPU runs | `[ ] A (+0)` / `[ ] B (+36)` / `[ ] C (replace)` / `[ ] D (+18)` |
| **`APPR-PLAN-02`** | Approve & freeze `docs/mlwa/analysis_plan.md` | **`DRAFT`** (lock file absent) | Required before any `MODE = "production"` run via `plan.py freeze` | `[ ] Approve freeze` / `[ ] Revise plan first` |
| **`APPR-OPT-GALDRAN-03`** | Authorize optional Galdran CSR baseline (`§7.2`) | **`Disabled by default`** (`VERIFIED_OPT_IN`) | Adds `+18` Softmax runs (`Scenario C`) | `[ ] Keep disabled` / `[ ] Enable (+18 runs)` |
| **`APPR-OPT-EXPMSE-04`** | Supply primary `utils/losses.py` / PMLR Vol. 307 text for `exp_MSE` | **`BLOCKED_BY_REFERENCE`** | Only way to unblock `18` `exp_mse` runs safely | `[ ] Keep blocked` / `[ ] Provide primary spec` |
| **`APPR-FB-SEEDS-05`** | Confirm fallback confirmation seed count if Scenario D is used (`§7.3` vs `§3.1`) | Supports `(0,1)` (`24`) and `(0,1,2)` (`36`) | Resolves `24` vs `36` confirmation run count (legacy `seed=42` rejected) | `[ ] Primary 72 (Scenario B/C)` / `[ ] Fallback 72+24` / `[ ] Fallback 72+36` |
| **`APPR-BUDGET-TIER-06`** | Select execution budget tier after Colab GPU `resource_benchmark` completes | Scenarios A (`108`), B (`126`), C (`144` now / `162` planned), D (`96`/`108`) | Authorizes GPU rental budget & run priority (`PENDING_GPU_BENCHMARK` until measured) | `[ ] Scenario A` / `[ ] Scenario B` / `[ ] Scenario C` / `[ ] Scenario D` |
| **`APPR-G2-E6-07`** | Authorize conditional post-GPU gates `E3` (`H3`), `E5` (opt-in transductive), `E6` (`G2`) | `E3` closed, `E5` off, `E6` gate-only | Keeps `E3`/`E6` disabled unless E1/G2 empirical thresholds pass | `[ ] Keep strict gates` |
