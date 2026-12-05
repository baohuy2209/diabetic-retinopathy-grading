# 19 · Executive Architecture Summary (Supervisor Briefing)

**Audit Date (UTC)**: `2026-12-05T14:25:47Z` | **Commit**: `fd34a1d4bc7077de4d3f31bd2a38d8796fbf08fc` (`main`)  
**Status**: Pre-GPU Technical Audit Complete (`0` production GPU runs executed; `analysis_plan.md` = `DRAFT`)

---

## 1. System Readiness at a Glance

- **Completed & Immutable (`result/`, `NB00`–`05`)**: Historical LODO `P0` replay (`36/36` shards, `G0=DIAGNOSTIC`), single-seed `E0` (`CIBD`), single-seed `E1` (`s_v3 = 54.09% > z_v3 = 51.09%`), §4.3 checks `A`–`G`, and `54,883`-image Within-1 decomposition are complete and read-only.
- **MLWA Journal Software (`experiments/mlwa/`, `NB06`–`15`)**: All 10 standalone Colab notebooks (`06`–`15`) and shared modules implement natural-prevalence 85/15 LODO splits (`16,791–46,010` images/fold), decoupled `Softmax`/`CLM`/`CORAL`/`CORN` heads, `Cui`/`Menon`/opt-in `Galdran` losses, epoch-boundary atomic resume, SHA-256 provenance, and 5 canonical modes (`smoke`, `preflight`, `list_jobs`, `resource_benchmark`, `production`).
- **What Has NOT Run Yet**: **Zero live CUDA GPU training or benchmark runs exist.** All GPU-hour and USD fields remain `PENDING_GPU_BENCHMARK`.

---

## 2. Primary (`DualBranchMIL`) vs. Fallback (`GlobalResNet50`) Trade-Offs

| Metric | Primary (`dual_branch_mil_v1`) | Fallback (`global_resnet50_v1`) |
| --- | --- | --- |
| **Parameters** | **`74.02M`** (`33.59M` in `QuadrantTokenAggregator`, `8.39M` `NonLocal`, `4.34M` `LocalMIL`) | **`24.56M`** (`-66.82%` / `3.01×` fewer) |
| **CNN Passes / Train Image** | `1` ResNet-50 (`512²`) + **`64` EfficientNet-B0 (`128²`)** | **`1` ResNet-50 (`512²`) only** |
| **Training Pixels / Image** | `1,310,720` px (`12 × 64 = 768` patches/batch unchunked) | `262,144` px (**`5.0×` fewer**) |
| **Scope & Confirmation** | Full scientific design (`108` Scenario A / `126` Scenario B / `144` unblocked Scenario C) | `72` `E2_FB` runs + `24` (`§7.3`) or `36` (`§3.1`) full-arch confirmation runs (`seed=42` **rejected**) |
| **Critical Code Gaps Found** | (1) CPU OpenCV Ben Graham/FOV/patches run un-cached every epoch; (2) `NB06` `resource_benchmark` crashed on Windows CPU (`0xC0000005` at `bs=12`) | (1) `DataLoader` **still extracts & discards 64 CPU patches** for `global_resnet50_v1`; (2) `NB08`/`NB09` do **not** implement `ARCH_TIER=fallback_global_resnet50` |

> [!IMPORTANT]
> **Scientific Boundary**: `global_resnet50_v1` is **not scientifically equivalent** to `dual_branch_mil_v1` because it removes focal micro-lesion MIL (`H1`) and spatial quadrant attention (`H2`). Any fallback campaign requires `24` or `36` full-architecture confirmation runs.

---

## 3. Feasibility Under the 15,000,000 VND Budget (`PENDING_GPU_BENCHMARK`)

At `15,000,000 VND` with `15%` overhead allowance ($\gamma=1.15$, `1 USD = 25,500 VND`), **affordable net training hours** range from **`~2,046 h`** (at `$0.25/h`, T4/3090 tier) to **`~1,137 h`** (at `$0.45/h`, L4/4090 tier) to **`~465 h`** (at `$1.10/h`, A100 tier). That gives exact per-run break-even limits:
- **Scenario B (`126` Primary runs)**: feasible if measured mean run time $h_P \le \mathbf{16.24\text{ h/run}}$ (`$0.25/h`), $\le \mathbf{9.02\text{ h/run}}$ (`$0.45/h`), or $\le \mathbf{3.69\text{ h/run}}$ (`$1.10/h`).
- **Scenario D (`72` Fallback + `24` Confirm, at $S_F=3\times$ speedup)**: equivalent to `48` primary runs (`2.63×` cheaper than Scenario B), feasible up to $h_P \le \mathbf{42.63\text{ h/run}}$ (`$0.25/h`) or $\le \mathbf{23.68\text{ h/run}}$ (`$0.45/h`).

**Recommended Immediate Action Before Large GPU Rental**:
1. Spend `< 50,000 VND` (1–2 hours on 1 target GPU) running `NB06` (`MODE="resource_benchmark"`) on Folds `4` and `1` (`E2_D` + `E2_FB_A` + `DIAGNOSTIC_SWEEP_PAIRS`) to measure real `h_P` and `S_F`.
2. Fix the **semantics-preserving DataLoader waste** (`runner_utils.py` skipping unused patch extraction for `global_resnet50_v1` + optional Ben Graham/anchor `.npz` cache) before running `Scenario D` or `Scenario B` so GPU compute is not CPU-starved.

---

## 4. Top Decisions Requiring Supervisor Approval Before Freezing Plan

| ID | Decision Required | Default in Code | Reference |
| --- | --- | --- | --- |
| **`APPR-E4-01`** | Resolve E4 Softmax (`analysis_plan.md` §3.3) vs. V3 (`Appendix B`) | Option A (`36` Softmax runs reusing `E2-A`) | [e4_ambiguity_and_approval_checklist.md](../e4_ambiguity_and_approval_checklist.md) |
| **`APPR-PLAN-02`** | Approve & freeze `docs/mlwa/analysis_plan.md` (`plan.py freeze`) | `DRAFT` (lock absent; blocks `production`) | [14_REPRODUCIBILITY_AND_SCIENTIFIC_CONTRACTS.md](14_REPRODUCIBILITY_AND_SCIENTIFIC_CONTRACTS.md) |
| **`APPR-OPT-GALDRAN-03`** | Include or exclude verified Galdran CSR (`+18` runs) | Disabled by default (`VERIFIED_OPT_IN`) | [07_EXPERIMENTAL_DESIGN.md](07_EXPERIMENTAL_DESIGN.md) |
| **`APPR-OPT-EXPMSE-04`** | Supply primary `utils/losses.py` / PMLR 307 spec or keep `exp_MSE` blocked | `BLOCKED_BY_REFERENCE` (`NotImplementedError`) | [05_CLASSIFICATION_HEADS_AND_LOSSES.md](05_CLASSIFICATION_HEADS_AND_LOSSES.md) |
| **`APPR-FB-SEEDS-05`** | Confirm `2` (`24`) vs. `3` (`36`) confirmation seeds if Scenario D chosen | Supports both; `seed=42` **rejected** | [11_PRIMARY_VS_FALLBACK_ARCHITECTURE.md](11_PRIMARY_VS_FALLBACK_ARCHITECTURE.md) |
| **`APPR-BUDGET-TIER-06`** | Select Scenario A (`108`), B (`126`), C (`144/162`), or D (`96/108`) post-benchmark | `PENDING_GPU_BENCHMARK` | [13_EXPERIMENTAL_COST_MODEL.md](13_EXPERIMENTAL_COST_MODEL.md) |
| **Fallback E4 Scope** | Confirm whether Scenario D needs `E4` on `global_resnet50_v1` (currently unimplemented in `NB09`) | Primary `dual_branch_mil_v1` only in `NB09` | [15_TECHNICAL_RISK_AND_GAP_ANALYSIS.md](15_TECHNICAL_RISK_AND_GAP_ANALYSIS.md) |
