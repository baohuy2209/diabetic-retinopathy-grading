# MLWA Journal Extension — Budgeted Workload Inventory (Scenarios A–D & Non-Training Categories)

**Generated**: `2026-12-05`  
**Machine-Readable Source**: [workload_inventory.json](file:///d:/Github/diabetic-retinopathy-grading/docs/mlwa/workload_inventory.json) (built directly from `experiments.mlwa.registry.build_workload_scenarios()`)  
**Benchmark Basis**: `NOT_YET_BENCHMARKED_ON_TARGET_GPU` (`NO_FABRICATED_GPU_HOURS_OR_USD`)

> **Important**: All GPU hours and USD cost fields below are explicitly marked **`PENDING_GPU_BENCHMARK`**. Do not substitute unmeasured guesses or historical thesis durations for L4/T4/A100 MLWA budget approval. Execute Notebook `06`–`09` in `MODE = "resource_benchmark"` on Colab GPU first to populate real per-run timings and storage footprints.

---

## 1. GPU Training Scenarios (Scenarios A–D)

| Scenario | Description | E2 Primary | E2b Link | E4 Mandatory | E4 Optional | Fallback + Confirm | Unique GPU Runs | Executable Now | Blocked Runs | Est. GPU Hours | Est. Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Scenario A — Minimal Core** | `E2` (`A–D`) + `E4` mandatory (`Cui`, `Menon`); reuses `E2-A` (`18`) | `72` | `0` | `36` | `0` | `0` | **`108`** | **`108`** | `0` | `PENDING_GPU_BENCHMARK` | `PENDING_GPU_BENCHMARK` |
| **Scenario B — Recommended** | Scenario A + `E2b` (`CLM(logit)`); reuses `E2-A` (`18`) & `E2-D` (`18`) | `72` | `18` | `36` | `0` | `0` | **`126`** | **`126`** | `0` | `PENDING_GPU_BENCHMARK` | `PENDING_GPU_BENCHMARK` |
| **Scenario C — Extended** | Scenario B + Optional distance-aware E4 (`Galdran CSR` `18` opt-in + `exp_MSE` `18` **BLOCKED**) | `72` | `18` | `36` | `36` planned (`18` Galdran opt-in, `18` `exp_MSE` blocked) | `0` | **`162` planned** | **`144`** (`126` + Galdran `18`) | **`18`** (`exp_MSE`) | `PENDING_GPU_BENCHMARK` | `PENDING_GPU_BENCHMARK` |
| **Scenario D — Computational Fallback (§7.3)** | Global ResNet-50 `E2` (`72`) + Full-Arch `V2`/`V3` confirmation (`24` for 2-seed §7.3 OR `36` for 3-seed §3.1) | `0` | `0` | `0` | `0` | `72 + 24` (`96`) or `72 + 36` (`108`) | **`96`** (§7.3) / **`108`** (§3.1) | **`96`** / **`108`** | `0` (`seed=42` rejected) | `PENDING_GPU_BENCHMARK` | `PENDING_GPU_BENCHMARK` |

- Note on E4 Supervisor Choice ([e4_ambiguity_and_approval_checklist.md](file:///d:/Github/diabetic-retinopathy-grading/docs/mlwa/e4_ambiguity_and_approval_checklist.md)): Selecting **Option B** or **Option D** adds `+36` or `+18` typed CLM imbalance runs on top of the selected primary scenario above; **Option A** adds `+0`.

---

## 2. Separated Non-Training & Conditional Workload Categories

| Category | Scope & Assets | Entry Point(s) | Compute Device | Gate / Readiness | Est. GPU Hours | Est. Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- |
| **1. Inference & Feature Extraction** | Held-out & `source_val` probability tables, 512-D `z.npy` feature caching, historical pooled 5-head replay | `NB06`, `NB07`–`NB09` (eval stage), `NB10` | GPU preferred (CPU supported for cached bundles) | `NB10` currently **`PENDING_ASSETS`** | `PENDING_GPU_BENCHMARK` | `PENDING_GPU_BENCHMARK` |
| **2. Head-Only Training (`E3` BRC)** | Linear/residual head tuning strictly on frozen `512-D` `z.npy` (no backbone updates) | `NB12` | CPU or lightweight GPU | **`SKIPPED_GATE_NOT_MET`** (`H3` closed) | `PENDING_GPU_BENCHMARK` | `PENDING_GPU_BENCHMARK` |
| **3. Statistical & CPU Analyses (`E0`, `E1`, `E5`, Reports)** | Bayes/CIBD decoders, linear probes + label permutation controls, opt-in Saerens EM/BBSE, hierarchical seed means, grouping-key bootstraps, Wilcoxon (`n=6`), LaTeX/MD reports | `NB11`, `NB13`, `NB15` | CPU-only | Ready (awaits `E2`/`E4` outputs for full tables) | `PENDING_GPU_BENCHMARK` | `PENDING_GPU_BENCHMARK` |
| **4. Conditional / Gated External (`E6`)** | External ordinal generality audit + `G2` GPU allocation gate | `NB14` | Conditional | **`GATE_ONLY_AWAITING_SCIENTIFIC_SPEC`** (`G2` closed) | `PENDING_GPU_BENCHMARK` | `PENDING_GPU_BENCHMARK` |
