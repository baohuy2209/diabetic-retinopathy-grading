# 13 · Experimental Cost Model & 15,000,000 VND Budget Feasibility

**Status**: `IMPLEMENTED` (Verified Job Counts & Parametric Model) / **`PENDING_GPU_BENCHMARK`** (Zero Measured GPU Hours or USD)  
**Primary Evidence**: [`experiments/mlwa/registry.py`](../../../experiments/mlwa/registry.py), [`docs/mlwa/workload_inventory.json`](../workload_inventory.json), [`docs/mlwa/workload_inventory.md`](../workload_inventory.md), [`docs/mlwa/e4_ambiguity_and_approval_checklist.md`](../e4_ambiguity_and_approval_checklist.md), [`docs/mlwa/computational_fallback_audit.md`](../computational_fallback_audit.md)

> [!CAUTION]
> **Strict No-Fabrication Contract**: Because no live CUDA GPU benchmark has been executed yet (`benchmark_basis = "NOT_YET_BENCHMARKED_ON_TARGET_GPU"`), all GPU-hour totals and currency estimates below are **parametric formulas and break-even thresholds**, NOT empirical runtime claims. Do NOT treat CPU synthetic timings (`0.98–1.86 s/step` on `64×64` images) as GPU estimates.

---

## 1. Verified Workload Counts (Scenarios A–D & Supervisor Amendments)

### 1.1 Exact Training Job Counts (`registry.build_workload_scenarios()`, `include_fallback=True`)

| Scenario | E2 Primary (`DualBranch`) | E2b (`CLM logit`) | E4 Mandatory (`Cui`, `Menon`) | E4 Optional | Fallback (`Global ResNet-50`) | Full-Arch Confirm (`V2`, `V3`) | Total Unique GPU Runs | Executable Now |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Scenario A — Minimal Core** | `72` | `0` | `36` | `0` | `0` | `0` | **`108`** | **`108`** |
| **Scenario B — Recommended** | `72` | `18` | `36` | `0` | `0` | `0` | **`126`** | **`126`** |
| **Scenario C — Extended** | `72` | `18` | `36` | `18` Galdran + `18` `exp_MSE` (`BLOCKED`) | `0` | `0` | **`162`** (`144` unblocked) | **`144`** |
| **Scenario D — Fallback (§7.3, 2-seed confirm)** | `0` | `0` | `0` | `0` | `72` | `24` (`seeds 0,1`) | **`96`** | **`96`** (`NB07`) |
| **Scenario D — Fallback (§3.1, 3-seed confirm)** | `0` | `0` | `0` | `0` | `72` | `36` (`seeds 0,1,2`) | **`108`** | **`108`** (`NB07`) |

- **Additional Supervisor Options (`APPR-E4-01`)**: Option B adds `+36` typed CLM imbalance runs; Option D adds `+18`; Option A adds `+0`.
- **Fallback `E4` / `E2b` Note**: `README_MLWA_EXPERIMENTS.md:93` mentions `72` fallback `E2` + `18` `E2b` + `36` `E4` + `36` confirm = `162` runs, **but `NB08`/`NB09` and `registry.py` only implement `E2` (`72`) + confirm (`24/36`) for `global_resnet50_v1`**. If `E4` on `global_resnet50_v1` (`+36`) is desired, `NB09` and `registry.py` must first be extended.
- **CPU / Conditional Categories (Zero GPU Training)**: `NB11` (`E0`/`E1`), `NB13` (`E5`), `NB15` (`Reports`) are CPU-only; `NB12` (`E3`, `H3` closed) and `NB14` (`E6`, `G2` closed) are `CONDITIONAL`; `NB10` (`Pooled 5-Head`) is `PENDING_ASSETS`.

---

## 2. Parametric GPU-Hour & VND Cost Equations

Let:
- $N_P$ = number of `dual_branch_mil_v1` training runs (including confirmation runs in Scenario D),
- $N_F$ = number of `global_resnet50_v1` training runs,
- $h_P$ = measured mean GPU-hours per `dual_branch_mil_v1` training run (weighted average across the 6 folds; note natural `source_train` sizes span `16,791` on Fold 4 to `46,010` on Fold 1, mean `38,751` images/fold),
- $h_F = h_P / S_F$ = measured mean GPU-hours per `global_resnet50_v1` run (where $S_F > 1$ is the measured end-to-end speedup factor of fallback vs. primary, accounting for both GPU and DataLoader time),
- $r_{\text{VND}}$ = effective rental rate in **VND per GPU-hour** (including storage, staging, and `~10–15%` preemption/benchmark overhead factor $\gamma \ge 1.0$).

Then total campaign GPU-hours $H_{\text{tot}}$ and total budget $C_{\text{VND}}$ are:
$$H_{\text{tot}} = \gamma \left( N_P \, h_P + N_F \, \frac{h_P}{S_F} + H_{\text{eval/bench}} \right), \qquad C_{\text{VND}} = H_{\text{tot}} \cdot r_{\text{VND}}$$

For **15,000,000 VND** budget feasibility ($C_{\text{VND}} \le 15{,}000{,}000$), the **maximum affordable total GPU-hours** at rate $r_{\text{VND}}$ is:
$$H_{\text{budget}}(r_{\text{VND}}) = \frac{15{,}000{,}000}{r_{\text{VND}}}$$

---

## 3. Break-Even Analysis Under the 15,000,000 VND Budget

Using an illustrative USD-to-VND reference (`1 USD = 25,500 VND` — verify live exchange/fee rates at purchase) and `15%` overhead allowance ($\gamma = 1.15$, reserving `~13%` for staging, benchmarks, restarts, and storage):

| Illustrative Hourly GPU Rate Tier | Rate (USD/h) | Rate (VND/h @ 25.5k) | Gross Budget Hours ($H_{\text{budget}}$) | Net Training Hours ($H_{\text{budget}} / 1.15$) | Break-Even $h_P$ for **Scenario A (`108` Primary)** | Break-Even $h_P$ for **Scenario B (`126` Primary)** | Break-Even $h_P$ for **Scenario D (`72 FB + 24 Confirm`, assuming $S_F=3\times$)** | Break-Even $h_P$ for **Scenario D (`72 FB + 36 Confirm`, assuming $S_F=3\times$)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Budget Cloud (`~T4 / RTX 3090`)** | `$0.25/h` | `6,375` | `2,352.9 h` | `2,046.0 h` | `<= 18.94 h/run` | `<= 16.24 h/run` | `<= 42.63 h/run` | `<= 34.10 h/run` |
| **Mid Cloud (`~L4 / RTX 4090`)** | `$0.45/h` | `11,475` | `1,307.2 h` | `1,136.7 h` | `<= 10.52 h/run` | `<= 9.02 h/run` | `<= 23.68 h/run` | `<= 18.95 h/run` |
| **High-Mem Cloud (`~A100-40/80G`)** | `$1.10/h` | `28,050` | `534.8 h` | `465.0 h` | `<= 4.31 h/run` | `<= 3.69 h/run` | `<= 9.69 h/run` | `<= 7.75 h/run` |
| **Premium / Colab Pro+ Equiv.** | `$1.80/h` | `45,900` | `326.8 h` | `284.2 h` | `<= 2.63 h/run` | `<= 2.26 h/run` | `<= 5.92 h/run` | `<= 4.74 h/run` |

*(Note: For Scenario D break-even, effective primary-equivalent run count is $N_{\text{eff}} = N_P + N_F / S_F$; e.g., at $S_F = 3\times$, `72/3 + 24 = 48` primary-equivalents (`2.25×–2.63×` cheaper than `108–126` primary runs); at $S_F = 4\times$, `72/4 + 24 = 42` primary-equivalents (`2.57×–3.00×` cheaper).)*

### 3.1 Key Insights for the Supervisor Decision (`NB06` Benchmark Gate)
1. **Why `global_resnet50_v1` Speedup $S_F$ Depends Critically on DataLoader Optimization**:
   - On GPU compute alone, `global_resnet50_v1` eliminates `64 × EfficientNet-B0` passes + `49.46M` params (`~5×` fewer input pixels in training).
   - **However**, `prepare_real_fold_loaders()` currently forces `global_resnet50_v1` to run full CPU `bilateralFilter` + FOV morphology + 64-patch cropping every epoch! If CPU DataLoader takes `T_data > T_gpu_fallback`, the realized speedup $S_F$ will be bottlenecked by CPU unless `global_resnet50_v1` skips patch extraction (and/or Ben Graham caching is enabled).
2. **Exact Go / No-Go Decision Rule Once `NB06` CUDA Benchmark Runs**:
   - Run `NB06` (`MODE="resource_benchmark"`) on Folds `4` and `1` for `E2_D` (`primary`) and `E2_FB_A` (`fallback`) on your target Vast.ai / Colab GPU (`~1–2 hours` rental cost `< 50,000 VND`).
   - Plug measured `projected_single_run_hours` (weighted across `mean_n_train = 38,751`, accounting for early stopping if `patience=15`) into the formula above:
     - If `126 × h_P × 1.15 × r_VND <= 15,000,000 VND`: **Execute Scenario B (`126` Primary Dual-Branch MIL)** directly.
     - Else if `108 × h_P × 1.15 × r_VND <= 15,000,000 VND`: **Execute Scenario A (`108` Primary)**.
     - Else: **Switch to Scenario D (`Fallback 72 + 24/36 Confirm`)** AND first fix the DataLoader CPU patch-skip for `global_resnet50_v1` so $S_F$ realizes its full `3×–5×` hardware speedup.
