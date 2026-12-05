# 11 · Primary Dual-Branch MIL vs. Global ResNet-50 Fallback Architecture

**Status**: `IMPLEMENTED` (`NB07` supports both; `NB08`/`NB09` primary-only)  
**Primary Evidence**: [`experiments/mlwa/models_adapters.py`](../../../experiments/mlwa/models_adapters.py), [`experiments/mlwa/config.py`](../../../experiments/mlwa/config.py), [`experiments/mlwa/registry.py`](../../../experiments/mlwa/registry.py), [`workflows/mlwa/07_E2_factorial_training.py`](../../../workflows/mlwa/07_E2_factorial_training.py), [`workflows/mlwa/08_E2b_link_ablation.py`](../../../workflows/mlwa/08_E2b_link_ablation.py), [`workflows/mlwa/09_E4_imbalance_baselines.py`](../../../workflows/mlwa/09_E4_imbalance_baselines.py), [`docs/mlwa/computational_fallback_audit.md`](../computational_fallback_audit.md)

---

## 1. Side-by-Side Architecture Comparison

| Dimension | Architecture A: Primary Dual-Branch MIL (`dual_branch_mil_v1`) | Architecture B: Global ResNet-50 Fallback (`global_resnet50_v1`) |
| --- | --- | --- |
| **Entry Point** | `JournalGradingModel` -> `JournalDualBranchEncoder(spec)` | `JournalGradingModel` -> `JournalGlobalResNet50Encoder(spec)` |
| **Config Identifier** | `architecture_id = "dual_branch_mil_v1"`, `ARCH_TIER = "primary_dual_branch"` | `architecture_id = "global_resnet50_v1"`, `ARCH_TIER = "fallback_global_resnet50"` |
| **Relation to Historical Models** | Matches `V2`/`V3` (`GlobalBranch` + `LocalMILBranch` + `DualBranchFusion`) | Matches `ResNet50AblationModel` / `PooledResNet50StemProjAdapter` (**NOT** `V0`, which used `DualBranchFusion`) |
| **Input Representation** | `global_img (B, 3, 512, 512)` + `local_patches (B, K, 3, 128, 128)` + `patch_mask (B, K)` | `global_img (B, 3, 512, 512)` *(Note: current DataLoader still extracts `local_patches` on CPU!)* |
| **Global Encoder** | ResNet-50 + `NonLocalBlock2D` + `CBAM` + `QuadrantTokenAggregator` (`4096-D`) | ResNet-50 (`stem -> layer1..4 -> GAP`, `2048-D`); **all 3 spatial attention modules removed** |
| **Local Encoder** | EfficientNet-B0 per patch + Masked 1D Max + `GatedAttentionPool` (`2560-D`) | **Removed completely** (`use_local_branch=False` enforced by `ModelSpec.validate`) |
| **Feature Fusion / Projection** | `DualBranchFusion`: `6656 -> 512 -> 512` (`Dropout 0.3`, `3,673,088` params) | Single-stage `proj`: `2048 -> 512` (`LayerNorm + Mish + Dropout 0.2`, `1,050,112` params) |
| **Classification Heads** | Shared: `JournalSoftmaxHead`, `JournalCLMHead` (`cloglog`/`logit`), `CORAL`, `CORN` | **Identical shared head classes** (`512 -> 5` or `512 -> 1 + 4`) |
| **Total Parameters (Softmax / CLM)** | **`74,022,564`** / **`74,020,515`** (`100%` trainable) | **`24,560,709`** / **`24,558,660`** (**`-66.82%` / `3.01×` fewer**) |
| **CNN Passes per Train Image** | `1` ResNet-50 (`512²`) + **`64` EfficientNet-B0 (`128²`)** | **`1` ResNet-50 (`512²`) only** (`0` EfficientNet-B0 passes) |
| **Input Pixels / Image (Train)** | `262,144 + 64 × 16,384 = 1,310,720` px | `262,144` px (**`5.0×` fewer input pixels** in forward/backward) |
| **Input Pixels / Image (Eval max `K=256`)** | `262,144 + 256 × 16,384 = 4,456,448` px | `262,144` px (**`17.0×` fewer input pixels** at `K=256`) |
| **CPU Eval Forward (Measured `B=2`, `K=25@224²`)** | `4.85s` (`CLM`) / `5.24s` (`Softmax`) | `2.25s` (`CLM`) / `2.35s` (`Softmax`) (`~2.2×–2.3×` faster even at small `K=25`) |
| **Estimated Storage / Unit** (`runner_utils.py:670`) | `~869.8 MB` (`52.0M` hardcode; actual `74M` = `~1,222 MB` for ckpts+caches) | `~431.4 MB` (`24.6M` param basis) |
| **Shared Training Engine & Artifacts** | `train_single_unit` + `predictions.parquet` + `z.npy` | **Identical training engine, loss factory, and artifact schema** |

---

## 2. Analytical Compute & Activation Memory Comparison

Where does `global_resnet50_v1` actually reduce computation and VRAM?
1. **Elimination of `64 × EfficientNet-B0` Backpropagation Graph**: During training (`batch_size=12`), `DualBranchMILModel` pushes **`768` (`12 × 64`)** `128×128` crops simultaneously through all 9 stages of EfficientNet-B0 (`eval_patch_chunk_size` only chunks when `not self.training`, [`models_adapters.py#L251`](../../../experiments/mlwa/models_adapters.py#L251)), dominating activation memory and backward FLOPs. `global_resnet50_v1` eliminates **100%** of EfficientNet-B0 activations (`0` patches on GPU).
2. **Elimination of `(B, 256, 256)` NonLocal Self-Attention & 33.6M-param `QuadrantTokenAggregator`**: Removes `42.5M` attention parameters (`NonLocalBlock2D` + `CBAM` + `QuadrantTokenAggregator`) and their optimizer states (in AdamW FP32 master weights + momentum + variance: `~16 bytes/param` -> saves `~791 MB` of static optimizer+model state alone on `49.46M` fewer parameters).
3. **Current Unfixed CPU Bottleneck in Fallback DataLoader (`CRITICAL` Gap)**: As audited in [`runner_utils.py#L295-L309`](../../../experiments/mlwa/runner_utils.py#L295-L309), `prepare_real_fold_loaders()` **still runs `FundusDualBranchDataset` and `extract_mil_patches_sliding(K=64)` on CPU for `global_resnet50_v1`**, discarding `local_patches` inside `JournalGlobalResNet50Encoder.forward()`! Unless `prepare_real_fold_loaders()` skips patch extraction when `use_local_branch=False` (via protocol-preserving refactor), `global_resnet50_v1` speedup on fast GPUs (L4/A100) could be partially masked by CPU DataLoader bottleneck!

---

## 3. Experimental Coverage & Discrepancy Audit

| Experiment / Baseline | Supported on `global_resnet50_v1`? | Supporting Source / Discrepancy |
| --- | --- | --- |
| **`E2` 2×2 Factorial (`A, B, C, D`)** | **`YES` (`IMPLEMENTED` & `TESTED`)** | `NB07` (`ARCH_TIER="fallback_global_resnet50"`) writes isolated outputs to `fallback_global_resnet50/` (`E2_FB_A..D`, `72` runs). |
| **Full-Arch Confirmation (`V2`, `V3`)** | **`YES` (`IMPLEMENTED` & `TESTED`)** | `NB07` (`FALLBACK_CONFIRMATION_MODE=True`) runs `24` (`2` seeds) or `36` (`3` seeds) `dual_branch_mil_v1` runs under `fallback_confirmation/`. Historical `seed=42` is **rejected** (`INCOMPATIBLE_WITH_CONFIRMATION_SEEDS`). |
| **`E2b` Link Ablation (`CLM logit`)** | **`NO` (`GAP` vs. `README_MLWA_EXPERIMENTS.md`)** | `NB08` (`08_E2b_link_ablation.py`) hardcodes `dual_branch_mil_v1` (no `ARCH_TIER` option), and `registry.py` omits `E2b_FB`. Contradicts `README_MLWA_EXPERIMENTS.md:93` claiming `18` fallback `E2b` runs. |
| **`E4` Mandatory (`Cui`, `Menon`) & Optional (`Galdran`)** | **`NO` (`GAP` vs. `README_MLWA_EXPERIMENTS.md`)** | `NB09` (`09_E4_imbalance_baselines.py`) hardcodes `dual_branch_mil_v1` (no `ARCH_TIER` option), and `registry.py` omits `E4_FB`. Contradicts `README_MLWA_EXPERIMENTS.md:93` claiming `36` fallback `E4` runs. |

---

## 4. Scientific Equivalence Boundary (`NO OVER-CLAIMING`)

> [!CAUTION]
> **Scientific Non-Equivalence**: `global_resnet50_v1` (`Scenario D`) is **NOT scientifically equivalent** to `dual_branch_mil_v1` (`Scenarios A–C`). Removing `LocalMILBranch` (which captures Grade 1 focal microaneurysms) and `NonLocalBlock2D` + `QuadrantTokenAggregator` (which model Grade 3 multi-quadrant spatial distribution) alters the representation $\mathbf{z}$ on which `E0`, `E1`, `E2`, and `E3` depend. Consequently:
> 1. Findings from `E2_FB_*` establish head-by-objective effects **on a global ResNet-50 backbone only** and do **not** automatically generalize to `dual_branch_mil_v1`.
> 2. That is precisely why `Scenario D` mandates `24` or `36` `dual_branch_mil_v1` confirmation runs (`E2_FB_CONFIRM_V2`, `E2_FB_CONFIRM_V3`) to verify whether the ordinal/decision effect reproduces on the full multi-scale architecture.
