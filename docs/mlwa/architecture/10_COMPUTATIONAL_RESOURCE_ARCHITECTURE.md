# 10 · Computational Resource Architecture & Bottleneck Analysis

**Status**: `IMPLEMENTED` (Telemetry & Benchmarker) / `PENDING_GPU_BENCHMARK` (Zero Live CUDA Measurements)  
**Primary Evidence**: [`experiments/mlwa/runner_utils.py`](../../../experiments/mlwa/runner_utils.py), [`experiments/mlwa/trainer.py`](../../../experiments/mlwa/trainer.py), [`workflows/mlwa/06_journal_preflight_and_pilot.py`](../../../workflows/mlwa/06_journal_preflight_and_pilot.py), [`workflows/mlwa/07_E2_factorial_training.py`](../../../workflows/mlwa/07_E2_factorial_training.py), [`data/datasets.py`](../../../data/datasets.py), [`docs/mlwa/workload_inventory.json`](../workload_inventory.json)

---

## 1. Execution Environments & Hardware Subsystems

| Subsystem | Google Colab (T4 / L4 / A100) | Vast.ai (Cloud GPU Containers) | Local Windows (`D:\Github\...`) |
| --- | --- | --- | --- |
| **Storage I/O** | Google Drive FUSE (`slow`, throttled on small files) -> **MUST stage `native_cropped.zip` to `/content/dr_thesis_work/` SSD** | Ephemeral local NVMe SSD + persistent volume or remote sync | Local NTFS SSD (`12` logical vCPUs, `24,283.87 MB` RAM observed on host) |
| **OS Telemetry** | Linux `/proc/stat`, `/proc/<pid>/task/*/children` (worker tree RSS), `/sys/fs/cgroup/cpu.max`, `nvidia-smi` | Same Linux `/proc` + `nvidia-smi` | Windows `GetSystemTimes` + `GetProcessMemoryInfo` (`tree_count=1` only) |
| **GPU & AMP** | T4 (`16 GB`, FP16), L4 (`24 GB`, BF16), A100 (`40/80 GB`, BF16) | RTX 3090/4090 (`24 GB`), A6000 (`48 GB`), A100 (`40/80 GB`), H100 (`80 GB`) | **No CUDA GPU** (`cuda_available=False`); CPU diagnostic only |
| **Session Limits** | 12–24h wall-clock timeout; preemption -> relies on epoch-boundary `checkpoint_last.pth` | Pay-per-hour container; interruptible vs. on-demand | No GPU; CPU-only smoke, preflight, `E0`/`E1`/`E5`/`NB15` |

---

## 2. Existing Benchmark Evidence Audit (Strict Synthetic vs. Real Separation)

All JSON files matching `*pilot*` / `*benchmark*` / `*status*` in the repository were inspected. **Zero real CUDA GPU benchmark outputs exist on disk**:

| Artifact Path | Execution Mode | Device | Dataset | Findings / Validity |
| --- | --- | --- | --- | --- |
| [`outputs/mlwa_nb_parity_check/06/pilot_fold_1_idrid.json`](../../../outputs/mlwa_nb_parity_check/06/pilot_fold_1_idrid.json) | `smoke` (`TEST_ONLY`) | `CPU` | Synthetic (`64×64`, `K=4` patches) | `0.981 s/step` on CPU synthetic -> extrapolated `5.01 h/run` (**INVALID for GPU budgets**) |
| [`outputs/mlwa_nb_parity_check/06/pilot_fold_4_eyepacs.json`](../../../outputs/mlwa_nb_parity_check/06/pilot_fold_4_eyepacs.json) | `smoke` (`TEST_ONLY`) | `CPU` | Synthetic (`64×64`, `K=4` patches) | `1.862 s/step` on CPU synthetic (`peak_vram_mb = 0.0`) (**INVALID for GPU budgets**) |
| `outputs/mlwa_smoke_test_only/06..15/` | `smoke` (`TEST_ONLY`) | `CPU` | Synthetic (`N=10–20`) | Proves pipeline wiring & contracts; zero GPU throughput data |
| `NB06` `resource_benchmark` (CPU test in session) | `resource_benchmark` | `CPU` | Tiny synthetic ZIP (`bs=12`, `K=25`) | **`E2_FB_A` (`global_resnet50_v1`) passed (`RC=0`)**; **`E2_A` (`dual_branch_mil_v1`) crashed with Windows `0xC0000005` access violation inside `_encode_local_whole_bag`** due to CPU RAM exhaustion |

---

## 3. Verified Code-Level Computational Bottlenecks

1. **Un-cached Per-Epoch CPU OpenCV Preprocessing (`data/datasets.py` + `runner_utils.py`)**:
   - `ManifestDualBranchAdapter` ([`runner_utils.py#L103-L113`](../../../experiments/mlwa/runner_utils.py#L103-L113)) never passes `cache_dir`, and `FundusDualBranchDataset` ([`data/datasets.py#L41-L116`](../../../data/datasets.py#L41-L116)) ignores `self.cache_dir` even if set.
   - Every image decode (`cv2.imread`), bilateral filter (`d=9`), Ben Graham Gaussian subtraction (`sigma=30`), Otsu + morphological FOV mask, and 64-patch crop repeats on CPU **every epoch** (`~46,010 × 30 = 1.38M` decodes per Fold 1 run).
2. **Fallback Architecture Pays Unused Patch-Extraction CPU Cost (`runner_utils.py#L295-L309`)**:
   - `prepare_real_fold_loaders()` builds `FundusDualBranchDataset` + `pad_collate_fn` even when `architecture_id == "global_resnet50_v1"`, forcing CPU workers to compute FOV masks and extract `(B, 64, 3, 128, 128)` patches that `JournalGlobalResNet50Encoder` discards.
3. **Training-Time Unchunked `B × K` EfficientNet-B0 Graph (`models_adapters.py#L251-L258`)**:
   - During `model.train()`, all `12 × 64 = 768` `128×128` patches run in a single tensor through EfficientNet-B0 (chunking by `eval_patch_chunk_size=32` applies **only** when `not self.training`).
4. **Heavy Global Attention Submodules (`33.6M` + `8.4M` params)**:
   - `QuadrantTokenAggregator` (`33.59M` params) + `NonLocalBlock2D` (`8.39M` params, `(B, 256, 256)` attention matrix) + `DualBranchFusion` (`3.67M` params) add `45.65M` parameters above ResNet-50 + EfficientNet-B0 (`~730 MB` extra FP32 model+AdamW state).
5. **Default `num_workers=0`, `pin_memory=False` in Notebook Configs (`NB06`–`09`)**:
   - Single-process DataLoader blocks GPU compute on CPU image decoding unless tuned via `DIAGNOSTIC_SWEEP_PAIRS` during `resource_benchmark`.
6. **Analytical Storage Footprint (`runner_utils.py#L662-L688`)**:
   - Note minor underestimate in `estimate_unit_storage_mb`: it uses `params_m = 52.0` for `dual_branch_mil_v1` instead of actual `74.02M` (`checkpoint_best` `~296 MB` + `checkpoint_last` `~888 MB` + `z.npy` + `source_val_epochs` `~38 MB` = **`~1.22 GB/unit`**, or **`~154 GB`** for `126` primary runs if all `checkpoint_last.pth` files are retained!).

---

## 4. Candidate Batch Sizes & Semantics-Preserving vs. Protocol-Sensitive Optimizations

### 4.1 Candidate Batch-Size Tiers (Unvalidated Hypotheses — Require CUDA `resource_benchmark`)

| GPU VRAM Tier | Primary `DualBranchMIL` Candidate `batch_size` | Global Fallback `ResNet50` Candidate `batch_size` | Validation Status |
| --- | ---: | ---: | --- |
| `24 GB` (L4 / RTX 3090 / 4090) | `16` (`16 × 64 = 1,024` patches) | `32–64` | `PLANNED` (`Not yet CUDA-tested`) |
| `32 GB` (V100-32G / 5090) | `20` | `32–128` | `PLANNED` (`Not yet CUDA-tested`) |
| `40 GB` (A100-40G) | `24` | `64–128` | `PLANNED` (`Not yet CUDA-tested`) |
| `48 GB` (A6000 / L40S) | `32` | `64–128` | `PLANNED` (`Not yet CUDA-tested`) |
| `80 GB` (A100-80G / H100) | `48` | `64–128+` | `PLANNED` (`Not yet CUDA-tested`) |

> [!WARNING]
> **Protocol Lock Rule**: Current locked `TrainingSpec` specifies `batch_size = 12` (`grad_accum_steps = 1`). `DIAGNOSTIC_SWEEP_PAIRS` in `NB06`–`NB09` tests candidate `(batch_size, num_workers)` values **without mutating production `TrainingSpec`**. Promoting any candidate `batch_size != 12` to production alters `ContinuousQWKLoss` and `BatchNorm2d` dynamics and **requires supervisor amendment before freezing `analysis_plan.md`**.

### 4.2 Optimization Classification

| Optimization | Preserves Scientific Semantics? | Protocol Amendment Needed? |
| --- | --- | --- |
| Stage `native_cropped.zip` to local NVMe SSD (`DR_WORK`) | **Yes** (exact same bytes) | **No** |
| Tune `num_workers`, `pin_memory=True`, `persistent_workers=True`, `prefetch_factor` | **Yes** (`torch.Generator` controls shuffle order) | **No** |
| Skip `extract_mil_patches_sliding` when `architecture_id == "global_resnet50_v1"` | **Yes** (`JournalGlobalResNet50Encoder` ignores `local_patches`) | **No** (DataLoader optimization only) |
| Cache deterministic Ben Graham + FOV anchors (only if `bilateralFilter`/Ben Graham is deterministic and train augmentations remain random per epoch) | **Yes** if ONLY pre-augmentation deterministic Ben Graham + anchors are cached (`checkpoint_reference/data_loader.py` design) | **No** (if byte/pixel equivalent) |
| Set `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1` in workers to prevent CPU oversubscription | **Yes** | **No** |
| Enable `bf16` AMP on Ampere+ GPUs (with FP32 heads/losses) | **Already implemented** (`amp_mode="auto"`) | **No** |
| Increase `batch_size > 12` or `grad_accum_steps > 1` | **NO** (changes QWK mini-batch expectation, BN stats, and optimizer steps/epoch) | **YES** (update `analysis_plan.md` before `freeze`) |
| Switch `DualBranchMIL` -> `GlobalResNet50` (`Scenario D`) | **NO** (alters learned representation; requires `24/36` confirmation runs) | **YES** (supervisor `APPR-BUDGET-TIER-06` + `APPR-FB-SEEDS-05`) |
