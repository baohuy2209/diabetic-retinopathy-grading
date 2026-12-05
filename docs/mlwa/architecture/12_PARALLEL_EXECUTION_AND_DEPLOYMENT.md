# 12 · Parallel Execution & Deployment Architecture (Colab & Vast.ai)

**Status**: `IMPLEMENTED` (1-Job-per-GPU Sharding & Atomic Epoch Resume) / `NOT_IMPLEMENTED` (Multi-GPU DDP/DP)  
**Primary Evidence**: [`workflows/mlwa/07_E2_factorial_training.py`](../../../workflows/mlwa/07_E2_factorial_training.py), [`experiments/mlwa/trainer.py`](../../../experiments/mlwa/trainer.py), [`experiments/mlwa/data_contract.py`](../../../experiments/mlwa/data_contract.py), [`experiments/mlwa/constants.py`](../../../experiments/mlwa/constants.py)

---

## 1. Parallelism Model: Embarrassingly Parallel Sharding (Zero DDP)

A repository-wide code search confirms **zero** occurrences of `DistributedDataParallel`, `DataParallel`, or `torch.distributed`. Every MLWA training unit `(config_id, fold_id, seed_train)` is an **independent single-GPU process**:
- **CLI / Notebook Sharding**: `NB07`, `NB08`, and `NB09` accept explicit subsets `--cells A B C D`, `--folds 0..5`, `--seeds 0 1 2` (or notebook Cell 2 `CELLS`, `FOLDS`, `SEEDS` variables).
- **Zero-Contention Output Layout**: Each unit writes to a deterministic, collision-free path:
  `<DR_JOURNAL_OUTPUTS>/<run_id>/<config_id>/fold_<fold_id>_<cohort>/seed_<seed_train>/`
  (with `ARCH_TIER="fallback_global_resnet50"` isolated under `fallback_global_resnet50/` and confirmation under `fallback_confirmation/`).
- **Calendar Time vs. Total GPU-Hours**:
  $$\text{Total GPU-Hours} = \sum_{u=1}^{N_{\text{runs}}} H_u, \qquad \text{Wall-Clock Calendar Hours} \approx \frac{\text{Total GPU-Hours}}{N_{\text{parallel GPUs}}}$$
  Running $W$ GPUs in parallel (e.g., `4×` or `6×` independent 1-GPU Vast.ai containers, one per fold or seed) reduces calendar time by $\sim W\times$ **without reducing total billed GPU-hours** (unless shared-node staging/idle overhead changes).

---

## 2. Environment-Specific Deployment Flows

### 2.1 Google Colab Deployment (Drive-Backed Standalone Notebooks)
1. Upload standalone `notebooks/mlwa/06_*.ipynb`..`15_*.ipynb` (no repo clone needed; `import_cells == [1]`).
2. `_mount_drive_strict()` verifies real `google.colab.drive.mount('/content/drive')` FUSE mount.
3. `stage_asset_with_provenance()` ([`data_contract.py#L89-L241`](../../../experiments/mlwa/data_contract.py#L89-L241)) checks local disk free space (`needed * 1.05`), extracts `native_cropped.zip` from `/content/drive/MyDrive/dr_thesis/inputs/` to `/content/dr_thesis_work/archives/<stem>_<hash16>/`, writes `.archive-complete`, and skips re-extraction on subsequent runs.
4. Outputs (`checkpoint_last.pth`, `checkpoint_best.pth`, `predictions.parquet`, `z.npy`, `COMPLETE.json`) persist atomically directly to Google Drive (`outputs/mlwa_journal/`).

### 2.2 Vast.ai Deployment (Multi-Instance Container Fleet)
1. **Code & Environment**: Clone repo at locked commit `fd34a1d4...` (or run `workflows/mlwa/0X_*.py` CLI scripts directly), install `pyproject.toml` dependencies, and set `DR_ROOT`, `DR_INPUTS`, `DR_WORK=/workspace/work` (local NVMe), `DR_JOURNAL_OUTPUTS=/workspace/outputs`, `DR_PLAN_PATH`, `DR_PLAN_LOCK_PATH`.
2. **Dataset Staging Across Multiple Hosts**: Each rented container downloads/stages `native_cropped.zip` and the 18 LODO CSVs onto its local NVMe (`/workspace/work/`) once at startup (`stage_asset_with_provenance` validates CRC & file sizes against `.archive-complete`).
3. **Recommended Scheduling Order (Budget & Risk Control)**:
   - **Wave 0**: Rent 1 target GPU (e.g., L4/RTX 4090/A100) for 1–2 hours; run `NB06` (`MODE="resource_benchmark"`) on Folds `4` (`eyepacs`, smallest `16,791`) and `1` (`idrid`, largest `46,010`) across `E2_A`, `E2_D`, `E2_FB_A`, and `DIAGNOSTIC_SWEEP_PAIRS` to measure real `s/step` and VRAM.
   - **Wave 1**: Freeze `analysis_plan.md` (`plan.py freeze`) after supervisor sign-off (`APPR-*`).
   - **Wave 2**: Launch `seed=0` across all `6` folds (`24` `E2` units + `12` `E4` units + optional `6` `E2b` units) on `4–6` parallel 1-GPU workers (1 fold or 1 config per worker). Audit initial `seed=0` completion and storage before launching `seeds {1, 2}`.
4. **Failure Recovery & Artifact Sync**:
   - On spot/preemptible interruption, re-launching the exact command resumes from `checkpoint_last.pth` at the last completed epoch boundary after verifying 6 SHA-256 identity fields (`trainer.py#L351-L398`).
   - Completed units carry `COMPLETE.json` with SHA-256 digests for `checkpoint_best.pth`, `checkpoint_params.json`, and `training_history.csv`. Sync completed unit folders (`rsync`/`rclone`) off ephemeral Vast.ai containers to permanent Drive/object storage before terminating instances. (Optionally prune `checkpoint_last.pth` **after** `COMPLETE.json` is verified and backed up, saving `~888 MB/unit`.)
