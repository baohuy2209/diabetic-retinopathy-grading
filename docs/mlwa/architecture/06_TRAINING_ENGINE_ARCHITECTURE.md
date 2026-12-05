# 06 · Training Engine Architecture

**Status**: `IMPLEMENTED` / `TESTED` (CPU Smoke & Resume Tests)  
**Primary Evidence**: [`experiments/mlwa/trainer.py`](../../../experiments/mlwa/trainer.py), [`experiments/mlwa/runner_utils.py`](../../../experiments/mlwa/runner_utils.py), [`training/trainer.py`](../../../training/trainer.py), [`training/head_trainer.py`](../../../training/head_trainer.py), [`training/optimization.py`](../../../training/optimization.py)

---

## 1. Authoritative vs. Historical Training Engines

| Feature | MLWA Journal Engine ([`experiments/mlwa/trainer.py`](../../../experiments/mlwa/trainer.py)) | Historical LODO Engine ([`training/trainer.py`](../../../training/trainer.py)) | Historical Pooled Engine ([`training/head_trainer.py`](../../../training/head_trainer.py)) |
| --- | --- | --- | --- |
| **Entry Function / Class** | `train_single_unit(...)` | `DRTrainer.fit(...)` | `DRHeadTrainer.fit(...)` |
| **Used By** | `NB07` (`E2`, `Fallback`), `NB08` (`E2b`), `NB09` (`E4`) | `workflows/dmip/03_pooled_main_model.py`, `05_lodo_component_analysis.py` | `workflows/dmip/04_pooled_head_ablation.py` |
| **Shared Init Control** | `initialize_shared_encoder_state()` + SHA-256 verification | None | None |
| **RNG Stream Isolation** | Separate `model_init_seed`, `data_order_seed`, `aug_seed` | Single global seed (`42`) | Single global seed (`42`) |
| **QWK Warmup** | Symmetric linear `0.0 -> 0.4` over `15` epochs for both Softmax & CLM | `update_qwk_warmup` (`5` epochs default; skipped SoftmaxQWK) | Step/epoch warmup (`5` epochs default) |
| **Checkpoint Selection** | Locked `argmax` Val QWK (tie-break: lower val `base_loss`, earlier epoch) | Native head `preds` Val QWK | Native head `preds` Val QWK |
| **Per-Epoch `source_val` Export** | `source_val_epochs/source_val_epoch_NNN.csv` every epoch | Not saved | Not saved |
| **Resume Granularity** | Atomic **epoch-boundary** (`checkpoint_last.pth` + identity/hash checks) | Epoch-end `save_checkpoint` | Epoch-end `save_checkpoint` |
| **Post-Train Feature Cache** | Restores `checkpoint_best.pth`, exports `z.npy` + `predictions` on `source_train`, `source_val`, `target` | Test eval only | Test eval only |

---

## 2. Detailed MLWA Training Lifecycle (`train_single_unit`)

### 2.1 Configuration, Seeding, and Shared Initialization
1. **Validation**: `cfg.validate()` verifies fold-cohort consistency (`0..5`), head-objective compatibility, and `grad_accum_steps == 1` ([`experiments/mlwa/config.py#L216-L229`](../../../experiments/mlwa/config.py#L216-L229)).
2. **RNG Streams (`RNGStreams.from_seed_train(s)`)** ([`trainer.py#L45-L60`](../../../experiments/mlwa/trainer.py#L45-L60)):
   - `model_init_seed = 10000 + s * 97`
   - `data_order_seed = 20000 + s * 193` (passed to `torch.Generator` on `source_train` `DataLoader`)
   - `aug_seed = 30000 + s * 389` (restored for training loop augmentations)
3. **Shared Encoder Initialization (`initialize_shared_encoder_state`)** ([`trainer.py#L87-L145`](../../../experiments/mlwa/trainer.py#L87-L145)):
   - When `pretrained=True`, preserves ImageNet weights on ResNet-50 and EfficientNet-B0 while deterministically re-initializing `NonLocalBlock2D`, `CBAM`, `QuadrantTokenAggregator`, `GatedAttentionPool`, `DualBranchFusion` (or `proj` for fallback) using `model_init_seed`.
   - Records `initial_shared_encoder_sha256` (`model.shared_encoder_digest()`) so paired Cells `A`–`D` for the same `(fold_id, seed_train)` are verifiably initialized identically.

### 2.2 Optimizer, Scheduler, and Mixed Precision (`AMP`)
- **Optimizer (`build_optimizer_and_scheduler`)** ([`trainer.py#L148-L168`](../../../experiments/mlwa/trainer.py#L148-L168)): `AdamW(lr=1e-4)`, separating `weight_decay=1e-4` from `0.0` for 1D tensors, `.bias`, `"norm"`, and `"bn"` parameters.
- **LR Scheduler**: `CosineAnnealingLR(T_max=30, eta_min=1e-6)`, stepped once per epoch.
- **Mixed Precision (`amp_mode="auto"`)** ([`trainer.py#L372-L375`](../../../experiments/mlwa/trainer.py#L372-L375)):
  - On CUDA with `torch.cuda.is_bf16_supported() == True` (Ampere+ L4/A100/RTX 3090/4090): uses **`bfloat16`** autocast with `GradScaler(enabled=False)`.
  - On older CUDA GPUs (T4 / V100): uses **`float16`** autocast with `GradScaler(enabled=True)`.
  - On CPU or `amp_mode="none"`: runs in FP32.
  - All classification heads (`JournalSoftmaxHead`, `JournalCLMHead`, `JournalCORALHead`, `JournalCORNHead`) and `JournalObjective.compute` explicitly disable autocast (`enabled=False`) and cast tensors to `.float()` (FP32).
- **Gradient Clipping**: `clip_grad_norm_(model.parameters(), 1.0)` (unscaling `GradScaler` first when FP16 is active).

### 2.3 Validation, Early Stopping, Checkpointing & Atomic Resume
- **Epochs & Patience**: Max `30` epochs, early stopping `patience = 15` monitoring `argmax` validation QWK (`cur_qwk > best_qwk + 1e-12`, tie-breaking on lower `val_base_loss`).
- **Atomic Saves (`atomic_torch_save` / `atomic_write_json`)**: Writes to a `.tmp` file with random UUID suffix and swaps via `os.replace`.
- **Saved Unit Artifacts** (under `<output_dir>/<run_id>/<config_id>/fold_<f>_<cohort>/seed_<s>/`):
  - `checkpoint_last.pth`: Full resumable epoch-boundary state (`model`, `optimizer`, `scheduler`, `scaler`, `epoch`, `global_step`, `best_*`, `history`, `rng_states`, `config_hash`, `plan_sha256`, `code_sha256`, `initial_shared_encoder_sha256`).
  - `checkpoint_best.pth`: Weights-only best-epoch state (`weights_only=True` safe on eval reload).
  - `source_val_epochs/source_val_epoch_NNN.csv`: Per-epoch `image_key`, `y_true`, `p0..p4`, plus `s`, `theta0..theta3`.
  - `checkpoint_params.json`, `training_history.csv`, `RUN_STATUS.json`, `COMPLETE.json`.
  - `source_train/`, `source_val/`, and (via `run_single_unit_with_target_and_cleanup` in `NB07`–`NB09`) `target/`: `predictions.parquet` (or `.csv`), `z.npy`, `z_manifest.json` (`cache_features=True`).
- **Resume Verification**: On restart, checks exact equality of `schema_version`, `config_hash`, `plan_sha256`, `code_sha256`, `source_train_manifest_sha256`, and `source_val_manifest_sha256`. Mid-epoch crashes restart cleanly from the last completed epoch boundary.

---

## 3. Training Run Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    participant NB as "NB07/08/09 Driver"
    participant PLAN as "plan.verify_frozen_plan"
    participant DATA as "prepare_real_fold_loaders"
    participant INIT as "initialize_shared_encoder_state"
    participant TRN as "train_single_unit"
    participant TGT as "predict_split (target)"

    NB->>PLAN: Verify FROZEN status & SHA-256 lock
    PLAN-->>NB: plan_sha256
    NB->>DATA: Build natural_source_train, val, target loaders
    DATA-->>NB: loaders, natural_counts, manifest hashes, gen
    NB->>INIT: Re-seed non-pretrained blocks with model_init_seed
    INIT-->>NB: initial_shared_encoder_sha256
    NB->>TRN: Launch epoch loop (max 30, patience 15)
    alt COMPLETE.json exists with matching identity
        TRN-->>NB: Return cached completion
    else checkpoint_last.pth exists
        TRN->>TRN: Verify hashes & restore RNG + optimizer + epoch+1
    end
    loop For each epoch
        TRN->>TRN: Train steps (AMP bf16/fp16, FP32 head/loss, grad_clip=1.0)
        TRN->>TRN: Eval source_val -> write source_val_epoch_NNN.csv
        TRN->>TRN: Update best via argmax QWK & atomic_torch_save(_last, _best)
    end
    TRN->>TRN: Reload checkpoint_best.pth & export source_train/source_val z.npy
    TRN-->>NB: COMPLETE.json
    NB->>TGT: Evaluate held-out target once & export predictions + z.npy
```
