# 04 · Dataset Inventory, LODO Protocol & Data Pipeline Architecture

**Status**: `IMPLEMENTED` / `TESTED` (Synthetic & Local Manifest Audits)  
**Primary Evidence**: [`data/datasets.py`](../../../data/datasets.py), [`data/patches.py`](../../../data/patches.py), [`data/fov.py`](../../../data/fov.py), [`data/preprocessing.py`](../../../data/preprocessing.py), [`data/transforms.py`](../../../data/transforms.py), [`data/lodo.py`](../../../data/lodo.py), [`data/balancing.py`](../../../data/balancing.py), [`experiments/mlwa/data_contract.py`](../../../experiments/mlwa/data_contract.py), [`experiments/mlwa/runner_utils.py`](../../../experiments/mlwa/runner_utils.py)

---

## 1. Six-Cohort Dataset Inventory & Denominator Reconciliation

Six clinical and screening fundus datasets are harmonized onto the 5-class ICDR scale (`0`: No DR, `1`: Mild, `2`: Moderate, `3`: Severe, `4`: Proliferative). Exact cohort definitions and CSV schema mappings appear in [`evaluation/checkpoint_reference/data_loader.py#L40-L89`](../../../evaluation/checkpoint_reference/data_loader.py#L40-L89) and [`config.py#L201-L210`](../../../config.py#L201-L210):

| Fold ID | Canonical Key | Cohort Name | Source CSV & Label Column | Raw Format | Inventory Images | Evaluated LODO Target | Target Grade 3 Support |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: |
| `0` | `aptos` | APTOS 2019 | `aptos/aptos_total.csv` (`diagnosis`) | `.png` | `3,662` | `3,662` | Verified in `result/` |
| `1` | `idrid` | IDRiD | `idrid/idrid_total.csv` (`diagnosis`) | `.jpg` (`4288×2848`) | `516` | `516` | Verified in `result/` |
| `2` | `messidor2` | Messidor-2 | `messidor2preprocess/messidor_data.csv` (`diagnosis`) | `.png` (`1440×960`) | **`1,744`** | **`1,057`** | Verified in `result/` |
| `3` | `ddr` | DDR | `ddr/DR_grading.csv` (`diagnosis`) | `.jpg` (varied) | `12,522` | `12,522` | Verified in `result/` |
| `4` | `eyepacs` | EyePACS (Kaggle) | `zipEyepacs/trainLabels.csv` (`level`) | `.jpeg` (varied) | `35,126` | `35,126` | Verified in `result/` |
| `5` | `deepdrid` | DeepDRiD | `deepdrid/deepdrid_total.csv` (`patient_DR_Level`) | `.jpg` (varied) | `2,000` | `2,000` | Verified in `result/` |
| **Total** | — | **6 Cohorts** | — | — | **`55,570`** | **`54,883`** | **`1,858`** (`VERIFICATION.md`) |

> [!WARNING]
> **Critical Code Ordering Pitfall**: `config.py:DataConfig.registered_cohorts` ([`config.py#L42-L50`](../../../config.py#L42-L50)) lists `["aptos", "ddr", "deepdrid", "idrid", "messidor2", "eyepacs"]` (alphabetical), which differs from the **locked canonical LODO fold order** `["aptos", "idrid", "messidor2", "ddr", "eyepacs", "deepdrid"]` (`0..5`) in [`experiments/mlwa/constants.py#L10-L12`](../../../experiments/mlwa/constants.py#L10-L12) and [`config.py#L210`](../../../config.py#L210). All MLWA modules use `CANONICAL_FOLD_TO_COHORT`.

### 1.1 Explicit Denominator & Identity Reconciliations
- **55,570 vs. 54,883**: Messidor-2 raw inventory has `1,744` images, whereas `fold_2_messidor2_test.csv` evaluates `1,057` gradable/manifest-included images (`-687` difference), yielding `54,883` total LODO target evaluations across 6 folds (`docs/mlwa/implementation_audit.md#L48-L50`, `docs/VERIFICATION.md#L18`).
- **`35,474` Grouping Keys (`legacy_unverified`)**: `parse_patient_and_side` ([`evaluation/checkpoint_reference/data_loader.py#L96-L139`](../../../evaluation/checkpoint_reference/data_loader.py#L96-L139)) namespaces cohort heuristics (`APTOS` 1 image = 1 key; `Messidor-2` date prefix; `DDR` first two hyphen parts; `EyePACS`/`DeepDRiD` prefix before `_`; `IDRiD` suffix after `_`). Because these lack clinical linkage tables, [`experiments/mlwa/data_contract.py#L386-L404`](../../../experiments/mlwa/data_contract.py#L386-L404) marks all records `patient_identity_status = "legacy_unverified"` unless an explicit verified `--patient-map` CSV is supplied.
- **Pooled Metadata**: Separate pooled manifests (`9,079` `train_balanced_metadata.csv` / `train_metadata.csv`, `8,238` `val_metadata.csv`, `8,075` `test_metadata.csv`; `docs/mlwa/implementation_audit.md#L61`) reside externally (`DR_POOLED_METADATA`).

---

## 2. LODO Protocol & Natural vs. Quota Sampling

### 2.1 Historical Quota-Balanced vs. MLWA Natural-Prevalence Splits
In [`data/lodo.py`](../../../data/lodo.py#L109-L221), each fold holds out 100% of one target cohort (`fold_{f}_{cohort}_test.csv`) and splits the remaining 5-cohort pool 85/15 by `patient_key` via `GroupShuffleSplit(random_state=42 + f)`. However:
- **Historical DMIP (`sampling_policy = "quota_balanced"`)**: `fold_{f}_{cohort}_train.csv` was subsampled via `create_balanced_master_pool` / `balance_training_records` ([`data/balancing.py#L12-L59`](../../../data/balancing.py#L12-L59)) to `7,159–10,352` images (`1,500–2,500` target per grade).
- **MLWA Journal (`sampling_policy = "natural_source_train"`)**: [`build_natural_source_train`](../../../experiments/mlwa/data_contract.py#L473-L532) deterministically reconstructs the full 85% source training partition from the union of the 5 non-target `*_test.csv` manifests minus `fold_{f}_{cohort}_val.csv`, verifying zero `image_key` duplicates and zero `patient_key` overlap with `source_val`:

| Fold | Held-Out Target | `quota_train` | `source_val` | Reconstructed `natural_source_train` | Natural Ratio | Grade 0..4 Counts (`natural_source_train`) |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| `0` | `aptos` | `9,202` | `7,891` | **`43,330`** | `84.6%` | `{28281, 3068, 9005, 1373, 1603}` |
| `1` | `idrid` | `10,352` | `8,357` | **`46,010`** | `84.6%` | `{29747, 3383, 9623, 1476, 1781}` |
| `2` | `messidor2` | `9,786` | `8,143` | **`45,683`** | `84.9%` | `{29444, 3258, 9643, 1503, 1835}` |
| `3` | `ddr` | `8,224` | `6,560` | **`35,801`** | `84.5%` | `{24525, 2866, 5981, 1360, 1069}` |
| `4` | `eyepacs` | `7,159` | `2,966` | **`16,791`** | `85.0%` | `{7982, 1345, 5351, 856, 1257}` |
| `5` | `deepdrid` | `8,543` | `7,990` | **`44,893`** | `84.9%` | `{29222, 3124, 9577, 1254, 1716}` |

*(Source: [`docs/mlwa/implementation_audit.md#L53-L58`](../implementation_audit.md#L53-L58); verified in `outputs/mlwa_journal_preflight_audit/lodo_manifest_audit.json`.)*

---

## 3. End-to-End Data Loading Pipeline & Compute Attribution

Trace from storage to GPU forward pass in MLWA training (`prepare_real_fold_loaders`, [`experiments/mlwa/runner_utils.py#L251-L317`](../../../experiments/mlwa/runner_utils.py#L251-L317)):

```text
Storage (Drive ZIP / SSD staged dir)
  ──[CPU: zipfile/shutil in data_contract.stage_asset_with_provenance]──▶ Local SSD (DR_WORK/archives/)
  ──[CPU worker: cv2.imread + BGR2RGB in FundusDualBranchDataset.__getitem__]──▶ Raw RGB (H, W, 3)
  ──[CPU worker: compute_fov_mask (GaussianBlur + Otsu + morph close/open + CC + erode 15px)]──▶ FOV Mask
  ──[CPU worker: apply_green_channel_ablation (bilateralFilter d=9 + GaussianBlur sigma=30 + addWeighted)]──▶ Ben Graham RGB
  ──[CPU worker: Albumentations global_transform (Resize 512x512 + train flips/rot90/Affine/BC)]──▶ global_img (3, 512, 512) uint8
  ──[CPU worker: extract_mil_patches_sliding (128x128, stride 96, K=64 train / <=256 eval)]──▶ local_patches (K, 3, 128, 128) uint8
  ──[CPU main/worker IPC: pad_collate_fn]──▶ Zero-padded uint8 batch + patch_mask (B, K_max) bool
  ──[PCIe H2D: .to(device) in trainer.py]──▶ GPU VRAM
  ──[GPU: _normalize_batch_u8 (div 255, ImageNet mean/std)]──▶ Float32 normalized tensor -> Model.forward()
```

### 3.1 Critical Pipeline Bottleneck Findings (`IMPLEMENTED` Audit)
1. **Repeated CPU Preprocessing on Every Epoch (`HIGH` Bottleneck)**:
   - `FundusDualBranchDataset.__init__` ([`data/datasets.py#L41-L52`](../../../data/datasets.py#L41-L52)) accepts `cache_dir`, **but `cache_dir` is dead code** (never referenced in `__getitem__`), and `ManifestDualBranchAdapter` ([`experiments/mlwa/runner_utils.py#L103-L113`](../../../experiments/mlwa/runner_utils.py#L103-L113)) never passes `cache_dir`.
   - Therefore, on **every epoch** of a 30-epoch run (up to `46,010 × 30 = 1.38M` image reads on Fold 1), the CPU re-decodes the image, runs `cv2.bilateralFilter(d=9)`, `cv2.GaussianBlur(sigma=30)`, Otsu + connected-component morphology, and crops 64–256 patches from scratch!
   - By contrast, [`evaluation/checkpoint_reference/data_loader.py#L749-L791`](../../../evaluation/checkpoint_reference/data_loader.py#L749-L791) implemented `.npz` disk caching of `processed_np` + `valid_anchors`.
2. **Fallback Model Pays Full Local-Patch Extraction CPU Cost (`CRITICAL` Waste)**:
   - `prepare_real_fold_loaders` ([`runner_utils.py#L295-L309`](../../../experiments/mlwa/runner_utils.py#L295-L309)) unconditionally uses `ManifestDualBranchAdapter` -> `FundusDualBranchDataset` and `pad_collate_fn` **even when `cfg.model.architecture_id == "global_resnet50_v1"`**.
   - Thus, `global_resnet50_v1` fallback currently extracts `64 × 128 × 128` patches per training image (`1,048,576` pixels, `4×` global area) and collates `(B, 64, 3, 128, 128)` `uint8` tensors on CPU—only for `JournalGlobalResNet50Encoder.forward()` ([`models_adapters.py#L309-L320`](../../../experiments/mlwa/models_adapters.py#L309-L320)) to discard `local_patches` and `patch_mask`!
3. **DataLoader Defaults**:
   - `DATALOADER_NUM_WORKERS = 0` and `PIN_MEMORY = False` by default in notebook config cells (`06`–`09`), with `persistent_workers = True` enabled whenever `num_workers > 0` ([`runner_utils.py#L304-L305`](../../../experiments/mlwa/runner_utils.py#L304-L305)).
   - `uint8` IPC collation reduces host-to-device and shared-memory (`shm`) bandwidth by `4×` vs. `float32` (`(12, 64, 3, 128, 128)` `uint8` = `37.75 MiB/batch` vs. `150.99 MiB/batch` in `float32`).
