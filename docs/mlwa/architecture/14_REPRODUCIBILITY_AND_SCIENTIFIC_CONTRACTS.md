# 14 · Reproducibility, Provenance & Scientific Contracts

**Status**: `IMPLEMENTED` / `TESTED` (`analysis_plan.md` currently **`DRAFT`**, `analysis_plan.lock.json` absent)  
**Primary Evidence**: [`experiments/mlwa/plan.py`](../../../experiments/mlwa/plan.py), [`experiments/mlwa/config.py`](../../../experiments/mlwa/config.py), [`experiments/mlwa/constants.py`](../../../experiments/mlwa/constants.py), [`experiments/mlwa/data_contract.py`](../../../experiments/mlwa/data_contract.py), [`experiments/mlwa/trainer.py`](../../../experiments/mlwa/trainer.py), [`docs/mlwa/analysis_plan.md`](../analysis_plan.md)

---

## 1. Frozen-Plan Enforcement Contract (`experiments/mlwa/plan.py`)

- **Current Plan State**: [`docs/mlwa/analysis_plan.md`](../analysis_plan.md#L3-L10) is `**status**: DRAFT` (`base_commit: c3e94a6...`), and `docs/mlwa/analysis_plan.lock.json` **does not exist**.
- **Mode-Based Gate Behavior**:
  - `smoke` (`TEST_ONLY`): Allowed without frozen lock (`allow_test_only=True`).
  - `preflight`, `list_jobs`, `resource_benchmark`: Non-destructive inspection via `inspect_analysis_plan_status()` — **explicitly permits `DRAFT` plans** so GPU/RAM/throughput profiling happens before protocol lock.
  - `production` / `pilot`: Calls `verify_frozen_plan()` (or checks `plan_stat["frozen_verified"]`) and **fails closed** (`RuntimeError`) if `status != FROZEN`, `analysis_plan.lock.json` is missing, or `sha256(analysis_plan.md) != lock["plan_sha256"]`.
- **Freeze Command**:
  ```powershell
  python -m experiments.mlwa.plan freeze docs/mlwa/analysis_plan.md --out docs/mlwa/analysis_plan.lock.json
  ```

---

## 2. Deterministic Identity, Hashes, and Provenance Schemas

1. **Configuration Digest (`JournalExperimentConfig.config_hash`)**: SHA-256 over canonical `json.dumps(..., sort_keys=True)` of `study_id`, `protocol_id`, `run_id`, `experiment`, `config_id`, `fold_id`, `cohort`, `seeds`, `model`, `objective`, `training`, `is_test_only`.
2. **Code Digest (`get_code_identity` / `NOTEBOOK_CODE_SHA256`)**: SHA-256 across `experiments/mlwa/*.py` (when running via repo) or embedded code cells (`NOTEBOOK_CODE_SHA256` inside standalone notebooks).
3. **Manifest & Archive Digests**: Every unit binds `source_train_manifest_sha256`, `source_val_manifest_sha256`, and staged `.archive-complete` CRC/size index hashes.
4. **33-Column Prediction Table Schema (`REQUIRED_PREDICTION_COLUMNS`, `constants.py#L52-L84`)**: Every saved `predictions.parquet`/`.csv` enforces `study_id`, `protocol_id`, `run_id`, `experiment`, `config_id`, `architecture_id`, `head_type`, `objective_id`, `clm_link`, `fold_id`, `cohort`, `seed_train`, `split_role`, `epoch`, `checkpoint_sha256`, `image_key`, `image_id`, `patient_key`, `patient_identity_status`, `y_true`, `p0..p4`, `pred_native`, `s`, `theta0..theta3`, `feature_file`, `feature_row`, `manifest_sha256`, `preprocessing_id`, `schema_version`, `code_sha256`, `plan_sha256`.
5. **Notebook Run Provenance Bundle**: Every execution of `NB06`–`NB15` writes `runtime_config.json`, `resolved_assets.json`, `notebook_provenance.json`, `environment_freeze.txt` (`pip freeze`), and `execution_status.json`.
6. **Feature Bundle (`z.npy` + `z_manifest.json`)**: `save_feature_bundle()` writes `float32` `(N, 512)` embedding array paired with row-aligned `image_key` list and SHA-256 verification.

---

## 3. Protocol Change Governance & Amendment Workflow

| Proposed Change | Scientific / Statistical Impact | Requires Supervisor Approval & Plan Amendment? |
| --- | --- | --- |
| Physical `batch_size != 12` or `grad_accum_steps > 1` | Alters `ContinuousQWKLoss` batch confusion matrix, `BatchNorm2d` stats, and step count/epoch | **YES** (update `analysis_plan.md` §3.1 before `freeze`) |
| Switching `primary_dual_branch` -> `global_resnet50_v1` (`Scenario D`) | Removes `LocalMILBranch` & spatial attention; changes learned $\mathbf{z}$; mandates confirmation runs | **YES** (`APPR-BUDGET-TIER-06`, `APPR-FB-SEEDS-05`) |
| `sampling_policy = "quota_balanced"` | Alters class priors $\pi_j$ and `source_train` sample count (`7k–10k` vs. `16k–46k`) | **YES** (historical compatibility only; invalid for natural E2/E4) |
| Changing `lr`, `weight_decay`, `epochs`, `patience`, QWK `0 -> 0.4` warmup | Changes optimization trajectory and paired factorial comparability | **YES** (must be identical across Cells `A`–`D`, `E2b`, `E4`) |
| Changing `E4` from Softmax (`Option A`) to CLM (`Option B/C/D`) | Changes E4 hypothesis comparator (`E2-A` vs. `E2-C`) and GPU run count | **YES** (`APPR-E4-01`) |
| Counting historical `seed=42` toward confirmation seeds | Violates sampling, CLM numerics, per-epoch `source_val`, and shared-init controls | **PROHIBITED** (`INCOMPATIBLE_WITH_CONFIRMATION_SEEDS`) |
| Opting in `galdran_cost_sensitive_ce` or unblocking `exp_MSE` | Adds `+18` runs each; `exp_MSE` requires primary equation verification first | **YES** (`APPR-OPT-GALDRAN-03`, `APPR-OPT-EXPMSE-04`) |
| Modifying `num_workers`, `pin_memory`, SSD staging, skipping unused fallback patches | Pure hardware/I/O throughput optimization; identical tensors and RNG streams | **NO** (semantics-preserving) |

### Amendment Steps Before Production Lock
1. Record supervisor decisions (`APPR-E4-01` .. `APPR-G2-E6-07`) and real GPU `resource_benchmark` outcome.
2. If any protocol parameter changes (`batch_size`, `Scenario D`, `E4` options), update `docs/mlwa/analysis_plan.md` and `experiments/mlwa/config.py` defaults cleanly while `status: DRAFT`.
3. Run `python -m experiments.mlwa.plan freeze docs/mlwa/analysis_plan.md --out docs/mlwa/analysis_plan.lock.json` and commit the locked hash before launching `MODE = "production"`.
