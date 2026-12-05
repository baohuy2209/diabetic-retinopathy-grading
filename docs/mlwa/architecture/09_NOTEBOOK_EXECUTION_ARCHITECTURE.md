# 09 · Notebook Execution Architecture & Workflow Sync Audit

**Status**: `IMPLEMENTED` / `TESTED` (`build_notebooks.py --check` passes `27/27`; `inline_mlwa_workflows.py --check` **FAILS** due to stale `tools/mlwa_drivers/`)  
**Primary Evidence**: [`tools/build_notebooks.py`](../../../tools/build_notebooks.py), [`tools/inline_mlwa_workflows.py`](../../../tools/inline_mlwa_workflows.py), [`workflows/mlwa/`](../../../workflows/mlwa/06_journal_preflight_and_pilot.py), [`notebooks/mlwa/`](../../../notebooks/mlwa/06_journal_preflight_and_pilot.ipynb), [`tests/test_mlwa_notebook06_colab_refactor.py`](../../../tests/test_mlwa_notebook06_colab_refactor.py)

---

## 1. Complete 27-Notebook Inventory

### 1.1 Historical DMIP (`notebooks/dmip/`, 5 Notebooks)
Rendered from `workflows/dmip/` via `build_notebooks.py`; rely on local repository imports (`models/`, `data/`, `training/`):
- `01_generate_lodo_manifests.ipynb` (`15` cells): Generate 6-fold LODO CSV manifests (`data/lodo.py`).
- `02_prepare_pooled_data.ipynb` (`15` cells): Prepare pooled train/val/test metadata (`data/splits.py`, `balancing.py`).
- `03_pooled_main_model.ipynb` (`19` cells): Train & evaluate pooled dual-branch model (`DRTrainer`).
- `04_pooled_head_ablation.ipynb` (`21` cells): Train & compare 5 heads on `ResNet50AblationModel` (`DRHeadTrainer`).
- `05_lodo_component_analysis.ipynb` (`27` cells): Train & evaluate `V0`–`V3` across 6 LODO folds.

### 1.2 Camera-Ready Audit (`notebooks/camera_ready/`, 6 Notebooks)
Rendered from `workflows/camera_ready/`; read-only audit & figure notebooks:
- `01_archived_predictions.ipynb` (`19` cells), `02_checkpoint_inference.ipynb` (`18` cells), `03_idrid_localization.ipynb` (`19` cells), `04_patient_cluster.ipynb` (`15` cells), `05_l4_fold_audit.ipynb` (`19` cells), `06_publication_figures.ipynb` (`17` cells).

### 1.3 Graduation Thesis Extensions (`notebooks/mlwa/00..05`, 6 Notebooks — Read-Only)
- `00_P0_historical_reproduction.ipynb` (`54` cells): Standalone P0 FP32 replay (`result/p0_fp32_main_lodo_v1`).
- `01_E0_decision_optimization_resume_v2.ipynb` (`25` cells): Standalone single-seed E0 (`result/p0_fp32_main_lodo_v1_e0_resume_v2`).
- `02_E1_representation_probes_resume_v2.ipynb` (`25` cells): Standalone single-seed E1 (`result/p0_fp32_main_lodo_v1_e1_resume_v2`).
- `03_thesis_supplementary_analyses.ipynb` (`43` cells): Section 4.3 checks `A`–`G`.
- `04_generate_thesis_figures.ipynb` (`31` cells): Overleaf thesis PDF/PNG figures.
- `05_within1_transition_decomposition.ipynb` (`33` cells): Paired 54,883-image transition decomposition.

### 1.4 MLWA Journal Notebooks (`notebooks/mlwa/06..15`, 10 Standalone Colab Notebooks)

All `06`–`15` notebooks enforce `import_cells == [1]` (single Master Import Cell), default `MODE = "smoke"` (`MOUNT_DRIVE_FOR_SMOKE = True`), zero local repo imports, and matching `NOTEBOOK_CODE_SHA256`:

| NB | Filename | Cells | Modes Supported | Default Device / Compute | Output Subdir (under `DR_OUTPUTS`) |
| --- | --- | ---: | --- | --- | --- |
| `06` | `06_journal_preflight_and_pilot.ipynb` | `46` | `smoke`, `dry_run`, `list_jobs`, `preflight`, `resource_benchmark`, `pilot`, `production` | CPU (`smoke`/`preflight`) / CUDA (`benchmark`/`pilot`) | `mlwa_journal/06_preflight_and_pilot` (or `_TEST_ONLY` / `_benchmarks`) |
| `07` | `07_E2_factorial_training.ipynb` | `51` | `smoke`, `list_jobs`, `preflight`, `resource_benchmark`, `production` | CUDA GPU (`auto`) | `mlwa_journal/07_E2_factorial` (`fallback_global_resnet50/` if fallback) |
| `08` | `08_E2b_link_ablation.ipynb` | `51` | `smoke`, `list_jobs`, `preflight`, `resource_benchmark`, `production` | CUDA GPU (`auto`) | `mlwa_journal/08_E2b_link_ablation` |
| `09` | `09_E4_imbalance_baselines.ipynb` | `51` | `smoke`, `list_jobs`, `preflight`, `resource_benchmark`, `production` | CUDA GPU (`auto`) | `mlwa_journal/09_E4_imbalance` |
| `10` | `10_pooled_heads_completion.ipynb` | `35` | `smoke`, `list_jobs`, `preflight`, `resource_benchmark`, `production` | CPU audit / GPU eval | `mlwa_journal/10_pooled_heads` |
| `11` | `11_journal_decoders_and_probes.ipynb` | `35` | `smoke`, `list_jobs`, `preflight`, `resource_benchmark`, `production` | CPU | `mlwa_journal/11_decoders_and_probes` |
| `12` | `12_E3_bounded_residual.ipynb` | `39` | `smoke`, `list_jobs`, `preflight`, `resource_benchmark` (**no `production`**) | CPU / light GPU | `mlwa_journal/12_E3_brc` |
| `13` | `13_E5_unlabelled_prior_adaptation.ipynb` | `35` | `smoke`, `list_jobs`, `preflight`, `resource_benchmark`, `production` (requires `ENABLE_E5=True`) | CPU | `mlwa_journal/13_E5_prior_adaptation` |
| `14` | `14_E6_generality.ipynb` | `29` | `smoke`, `list_jobs`, `preflight`, `resource_benchmark` (**no `production`**) | CPU gate audit | `mlwa_journal/14_E6_generality` |
| `15` | `15_journal_reports.ipynb` | `37` | `smoke`, `list_jobs`, `preflight`, `resource_benchmark`, `production` | CPU | `mlwa_journal/15_journal_reports` |

> [!NOTE]
> **`freeze_plan` Mode**: None of notebooks `06`–`15` expose a `MODE = "freeze_plan"` option; freezing `analysis_plan.md` is intentionally an explicit CLI action (`python -m experiments.mlwa.plan freeze docs/mlwa/analysis_plan.md --out docs/mlwa/analysis_plan.lock.json`) so notebooks can never silently mutate or freeze protocol governance.

---

## 2. Standalone Notebook Generation & Drift Audit

1. **Authoritative Sync (`workflows/` -> `notebooks/`)**: [`tools/build_notebooks.py`](../../../tools/build_notebooks.py) parses `# %%` percent-cells, computes `NOTEBOOK_CODE_SHA256` over all code cells (excluding the hash cell itself), compiles every code cell, and writes `.ipynb` JSON. **Verified PASS** (`Checked 27 Python/notebook pairs`).
2. **Stale Generator Drift (`tools/mlwa_drivers/` -> `workflows/mlwa/06..15`)**: [`tools/inline_mlwa_workflows.py`](../../../tools/inline_mlwa_workflows.py) originally generated `workflows/mlwa/06..15_*.py` by inlining transitive dependencies from `tools/mlwa_drivers/`. During feature `006`, `workflows/mlwa/06..15_*.py` were refactored directly (to enforce single Master Import Cell and 5-mode parity) while `tools/mlwa_drivers/` was left at commit `0983a6b`. Running `python tools/inline_mlwa_workflows.py --check` currently **fails** (`ValueError: Out-of-date standalone workflow: workflows/mlwa/06_journal_preflight_and_pilot.py`). Running `inline_mlwa_workflows.py` without `--check` would **overwrite and break** the refactored `06`–`15` workflows!

---

## 3. Notebook Dependency Flow

```mermaid
flowchart TD
    PLAN["CLI: python -m experiments.mlwa.plan freeze"] -->|"analysis_plan.lock.json"| NB07
    NB06["NB06 Preflight & Unified Benchmarker"] -->|"Asset/Manifest/VRAM Validation"| NB07["NB07 E2 Factorial (or Fallback)"]
    NB06 --> NB08["NB08 E2b CLM(logit)"]
    NB06 --> NB09["NB09 E4 Baselines"]
    NB06 --> NB10["NB10 Pooled 5-Head (PENDING_ASSETS)"]
    NB07 -->|"E2-D checkpoints"| NB08
    NB07 -->|"E2-A checkpoints"| NB09
    NB07 --> NB11["NB11 Multi-Seed E0 & E1"]
    NB08 --> NB11
    NB09 --> NB11
    NB11 -->|"H3 Gate Check"| NB12["NB12 E3 BRC (Gate Closed)"]
    NB07 --> NB13["NB13 E5 Prior Adaptation (Opt-In)"]
    NB11 -->|"G2 Gate Check"| NB14["NB14 E6 Generality (Gate Only)"]
    NB10 --> NB15["NB15 Journal Reports"]
    NB11 --> NB15
    NB12 --> NB15
    NB13 --> NB15
    NB14 --> NB15
```
