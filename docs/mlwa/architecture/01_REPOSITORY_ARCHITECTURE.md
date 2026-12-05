# 01 · Repository Architecture & Module Responsibilities

**Status**: `IMPLEMENTED` / `TESTED`  
**Audit Commit**: `fd34a1d4bc7077de4d3f31bd2a38d8796fbf08fc` (`main`)  
**Primary Evidence**: [`pyproject.toml`](../../../pyproject.toml), [`AGENTS.md`](../../../AGENTS.md), [`README.md`](../../../README.md), [`README_MLWA_EXPERIMENTS.md`](../../../README_MLWA_EXPERIMENTS.md)

---

## 1. High-Level Repository Topology

The repository houses three distinct evolutionary layers within a single Python package (`diabetic-retinopathy-grading`, `requires-python >= 3.10`, [`pyproject.toml`](../../../pyproject.toml)) plus archived thesis outputs, SpecKit governance specs, and standalone Colab notebooks:

| Directory / File | File Count | Layer / Role | Authoritative vs. Derivative | Status |
| --- | ---: | --- | --- | --- |
| [`models/`](../../../models/factory.py) | 21 | Modular DMIP neural architectures, attention blocks, streams, heads | **Authoritative** (modular models; reused by MLWA adapters) | `IMPLEMENTED` |
| [`losses/`](../../../losses/qwk.py) | 3 | Differentiable `ContinuousQWKLoss`, `coral_loss`, `corn_loss`, `ordinal_nll_loss` | **Authoritative** (`ContinuousQWKLoss` imported by MLWA) | `IMPLEMENTED` |
| [`data/`](../../../data/datasets.py) | 29 | Dataset downloaders/preppers, FOV mask, patches, LODO splitter, `FundusDualBranchDataset` | **Authoritative** (`FundusDualBranchDataset` wrapped by MLWA) | `IMPLEMENTED` |
| [`training/`](../../../training/trainer.py) | 5 | Historical `DRTrainer`, `DRHeadTrainer`, `build_optimizer`, `build_scheduler`, checkpoints | **Historical** (superseded for MLWA by `experiments/mlwa/trainer.py`) | `IMPLEMENTED` |
| [`evaluation/`](../../../evaluation/metrics.py) | 16 | Legacy metrics, `paired_bootstrap.py`, `camera_ready.py`, `checkpoint_reference/` | **Authoritative** for historical P0/camera-ready replay | `IMPLEMENTED` |
| [`experiments/`](../../../experiments/camera_ready.py) | 24 | Camera-ready CLIs (`camera_ready.py`, `checkpoint_inference.py`, `xai.py`) + **`experiments/mlwa/`** (`18` files) | **Authoritative** for MLWA Journal Extension (`experiments/mlwa/`) | `IMPLEMENTED` |
| [`explainability/`](../../../explainability/gradcam.py) | 5 | `FundusGradCAM`, `MILAttentionSaliency`, IDRiD lesion localization metrics | **Authoritative** (DMIP / camera-ready XAI) | `IMPLEMENTED` |
| [`visualization/`](../../../visualization/paper_figures.py) | 2 | DMIP & camera-ready figure plotting | **Authoritative** (legacy figures) | `IMPLEMENTED` |
| [`utils/`](../../../utils/seed.py) | 5 | Seed, device, I/O, logging helpers | **Authoritative** (`utils.logging` used by `data/`) | `IMPLEMENTED` |
| [`workflows/`](../../../workflows/mlwa/06_journal_preflight_and_pilot.py) | 27 | Percent-cell Python scripts (`dmip/` 5, `camera_ready/` 6, `mlwa/` 16) | **Authoritative for `00`–`05` & `build_notebooks.py`**; **drifted from `tools/mlwa_drivers/` for `06`–`15`** | `IMPLEMENTED` |
| [`notebooks/`](../../../notebooks/mlwa/06_journal_preflight_and_pilot.ipynb) | 27 | Rendered standalone Jupyter/Colab `.ipynb` mirrors of `workflows/` | **Generated derivative** (via [`tools/build_notebooks.py`](../../../tools/build_notebooks.py)) | `TESTED` |
| [`tools/`](../../../tools/build_notebooks.py) | 13 | `build_notebooks.py`, `inline_mlwa_workflows.py`, `build_mlwa_bundle.py`, `mlwa_drivers/` (10 files) | **Build tooling** (`mlwa_drivers/` currently out-of-date vs. `workflows/mlwa/06..15`) | `IMPLEMENTED` |
| [`configs/`](../../../configs/local.example.ps1) | 1 | Local Windows PowerShell env template pointing to external `D:\Github\...` sibling repos | **Example template** (non-authoritative) | `IMPLEMENTED` |
| [`config.py`](../../../config.py), [`paths.py`](../../../paths.py) | 2 | Legacy dataclasses & hardcoded-relative path defaults | **Historical** (note: `DATASET_KEYS` order ≠ `registered_cohorts` order) | `IMPLEMENTED` |
| [`docs/`](../../../docs/VERIFICATION.md) | 17 | Protocol docs, `analysis_plan.md`, audits, registries, verification reports | **Authoritative Governance & Audits** | `IMPLEMENTED` |
| [`result/`](../../../result/README.md) | 3,612 | Completed P0, E0, E1, supplementary, decomposition, figures | **Read-only Executed Thesis Evidence** | `EXECUTED` |
| [`outputs/`](../../../outputs/mlwa_journal_preflight_audit/PREFLIGHT_SUMMARY.json) | 152 | Verification, preflight, smoke, and baseline report outputs | **Mixed Verification / Smoke Artifacts** (zero real GPU training runs) | `EXECUTED` |
| [`dist/`](../../../dist/mlwa_journal_bundle.sha256) | 2 | `mlwa_journal_bundle.zip` + `.sha256` | **Legacy generated bundle** (superseded by standalone notebooks) | `IMPLEMENTED` |
| [`tests/`](../../../tests/test_smoke.py) | 11 | Automated `pytest` regression suites (2,858 lines across 11 files) | **Authoritative Test Suite** | `TESTED` |
| [`specs/`](../../../specs/006-mlwa-coverage-audit-baselines/tasks.md) & [`.specify/`](../../../.specify/memory/constitution.md) | 44 | SpecKit specifications, plans, tasks, draft constitution `v0.1.0-draft` | **Governance & Planning** | `IMPLEMENTED` |

---

## 2. Authoritative vs. Historical vs. Generated Sources

### 2.1 Authoritative Core for MLWA Journal Experiments (`experiments/mlwa/`)
All new MLWA journal experiments (`E2`, `E2b`, `E3`, `E4`, `E5`, `E6`, plus refreshed `E0`/`E1`) are governed by the 17 implementation modules inside [`experiments/mlwa/`](../../../experiments/mlwa/__init__.py):

- **Contracts & Constants**: [`constants.py`](../../../experiments/mlwa/constants.py), [`config.py`](../../../experiments/mlwa/config.py), [`plan.py`](../../../experiments/mlwa/plan.py), [`registry.py`](../../../experiments/mlwa/registry.py), [`data_contract.py`](../../../experiments/mlwa/data_contract.py)
- **Models & Objectives**: [`models_adapters.py`](../../../experiments/mlwa/models_adapters.py), [`objectives.py`](../../../experiments/mlwa/objectives.py), [`brc.py`](../../../experiments/mlwa/brc.py)
- **Training & Runner Utilities**: [`trainer.py`](../../../experiments/mlwa/trainer.py), [`runner_utils.py`](../../../experiments/mlwa/runner_utils.py)
- **Evaluation, Decoders, Probes & Extensions**: [`decoders.py`](../../../experiments/mlwa/decoders.py), [`evaluator.py`](../../../experiments/mlwa/evaluator.py), [`probes.py`](../../../experiments/mlwa/probes.py), [`prior_shift.py`](../../../experiments/mlwa/prior_shift.py), [`generality.py`](../../../experiments/mlwa/generality.py), [`reporting.py`](../../../experiments/mlwa/reporting.py)

### 2.2 Reused Shared Modules (`models/`, `losses/`, `data/`)
`experiments/mlwa/` does **not** duplicate the backbone CNNs, attention layers, or dataset preprocessing; instead it imports and wraps:
- `GlobalBranch` ([`models/streams/global_context.py`](../../../models/streams/global_context.py)), `LocalMILBranch` ([`models/streams/local_mil.py`](../../../models/streams/local_mil.py)), `DualBranchFusion` ([`models/fusion.py`](../../../models/fusion.py)), and attention primitives ([`models/attention/cbam.py`](../../../models/attention/cbam.py), [`non_local.py`](../../../models/attention/non_local.py), [`quadrant_tokens.py`](../../../models/attention/quadrant_tokens.py)).
- `ContinuousQWKLoss` ([`losses/qwk.py`](../../../losses/qwk.py)).
- `FundusDualBranchDataset` ([`data/datasets.py`](../../../data/datasets.py)), which invokes `compute_fov_mask` ([`data/fov.py`](../../../data/fov.py)), `apply_green_channel_ablation` ([`data/preprocessing.py`](../../../data/preprocessing.py)), `get_global_augmentations` ([`data/transforms.py`](../../../data/transforms.py)), and `extract_mil_patches_sliding` ([`data/patches.py`](../../../data/patches.py)).

### 2.3 Parallel / Duplicated Reference Implementation (`evaluation/checkpoint_reference/`)
To load and replay historical DMIP `V2`/`V3` `.pth` checkpoints without `strict=False` mismatches, [`evaluation/checkpoint_reference/`](../../../evaluation/checkpoint_reference/models.py) maintains a frozen copy of the historical classes:
- `models.py`: Defines `DualBranchMILModel` with attribute `self.fusion_layer` (instead of `self.fusion` in [`models/full_model.py`](../../../models/full_model.py)), and `LocalMILBranch` with `eval_patch_chunk_size` attribute defaulting to `32` (with `patch_size=128` docstring saying `128, 128`).
- `losses_and_heads.py`: Defines `CumulativeLinkModelQWKHead` with `clamp(-10.0, 4.0)` and `current_qwk_weight=0.0` (whereas [`models/heads/clm.py`](../../../models/heads/clm.py) uses `clamp(-15.0, 15.0)` and `current_qwk_weight=0.4`).
- `data_loader.py`: Includes an optional `.npz` disk cache (`cache_dir`) for Ben Graham images + valid anchors (`lines 749–791`), which is **absent** in [`data/datasets.py`](../../../data/datasets.py) (`cache_dir` accepted in `__init__` at line 41 but **never read or written** inside `__getitem__`).

### 2.4 Generated Derivatives & Synchronization Drift
- **Synced Pair (`workflows/` <-> `notebooks/`)**: `python tools/build_notebooks.py --check` passes across all `27` script/notebook pairs (`5` DMIP, `6` camera-ready, `16` MLWA).
- **Drifted Generator (`tools/mlwa_drivers/` -> `workflows/mlwa/06..15`)**: Running `python tools/inline_mlwa_workflows.py --check` currently **fails** (`ValueError: Out-of-date standalone workflow: workflows/mlwa/06_journal_preflight_and_pilot.py`). During feature `006`, `workflows/mlwa/06..15_*.py` were regenerated directly while [`tools/mlwa_drivers/`](../../../tools/mlwa_drivers/06_journal_preflight_and_pilot.py) remained at the older `0983a6b` revision. Consequently, **`workflows/mlwa/06..15_*.py` + `experiments/mlwa/` are currently authoritative**, whereas `tools/mlwa_drivers/` and [`dist/mlwa_journal_bundle.zip`](../../../dist/mlwa_journal_bundle.sha256) are stale artifacts.

---

## 3. Dependency Overview

```mermaid
flowchart TB
    subgraph Core["Shared Core Packages"]
        DATA["data/ (datasets, fov, patches, preprocessing, transforms)"]
        MODELS["models/ (streams, attention, fusion, heads, variants)"]
        LOSSES["losses/ (qwk, ordinal)"]
    end

    subgraph Legacy["Historical DMIP & Thesis Layer"]
        TRAIN_LEG["training/ (DRTrainer, DRHeadTrainer)"]
        REF["evaluation/checkpoint_reference/"]
        CR["evaluation/camera_ready.py & experiments/checkpoint_inference.py"]
        WF_LEG["workflows/mlwa/00..05 & workflows/dmip/"]
    end

    subgraph MLWA["MLWA Journal Layer (experiments/mlwa/)"]
        CFG["constants, config, plan, registry"]
        DC["data_contract"]
        MOD_A["models_adapters, objectives, brc"]
        TRN["trainer, runner_utils"]
        EVAL["decoders, evaluator, probes, prior_shift, generality, reporting"]
        WF_JRN["workflows/mlwa/06..15 (self-contained inlined)"]
        NB_JRN["notebooks/mlwa/06..15 (.ipynb mirrors)"]
    end

    DATA --> TRN
    MODELS --> MOD_A
    LOSSES --> MOD_A
    CFG --> TRN
    DC --> TRN
    MOD_A --> TRN
    EVAL --> TRN
    TRN --> WF_JRN
    WF_JRN -->|"tools/build_notebooks.py"| NB_JRN
    REF --> CR
    REF --> WF_LEG
```
