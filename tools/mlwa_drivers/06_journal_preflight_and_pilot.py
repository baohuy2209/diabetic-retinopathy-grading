# %% [markdown]
# # 1. Notebook 06 · MLWA Journal Preflight, Asset Audit & Pilot Profiler
#
# Standalone Google Colab and local workflow for MLWA journal preflight checks,
# Notebook 00-compatible asset staging, historical P0 validation, real DataLoader
# inspection, and protocol-faithful GPU pilot profiling (`E2_D_clm_cloglog_nll_qwk`,
# Folds 4 & 1).
#
# - **Smoke mode** (`MODE = "smoke"`): Offline `TEST_ONLY` synthetic verification.
# - **Preflight mode** (`MODE = "preflight"`): Evidence-based asset, manifest, P0,
#   pooled-head, and analysis-plan audit (non-destructive).
# - **Pilot mode** (`MODE = "pilot"`): Requires real images, all 18 canonical LODO
#   manifests, a frozen `analysis_plan.md` + `analysis_plan.lock.json`, and a CUDA GPU.

# %%
NOTEBOOK_CODE_SHA256 = '0000000000000000000000000000000000000000000000000000000000000000'

# %% [markdown]
# ## 2. Environment Bootstrap and Dependency Setup

# %%
import importlib.util
import os
import platform
import subprocess
import sys
from pathlib import Path

IN_COLAB: bool = (
    'COLAB_RELEASE_TAG' in os.environ
    or 'COLAB_BACKEND_VERSION' in os.environ
    or 'google.colab' in sys.modules
)


def _running_in_notebook() -> bool:
    if 'ipykernel' not in sys.modules and 'google.colab' not in sys.modules:
        return False
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and ip.__class__.__name__ != 'TerminalInteractiveShell'
    except Exception:
        return False


def _ensure_missing_dependencies() -> dict:
    """Install only missing PyPI dependencies without altering preinstalled PyTorch/CUDA/NumPy/OpenCV."""
    # Core stack checked gently; never force-upgrade torch/torchvision/numpy/cv2 in Colab.
    required_pkgs = {
        'numpy': 'numpy',
        'pandas': 'pandas',
        'scipy': 'scipy',
        'sklearn': 'scikit-learn',
        'pyarrow': 'pyarrow',
        'tqdm': 'tqdm',
        'PIL': 'Pillow',
        'albumentations': 'albumentations',
        'cv2': 'opencv-python-headless',
        'torch': 'torch',
        'torchvision': 'torchvision',
    }
    missing = [pkg for mod, pkg in required_pkgs.items() if importlib.util.find_spec(mod) is None]
    installed_now = []
    if missing and IN_COLAB:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', *missing])
        installed_now = list(missing)
    elif missing:
        raise ImportError(
            f'Missing required Python packages in local environment: {missing}. '
            'Install them in your environment before running Notebook 06.'
        )
    return {'missing_installed': installed_now, 'in_colab': IN_COLAB}


_BOOTSTRAP_INFO = _ensure_missing_dependencies() if (__name__ == '__main__' or _running_in_notebook()) else {'missing_installed': [], 'in_colab': IN_COLAB}

# %% [markdown]
# ## 3. Master Imports

# %%
import argparse
import gc
import hashlib
import json
import logging
import math
import random
import re
import shutil
import time
import warnings
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from uuid import uuid4

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from PIL import Image
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score, roc_curve
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

try:
    from IPython.display import display
except Exception:
    def display(obj: Any) -> None:
        print(obj)

if not hasattr(A, 'Affine') or not hasattr(A, 'RandomBrightnessContrast') or not hasattr(A, 'Resize'):
    raise RuntimeError(
        f'Incompatible Albumentations version ({getattr(A, "__version__", "unknown")}): '
        'expected Resize, Affine, and RandomBrightnessContrast.'
    )

_RUNTIME_ENV_VERSIONS = {
    'python': platform.python_version(),
    'platform': platform.platform(),
    'numpy': getattr(np, '__version__', 'unknown'),
    'pandas': getattr(pd, '__version__', 'unknown'),
    'torch': getattr(torch, '__version__', 'unknown'),
    'torchvision': getattr(__import__('torchvision'), '__version__', 'unknown'),
    'cuda_available': bool(torch.cuda.is_available()),
    'cuda_device_count': int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    'cuda_device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    'cv2': getattr(cv2, '__version__', 'unknown'),
    'albumentations': getattr(A, '__version__', 'unknown'),
}
print('Runtime environment versions:', json.dumps(_RUNTIME_ENV_VERSIONS, indent=2))

# %% [markdown]
# ## 4. Runtime Configuration and Execution Mode

# %%
# Single authoritative execution mode for notebook runs:
#   "smoke"     : Offline TEST_ONLY CPU check on synthetic fixtures (no Drive or frozen plan needed)
#   "preflight" : Non-destructive audit of LODO manifests, images, P0 cache, pooled assets & plan
#   "pilot"     : Real-asset GPU profiling on Fold 4 (EyePACS) and Fold 1 (IDRiD) under frozen plan
#   "list_jobs" : Print expanded MLWA job matrix summary
#   "dry_run"   : Resolve and validate paths/configuration without staging or training
MODE: str = os.environ.get('DR_NOTEBOOK_MODE', 'smoke')
RUN_TAG: Optional[str] = os.environ.get('DR_RUN_TAG') or None  # Optional custom subfolder tag inside mode directory
OUTPUT_DIR: Optional[str] = (
    os.environ.get('DR_SMOKE_DIR')
    if MODE == 'smoke' and os.environ.get('DR_SMOKE_DIR')
    else os.environ.get('DR_OUTPUT_DIR')
) or None  # Optional explicit full output directory override

# Optional explicit path overrides (None lets Notebook 00 / Colab defaults and DR_* env vars apply)
THESIS_ROOT_OVERRIDE: Optional[str] = None
INPUTS_OVERRIDE: Optional[str] = None
OUTPUTS_OVERRIDE: Optional[str] = None
WORK_OVERRIDE: Optional[str] = None
IMAGE_SOURCE_OVERRIDE: Optional[str] = None
FOLD_SOURCE_OVERRIDE: Optional[str] = None
CHECKPOINT_SOURCE_OVERRIDE: Optional[str] = None
IMAGE_ROOT_OVERRIDE: Optional[str] = None
MANIFEST_ROOT_OVERRIDE: Optional[str] = None
PATIENT_MAP_OVERRIDE: Optional[str] = None
P0_RUN_OVERRIDE: Optional[str] = None
PLAN_PATH_OVERRIDE: Optional[str] = None
PLAN_LOCK_PATH_OVERRIDE: Optional[str] = None
POOLED_CHECKPOINTS_OVERRIDE: Optional[str] = None
POOLED_METADATA_OVERRIDE: Optional[str] = None

# Colab & profiling operational settings
MOUNT_DRIVE_FOR_SMOKE: bool = False
STAGE_DRIVE_DIR_TO_SSD: bool = False  # Copy already-extracted Drive folders onto local SSD before pilot
SHOW_PROGRESS: bool = True
DATALOADER_NUM_WORKERS: int = 2 if IN_COLAB else 0
PIN_MEMORY: bool = bool(torch.cuda.is_available())
PILOT_WARMUP_STEPS: int = 1
PILOT_PROFILE_STEPS: int = 4
ALLOW_CPU_PILOT_DIAGNOSTIC: bool = os.environ.get('DR_ALLOW_CPU_PILOT_DIAGNOSTIC', '0').lower() in ('1', 'true', 'yes')  # Never silently fall back to CPU during real GPU pilot

VALID_NOTEBOOK_MODES = ('smoke', 'preflight', 'pilot', 'list_jobs', 'dry_run')
if MODE not in VALID_NOTEBOOK_MODES:
    raise ValueError(f"Unsupported MODE='{MODE}'. Expected one of {VALID_NOTEBOOK_MODES}.")

# %% [markdown]
# ## 5. Google Drive Initialization

# %%
def mount_google_drive_if_needed(mode: str = MODE, mount_for_smoke: bool = MOUNT_DRIVE_FOR_SMOKE) -> bool:
    """Mount Google Drive conditionally in Colab without breaking local execution or smoke mode."""
    if not IN_COLAB:
        return False
    if mode == 'smoke' and not mount_for_smoke:
        return Path('/content/drive/MyDrive').is_dir()
    if not Path('/content/drive/MyDrive').is_dir():
        from google.colab import drive
        drive.mount('/content/drive')
    return Path('/content/drive/MyDrive').is_dir()


if __name__ == '__main__' and _running_in_notebook():
    _DRIVE_MOUNTED = mount_google_drive_if_needed(MODE, MOUNT_DRIVE_FOR_SMOKE)
else:
    _DRIVE_MOUNTED = False

# %% [markdown]
# ## 6. Runtime Path Resolution

# %% [embedded-runtime-paths]
# Path helpers from experiments.mlwa.constants are placed here automatically when inlined.

# %%
from experiments.mlwa.constants import (
    CANONICAL_FOLD_TO_COHORT,
    COHORT_ORDER,
    PROB_COLS,
    REQUIRED_PREDICTION_COLUMNS,
    SCHEMA_VERSION,
    STATUS_COMPLETE,
    STATUS_FAILED,
    STATUS_PENDING_ASSETS,
    STATUS_PREFLIGHT_OK,
    STATUS_RUNNING,
    STATUS_TEST_ONLY,
    THETA_COLS,
    TIE_TOL,
    find_optional_repo_root,
    find_repo_root,
    is_colab_runtime,
    resolve_runtime_paths,
)
from experiments.mlwa.config import JournalExperimentConfig, ModelSpec, ObjectiveSpec, SeedConfig, TrainingSpec
from experiments.mlwa.data_contract import (
    CANONICAL_MANIFEST_FILENAMES,
    atomic_write_json,
    audit_lodo_manifests,
    audit_p0_cache_status,
    build_natural_source_train,
    containing,
    discover_manifest_root,
    find_unique_root,
    normalize_manifest_df,
    object_hash,
    read_manifest,
    relative_image_path,
    resolve_assets,
    sha256_file,
    stage_archive_safe,
    stage_asset_with_provenance,
    validate_p0_cache,
    verify_images_readable,
)
from experiments.mlwa.models_adapters import JournalGradingModel, PooledResNet50StemProjAdapter
from experiments.mlwa.objectives import JournalObjective
from experiments.mlwa.plan import inspect_analysis_plan_status, verify_frozen_plan
from experiments.mlwa.registry import build_expanded_job_matrix, write_registry_artifacts
from experiments.mlwa.runner_utils import (
    SyntheticDRDataset,
    get_code_identity,
    pad_collate_fn,
    prepare_real_fold_loaders,
    run_real_dataloader_sanity_check,
)
from experiments.mlwa.trainer import run_pilot_profile


def build_notebook_runtime_config(
    mode: str = MODE,
    explicit_output_dir: Optional[str] = OUTPUT_DIR,
    run_tag: Optional[str] = RUN_TAG,
) -> Dict[str, Any]:
    """Resolve and record runtime configuration following Notebook 00 Colab/Drive defaults."""
    explicit_overrides = {
        'dr_root': THESIS_ROOT_OVERRIDE,
        'inputs': INPUTS_OVERRIDE,
        'outputs': OUTPUTS_OVERRIDE,
        'work': WORK_OVERRIDE,
        'images': IMAGE_SOURCE_OVERRIDE,
        'folds': FOLD_SOURCE_OVERRIDE,
        'checkpoints': CHECKPOINT_SOURCE_OVERRIDE,
        'image_root_override': IMAGE_ROOT_OVERRIDE,
        'manifest_root_override': MANIFEST_ROOT_OVERRIDE,
        'patient_map': PATIENT_MAP_OVERRIDE,
        'p0_run': P0_RUN_OVERRIDE,
        'plan_path': PLAN_PATH_OVERRIDE,
        'plan_lock_path': PLAN_LOCK_PATH_OVERRIDE,
        'pooled_checkpoints': POOLED_CHECKPOINTS_OVERRIDE,
        'pooled_metadata': POOLED_METADATA_OVERRIDE,
    }
    paths = resolve_runtime_paths(explicit_overrides=explicit_overrides)
    if explicit_output_dir is not None:
        base_out = Path(explicit_output_dir).expanduser().resolve()
    else:
        sub_name = f'smoke_TEST_ONLY_{run_tag}' if (mode == 'smoke' and run_tag) else (
            'smoke_TEST_ONLY' if mode == 'smoke' else (f'{mode}_{run_tag}' if run_tag else mode)
        )
        base_out = Path(paths['journal_output']).resolve() / sub_name

    return {
        'mode': mode,
        'run_tag': run_tag,
        'in_colab': paths['in_colab'],
        'drive_mounted': _DRIVE_MOUNTED,
        'optional_repo_root': str(paths['optional_repo_root']) if paths['optional_repo_root'] is not None else None,
        'thesis_root': str(paths['thesis_root']),
        'inputs': str(paths['inputs']),
        'outputs': str(paths['outputs']),
        'work': str(paths['work']),
        'image_source': str(paths['image_source']),
        'fold_source': str(paths['fold_source']),
        'checkpoint_source': str(paths['checkpoint_source']),
        'reference_path': str(paths['reference_path']) if paths['reference_path'] is not None else None,
        'patient_map': str(paths['patient_map']) if paths['patient_map'] is not None else None,
        'p0_run_id': paths['p0_run_id'],
        'p0_run': str(paths['p0_run']),
        'pooled_checkpoints': str(paths['pooled_checkpoints']),
        'pooled_metadata': str(paths['pooled_metadata']),
        'plan_path': str(paths['plan_path']),
        'plan_lock_path': str(paths['plan_lock_path']),
        'image_root_override': str(paths['image_root_override']) if paths['image_root_override'] is not None else None,
        'manifest_root_override': str(paths['manifest_root_override']) if paths['manifest_root_override'] is not None else None,
        'journal_output': str(paths['journal_output']),
        'mode_output_dir': str(base_out),
        'stage_drive_dir_to_ssd': bool(STAGE_DRIVE_DIR_TO_SSD),
        'dataloader_num_workers': int(DATALOADER_NUM_WORKERS),
        'pin_memory': bool(PIN_MEMORY),
        'pilot_warmup_steps': int(PILOT_WARMUP_STEPS),
        'pilot_profile_steps': int(PILOT_PROFILE_STEPS),
        'allow_cpu_pilot_diagnostic': bool(ALLOW_CPU_PILOT_DIAGNOSTIC),
    }


if __name__ == '__main__' and _running_in_notebook():
    RUNTIME_CONFIG = build_notebook_runtime_config(MODE, OUTPUT_DIR, RUN_TAG)
    print('Resolved runtime configuration:')
    print(json.dumps(RUNTIME_CONFIG, indent=2))

# %% [markdown]
# ## 7–11. Embedded Domain Modules (Populated Automatically for Standalone Notebooks)

# %% [embedded-modules]
# Standalone module cells for Sections 7-11 are injected here by tools/inline_mlwa_workflows.py.

# %% [markdown]
# ## 12. Real Asset Staging and Validation

# %%
def _audit_pooled_metadata_dir(pooled_metadata_dir: Optional[Path]) -> Dict[str, Any]:
    """Audit optional pooled 5-head metadata files if a directory is supplied."""
    expected_files = ('train_balanced_metadata.csv', 'val_metadata.csv', 'test_metadata.csv')
    if pooled_metadata_dir is None:
        return {'status': 'NOT_CONFIGURED', 'dir': None, 'files': {}}
    mdir = Path(pooled_metadata_dir).expanduser().resolve()
    if not mdir.is_dir():
        return {'status': STATUS_PENDING_ASSETS, 'dir': str(mdir), 'reason': 'Directory not found.', 'files': {}}

    file_reports: Dict[str, Any] = {}
    all_ok = True
    seen_keys: Dict[str, set] = {}
    for fn in expected_files:
        fp = mdir / fn
        if not fp.is_file():
            all_ok = False
            file_reports[fn] = {'exists': False}
            continue
        df = pd.read_csv(fp, dtype={'image_id': str, 'patient_id': str})
        has_req = {'image_id', 'diagnosis'}.issubset(df.columns) and not df[['image_id', 'diagnosis']].isna().any().any()
        if not has_req:
            all_ok = False
        if 'image_id' in df.columns and 'dataset_key' in df.columns:
            seen_keys[fn] = set(df['dataset_key'].astype(str) + '::' + df['image_id'].astype(str))
        else:
            seen_keys[fn] = set(df['image_id'].astype(str)) if 'image_id' in df.columns else set()
        file_reports[fn] = {'exists': True, 'rows': int(len(df)), 'sha256': sha256_file(fp), 'valid_schema': bool(has_req)}

    overlap_pairs = {}
    if all(fn in seen_keys for fn in expected_files):
        for a, b in [('train_balanced_metadata.csv', 'val_metadata.csv'), ('train_balanced_metadata.csv', 'test_metadata.csv'), ('val_metadata.csv', 'test_metadata.csv')]:
            ov = len(seen_keys[a] & seen_keys[b])
            overlap_pairs[f'{a}__vs__{b}'] = ov
            if ov > 0:
                all_ok = False

    return {
        'status': 'VALIDATED' if all_ok else 'INCOMPLETE_OR_INVALID',
        'dir': str(mdir),
        'files': file_reports,
        'split_image_key_overlaps': overlap_pairs,
    }


def _audit_pooled_checkpoints_dir(pooled_checkpoints_dir: Optional[Path]) -> Dict[str, Any]:
    """Strict audit of optional pooled 5-head checkpoints (requires strict load + trained epochs)."""
    head_filenames = {
        'Softmax_CE': ('resnet50_softmax_ce_best.pth', 'softmax_ce_best.pth'),
        'Softmax_QWK': ('resnet50_softmax_qwk_best.pth', 'softmax_qwk_best.pth'),
        'CORAL': ('resnet50_coral_best.pth', 'coral_best.pth'),
        'CORN': ('resnet50_corn_best.pth', 'corn_best.pth'),
        'CLM_QWK': ('resnet50_clm_qwk_best.pth', 'clm_qwk_best.pth'),
    }
    if pooled_checkpoints_dir is None:
        return {'status': 'NOT_CONFIGURED', 'dir': None, 'checkpoints': {}}
    cdir = Path(pooled_checkpoints_dir).expanduser().resolve()
    if not cdir.is_dir():
        return {'status': STATUS_PENDING_ASSETS, 'dir': str(cdir), 'reason': 'Directory not found.', 'checkpoints': {}}

    reports: Dict[str, Any] = {}
    all_ready = True
    for head_name, candidates in head_filenames.items():
        found = next((cdir / fn for fn in candidates if (cdir / fn).is_file()), None)
        if found is None:
            all_ready = False
            reports[head_name] = {'status': STATUS_PENDING_ASSETS, 'found': False}
            continue
        meta = torch.load(found, map_location='cpu', weights_only=False)
        sd = meta.get('model_state_dict', meta) if isinstance(meta, dict) else meta
        ep = meta.get('epoch') if isinstance(meta, dict) else None
        vq = meta.get('val_qwk') if isinstance(meta, dict) else None
        strict_ok = False
        strict_err = None
        try:
            PooledResNet50StemProjAdapter(head_name).load_state_dict(sd, strict=True)
            strict_ok = True
        except Exception as exc:
            strict_err = str(exc)[:300]
        head_usable = bool(strict_ok and (ep or 0) > 1)
        if not head_usable:
            all_ready = False
        reports[head_name] = {
            'status': 'VERIFIED' if head_usable else STATUS_PENDING_ASSETS,
            'checkpoint': str(found),
            'sha256': sha256_file(found),
            'epoch': ep,
            'val_qwk': vq,
            'strict_load_stem_proj_v1': strict_ok,
            'strict_error': strict_err,
        }
    return {
        'status': 'VALIDATED' if all_ready else STATUS_PENDING_ASSETS,
        'dir': str(cdir),
        'checkpoints': reports,
    }


def run_preflight_audit(
    folds_dir: Optional[Path],
    p0_dir: Optional[Path],
    pooled_checkpoints_dir: Optional[Path],
    pooled_metadata_dir: Optional[Path],
    output_dir: Path,
    plan_path: Optional[Path] = None,
    plan_lock_path: Optional[Path] = None,
    check_images_root: Optional[Path] = None,
    image_source: Optional[Path] = None,
    workspace: Optional[Path] = None,
    manifest_root_override: Optional[Path] = None,
    image_root_override: Optional[Path] = None,
    patient_map: Optional[Path] = None,
    reference_path: Optional[Path] = None,
    stage_dir_to_ssd: bool = False,
    allow_draft_plan_audit: bool = True,
    show_progress: bool = False,
) -> Dict[str, Any]:
    """Evidence-based, non-destructive preflight audit across manifests, images, P0 cache, pooled assets, and plan."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ws = Path(workspace).resolve() if workspace is not None else (out / '_staging_workspace')

    # 1. Analysis plan inspection (never auto-freezes/edits/fabricates)
    plan_status = inspect_analysis_plan_status(plan_path, plan_lock_path)
    if not plan_status['frozen_verified'] and not allow_draft_plan_audit:
        raise RuntimeError(f"Plan guard blocked preflight: {plan_status['reason']}")

    # 2. Required LODO manifests + optional image staging/validation
    manifest_audit = None
    manifest_error = None
    resolved_manifest_root: Optional[Path] = None
    resolved_images_root: Optional[Path] = Path(check_images_root).resolve() if check_images_root is not None else (
        Path(image_root_override).resolve() if image_root_override is not None else None
    )
    resolved_assets_info: Dict[str, Any] = {
        'manifest_root': None,
        'images_root': str(resolved_images_root) if resolved_images_root else None,
        'patient_map': str(patient_map) if patient_map else None,
    }

    has_fold_input = (manifest_root_override is not None and Path(manifest_root_override).exists()) or (
        folds_dir is not None and Path(folds_dir).exists()
    )
    if has_fold_input:
        try:
            img_src_for_resolve = image_source if (image_source is not None and Path(image_source).exists() and resolved_images_root is None) else None
            ra = resolve_assets(
                fold_source=Path(folds_dir) if folds_dir is not None else Path(manifest_root_override),
                image_source=img_src_for_resolve,
                workspace=ws,
                manifest_root_override=manifest_root_override,
                image_root_override=resolved_images_root,
                patient_map=patient_map,
                stage_dir_to_ssd=stage_dir_to_ssd,
                check_decode_per_cohort=3,
                show_progress=show_progress,
            )
            resolved_manifest_root = Path(ra['manifest_root'])
            resolved_images_root = Path(ra['images_root']) if ra['images_root'] else None
            resolved_assets_info.update(ra)
            manifest_audit = audit_lodo_manifests(
                resolved_manifest_root,
                images_root=resolved_images_root,
                check_decode=resolved_images_root is not None,
                patient_map=patient_map,
                max_decode_per_cohort=3,
            )
            atomic_write_json(out / 'lodo_manifest_audit.json', manifest_audit)
        except Exception as exc:
            manifest_error = repr(exc)

    # 3. Historical P0 cache audit (Notebook 00 format)
    p0_audit = audit_p0_cache_status(p0_dir, require_features=True)
    atomic_write_json(out / 'p0_cache_audit.json', p0_audit)

    # 4. Optional pooled 5-head checkpoints and metadata audit
    pooled_ckpt_report = _audit_pooled_checkpoints_dir(pooled_checkpoints_dir)
    pooled_meta_report = _audit_pooled_metadata_dir(pooled_metadata_dir)
    pooled_ready = (pooled_ckpt_report['status'] == 'VALIDATED') and (pooled_meta_report['status'] == 'VALIDATED')
    pooled_audit = {
        'status': STATUS_PREFLIGHT_OK if pooled_ready else STATUS_PENDING_ASSETS,
        'checkpoints_audit': pooled_ckpt_report,
        'metadata_audit': pooled_meta_report,
    }
    atomic_write_json(out / 'pooled_asset_audit.json', pooled_audit)

    # 5. Expanded experiment job matrix
    jobs_df = build_expanded_job_matrix(include_fallback=True)
    jobs_df.to_csv(out / 'expanded_job_matrix.csv', index=False)

    # 6. Evidence-based asset inventory & readiness flags
    ref_present = bool(reference_path is not None and Path(reference_path).is_file())
    manifests_valid = bool(manifest_audit is not None and manifest_error is None)
    images_valid = bool(manifests_valid and resolved_images_root is not None and resolved_images_root.is_dir())
    img_source_exists = bool(
        (image_root_override is not None and Path(image_root_override).exists())
        or (check_images_root is not None and Path(check_images_root).exists())
        or (image_source is not None and Path(image_source).exists())
    )

    missing_required: List[str] = []
    if not manifests_valid:
        missing_required.append(f'lodo_manifests ({manifest_error or "missing 18 canonical CSVs"})')
    if not images_valid:
        missing_required.append(
            f'fundus_images ({manifest_error if (img_source_exists and manifest_error) else "missing or unverified"})'
        )
    if not plan_status['frozen_verified']:
        missing_required.append(f'frozen_analysis_plan ({plan_status["status"]})')

    missing_optional: List[str] = []
    if not p0_audit['ok']:
        missing_optional.append(f'p0_cache ({p0_audit["status"]})')
    if pooled_ckpt_report['status'] != 'VALIDATED':
        missing_optional.append(f'pooled_checkpoints ({pooled_ckpt_report["status"]})')
    if pooled_meta_report['status'] != 'VALIDATED':
        missing_optional.append(f'pooled_metadata ({pooled_meta_report["status"]})')
    if not ref_present:
        missing_optional.append('reference_summary_json (MISSING)')

    # Overall status semantics: never report PREFLIGHT_OK when required manifests are missing or any audit errored
    if manifest_error is not None or p0_audit['status'] == 'INVALID' or (img_source_exists and not images_valid):
        overall_status = STATUS_FAILED if manifest_error is not None else STATUS_PENDING_ASSETS
    elif not manifests_valid:
        overall_status = STATUS_PENDING_ASSETS
    else:
        overall_status = STATUS_PREFLIGHT_OK

    readiness = {
        'draft_plan_audited': bool(plan_status['status'] == 'DRAFT_UNFROZEN' and allow_draft_plan_audit),
        'frozen_plan_verified': bool(plan_status['frozen_verified']),
        'manifests_ready': manifests_valid,
        'images_ready': images_valid,
        'preflight_audit_complete': overall_status == STATUS_PREFLIGHT_OK,
        'pilot_ready': bool(manifests_valid and images_valid and plan_status['frozen_verified']),
        'production_ready': bool(manifests_valid and images_valid and plan_status['frozen_verified']),
        'p0_ready': bool(p0_audit['ok']),
        'pooled_ready': pooled_ready,
    }

    asset_inventory = {
        'required_assets': {
            'manifests_valid': manifests_valid,
            'manifest_root': str(resolved_manifest_root) if resolved_manifest_root else None,
            'manifest_error': manifest_error,
            'images_valid': images_valid,
            'images_root': str(resolved_images_root) if resolved_images_root else None,
            'plan_status': plan_status,
            'missing_required': missing_required,
        },
        'optional_assets': {
            'p0_cache_status': p0_audit['status'],
            'pooled_checkpoints_status': pooled_ckpt_report['status'],
            'pooled_metadata_status': pooled_meta_report['status'],
            'reference_present': ref_present,
            'missing_optional': missing_optional,
        },
        'readiness': readiness,
    }
    atomic_write_json(out / 'resolved_assets.json', resolved_assets_info)
    atomic_write_json(out / 'asset_inventory.json', asset_inventory)

    summary = {
        'status': overall_status,
        'plan_status': plan_status,
        'readiness': readiness,
        'manifest_audit_present': manifest_audit is not None,
        'manifest_error': manifest_error,
        'images_verified': images_valid,
        'p0_cache_status': p0_audit['status'],
        'p0_cache_audit_present': bool(p0_audit['ok']),
        'pooled_status': pooled_audit['status'],
        'pooled_metadata_status': pooled_meta_report['status'],
        'missing_required': missing_required,
        'missing_optional': missing_optional,
        'total_matrix_rows_with_fallback': int(len(jobs_df)),
    }
    atomic_write_json(out / 'PREFLIGHT_SUMMARY.json', summary)
    return summary

# %% [markdown]
# ## 13. DataLoader Sanity Checks

# %%
def verify_real_pilot_dataloaders(
    folds_dir: Path,
    images_root: Path,
    output_dir: Path,
    folds: Sequence[int] = (4, 1),
    batch_size: int = 4,
    num_workers: int = DATALOADER_NUM_WORKERS,
    pin_memory: bool = PIN_MEMORY,
    patient_map: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fetch one real training batch from each pilot fold to verify shapes, dtypes, masks, and paths."""
    rep = run_real_dataloader_sanity_check(
        folds_dir=Path(folds_dir),
        images_root=Path(images_root),
        folds=folds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        patient_map=patient_map,
    )
    atomic_write_json(Path(output_dir) / 'dataloader_sanity_check.json', rep)
    return rep

# %% [markdown]
# ## 14. Mode-Specific Workflow Execution

# %%
def run_pilot(
    output_dir: Path,
    folds_dir: Optional[Path] = None,
    images_root: Optional[Path] = None,
    plan_path: Optional[Path] = None,
    plan_lock_path: Optional[Path] = None,
    smoke: bool = False,
    device: str = 'auto',
    *,
    image_source: Optional[Path] = None,
    workspace: Optional[Path] = None,
    manifest_root_override: Optional[Path] = None,
    image_root_override: Optional[Path] = None,
    patient_map: Optional[Path] = None,
    stage_dir_to_ssd: bool = False,
    num_workers: int = DATALOADER_NUM_WORKERS,
    pin_memory: bool = PIN_MEMORY,
    n_warmup_steps: int = PILOT_WARMUP_STEPS,
    n_profile_steps: int = PILOT_PROFILE_STEPS,
    allow_cpu_diagnostic: bool = ALLOW_CPU_PILOT_DIAGNOSTIC,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Profile smallest (fold 4 EyePACS) and largest (fold 1 IDRiD) folds with strict plan/GPU guards."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ws = Path(workspace).resolve() if workspace is not None else (out / '_staging_workspace')

    # Never bypass verify_frozen_plan with allow_test_only=True in production pilot
    plan_lock = verify_frozen_plan(plan_path, plan_lock_path, allow_test_only=smoke)

    if smoke:
        dev = 'cpu'
        resolved_manifest_root = None
        resolved_images_root = None
        sanity_report = None
        resolved_assets_info = {'mode': 'TEST_ONLY_SMOKE', 'synthetic_fixtures': True}
    else:
        if device == 'auto':
            if torch.cuda.is_available():
                dev = 'cuda'
            elif allow_cpu_diagnostic:
                dev = 'cpu'
            else:
                raise RuntimeError(
                    'Real GPU pilot requires a CUDA GPU, but torch.cuda.is_available() is False. '
                    'Enable a GPU runtime in Google Colab or set ALLOW_CPU_PILOT_DIAGNOSTIC=True explicitly.'
                )
        elif str(device).startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{device}' but CUDA is unavailable.")
        else:
            dev = str(device)

        has_fold_src = (manifest_root_override is not None and Path(manifest_root_override).exists()) or (
            folds_dir is not None and Path(folds_dir).exists()
        )
        if not has_fold_src:
            raise FileNotFoundError(f'Real pilot requires valid LODO manifests (folds_dir={folds_dir}).')

        effective_img_override = Path(image_root_override) if image_root_override is not None else (
            Path(images_root) if (images_root is not None and Path(images_root).is_dir() and image_source is None) else None
        )
        effective_img_source = image_source if image_source is not None else (
            Path(images_root) if (images_root is not None and Path(images_root).is_file()) else None
        )
        if effective_img_override is None and (effective_img_source is None or not Path(effective_img_source).exists()):
            raise FileNotFoundError(
                f'Real pilot requires real image archive/directory (image_source={effective_img_source}, images_root={images_root}).'
            )

        resolved_assets_info = resolve_assets(
            fold_source=Path(folds_dir) if folds_dir is not None else Path(manifest_root_override),
            image_source=effective_img_source,
            workspace=ws,
            manifest_root_override=manifest_root_override,
            image_root_override=effective_img_override,
            patient_map=patient_map,
            stage_dir_to_ssd=stage_dir_to_ssd,
            check_decode_per_cohort=5,
            show_progress=show_progress,
        )
        resolved_manifest_root = Path(resolved_assets_info['manifest_root'])
        resolved_images_root = Path(resolved_assets_info['images_root']) if resolved_assets_info['images_root'] else None
        if resolved_images_root is None:
            raise RuntimeError('Failed to resolve fundus image root for real pilot.')
        atomic_write_json(out / 'resolved_assets.json', resolved_assets_info)

        sanity_report = verify_real_pilot_dataloaders(
            folds_dir=resolved_manifest_root,
            images_root=resolved_images_root,
            output_dir=out,
            folds=(4, 1),
            batch_size=4,
            num_workers=num_workers,
            pin_memory=pin_memory and ('cuda' in dev),
            patient_map=patient_map,
        )

    is_cpu_diag = (not smoke) and (not ('cuda' in str(dev)))
    reports: List[Dict[str, Any]] = []
    for fid in (4, 1):
        cohort = CANONICAL_FOLD_TO_COHORT[fid]
        mspec = ModelSpec(
            head_type='clm',
            clm_link='cloglog',
            pretrained=not smoke,
            use_local_branch=True,
            use_nonlocal=not smoke,
            use_quadrant_tokens=not smoke,
            use_cbam=not smoke,
            eval_patch_chunk_size=4 if smoke else 32,
        )
        ospec = ObjectiveSpec(objective_id='clm_nll_qwk', use_qwk=True, target_qwk_weight=0.4, qwk_warmup_epochs=15)
        tspec = TrainingSpec(
            epochs=2 if smoke else 30,
            batch_size=5 if smoke else 12,
            amp_mode='none' if dev == 'cpu' else 'auto',
        )
        run_label = 'pilot_smoke' if smoke else ('pilot_cpu_diagnostic' if is_cpu_diag else 'pilot_profile_v1')
        cfg = JournalExperimentConfig(
            study_id='TEST_ONLY_PILOT' if smoke else ('DIAGNOSTIC_CPU_PILOT' if is_cpu_diag else 'mlwa_dr_ordinal_extension'),
            protocol_id='TEST_ONLY_PILOT' if smoke else 'mlwa_journal_v1',
            run_id=run_label,
            experiment='PILOT',
            config_id='E2_D_clm_cloglog_nll_qwk',
            fold_id=fid,
            cohort=cohort,
            seeds=SeedConfig(seed_train=0),
            model=mspec,
            objective=ospec,
            training=tspec,
            is_test_only=smoke,
        )
        model = JournalGradingModel(mspec)
        if smoke:
            ds = SyntheticDRDataset(n_samples=10, cohort=cohort, seed=42 + fid, include_patches=True)
            loader = DataLoader(ds, batch_size=5, shuffle=False, collate_fn=pad_collate_fn)
            nat_counts = np.bincount(ds.labels, minlength=5)
            n_full = 16791 if fid == 4 else 46010
            warmup_use = 0
            steps_use = 2
        else:
            assert resolved_manifest_root is not None and resolved_images_root is not None
            loader, _, _, nat_counts, _, _ = prepare_real_fold_loaders(
                folds_dir=resolved_manifest_root,
                images_root=resolved_images_root,
                cfg=cfg,
                num_workers=num_workers,
                pin_memory=pin_memory and ('cuda' in dev),
                patient_map=patient_map,
            )
            n_full = int(nat_counts.sum())
            warmup_use = int(n_warmup_steps)
            steps_use = int(n_profile_steps)

        obj = JournalObjective(ospec, natural_train_counts=nat_counts)
        rep = run_pilot_profile(
            cfg=cfg,
            model=model,
            objective=obj,
            loader=loader,
            n_train_images_full=n_full,
            output_path=out / f'pilot_fold_{fid}_{cohort}.json',
            device=dev,
            n_profile_steps=steps_use,
            n_warmup_steps=warmup_use,
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        reports.append(rep)

    return {
        'status': STATUS_TEST_ONLY if smoke else ('PILOT_CPU_DIAGNOSTIC' if is_cpu_diag else 'PILOT_COMPLETE'),
        'plan_verification': plan_lock,
        'dataloader_sanity': sanity_report,
        'resolved_assets': resolved_assets_info,
        'pilots': reports,
    }


def write_provenance_bundle(
    output_dir: Path,
    runtime_cfg: Dict[str, Any],
    result_payload: Optional[Dict[str, Any]],
    status_str: str,
    error_repr: Optional[str] = None,
) -> None:
    """Persist runtime config, environment freeze, code/plan digests, and execution status."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out / 'runtime_config.json', runtime_cfg)

    try:
        freeze_txt = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True, timeout=60)
    except Exception as exc:
        freeze_txt = f'# pip freeze unavailable: {exc}\n' + json.dumps(_RUNTIME_ENV_VERSIONS, indent=2) + '\n'
    (out / 'environment_freeze.txt').write_text(freeze_txt, encoding='utf-8')

    plan_info = inspect_analysis_plan_status(
        Path(runtime_cfg['plan_path']) if runtime_cfg.get('plan_path') else None,
        Path(runtime_cfg['plan_lock_path']) if runtime_cfg.get('plan_lock_path') else None,
    )
    provenance = {
        'schema_version': SCHEMA_VERSION,
        'timestamp_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'mode': runtime_cfg['mode'],
        'code_sha256': get_code_identity(),
        'notebook_code_sha256': NOTEBOOK_CODE_SHA256,
        'plan_inspection': plan_info,
        'environment': _RUNTIME_ENV_VERSIONS,
    }
    atomic_write_json(out / 'notebook_provenance.json', provenance)

    if not (out / 'resolved_assets.json').is_file():
        atomic_write_json(out / 'resolved_assets.json', {
            'mode': runtime_cfg['mode'],
            'image_source': runtime_cfg.get('image_source'),
            'fold_source': runtime_cfg.get('fold_source'),
            'p0_run': runtime_cfg.get('p0_run'),
        })
    if not (out / 'asset_inventory.json').is_file():
        atomic_write_json(out / 'asset_inventory.json', {
            'mode': runtime_cfg['mode'],
            'note': 'Populated directly by preflight audit; minimal placeholder for non-preflight mode.',
        })

    exec_status = {
        'status': status_str,
        'mode': runtime_cfg['mode'],
        'output_dir': str(out),
        'timestamp_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'error': error_repr,
        'result_summary': result_payload.get('status') if isinstance(result_payload, dict) else None,
    }
    atomic_write_json(out / 'execution_status.json', exec_status)


def execute_notebook_mode(runtime_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Execute the configured Notebook 06 mode end-to-end with persistent provenance logging."""
    mode = runtime_cfg['mode']
    out = Path(runtime_cfg['mode_output_dir']).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ws = Path(runtime_cfg['work']).resolve()

    try:
        if mode == 'list_jobs':
            df = build_expanded_job_matrix(include_fallback=True)
            df.to_csv(out / 'expanded_job_matrix.csv', index=False)
            summary_txt = df.groupby(['experiment', 'priority', 'is_unique_training_job']).size().to_string()
            print(summary_txt)
            res = {'status': 'LIST_JOBS_OK', 'total_rows': int(len(df)), 'output_dir': str(out)}
        elif mode == 'dry_run':
            plan_info = inspect_analysis_plan_status(
                Path(runtime_cfg['plan_path']), Path(runtime_cfg['plan_lock_path'])
            )
            res = {'status': 'DRY_RUN_OK', 'runtime_config': runtime_cfg, 'plan_status': plan_info}
        elif mode == 'smoke':
            res = run_pilot(
                output_dir=out,
                plan_path=Path(runtime_cfg['plan_path']) if Path(runtime_cfg['plan_path']).is_file() else None,
                plan_lock_path=Path(runtime_cfg['plan_lock_path']) if Path(runtime_cfg['plan_lock_path']).is_file() else None,
                smoke=True,
                device='cpu',
            )
        elif mode == 'pilot':
            res = run_pilot(
                output_dir=out,
                folds_dir=Path(runtime_cfg['fold_source']),
                image_source=Path(runtime_cfg['image_source']),
                plan_path=Path(runtime_cfg['plan_path']),
                plan_lock_path=Path(runtime_cfg['plan_lock_path']),
                smoke=False,
                device='auto',
                workspace=ws,
                manifest_root_override=Path(runtime_cfg['manifest_root_override']) if runtime_cfg.get('manifest_root_override') else None,
                image_root_override=Path(runtime_cfg['image_root_override']) if runtime_cfg.get('image_root_override') else None,
                patient_map=Path(runtime_cfg['patient_map']) if runtime_cfg.get('patient_map') else None,
                stage_dir_to_ssd=bool(runtime_cfg.get('stage_drive_dir_to_ssd', False)),
                num_workers=int(runtime_cfg.get('dataloader_num_workers', 0)),
                pin_memory=bool(runtime_cfg.get('pin_memory', False)),
                n_warmup_steps=int(runtime_cfg.get('pilot_warmup_steps', 1)),
                n_profile_steps=int(runtime_cfg.get('pilot_profile_steps', 4)),
                allow_cpu_diagnostic=bool(runtime_cfg.get('allow_cpu_pilot_diagnostic', False)),
                show_progress=SHOW_PROGRESS,
            )
        elif mode == 'preflight':
            res = run_preflight_audit(
                folds_dir=Path(runtime_cfg['fold_source']),
                p0_dir=Path(runtime_cfg['p0_run']),
                pooled_checkpoints_dir=Path(runtime_cfg['pooled_checkpoints']),
                pooled_metadata_dir=Path(runtime_cfg['pooled_metadata']),
                output_dir=out,
                plan_path=Path(runtime_cfg['plan_path']),
                plan_lock_path=Path(runtime_cfg['plan_lock_path']),
                image_source=Path(runtime_cfg['image_source']),
                workspace=ws,
                manifest_root_override=Path(runtime_cfg['manifest_root_override']) if runtime_cfg.get('manifest_root_override') else None,
                image_root_override=Path(runtime_cfg['image_root_override']) if runtime_cfg.get('image_root_override') else None,
                patient_map=Path(runtime_cfg['patient_map']) if runtime_cfg.get('patient_map') else None,
                reference_path=Path(runtime_cfg['reference_path']) if runtime_cfg.get('reference_path') else None,
                stage_dir_to_ssd=bool(runtime_cfg.get('stage_drive_dir_to_ssd', False)),
                allow_draft_plan_audit=True,
                show_progress=SHOW_PROGRESS,
            )
        else:
            raise ValueError(f'Unsupported mode: {mode}')

        write_provenance_bundle(out, runtime_cfg, res, status_str=str(res.get('status', STATUS_COMPLETE)))
        return res
    except BaseException as exc:
        write_provenance_bundle(out, runtime_cfg, None, status_str=STATUS_FAILED, error_repr=repr(exc))
        raise


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='06: MLWA journal preflight audit, job matrix, and pilot profiler.')
    p.add_argument('--preflight', action='store_true', help='Run non-destructive asset/manifest/P0 audit.')
    p.add_argument('--list-jobs', action='store_true', help='Print expanded job matrix summary and exit.')
    p.add_argument('--dry-run', action='store_true', help='Validate arguments/paths cleanly without training.')
    p.add_argument('--pilot', action='store_true', help='Run bounded pilot step/VRAM profiler on folds 4 & 1.')
    p.add_argument('--smoke', action='store_true', help='Run TEST_ONLY CPU smoke pilot on synthetic fixtures.')
    p.add_argument('--folds-dir', type=Path, default=None)
    p.add_argument('--images-root', type=Path, default=None)
    p.add_argument('--p0-dir', type=Path, default=None)
    p.add_argument('--pooled-checkpoints-dir', type=Path, default=None)
    p.add_argument('--pooled-metadata-dir', type=Path, default=None)
    p.add_argument('--patient-map', type=Path, default=None)
    p.add_argument('--plan-path', type=Path, default=None)
    p.add_argument('--plan-lock-path', type=Path, default=None)
    p.add_argument('--output-dir', type=Path, default=None)
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--allow-cpu-diagnostic', action='store_true')
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    paths = resolve_runtime_paths()

    out_dir = Path(args.output_dir) if args.output_dir is not None else Path(paths['journal_output'])
    plan_p = Path(args.plan_path) if args.plan_path is not None else Path(paths['plan_path'])
    lock_p = Path(args.plan_lock_path) if args.plan_lock_path is not None else Path(paths['plan_lock_path'])

    if args.list_jobs:
        df = build_expanded_job_matrix(include_fallback=True)
        print(df.groupby(['experiment', 'priority', 'is_unique_training_job']).size().to_string())
        return 0

    if args.dry_run:
        print(json.dumps({'status': 'DRY_RUN_OK', 'output_dir': str(out_dir), 'p0_dir': str(args.p0_dir or paths['p0_run'])}, indent=2))
        return 0

    if args.smoke or args.pilot:
        res = run_pilot(
            output_dir=out_dir,
            folds_dir=args.folds_dir or paths['fold_source'],
            images_root=args.images_root,
            image_source=None if args.images_root is not None else paths['image_source'],
            plan_path=plan_p if not args.smoke or plan_p.is_file() else None,
            plan_lock_path=lock_p if not args.smoke or lock_p.is_file() else None,
            smoke=args.smoke,
            device=args.device,
            workspace=paths['work'],
            patient_map=args.patient_map or paths['patient_map'],
            allow_cpu_diagnostic=args.allow_cpu_diagnostic,
        )
        print(json.dumps(res, indent=2))
        return 0

    res = run_preflight_audit(
        folds_dir=args.folds_dir or paths['fold_source'],
        p0_dir=args.p0_dir or paths['p0_run'],
        pooled_checkpoints_dir=args.pooled_checkpoints_dir or paths['pooled_checkpoints'],
        pooled_metadata_dir=args.pooled_metadata_dir or paths['pooled_metadata'],
        output_dir=out_dir,
        plan_path=plan_p,
        plan_lock_path=lock_p,
        check_images_root=args.images_root,
        image_source=paths['image_source'],
        workspace=paths['work'],
        patient_map=args.patient_map or paths['patient_map'],
        reference_path=paths['reference_path'],
        allow_draft_plan_audit=True,
    )
    print(json.dumps(res, indent=2))
    return 0

# %% [markdown]
# ## 15. Persistent Outputs and Final Execution Summary

# %%
if __name__ == '__main__' and _running_in_notebook():
    _EXECUTION_RESULT = execute_notebook_mode(RUNTIME_CONFIG)
    print('\n=== NOTEBOOK 06 EXECUTION SUMMARY ===')
    print(json.dumps({
        'mode': RUNTIME_CONFIG['mode'],
        'status': _EXECUTION_RESULT.get('status'),
        'output_dir': RUNTIME_CONFIG['mode_output_dir'],
        'p0_run': RUNTIME_CONFIG['p0_run'],
    }, indent=2))
    if isinstance(_EXECUTION_RESULT.get('pilots'), list):
        display(pd.DataFrame([p['measured'] for p in _EXECUTION_RESULT['pilots']]))
        display(pd.DataFrame([p['projected'] for p in _EXECUTION_RESULT['pilots']]))

# %%
if __name__ == '__main__' and not _running_in_notebook():
    raise SystemExit(main())
