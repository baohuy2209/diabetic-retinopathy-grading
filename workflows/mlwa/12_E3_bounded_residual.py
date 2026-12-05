# %% [markdown]
# # 12 · E3 Gated Bounded Residual Correction (H3 Gate & Controls, Standalone Colab)
# 
# - **Experiment**: `E3` bounded residual correction (`residual_corrected_clm`) + 7 controls, gated strictly by `H3` multi-seed E1 superiority (`evaluate_h3_gate`).
# - **Gate Integrity**: Never manufactures gate evidence from `TEST_ONLY` smoke files (`SKIPPED_GATE_NOT_MET` when gate closed).
# - **Persistent Outputs**: `outputs/mlwa_journal/e3_brc/`.

# %%
NOTEBOOK_CODE_SHA256 = '143f6f93dc6e968fbaee49e7711670a0a8174241f4f600109fd946e0ed7109ec'

# %% [markdown]
# ## Master Imports & Environment Bootstrap (Single Import Cell)

# %%
# ==============================================================================
# MASTER IMPORTS (SINGLE IMPORT CELL FOR ENTIRE NOTEBOOK)
# Execution order: stdlib -> runtime detect -> dep check/install -> 3p -> Colab
# ==============================================================================

# 1. Python standard library imports
import argparse
import copy
import ctypes
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from uuid import uuid4
import warnings
import zipfile

# 2. Runtime detection
IN_COLAB: bool = (
    'COLAB_RELEASE_TAG' in os.environ
    or 'COLAB_BACKEND_VERSION' in os.environ
    or 'google.colab' in sys.modules
)


def _running_in_notebook() -> bool:
    if 'ipykernel' not in sys.modules and 'google.colab' not in sys.modules:
        return False
    ipy_mod = sys.modules.get('IPython')
    if ipy_mod is not None and hasattr(ipy_mod, 'get_ipython'):
        ip = ipy_mod.get_ipython()
        return ip is not None and ip.__class__.__name__ != 'TerminalInteractiveShell'
    return 'google.colab' in sys.modules


# 3. Dependency availability checks (never reinstall/upgrade PyTorch/NumPy/CUDA)
_REQUIRED_PACKAGES: Dict[str, str] = {
        "numpy": "numpy",
        "pandas": "pandas",
        "scipy": "scipy",
        "sklearn": "scikit-learn",
        "pyarrow": "pyarrow",
        "tqdm": "tqdm",
        "cv2": "opencv-python-headless",
        "torch": "torch"
}
_missing_pkgs = [
    pkg for mod, pkg in _REQUIRED_PACKAGES.items() if importlib.util.find_spec(mod) is None
]

# 4. Install only genuinely missing dependencies inside Colab
if _missing_pkgs:
    if IN_COLAB and os.environ.get('DR_SKIP_PIP_BOOTSTRAP', '0') != '1':
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', *_missing_pkgs])
    else:
        raise ImportError(
            f'Missing required Python packages: {_missing_pkgs}. '
            'Install them before running this notebook.'
        )

# 5. Third-party scientific & deep-learning imports
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import ndtr
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score, roc_curve
from tqdm.auto import tqdm

# 6. Conditional Google Colab & notebook display imports
if IN_COLAB:
    from google.colab import drive as _colab_drive
else:
    _colab_drive = None

if _running_in_notebook():
    try:
        from IPython.display import display
    except Exception:
        def display(*objs: Any) -> None:
            for _obj in objs:
                print(_obj)
else:
    def display(*objs: Any) -> None:
        for _obj in objs:
            print(_obj)

if 'matplotlib.pyplot' in sys.modules:
    try:
        sys.modules['matplotlib.pyplot'].switch_backend('Agg')
    except Exception:
        pass

_RUNTIME_ENV_VERSIONS: Dict[str, Any] = {
    'python': platform.python_version(),
    'platform': platform.platform(),
    'in_colab': IN_COLAB,
    'numpy': getattr(np, '__version__', 'unavailable'),
    'pandas': getattr(pd, '__version__', 'unavailable'),
}
if 'torch' in globals():
    _t = globals()['torch']
    _RUNTIME_ENV_VERSIONS.update({
        'torch': getattr(_t, '__version__', 'unavailable'),
        'cuda_available': bool(_t.cuda.is_available()),
        'cuda_device_count': int(_t.cuda.device_count()) if _t.cuda.is_available() else 0,
        'cuda_device_name': _t.cuda.get_device_name(0) if _t.cuda.is_available() else None,
    })
if 'cv2' in globals():
    _RUNTIME_ENV_VERSIONS['cv2'] = getattr(globals()['cv2'], '__version__', 'unavailable')
if 'A' in globals():
    _RUNTIME_ENV_VERSIONS['albumentations'] = getattr(globals()['A'], '__version__', 'unavailable')
print('Master Imports OK | Environment versions:', json.dumps(_RUNTIME_ENV_VERSIONS, indent=2))

# %% [markdown]
# ## Configuration (Edit `MODE` & Overrides Here Before Runtime -> Run all)

# %%
# Single authoritative execution mode: ('smoke', 'preflight', 'list_jobs', 'resource_benchmark', 'production')
MODE: str = os.environ.get('DR_NOTEBOOK_MODE', 'smoke')
SMOKE: bool = (MODE == 'smoke')
RUN_TAG: Optional[str] = os.environ.get('DR_RUN_TAG') or None
OUTPUT_DIR: Optional[str] = (
    os.environ.get('DR_SMOKE_DIR')
    if SMOKE and os.environ.get('DR_SMOKE_DIR')
    else os.environ.get('DR_OUTPUT_DIR')
) or None
DEVICE: str = os.environ.get('DR_DEVICE', 'auto')

_VALID_MODES = ('smoke', 'preflight', 'list_jobs', 'resource_benchmark', 'production')
if MODE not in _VALID_MODES:
    raise ValueError(f"Unsupported MODE='{MODE}'. Expected one of {_VALID_MODES}.")

# Explicit Path Overrides (leave None to use DR_* env vars & Notebook 00 Colab/Drive defaults)
THESIS_ROOT_OVERRIDE: Optional[str] = None
INPUTS_OVERRIDE: Optional[str] = None
OUTPUTS_OVERRIDE: Optional[str] = None
WORK_OVERRIDE: Optional[str] = None
IMAGE_SOURCE_OVERRIDE: Optional[str] = None
CHECKPOINT_SOURCE_OVERRIDE: Optional[str] = None
FOLD_SOURCE_OVERRIDE: Optional[str] = None
REFERENCE_PATH_OVERRIDE: Optional[str] = None
PATIENT_MAP_OVERRIDE: Optional[str] = None
P0_RUN_OVERRIDE: Optional[str] = None
POOLED_CHECKPOINTS_OVERRIDE: Optional[str] = None
POOLED_METADATA_OVERRIDE: Optional[str] = None
JOURNAL_ROOT_OVERRIDE: Optional[str] = None
PLAN_PATH_OVERRIDE: Optional[str] = None
PLAN_LOCK_PATH_OVERRIDE: Optional[str] = None
IMAGE_ROOT_OVERRIDE: Optional[str] = None
MANIFEST_ROOT_OVERRIDE: Optional[str] = None

# E3 H3 Gate & Input Overrides
PROBE_CSV_OVERRIDE: Optional[str] = None
E2_RUNS_DIR_OVERRIDE: Optional[str] = None
EVIDENCE_TYPE: str = 'journal_multiseed'  # or 'retrospective_legacy'
STAGE_DRIVE_DIR_TO_SSD: bool = False
SHOW_PROGRESS: bool = False
MOUNT_DRIVE_FOR_SMOKE: bool = True

# %% [markdown]
# ## Drive Mount, Runtime Path Resolution & Provenance Helpers

# %%
def _is_google_drive_mounted(mount_point: Path = Path('/content/drive')) -> bool:
    """Verify Google Drive is genuinely mounted at mount_point (never fooled by a fake empty dir)."""
    mp = Path(mount_point)
    if not (mp / 'MyDrive').is_dir():
        return False
    try:
        if os.path.ismount(str(mp)):
            return True
    except Exception:
        pass
    mounts_file = Path('/proc/mounts')
    if mounts_file.is_file():
        try:
            mp_str = str(mp.resolve()) if mp.exists() else str(mp)
            for line in mounts_file.read_text(encoding='utf-8', errors='ignore').splitlines():
                parts = line.split()
                if len(parts) >= 2 and (parts[1] == str(mp) or parts[1] == mp_str):
                    return True
        except Exception:
            pass
    return False


def _is_under_drive_root(target_path: Path, mount_point: Path = Path('/content/drive')) -> bool:
    p_str = os.path.abspath(str(target_path)).replace('\\', '/').rstrip('/')
    m_str = os.path.abspath(str(mount_point)).replace('\\', '/').rstrip('/')
    p_posix = str(target_path).replace('\\', '/').rstrip('/')
    return (
        p_str == m_str
        or p_str.startswith(m_str + '/')
        or p_posix == '/content/drive'
        or p_posix.startswith('/content/drive/')
    )


def _assert_drive_mounted_for_path(target_path: Path) -> None:
    """Fail loudly rather than silently writing to an unmounted fake /content/drive directory in Colab."""
    if not IN_COLAB:
        return
    if _is_under_drive_root(Path(target_path)) and not _is_google_drive_mounted():
        raise RuntimeError(
            f'Google Drive is not mounted at /content/drive, refusing persistent access to {str(target_path)!r}. '
            'Wait for google.colab.drive.mount or set THESIS_ROOT_OVERRIDE/OUTPUTS_OVERRIDE/OUTPUT_DIR to local storage.'
        )


def _is_subpath(child: Path, parent: Path) -> bool:
    try:
        Path(child).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def _paths_overlap(a: Path, b: Path) -> bool:
    ar = Path(a).resolve()
    br = Path(b).resolve()
    return ar == br or _is_subpath(ar, br) or _is_subpath(br, ar)


def _validate_diagnostic_output_isolation(
    mode: str,
    mode_out: Path,
    outputs_dir: Path,
    journal_root: Path,
    p0_run: Optional[Path],
    production_dir: Path,
) -> None:
    """Reject smoke or resource_benchmark output paths that overlap historical or production directories."""
    if mode not in ('smoke', 'resource_benchmark'):
        return
    protected: List[Tuple[str, Path]] = [
        ('historical outputs/mlwa', outputs_dir / 'mlwa'),
        ('production outputs/mlwa_journal', journal_root),
        ('notebook production directory', production_dir),
    ]
    if p0_run is not None:
        protected.append(('P0_RUN cache', p0_run))
    for label, ppath in protected:
        if _paths_overlap(mode_out, ppath):
            raise ValueError(
                f'Refusing MODE={mode!r} output directory {str(mode_out)!r}: overlaps {label} ({str(ppath)!r}).'
            )


def mount_google_drive_if_needed(mode: str = MODE, mount_for_smoke: bool = MOUNT_DRIVE_FOR_SMOKE) -> bool:
    """Mount Google Drive in Colab and verify mount status before accessing persistent Drive assets."""
    if not IN_COLAB:
        return False
    if mode == 'smoke' and not mount_for_smoke:
        return _is_google_drive_mounted()
    if not _is_google_drive_mounted():
        if _colab_drive is None:
            raise RuntimeError('Colab detected but google.colab.drive could not be imported.')
        _colab_drive.mount('/content/drive')
        if not _is_google_drive_mounted():
            raise RuntimeError(
                'google.colab.drive.mount returned without an active /content/drive/MyDrive mount.'
            )
    return True


if __name__ == '__main__' and _running_in_notebook():
    _DRIVE_MOUNTED = mount_google_drive_if_needed(MODE, MOUNT_DRIVE_FOR_SMOKE)
else:
    _DRIVE_MOUNTED = _is_google_drive_mounted() if IN_COLAB else False


def _pick_path_override(explicit_val: Optional[Any], env_names: Tuple[str, ...], default_val: Optional[Path]) -> Optional[Path]:
    if explicit_val is not None:
        return Path(explicit_val).expanduser().resolve()
    for _name in env_names:
        _v = os.environ.get(_name)
        if _v:
            return Path(_v).expanduser().resolve()
    return default_val.expanduser().resolve() if default_val is not None else None


def resolve_notebook_runtime_paths(nb_slug: str, mode: str = MODE, run_tag: Optional[str] = RUN_TAG) -> Dict[str, Any]:
    """Notebook 00-compatible path resolution with strict override > DR_* env > Colab/local precedence."""
    default_thesis_root = (
        Path('/content/drive/MyDrive/dr_thesis') if IN_COLAB else Path.cwd()
    )
    thesis_root = _pick_path_override(THESIS_ROOT_OVERRIDE, ('DR_ROOT', 'DR_THESIS_ROOT'), default_thesis_root)
    assert thesis_root is not None

    inputs_dir = _pick_path_override(INPUTS_OVERRIDE, ('DR_INPUTS',), thesis_root / 'inputs')
    outputs_dir = _pick_path_override(OUTPUTS_OVERRIDE, ('DR_OUTPUTS',), thesis_root / 'outputs')
    default_work = Path('/content/dr_thesis_work') if IN_COLAB else (thesis_root / 'work')
    work_dir = _pick_path_override(WORK_OVERRIDE, ('DR_WORK',), default_work)
    assert inputs_dir is not None and outputs_dir is not None and work_dir is not None

    if IN_COLAB and (_is_under_drive_root(outputs_dir) or _is_under_drive_root(inputs_dir)):
        if mode != 'smoke' or MOUNT_DRIVE_FOR_SMOKE:
            mount_google_drive_if_needed(mode, MOUNT_DRIVE_FOR_SMOKE)

    local_root = work_dir / 'mlwa'
    archive_workspace = work_dir / 'archives'

    image_zip_cand = inputs_dir / 'native_cropped.zip'
    image_dir_cand = inputs_dir / 'native_cropped'
    default_image_src = (
        image_zip_cand if image_zip_cand.is_file()
        else (image_dir_cand if image_dir_cand.is_dir() else image_zip_cand)
    )
    image_source = _pick_path_override(IMAGE_SOURCE_OVERRIDE, ('DR_IMAGES', 'DR_IMAGE_SOURCE'), default_image_src)

    ckpt_zip_cand = inputs_dir / 'checkpoints.zip'
    ckpt_dir_cand = inputs_dir / 'checkpoints'
    default_ckpt_src = (
        ckpt_zip_cand if ckpt_zip_cand.is_file()
        else (ckpt_dir_cand if ckpt_dir_cand.is_dir() else ckpt_zip_cand)
    )
    checkpoint_source = _pick_path_override(CHECKPOINT_SOURCE_OVERRIDE, ('DR_CHECKPOINTS', 'DR_CHECKPOINT_SOURCE'), default_ckpt_src)

    fold_dir_cand = inputs_dir / 'lodo_folds'
    fold_zip_cand = inputs_dir / 'lodo_folds.zip'
    default_fold_src = (
        fold_dir_cand if fold_dir_cand.is_dir()
        else (fold_zip_cand if fold_zip_cand.is_file() else fold_dir_cand)
    )
    fold_source = _pick_path_override(FOLD_SOURCE_OVERRIDE, ('DR_FOLDS', 'DR_FOLD_SOURCE'), default_fold_src)

    reference_path = _pick_path_override(
        REFERENCE_PATH_OVERRIDE,
        ('DR_REFERENCE',),
        inputs_dir / 'reference' / 'lodo_summary_with_calibrated_screening.json',
    )
    patient_map = _pick_path_override(PATIENT_MAP_OVERRIDE, ('DR_PATIENT_MAP',), None)

    p0_run_id = os.environ.get('DR_P0_ID', 'p0_thesis_fp32')
    p0_run = _pick_path_override(P0_RUN_OVERRIDE, ('DR_P0_RUN',), outputs_dir / 'mlwa' / p0_run_id)

    pooled_ckpt_root = _pick_path_override(POOLED_CHECKPOINTS_OVERRIDE, ('DR_POOLED_CHECKPOINTS',), inputs_dir / 'checkpoints_head_ablation')
    pooled_meta_root = _pick_path_override(POOLED_METADATA_OVERRIDE, ('DR_POOLED_METADATA',), inputs_dir / 'hybrid')

    journal_root = _pick_path_override(JOURNAL_ROOT_OVERRIDE, ('DR_JOURNAL_OUTPUTS',), outputs_dir / 'mlwa_journal')
    assert journal_root is not None

    plan_path = _pick_path_override(PLAN_PATH_OVERRIDE, ('DR_PLAN_PATH',), thesis_root / 'docs' / 'mlwa' / 'analysis_plan.md')
    assert plan_path is not None
    plan_lock_path = _pick_path_override(PLAN_LOCK_PATH_OVERRIDE, ('DR_PLAN_LOCK_PATH',), plan_path.with_name('analysis_plan.lock.json'))

    image_root_ovr = _pick_path_override(IMAGE_ROOT_OVERRIDE, ('DR_IMAGE_ROOT_OVERRIDE',), None)
    manifest_root_ovr = _pick_path_override(MANIFEST_ROOT_OVERRIDE, ('DR_MANIFEST_ROOT_OVERRIDE',), None)

    production_dir = (journal_root / nb_slug).resolve()

    # Mode-isolated output directory (smoke/benchmarks NEVER overlap historical or production directories)
    if OUTPUT_DIR is not None:
        mode_out = Path(OUTPUT_DIR).expanduser().resolve()
    elif mode == 'smoke':
        sub = f'smoke_{run_tag}' if run_tag else 'smoke'
        mode_out = (outputs_dir / 'mlwa_journal_TEST_ONLY' / nb_slug / sub).resolve()
    elif mode == 'resource_benchmark':
        sub = f'benchmark_{run_tag}' if run_tag else 'benchmark'
        mode_out = (outputs_dir / 'mlwa_journal_benchmarks' / nb_slug / sub).resolve()
    elif mode == 'preflight':
        sub = f'preflight_{run_tag}' if run_tag else 'preflight'
        mode_out = (journal_root / nb_slug / sub).resolve()
    elif mode == 'list_jobs':
        sub = f'list_jobs_{run_tag}' if run_tag else 'list_jobs'
        mode_out = (journal_root / nb_slug / sub).resolve()
    else:
        mode_out = production_dir

    _validate_diagnostic_output_isolation(mode, mode_out, outputs_dir, journal_root, p0_run, production_dir)
    _assert_drive_mounted_for_path(mode_out)

    return {
        'notebook_slug': nb_slug,
        'mode': mode,
        'smoke': mode == 'smoke',
        'mount_drive_for_smoke': bool(MOUNT_DRIVE_FOR_SMOKE),
        'run_tag': run_tag,
        'in_colab': IN_COLAB,
        'drive_mounted': _is_google_drive_mounted() if IN_COLAB else False,
        'thesis_root': str(thesis_root),
        'inputs': str(inputs_dir),
        'outputs': str(outputs_dir),
        'work': str(work_dir),
        'local_root': str(local_root),
        'archive_workspace': str(archive_workspace),
        'image_source': str(image_source) if image_source else None,
        'checkpoint_source': str(checkpoint_source) if checkpoint_source else None,
        'fold_source': str(fold_source) if fold_source else None,
        'reference_path': str(reference_path) if reference_path else None,
        'patient_map': str(patient_map) if patient_map else None,
        'p0_run_id': p0_run_id,
        'p0_run': str(p0_run) if p0_run else None,
        'pooled_head_checkpoint_root': str(pooled_ckpt_root) if pooled_ckpt_root else None,
        'pooled_metadata_root': str(pooled_meta_root) if pooled_meta_root else None,
        'journal_root': str(journal_root),
        'production_dir': str(production_dir),
        'mode_output_dir': str(mode_out),
        'plan_path': str(plan_path),
        'plan_lock_path': str(plan_lock_path) if plan_lock_path else None,
        'image_root_override': str(image_root_ovr) if image_root_ovr else None,
        'manifest_root_override': str(manifest_root_ovr) if manifest_root_ovr else None,
        'device': DEVICE,
    }


def _atomic_write_json_nb(path: Path, payload: Dict[str, Any]) -> None:
    p = Path(path)
    _assert_drive_mounted_for_path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f'{p.name}.{uuid4().hex[:8]}.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')
    os.replace(tmp, p)


def _get_system_ram_mb() -> Dict[str, Optional[float]]:
    """Query total and currently used physical system RAM across Linux and Windows."""
    total_mb: Optional[float] = None
    used_mb: Optional[float] = None
    avail_mb: Optional[float] = None
    try:
        meminfo = Path('/proc/meminfo')
        if meminfo.is_file():
            vals: Dict[str, float] = {}
            for line in meminfo.read_text(encoding='utf-8', errors='ignore').splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(':'):
                    vals[parts[0][:-1]] = float(int(parts[1]) / 1024.0)
            total_mb = vals.get('MemTotal')
            avail_mb = vals.get('MemAvailable')
            if total_mb is not None and avail_mb is not None:
                used_mb = float(max(0.0, total_mb - avail_mb))
        elif os.name == 'nt':
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_ulong),
                    ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
                ]
            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(st)
            k32 = ctypes.windll.kernel32
            k32.GlobalMemoryStatusEx.argtypes = [ctypes.c_void_p]
            k32.GlobalMemoryStatusEx.restype = ctypes.c_int
            if k32.GlobalMemoryStatusEx(ctypes.byref(st)):
                total_mb = float(st.ullTotalPhys / (1024.0 ** 2))
                avail_mb = float(st.ullAvailPhys / (1024.0 ** 2))
                used_mb = float(max(0.0, total_mb - avail_mb))
    except Exception:
        pass
    return {
        'total_system_ram_mb': total_mb,
        'system_ram_available_mb': avail_mb,
        'system_ram_used_mb': used_mb,
    }


def _read_proc_rss_mb(pid: int) -> Optional[float]:
    st = Path(f'/proc/{int(pid)}/status')
    if not st.is_file():
        return None
    try:
        for line in st.read_text(encoding='utf-8', errors='ignore').splitlines():
            if line.startswith('VmRSS:'):
                return float(int(line.split()[1]) / 1024.0)
    except Exception:
        return None
    return None


def _get_process_tree_pids(root_pid: int) -> List[int]:
    """Enumerate main PID plus descendant worker PIDs on Linux /proc."""
    seen: List[int] = [int(root_pid)]
    visited = {int(root_pid)}
    queue: List[int] = [int(root_pid)]
    for _ in range(64):
        if not queue:
            break
        cur = queue.pop(0)
        task_dir = Path(f'/proc/{cur}/task')
        if not task_dir.is_dir():
            continue
        try:
            for ch_file in task_dir.glob('*/children'):
                for tok in ch_file.read_text(encoding='utf-8', errors='ignore').split():
                    cpid = int(tok)
                    if cpid not in visited:
                        visited.add(cpid)
                        seen.append(cpid)
                        queue.append(cpid)
        except Exception:
            continue
    return seen


def _get_process_ram_mb() -> Dict[str, Any]:
    """Cross-platform main RSS, lifetime HWM, process-tree RSS (including DataLoader workers), and system RAM."""
    rss_mb: Optional[float] = None
    lifetime_hwm_mb: Optional[float] = None
    tree_rss_mb: Optional[float] = None
    worker_count: int = 0
    tree_tracked: bool = False
    try:
        proc_status = Path('/proc/self/status')
        if proc_status.is_file():
            for line in proc_status.read_text(encoding='utf-8', errors='ignore').splitlines():
                if line.startswith('VmRSS:'):
                    rss_mb = float(int(line.split()[1]) / 1024.0)
                elif line.startswith('VmHWM:'):
                    lifetime_hwm_mb = float(int(line.split()[1]) / 1024.0)
            pids = _get_process_tree_pids(os.getpid())
            rss_vals = [v for v in (_read_proc_rss_mb(pid) for pid in pids) if v is not None]
            if rss_vals:
                tree_rss_mb = float(sum(rss_vals))
                worker_count = max(0, len(rss_vals) - 1)
                tree_tracked = True
        elif os.name == 'nt':
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ('cb', ctypes.c_ulong),
                    ('PageFaultCount', ctypes.c_ulong),
                    ('PeakWorkingSetSize', ctypes.c_size_t),
                    ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t),
                    ('PeakPagefileUsage', ctypes.c_size_t),
                ]
            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            hproc = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
                rss_mb = float(counters.WorkingSetSize / (1024.0 ** 2))
                lifetime_hwm_mb = float(counters.PeakWorkingSetSize / (1024.0 ** 2))
                tree_rss_mb = rss_mb
    except Exception:
        pass
    sys_ram = _get_system_ram_mb()
    return {
        'main_rss_mb': rss_mb,
        'process_tree_rss_mb': tree_rss_mb if tree_rss_mb is not None else rss_mb,
        'process_tree_tracked': tree_tracked,
        'worker_process_count': int(worker_count),
        'process_lifetime_hwm_mb': lifetime_hwm_mb,
        'ram_rss_mb': rss_mb,
        'ram_peak_mb': lifetime_hwm_mb,
        **sys_ram,
    }


def write_nb_provenance_bundle(
    output_dir: Path,
    runtime_cfg: Dict[str, Any],
    resolved_assets: Optional[Dict[str, Any]],
    result_payload: Optional[Dict[str, Any]],
    status_str: str,
    error_repr: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist runtime_config.json, resolved_assets.json, notebook_provenance.json, environment_freeze.txt, execution_status.json."""
    out = Path(output_dir).resolve()
    _assert_drive_mounted_for_path(out)
    out.mkdir(parents=True, exist_ok=True)
    _atomic_write_json_nb(out / 'runtime_config.json', runtime_cfg)
    _atomic_write_json_nb(out / 'resolved_assets.json', resolved_assets or {'status': 'NOT_RESOLVED_IN_THIS_MODE'})

    freeze_path = out / 'environment_freeze.txt'
    if not freeze_path.is_file():
        try:
            freeze_txt = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True, timeout=60)
        except Exception as exc:
            freeze_txt = f'# pip freeze unavailable: {exc}\n'
        freeze_path.write_text(freeze_txt, encoding='utf-8')

    nb_prov = {
        'notebook_slug': runtime_cfg.get('notebook_slug'),
        'notebook_code_sha256': globals().get('NOTEBOOK_CODE_SHA256'),
        'mode': runtime_cfg.get('mode'),
        'plan_path': runtime_cfg.get('plan_path'),
        'plan_lock_path': runtime_cfg.get('plan_lock_path'),
        'versions': _RUNTIME_ENV_VERSIONS,
        'recorded_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    }
    _atomic_write_json_nb(out / 'notebook_provenance.json', nb_prov)

    artifacts = sorted(str(p.relative_to(out).as_posix()) for p in out.rglob('*') if p.is_file())
    exec_status = {
        'status': status_str,
        'mode': runtime_cfg.get('mode'),
        'output_dir': str(out),
        'recorded_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'error': error_repr,
        'result_summary': result_payload,
        'artifact_count': len(artifacts),
        'artifacts_sample': artifacts[:60],
    }
    _atomic_write_json_nb(out / 'execution_status.json', exec_status)
    return exec_status


RUNTIME_CONFIG: Dict[str, Any] = resolve_notebook_runtime_paths('e3_brc', mode=MODE, run_tag=RUN_TAG)
print('Resolved RUNTIME_CONFIG:', json.dumps(RUNTIME_CONFIG, indent=2))

# %% [markdown]
# ## Embedded Standalone Project Modules

# %% [markdown]
# ### Embedded `experiments.mlwa.constants`

# %%
"""Canonical constants, status codes, and portable environment resolution for MLWA journal experiments."""


COHORT_ORDER: Tuple[str, ...] = ("aptos", "idrid", "messidor2", "ddr", "eyepacs", "deepdrid")
CANONICAL_FOLD_TO_COHORT: Dict[int, str] = {i: c for i, c in enumerate(COHORT_ORDER)}
COHORT_TO_FOLD: Dict[str, int] = {c: i for i, c in enumerate(COHORT_ORDER)}

COHORT_LABELS: Dict[str, str] = {
    "aptos": "APTOS 2019",
    "idrid": "IDRiD",
    "messidor2": "Messidor-2",
    "ddr": "DDR",
    "eyepacs": "EyePACS",
    "deepdrid": "DeepDRiD",
}

PROB_COLS: Tuple[str, ...] = ("p0", "p1", "p2", "p3", "p4")
THETA_COLS: Tuple[str, ...] = ("theta0", "theta1", "theta2", "theta3")
TIE_TOL: float = 1e-12
SCHEMA_VERSION: str = "mlwa_journal_v1"

STATUS_PLANNED = "PLANNED"
STATUS_PREFLIGHT_OK = "PREFLIGHT_OK"
STATUS_PENDING_ASSETS = "PENDING_ASSETS"
STATUS_RUNNING = "RUNNING"
STATUS_INTERRUPTED = "INTERRUPTED"
STATUS_FAILED = "FAILED"
STATUS_COMPLETE = "COMPLETE"
STATUS_DIAGNOSTIC_REPLAY = "DIAGNOSTIC_REPLAY"
STATUS_SKIPPED_GATE_NOT_MET = "SKIPPED_GATE_NOT_MET"
STATUS_TEST_ONLY = "TEST_ONLY"

STATUS_CODES: Tuple[str, ...] = (
    STATUS_PLANNED,
    STATUS_PREFLIGHT_OK,
    STATUS_PENDING_ASSETS,
    STATUS_RUNNING,
    STATUS_INTERRUPTED,
    STATUS_FAILED,
    STATUS_COMPLETE,
    STATUS_DIAGNOSTIC_REPLAY,
    STATUS_SKIPPED_GATE_NOT_MET,
    STATUS_TEST_ONLY,
)

REQUIRED_PREDICTION_COLUMNS: Tuple[str, ...] = (
    "study_id",
    "protocol_id",
    "run_id",
    "experiment",
    "config_id",
    "architecture_id",
    "head_type",
    "objective_id",
    "clm_link",
    "fold_id",
    "cohort",
    "seed_train",
    "split_role",
    "epoch",
    "checkpoint_sha256",
    "image_key",
    "image_id",
    "patient_key",
    "patient_identity_status",
    "y_true",
    *PROB_COLS,
    "pred_native",
    "s",
    *THETA_COLS,
    "feature_file",
    "feature_row",
    "manifest_sha256",
    "preprocessing_id",
    "schema_version",
    "code_sha256",
    "plan_sha256",
)


def is_colab_runtime() -> bool:
    """Detect Google Colab runtime cleanly via environment markers or loaded module."""
    return (
        "COLAB_RELEASE_TAG" in os.environ
        or "COLAB_BACKEND_VERSION" in os.environ
        or "google.colab" in sys.modules
    )


def find_optional_repo_root(start: Optional[Path] = None) -> Optional[Path]:
    """Return optional source repository root ONLY if pyproject.toml and experiments/mlwa/ exist."""
    cands = []
    if start is not None:
        cands.append(Path(start).expanduser().resolve())
    cands.append(Path.cwd().resolve())
    if "__file__" in globals():
        cands.append(Path(__file__).resolve().parents[2])
    for base in cands:
        for cur in (base, *base.parents):
            if (cur / "pyproject.toml").is_file() and (cur / "experiments" / "mlwa").is_dir():
                return cur
    return None


def find_repo_root(start: Optional[Path] = None) -> Path:
    """Locate optional repo root without silently discarding an explicit research root."""
    repo = find_optional_repo_root(start)
    if repo is not None:
        return repo
    if start is not None:
        return Path(start).expanduser().resolve()
    if "__file__" in globals():
        return Path(__file__).resolve().parents[2]
    return Path.cwd().resolve()


def _pick_env_or_override(
    explicit_value: Optional[Any],
    env_names: Tuple[str, ...],
    default_value: Optional[Path],
) -> Optional[Path]:
    if explicit_value is not None:
        return Path(explicit_value).expanduser().resolve()
    for env_name in env_names:
        val = os.environ.get(env_name)
        if val:
            return Path(val).expanduser().resolve()
    return default_value.expanduser().resolve() if default_value is not None else None


def resolve_runtime_paths(
    repo_root: Optional[Path] = None,
    *,
    in_colab: Optional[bool] = None,
    explicit_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve portable runtime paths using Notebook 00 Colab/Drive defaults and strict precedence.

    Precedence for every path:
      1. Explicit non-None override in ``explicit_overrides`` (or ``repo_root`` when repo is absent).
      2. Corresponding ``DR_*`` environment variable.
      3. Google Colab / Notebook 00 defaults (``/content/drive/MyDrive/dr_thesis``, ``/content/dr_thesis_work``)
         when running in Colab, or current local root otherwise.
    """
    ovr = explicit_overrides or {}
    colab = is_colab_runtime() if in_colab is None else bool(in_colab)
    optional_repo = find_optional_repo_root(repo_root)

    default_thesis_root = (
        Path("/content/drive/MyDrive/dr_thesis")
        if colab
        else (Path(repo_root).expanduser().resolve() if repo_root is not None else (optional_repo or Path.cwd().resolve()))
    )
    dr_root = _pick_env_or_override(
        ovr.get("dr_root") if ovr.get("dr_root") is not None else ovr.get("thesis_root"),
        ("DR_ROOT", "DR_THESIS_ROOT"),
        default_thesis_root,
    )
    assert dr_root is not None

    inputs = _pick_env_or_override(ovr.get("inputs"), ("DR_INPUTS",), dr_root / "inputs")
    assert inputs is not None
    outputs_base = _pick_env_or_override(ovr.get("outputs"), ("DR_OUTPUTS",), dr_root / "outputs")
    assert outputs_base is not None
    default_work = Path("/content/dr_thesis_work") if colab else (dr_root / "work")
    work = _pick_env_or_override(ovr.get("work"), ("DR_WORK",), default_work)
    assert work is not None

    # Asset defaults compatible with Notebook 00 (supporting both ZIP archives and directories)
    img_zip_cand = inputs / "native_cropped.zip"
    img_dir_cand = inputs / "native_cropped"
    default_images = img_zip_cand if img_zip_cand.is_file() else (img_dir_cand if img_dir_cand.is_dir() else img_zip_cand)
    images = _pick_env_or_override(
        ovr.get("images") if ovr.get("images") is not None else ovr.get("image_source"),
        ("DR_IMAGES", "DR_IMAGE_SOURCE"),
        default_images,
    )
    assert images is not None

    fold_dir_cand = inputs / "lodo_folds"
    fold_zip_cand = inputs / "lodo_folds.zip"
    default_folds = fold_zip_cand if (not fold_dir_cand.is_dir() and fold_zip_cand.is_file()) else fold_dir_cand
    folds = _pick_env_or_override(
        ovr.get("folds") if ovr.get("folds") is not None else ovr.get("fold_source"),
        ("DR_FOLDS", "DR_FOLD_SOURCE"),
        default_folds,
    )
    assert folds is not None

    ckpt_zip_cand = inputs / "checkpoints.zip"
    ckpt_dir_cand = inputs / "checkpoints"
    default_ckpts = ckpt_zip_cand if ckpt_zip_cand.is_file() else (ckpt_dir_cand if ckpt_dir_cand.is_dir() else ckpt_zip_cand)
    checkpoints = _pick_env_or_override(
        ovr.get("checkpoints") if ovr.get("checkpoints") is not None else ovr.get("checkpoint_source"),
        ("DR_CHECKPOINTS", "DR_CHECKPOINT_SOURCE"),
        default_ckpts,
    )
    assert checkpoints is not None

    reference_path = _pick_env_or_override(
        ovr.get("reference_path"),
        ("DR_REFERENCE",),
        inputs / "reference" / "lodo_summary_with_calibrated_screening.json",
    )
    patient_map = _pick_env_or_override(ovr.get("patient_map"), ("DR_PATIENT_MAP",), None)
    pooled_ckpts = _pick_env_or_override(ovr.get("pooled_checkpoints"), ("DR_POOLED_CHECKPOINTS",), inputs / "checkpoints_head_ablation")
    pooled_meta = _pick_env_or_override(ovr.get("pooled_metadata"), ("DR_POOLED_METADATA",), inputs / "hybrid")

    p0_run_id = str(ovr.get("p0_run_id") or os.environ.get("DR_P0_ID", "p0_thesis_fp32"))
    default_p0_colab = outputs_base / "mlwa" / p0_run_id
    repo_p0_cand = (optional_repo / "result" / "p0_fp32_main_lodo_v1") if optional_repo is not None else None
    if ovr.get("p0_run") is not None:
        p0_run = Path(ovr["p0_run"]).expanduser().resolve()
    elif os.environ.get("DR_P0_RUN"):
        p0_run = Path(os.environ["DR_P0_RUN"]).expanduser().resolve()
    elif ovr.get("p0_run_id") or os.environ.get("DR_P0_ID") or default_p0_colab.exists() or colab or repo_p0_cand is None:
        p0_run = default_p0_colab.resolve()
    elif repo_p0_cand.is_dir():
        p0_run = repo_p0_cand.resolve()
    else:
        p0_run = default_p0_colab.resolve()

    if ovr.get("journal_outputs_root") is not None:
        journal_outputs_root = Path(ovr["journal_outputs_root"]).expanduser().resolve()
    elif os.environ.get("DR_JOURNAL_OUTPUTS"):
        journal_outputs_root = Path(os.environ["DR_JOURNAL_OUTPUTS"]).expanduser().resolve()
    else:
        journal_outputs_root = (outputs_base / "mlwa_journal").resolve()

    if ovr.get("journal_output") is not None:
        journal_output = Path(ovr["journal_output"]).expanduser().resolve()
    else:
        journal_output = (journal_outputs_root / "06_preflight_and_pilot").resolve()

    plan_candidates = [dr_root / "docs" / "mlwa" / "analysis_plan.md", inputs / "analysis_plan.md"]
    if optional_repo is not None:
        plan_candidates.append(optional_repo / "docs" / "mlwa" / "analysis_plan.md")
    default_plan = next((p for p in plan_candidates if p.is_file()), dr_root / "docs" / "mlwa" / "analysis_plan.md")
    plan_path = _pick_env_or_override(ovr.get("plan_path"), ("DR_PLAN_PATH",), default_plan)
    assert plan_path is not None
    default_lock = plan_path.with_name("analysis_plan.lock.json")
    plan_lock_path = _pick_env_or_override(ovr.get("plan_lock_path"), ("DR_PLAN_LOCK_PATH",), default_lock)

    image_root_override = _pick_env_or_override(ovr.get("image_root_override"), ("DR_IMAGE_ROOT_OVERRIDE",), None)
    manifest_root_override = _pick_env_or_override(ovr.get("manifest_root_override"), ("DR_MANIFEST_ROOT_OVERRIDE",), None)

    return {
        "in_colab": colab,
        "optional_repo_root": optional_repo,
        "repo_root": optional_repo if optional_repo is not None else dr_root,
        "dr_root": dr_root,
        "thesis_root": dr_root,
        "inputs": inputs,
        "outputs": outputs_base,
        "work": work,
        "images": images,
        "image_source": images,
        "folds": folds,
        "fold_source": folds,
        "checkpoints": checkpoints,
        "checkpoint_source": checkpoints,
        "reference_path": reference_path,
        "patient_map": patient_map,
        "pooled_checkpoints": pooled_ckpts,
        "pooled_metadata": pooled_meta,
        "p0_run_id": p0_run_id,
        "p0_run": p0_run,
        "journal_outputs_root": journal_outputs_root,
        "journal_output": journal_output,
        "plan_path": plan_path,
        "plan_lock_path": plan_lock_path,
        "image_root_override": image_root_override,
        "manifest_root_override": manifest_root_override,
    }

# %% [markdown]
# ### Embedded `experiments.mlwa.config`

# %%
"""Validated configuration dataclasses and deterministic hashing for MLWA journal runs."""


VALID_HEAD_TYPES = ("softmax", "clm", "coral", "corn")
VALID_CLM_LINKS = ("none", "cloglog", "logit", "probit")
VALID_ARCH_IDS = ("dual_branch_mil_v1", "global_resnet50_v1")
VALID_OBJECTIVES = (
    "softmax_ce",
    "softmax_ce_qwk",
    "clm_nll",
    "clm_nll_qwk",
    "cui_cb_ce",
    "menon_logit_adj_ce",
    "clm_cui_weighted_nll",
    "clm_logprob_adjusted_nll",
    "galdran_cost_sensitive_ce",
    "coral_bce",
    "corn_bce",
)
VALID_SAMPLING_POLICIES = ("natural_source_train", "quota_balanced")
VALID_DECODERS = ("argmax", "posterior_median", "rounded_expectation_bayes", "native_legacy_round")


@dataclass(frozen=True)
class SeedConfig:
    """Explicit separation of split, training, resampling, and probe-control seeds."""

    seed_train: int = 0
    seed_split: int = 42
    seed_resampling: int = 42
    seed_probe_control: Tuple[int, ...] = (0, 1, 2)

    def validate(self) -> None:
        if self.seed_train < 0 or self.seed_split < 0 or self.seed_resampling < 0:
            raise ValueError("All seeds must be non-negative integers.")
        if not self.seed_probe_control or any(s < 0 for s in self.seed_probe_control):
            raise ValueError("seed_probe_control must contain non-negative integer seeds.")


@dataclass(frozen=True)
class ModelSpec:
    """Architecture, head, link, and preprocessing contract (distinct from objective and decoder)."""

    architecture_id: str = "dual_branch_mil_v1"
    backbone_name: str = "resnet50"
    head_type: str = "softmax"
    clm_link: str = "none"
    pretrained: bool = True
    use_local_branch: bool = True
    use_nonlocal: bool = True
    use_quadrant_tokens: bool = True
    use_cbam: bool = True
    fusion_dim: int = 512
    dropout: float = 0.3
    eval_patch_chunk_size: Optional[int] = 32
    preprocessing_id: str = "ben_graham_green_512_fov15_p128_s96"

    def validate(self) -> None:
        if self.architecture_id not in VALID_ARCH_IDS:
            raise ValueError(f"Unsupported architecture_id '{self.architecture_id}'.")
        if self.head_type not in VALID_HEAD_TYPES:
            raise ValueError(f"Unsupported head_type '{self.head_type}'.")
        if self.head_type == "clm" and self.clm_link not in ("cloglog", "logit", "probit"):
            raise ValueError(f"CLM head requires clm_link in cloglog|logit|probit, got '{self.clm_link}'.")
        if self.head_type != "clm" and self.clm_link != "none":
            raise ValueError(f"Non-CLM head '{self.head_type}' must have clm_link='none', got '{self.clm_link}'.")
        if self.architecture_id == "global_resnet50_v1" and self.use_local_branch:
            raise ValueError("global_resnet50_v1 cannot enable use_local_branch=True.")
        if self.fusion_dim <= 0 or (self.eval_patch_chunk_size is not None and self.eval_patch_chunk_size <= 0):
            raise ValueError("fusion_dim and eval_patch_chunk_size must be positive.")


@dataclass(frozen=True)
class ObjectiveSpec:
    """Explicit training objective specification preventing silent QWK or double-rebalancing bugs."""

    objective_id: str = "softmax_ce"
    use_qwk: bool = False
    target_qwk_weight: float = 0.4
    qwk_warmup_epochs: int = 15
    qwk_schedule_mode: str = "linear"
    cui_beta: float = 0.9999
    logit_adj_tau_train: float = 1.0
    galdran_lambda: float = 1.0
    galdran_power: int = 2
    galdran_normalize_cost: bool = False
    allow_combined_rebalancing: bool = False

    def validate(self, model: ModelSpec, sampling_policy: str) -> None:
        if self.objective_id == "exp_mse":
            raise NotImplementedError(
                "BLOCKED_BY_REFERENCE (NEEDS_METHOD_SPEC): Stelter et al. (NLDL 2026, PMLR Vol. 307, "
                "pp. 388-414; Trustworthy-AI-UU-NKI/Ordinal-DR-Grading: utils/losses.py) exp_MSE "
                "exact equation and source code are not verified offline. Do not invent from name."
            )
        if self.objective_id not in VALID_OBJECTIVES:
            raise ValueError(f"Unsupported objective_id '{self.objective_id}'.")

        if isinstance(self.galdran_power, bool) or self.galdran_power not in (1, 2):
            raise ValueError(f"galdran_power must be 1 or 2, got {self.galdran_power!r}.")
        if self.galdran_lambda < 0.0:
            raise ValueError(f"galdran_lambda must be >= 0.0, got {self.galdran_lambda}.")

        is_softmax_obj = self.objective_id in (
            "softmax_ce",
            "softmax_ce_qwk",
            "cui_cb_ce",
            "menon_logit_adj_ce",
            "galdran_cost_sensitive_ce",
        )
        is_clm_obj = self.objective_id in (
            "clm_nll",
            "clm_nll_qwk",
            "clm_cui_weighted_nll",
            "clm_logprob_adjusted_nll",
        )
        if is_softmax_obj and model.head_type != "softmax":
            raise ValueError(
                f"Objective '{self.objective_id}' requires head_type='softmax' (got '{model.head_type}'). "
                "Do not silently apply Softmax logit adjustment/CE to scalar CLM outputs."
            )
        if is_clm_obj and model.head_type != "clm":
            raise ValueError(f"Objective '{self.objective_id}' requires head_type='clm', got '{model.head_type}'.")
        if self.objective_id == "coral_bce" and model.head_type != "coral":
            raise ValueError("coral_bce requires head_type='coral'.")
        if self.objective_id == "corn_bce" and model.head_type != "corn":
            raise ValueError("corn_bce requires head_type='corn'.")

        if self.objective_id in ("softmax_ce_qwk", "clm_nll_qwk"):
            if not self.use_qwk or self.target_qwk_weight <= 0.0:
                raise ValueError(f"QWK-enabled objective '{self.objective_id}' requires use_qwk=True and target_qwk_weight > 0.")
        elif self.use_qwk:
            raise ValueError(f"Pure objective '{self.objective_id}' must set use_qwk=False (no silent QWK injection).")

        if not (0.0 <= self.cui_beta < 1.0):
            raise ValueError(f"cui_beta must lie in [0, 1), got {self.cui_beta}.")
        if self.qwk_schedule_mode not in ("linear", "fixed"):
            raise ValueError(f"Unsupported qwk_schedule_mode '{self.qwk_schedule_mode}'.")

        is_loss_rebalanced = self.objective_id in (
            "cui_cb_ce",
            "menon_logit_adj_ce",
            "clm_cui_weighted_nll",
            "clm_logprob_adjusted_nll",
        )
        if is_loss_rebalanced and sampling_policy == "quota_balanced" and not self.allow_combined_rebalancing:
            raise ValueError(
                f"Refusing unintended double rebalancing: objective '{self.objective_id}' with "
                f"sampling_policy='quota_balanced' requires allow_combined_rebalancing=True."
            )


@dataclass(frozen=True)
class TrainingSpec:
    """Shared optimization, batching, warmup, and checkpoint-selection settings."""

    epochs: int = 30
    batch_size: int = 12
    grad_accum_steps: int = 1
    lr: float = 1e-4
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    cosine_t_max: int = 30
    min_lr: float = 1e-6
    patience: int = 15
    grad_clip: float = 1.0
    amp_mode: str = "auto"
    checkpoint_selection_decoder: str = "argmax"
    sampling_policy: str = "natural_source_train"
    quota_target_per_class: int = 2000
    allow_grad_accum_qwk_mismatch: bool = False

    def validate(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0 or self.grad_accum_steps <= 0 or self.patience <= 0:
            raise ValueError("epochs, batch_size, grad_accum_steps, and patience must be positive.")
        if self.lr <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("lr must be > 0 and weight_decay >= 0.")
        if self.checkpoint_selection_decoder not in VALID_DECODERS:
            raise ValueError(f"Unsupported checkpoint_selection_decoder '{self.checkpoint_selection_decoder}'.")
        if self.sampling_policy not in VALID_SAMPLING_POLICIES:
            raise ValueError(f"Unsupported sampling_policy '{self.sampling_policy}'.")
        if self.grad_accum_steps > 1 and not self.allow_grad_accum_qwk_mismatch:
            raise ValueError(
                "grad_accum_steps > 1 alters BatchNorm and batch-coupled QWK observation batch size relative to "
                "physical batch_size; set allow_grad_accum_qwk_mismatch=True explicitly if intended."
            )


@dataclass(frozen=True)
class JournalExperimentConfig:
    """Top-level immutable configuration unit for one MLWA journal training/eval job."""

    study_id: str = "mlwa_dr_ordinal_extension"
    protocol_id: str = "mlwa_journal_v1"
    run_id: str = "journal_run_001"
    experiment: str = "E2"
    config_id: str = "E2_A_softmax_ce"
    fold_id: int = 0
    cohort: str = "aptos"
    seeds: SeedConfig = field(default_factory=SeedConfig)
    model: ModelSpec = field(default_factory=ModelSpec)
    objective: ObjectiveSpec = field(default_factory=ObjectiveSpec)
    training: TrainingSpec = field(default_factory=TrainingSpec)
    is_test_only: bool = False

    def validate(self) -> None:
        if self.fold_id not in CANONICAL_FOLD_TO_COHORT:
            raise ValueError(f"Invalid fold_id={self.fold_id}; expected 0..5.")
        expected_cohort = CANONICAL_FOLD_TO_COHORT[self.fold_id]
        if self.cohort != expected_cohort:
            raise ValueError(
                f"Mismatched fold_id={self.fold_id} and cohort='{self.cohort}'; "
                f"canonical LODO cohort is '{expected_cohort}'."
            )
        self.seeds.validate()
        self.model.validate()
        self.training.validate()
        self.objective.validate(self.model, self.training.sampling_policy)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def save_json(self, path: Path) -> None:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "JournalExperimentConfig":
        cfg = cls(
            study_id=raw["study_id"],
            protocol_id=raw["protocol_id"],
            run_id=raw["run_id"],
            experiment=raw["experiment"],
            config_id=raw["config_id"],
            fold_id=int(raw["fold_id"]),
            cohort=str(raw["cohort"]),
            seeds=SeedConfig(
                seed_train=int(raw["seeds"]["seed_train"]),
                seed_split=int(raw["seeds"]["seed_split"]),
                seed_resampling=int(raw["seeds"]["seed_resampling"]),
                seed_probe_control=tuple(int(x) for x in raw["seeds"]["seed_probe_control"]),
            ),
            model=ModelSpec(**raw["model"]),
            objective=ObjectiveSpec(**raw["objective"]),
            training=TrainingSpec(**raw["training"]),
            is_test_only=bool(raw.get("is_test_only", False)),
        )
        cfg.validate()
        return cfg

    @classmethod
    def load_json(cls, path: Path) -> "JournalExperimentConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


def build_factorial_cell_spec(cell: str, pretrained: bool = True) -> Tuple[str, ModelSpec, ObjectiveSpec]:
    """Return canonical ModelSpec and ObjectiveSpec for E2 cells A, B, C, or D."""
    c = cell.strip().upper()
    if c == "A":
        return (
            "E2_A_softmax_ce",
            ModelSpec(head_type="softmax", clm_link="none", pretrained=pretrained),
            ObjectiveSpec(objective_id="softmax_ce", use_qwk=False),
        )
    if c == "B":
        return (
            "E2_B_softmax_ce_qwk",
            ModelSpec(head_type="softmax", clm_link="none", pretrained=pretrained),
            ObjectiveSpec(objective_id="softmax_ce_qwk", use_qwk=True, target_qwk_weight=0.4, qwk_warmup_epochs=15),
        )
    if c == "C":
        return (
            "E2_C_clm_cloglog_nll",
            ModelSpec(head_type="clm", clm_link="cloglog", pretrained=pretrained),
            ObjectiveSpec(objective_id="clm_nll", use_qwk=False),
        )
    if c == "D":
        return (
            "E2_D_clm_cloglog_nll_qwk",
            ModelSpec(head_type="clm", clm_link="cloglog", pretrained=pretrained),
            ObjectiveSpec(objective_id="clm_nll_qwk", use_qwk=True, target_qwk_weight=0.4, qwk_warmup_epochs=15),
        )
    raise ValueError(f"Unknown E2 cell '{cell}'. Expected A, B, C, or D.")

# %% [markdown]
# ### Embedded `experiments.mlwa.plan`

# %%
"""Draft/Frozen verification and reproducible locking for docs/mlwa/analysis_plan.md."""


def _parse_plan_metadata(text: str) -> Dict[str, str]:
    meta: Dict[str, str] = {}
    for line in text.splitlines()[:25]:
        m = re.match(r"^\*\*([A-Za-z0-9_]+)\*\*:\s*(.+?)\s*$", line.strip())
        if m:
            meta[m.group(1)] = m.group(2).strip("` ")
    return meta


def compute_plan_sha256(plan_path: Path) -> str:
    data = Path(plan_path).read_bytes()
    return hashlib.sha256(data).hexdigest()


def _git_head(repo_root: Path) -> Optional[str]:
    if not (repo_root / ".git").exists():
        return None
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return None


def freeze_analysis_plan(
    plan_path: Path,
    lock_path: Path,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Promote status to FROZEN cleanly and write an immutable lock JSON."""
    plan_path = Path(plan_path).resolve()
    lock_path = Path(lock_path).resolve()
    if not plan_path.is_file():
        raise FileNotFoundError(f"Analysis plan not found: {plan_path}")

    text = plan_path.read_text(encoding="utf-8")
    meta = _parse_plan_metadata(text)
    if meta.get("status", "DRAFT").upper() == "DRAFT":
        text = re.sub(
            r"^\*\*status\*\*:\s*DRAFT\b",
            "**status**: FROZEN",
            text,
            count=1,
            flags=re.MULTILINE,
        )
        plan_path.write_text(text, encoding="utf-8", newline="\n")
        meta = _parse_plan_metadata(text)

    if meta.get("status", "").upper() != "FROZEN":
        raise ValueError(f"Cannot lock plan with status='{meta.get('status')}'; expected DRAFT or FROZEN.")

    plan_sha = compute_plan_sha256(plan_path)
    root = Path(repo_root).resolve() if repo_root else plan_path.parents[2]
    lock_payload: Dict[str, Any] = {
        "schema": "mlwa_analysis_plan_lock_v1",
        "status": "FROZEN",
        "protocol_id": meta.get("protocol_id", "mlwa_journal_v1"),
        "study_id": meta.get("study_id", "mlwa_dr_ordinal_extension"),
        "created_date": meta.get("created_date"),
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git_head(root),
        "plan_relpath": str(plan_path),
        "plan_sha256": plan_sha,
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return lock_payload


def verify_frozen_plan(
    plan_path: Optional[Path],
    lock_path: Optional[Path],
    allow_test_only: bool = False,
) -> Dict[str, Any]:
    """Refuse production runs unless plan status is FROZEN and lock hash matches."""
    if allow_test_only:
        if plan_path is not None and Path(plan_path).is_file():
            return {
                "status": "TEST_ONLY",
                "plan_sha256": compute_plan_sha256(Path(plan_path)),
                "protocol_id": "TEST_ONLY_SYNTHETIC_PLAN",
            }
        return {"status": "TEST_ONLY", "plan_sha256": "TEST_ONLY", "protocol_id": "TEST_ONLY_SYNTHETIC_PLAN"}

    if plan_path is None or lock_path is None:
        raise ValueError("Production execution requires both --plan-path and --plan-lock-path.")
    plan_p = Path(plan_path)
    lock_p = Path(lock_path)
    if not plan_p.is_file():
        raise FileNotFoundError(f"Analysis plan not found: {plan_p}")
    text = plan_p.read_text(encoding="utf-8")
    meta = _parse_plan_metadata(text)
    if meta.get("status", "").upper() != "FROZEN":
        raise RuntimeError(
            f"Refusing production run against unfrozen plan ({plan_p}, status={meta.get('status')}). "
            "Run `python -m experiments.mlwa.plan freeze docs/mlwa/analysis_plan.md --out docs/mlwa/analysis_plan.lock.json` first."
        )
    if not lock_p.is_file():
        raise RuntimeError(f"Refusing production run without plan lock file: {lock_p}")
    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    if lock.get("status") != "FROZEN":
        raise RuntimeError(f"Plan lock status is not FROZEN: {lock.get('status')}")
    actual_sha = compute_plan_sha256(plan_p)
    if lock.get("plan_sha256") != actual_sha:
        raise RuntimeError(
            f"Analysis plan modified after freeze! lock={lock.get('plan_sha256')}, actual={actual_sha}"
        )
    return lock


def inspect_analysis_plan_status(
    plan_path: Optional[Path],
    lock_path: Optional[Path],
) -> Dict[str, Any]:
    """Read-only, non-throwing inspection of analysis plan and freeze lock (never auto-freezes/edits)."""
    if plan_path is None:
        return {
            "status": "MISSING_PLAN",
            "frozen_verified": False,
            "plan_path": None,
            "lock_path": str(lock_path) if lock_path is not None else None,
            "plan_sha256": None,
            "lock_sha256": None,
            "protocol_id": None,
            "reason": "No analysis_plan.md path configured.",
        }
    plan_p = Path(plan_path).expanduser().resolve()
    lock_p = Path(lock_path).expanduser().resolve() if lock_path is not None else None
    if not plan_p.is_file():
        return {
            "status": "MISSING_PLAN",
            "frozen_verified": False,
            "plan_path": str(plan_p),
            "lock_path": str(lock_p) if lock_p is not None else None,
            "plan_sha256": None,
            "lock_sha256": None,
            "protocol_id": None,
            "reason": f"Analysis plan file not found: {plan_p}",
        }

    text = plan_p.read_text(encoding="utf-8")
    meta = _parse_plan_metadata(text)
    actual_sha = compute_plan_sha256(plan_p)
    plan_status = meta.get("status", "UNKNOWN").upper()
    protocol_id = meta.get("protocol_id", "mlwa_journal_v1")

    if plan_status != "FROZEN":
        return {
            "status": "DRAFT_UNFROZEN" if plan_status == "DRAFT" else f"UNFROZEN_{plan_status}",
            "frozen_verified": False,
            "plan_path": str(plan_p),
            "lock_path": str(lock_p) if lock_p is not None else None,
            "plan_sha256": actual_sha,
            "lock_sha256": None,
            "protocol_id": protocol_id,
            "reason": f"Plan status is '{plan_status}', not FROZEN.",
        }

    if lock_p is None or not lock_p.is_file():
        return {
            "status": "LOCK_MISSING",
            "frozen_verified": False,
            "plan_path": str(plan_p),
            "lock_path": str(lock_p) if lock_p is not None else None,
            "plan_sha256": actual_sha,
            "lock_sha256": None,
            "protocol_id": protocol_id,
            "reason": f"Frozen plan lock file missing: {lock_p}",
        }

    try:
        lock = json.loads(lock_p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "status": "INVALID_LOCK",
            "frozen_verified": False,
            "plan_path": str(plan_p),
            "lock_path": str(lock_p),
            "plan_sha256": actual_sha,
            "lock_sha256": None,
            "protocol_id": protocol_id,
            "reason": f"Malformed lock JSON: {exc}",
        }

    if lock.get("status") != "FROZEN":
        return {
            "status": "INVALID_LOCK",
            "frozen_verified": False,
            "plan_path": str(plan_p),
            "lock_path": str(lock_p),
            "plan_sha256": actual_sha,
            "lock_sha256": lock.get("plan_sha256"),
            "protocol_id": lock.get("protocol_id", protocol_id),
            "reason": f"Lock file status is '{lock.get('status')}', expected FROZEN.",
        }

    if lock.get("plan_sha256") != actual_sha:
        return {
            "status": "DIGEST_MISMATCH",
            "frozen_verified": False,
            "plan_path": str(plan_p),
            "lock_path": str(lock_p),
            "plan_sha256": actual_sha,
            "lock_sha256": lock.get("plan_sha256"),
            "protocol_id": lock.get("protocol_id", protocol_id),
            "reason": "analysis_plan.md digest differs from analysis_plan.lock.json.",
        }

    return {
        "status": "FROZEN_VERIFIED",
        "frozen_verified": True,
        "plan_path": str(plan_p),
        "lock_path": str(lock_p),
        "plan_sha256": actual_sha,
        "lock_sha256": lock.get("plan_sha256"),
        "protocol_id": lock.get("protocol_id", protocol_id),
        "reason": "Frozen plan and SHA-256 lock verified.",
    }

# %% [markdown]
# ### Embedded `experiments.mlwa.data_contract`

# %%
"""Data, manifest, image-identity, archive staging, P0 cache, and prediction schema contracts."""


CANONICAL_MANIFEST_FILENAMES: Tuple[str, ...] = tuple(
    f"fold_{fold_id}_{cohort}_{suffix}.csv"
    for fold_id, cohort in CANONICAL_FOLD_TO_COHORT.items()
    for suffix in ("train", "val", "test")
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def object_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def relative_image_path(value: str) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise ValueError("Missing image path entry in manifest.")
    raw_str = str(value).strip()
    if not raw_str or raw_str.lower() == "nan":
        raise ValueError(f"Empty image path entry in manifest: {value!r}")
    parts = PurePosixPath(raw_str.replace("\\", "/")).parts
    lower = [p.lower() for p in parts]
    if "native_cropped" in lower:
        parts = parts[lower.index("native_cropped") + 1 :]
    if not parts or ".." in parts or any(":" in p for p in parts) or parts[0] == "/":
        raise ValueError(f"Unsafe or unresolved relative image path: {value}")
    return PurePosixPath(*parts).as_posix()


def _check_disk_space(dest_parent: Path, needed_bytes: int, label: str) -> None:
    dest_parent = Path(dest_parent)
    dest_parent.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(dest_parent).free
    required_with_margin = int(needed_bytes * 1.05)
    if free_bytes < required_with_margin:
        raise OSError(
            f"Insufficient disk space in {dest_parent} to stage {label}: "
            f"need {required_with_margin / (1024**3):.2f} GiB (including 5% margin), "
            f"available {free_bytes / (1024**3):.2f} GiB."
        )


def stage_asset_with_provenance(
    source: Path,
    workspace: Path,
    *,
    stage_dir_to_ssd: bool = False,
    show_progress: bool = True,
) -> Tuple[Path, Dict[str, Any]]:
    """Stage a ZIP archive (or optional directory) onto local SSD with integrity & cache reuse."""
    src_path = Path(source).expanduser().resolve(strict=True)
    ws_path = Path(workspace).expanduser().resolve()

    if src_path.is_dir():
        if not stage_dir_to_ssd:
            return src_path, {
                "source_path": str(src_path),
                "source_type": "directory",
                "staged_path": str(src_path),
                "staged_to_ssd": False,
                "reused_cache": True,
                "archive_index_sha256": None,
                "uncompressed_bytes": None,
            }

        rel_entries: List[Tuple[str, int]] = []
        total_bytes = 0
        for p in sorted(src_path.rglob("*")):
            if p.is_file():
                sz = int(p.stat().st_size)
                rel_entries.append((p.relative_to(src_path).as_posix(), sz))
                total_bytes += sz
        key = object_hash(rel_entries)
        target = ws_path / f"{src_path.name}_{key[:16]}"
        ready = target / ".archive-complete"
        if ready.is_file() and ready.read_text(encoding="utf-8").strip() == key:
            all_ok = all((target / rel).is_file() and (target / rel).stat().st_size == sz for rel, sz in rel_entries)
            if all_ok:
                return target, {
                    "source_path": str(src_path),
                    "source_type": "directory",
                    "staged_path": str(target),
                    "staged_to_ssd": True,
                    "reused_cache": True,
                    "archive_index_sha256": key,
                    "uncompressed_bytes": total_bytes,
                }
            shutil.rmtree(target, ignore_errors=True)

        _check_disk_space(ws_path, total_bytes, src_path.name)
        temp = target.with_name(f"{target.name}.{uuid4().hex}.partial")
        temp.mkdir(parents=True, exist_ok=True)
        try:
            iterator = tqdm(rel_entries, desc=f"Staging {src_path.name}", disable=not show_progress)
            for rel, _ in iterator:
                dst = temp.joinpath(*PurePosixPath(rel).parts)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_path / rel, dst)
            (temp / ".archive-complete").write_text(key, encoding="utf-8")
            try:
                temp.rename(target)
            except OSError:
                if not ready.is_file() or ready.read_text(encoding="utf-8").strip() != key:
                    raise
        finally:
            if temp.exists():
                shutil.rmtree(temp, ignore_errors=True)
        return target, {
            "source_path": str(src_path),
            "source_type": "directory",
            "staged_path": str(target),
            "staged_to_ssd": True,
            "reused_cache": False,
            "archive_index_sha256": key,
            "uncompressed_bytes": total_bytes,
        }

    with zipfile.ZipFile(src_path) as archive:
        entries = archive.infolist()
        seen = set()
        needed = 0
        for info in entries:
            name = info.filename.replace("\\", "/")
            rel = PurePosixPath(name)
            is_symlink = ((info.external_attr >> 16) & 0o170000) == 0o120000
            if rel.is_absolute() or ".." in rel.parts or ":" in name or is_symlink or not rel.parts:
                raise ValueError(f"Unsafe ZIP member: {info.filename}")
            if name.casefold() in seen:
                raise ValueError(f"Duplicate ZIP member path: {info.filename}")
            seen.add(name.casefold())
            if not info.is_dir():
                needed += int(info.file_size)

        index = [(m.filename, m.file_size, m.CRC) for m in entries]
        key = object_hash(index)
        target = ws_path / f"{src_path.stem}_{key[:16]}"
        ready = target / ".archive-complete"
        if ready.is_file() and ready.read_text(encoding="utf-8").strip() == key:
            # Verify no member is missing or truncated before reusing cached extraction
            intact = all(
                m.is_dir()
                or (
                    target.joinpath(*PurePosixPath(m.filename.replace("\\", "/")).parts).is_file()
                    and target.joinpath(*PurePosixPath(m.filename.replace("\\", "/")).parts).stat().st_size == m.file_size
                )
                for m in entries
            )
            if intact:
                return target, {
                    "source_path": str(src_path),
                    "source_type": "zip",
                    "staged_path": str(target),
                    "staged_to_ssd": True,
                    "reused_cache": True,
                    "archive_index_sha256": key,
                    "uncompressed_bytes": needed,
                }
            shutil.rmtree(target, ignore_errors=True)

        _check_disk_space(ws_path, needed, src_path.name)
        temp = target.with_name(f"{target.name}.{uuid4().hex}.partial")
        temp.mkdir(parents=True, exist_ok=True)
        try:
            iterator = tqdm(entries, desc=f"Extracting {src_path.name}", disable=not show_progress)
            for m in iterator:
                parts = PurePosixPath(m.filename.replace("\\", "/")).parts
                dest = temp.joinpath(*parts)
                if not dest.resolve().is_relative_to(temp.resolve()):
                    raise ValueError(f"Path traversal blocked: {m.filename}")
                if m.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(m) as src, dest.open("wb") as dst:
                        shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
            (temp / ".archive-complete").write_text(key, encoding="utf-8")
            try:
                temp.rename(target)
            except OSError:
                if not ready.is_file() or ready.read_text(encoding="utf-8").strip() != key:
                    raise
        finally:
            if temp.exists():
                shutil.rmtree(temp, ignore_errors=True)

    return target, {
        "source_path": str(src_path),
        "source_type": "zip",
        "staged_path": str(target),
        "staged_to_ssd": True,
        "reused_cache": False,
        "archive_index_sha256": key,
        "uncompressed_bytes": needed,
    }


def stage_archive_safe(
    source: Path,
    workspace: Path,
    *,
    stage_dir_to_ssd: bool = False,
    show_progress: bool = False,
) -> Path:
    """Safely extract an immutable ZIP to a keyed local folder or return an existing directory."""
    staged, _ = stage_asset_with_provenance(
        source,
        workspace,
        stage_dir_to_ssd=stage_dir_to_ssd,
        show_progress=show_progress,
    )
    return staged


def containing(root: Path, filename: str) -> Path:
    """Locate the unique parent directory below ``root`` containing ``filename`` (Notebook 00 helper)."""
    root = Path(root).expanduser().resolve()
    if (root / filename).is_file():
        return root
    matches = sorted(root.rglob(filename))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one '{filename}' below {root}, found {len(matches)}: {matches[:5]}")
    return matches[0].parent


def discover_manifest_root(
    staged_fold_dir: Path,
    manifest_root_override: Optional[Path] = None,
) -> Path:
    """Locate and verify all 18 canonical LODO manifest files across folds 0..5."""
    root = (
        Path(manifest_root_override).expanduser().resolve(strict=True)
        if manifest_root_override is not None
        else containing(staged_fold_dir, "fold_0_aptos_train.csv")
    )
    missing = [name for name in CANONICAL_MANIFEST_FILENAMES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Manifest directory {root} is missing {len(missing)} canonical LODO files: {missing[:6]}"
        )
    return root


def find_unique_root(extracted: Path, required_relpaths: Sequence[str]) -> Path:
    """Discover the unique root directory under ``extracted`` containing all ``required_relpaths``."""
    extracted = Path(extracted).expanduser().resolve()
    if not required_relpaths:
        raise ValueError("Cannot discover image root from an empty relative-path list.")
    normalized = [PurePosixPath(str(rel).replace("\\", "/")) for rel in required_relpaths]
    probe = normalized[0]

    candidate_roots: List[Path] = [extracted, extracted / "native_cropped"]
    for p in extracted.rglob(probe.name):
        root = p
        for _ in probe.parts:
            root = root.parent
        candidate_roots.append(root)

    seen_str = set()
    valid_candidates: List[Path] = []
    for cand in candidate_roots:
        resolved = cand.resolve()
        key = str(resolved)
        if key in seen_str or not resolved.is_dir():
            continue
        seen_str.add(key)
        if all(resolved.joinpath(*rel.parts).is_file() for rel in normalized):
            valid_candidates.append(resolved)

    if len(valid_candidates) != 1:
        raise ValueError(
            f"Expected one unique image root below {extracted} containing {len(normalized)} required files; "
            f"found {len(valid_candidates)}: {[str(c) for c in valid_candidates[:5]]}. "
            "Set DR_IMAGE_ROOT_OVERRIDE / IMAGE_ROOT_OVERRIDE if needed."
        )
    return valid_candidates[0]


def _check_non_empty_column(df: pd.DataFrame, col: str, context: str) -> None:
    if df[col].isna().any():
        raise ValueError(f"Manifest column '{col}' contains missing/NaN values in {context}.")
    stripped = df[col].astype(str).str.strip()
    if (stripped == "").any() or (stripped.str.lower() == "nan").any():
        raise ValueError(f"Manifest column '{col}' contains empty/invalid string identifiers in {context}.")


def normalize_manifest_df(
    df: pd.DataFrame,
    patient_map: Optional[Path] = None,
    images_root: Optional[Path] = None,
    context: str = "manifest",
) -> pd.DataFrame:
    """Attach canonical image_key, grouping/patient_key, and identity status cleanly."""
    out = df.copy()
    id_col = "image_id"
    if id_col not in out.columns:
        raise ValueError("Manifest missing required column 'image_id'.")
    y_col = "diagnosis" if "diagnosis" in out.columns else ("y_true" if "y_true" in out.columns else None)
    if y_col is None:
        raise ValueError("Manifest missing label column ('diagnosis' or 'y_true').")
    cohort_col = "dataset_key" if "dataset_key" in out.columns else ("cohort" if "cohort" in out.columns else None)
    if cohort_col is None:
        raise ValueError("Manifest missing cohort column ('dataset_key' or 'cohort').")

    _check_non_empty_column(out, id_col, context)
    _check_non_empty_column(out, cohort_col, context)
    if out[y_col].isna().any():
        raise ValueError(f"Manifest label column '{y_col}' contains NaN in {context}.")

    out["image_id"] = out[id_col].astype(str).str.strip()
    out["cohort"] = (
        out[cohort_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({"messidor-2": "messidor2", "messidor_2": "messidor2", "deep-drid": "deepdrid", "deep_drid": "deepdrid"})
    )
    out["y_true"] = pd.to_numeric(out[y_col], errors="raise").astype(int)
    if not out["y_true"].isin(range(5)).all():
        raise ValueError("Manifest contains invalid grade outside {0..4}.")

    if "image_key" not in out.columns:
        out["image_key"] = out["cohort"] + "::" + out["image_id"]
    else:
        _check_non_empty_column(out, "image_key", context)
        out["image_key"] = out["image_key"].astype(str).str.strip()

    if out["image_key"].duplicated().any():
        dups = out.loc[out["image_key"].duplicated(), "image_key"].head(5).tolist()
        raise ValueError(f"Duplicate image_key entries in manifest: {dups}")

    if "patient_key" in out.columns:
        _check_non_empty_column(out, "patient_key", context)
        out["patient_key"] = out["patient_key"].astype(str).str.strip()
    elif "patient_id" in out.columns:
        _check_non_empty_column(out, "patient_id", context)
        out["patient_key"] = out["patient_id"].astype(str).str.strip()
    else:
        out["patient_key"] = out["image_key"]

    if "patient_identity_status" not in out.columns:
        out["patient_identity_status"] = "legacy_unverified"

    if patient_map is not None:
        pm_path = Path(patient_map).expanduser().resolve()
        if not pm_path.is_file():
            raise FileNotFoundError(f"Patient map file not found: {pm_path}")
        mapping = pd.read_csv(pm_path, dtype=str)
        if not {"image_key", "patient_key"}.issubset(mapping.columns):
            raise ValueError(f"Patient map {pm_path} must contain 'image_key' and 'patient_key' columns.")
        _check_non_empty_column(mapping, "image_key", str(pm_path))
        _check_non_empty_column(mapping, "patient_key", str(pm_path))
        if mapping["image_key"].duplicated().any():
            raise ValueError(f"Invalid verified patient mapping (duplicate image_key): {pm_path}")
        mp = mapping.set_index("image_key")["patient_key"]
        known = out["image_key"].isin(mp.index)
        out.loc[known, "patient_key"] = out.loc[known, "image_key"].map(mp)
        out.loc[known, "patient_identity_status"] = "verified"

    path_src_col = next((c for c in ("native_path", "raw_full_path", "original_relative_path") if c in out.columns), None)
    if path_src_col is not None:
        _check_non_empty_column(out, path_src_col, context)
        out["original_relative_path"] = out[path_src_col].astype(str).map(relative_image_path)
    if images_root is not None and "original_relative_path" in out.columns:
        root = Path(images_root)
        out["runtime_path"] = [str(root.joinpath(*PurePosixPath(p).parts)) for p in out["original_relative_path"]]
    return out


def read_manifest(
    path: Path,
    images_root: Optional[Path] = None,
    patient_map: Optional[Path] = None,
    verify_files: bool = True,
) -> pd.DataFrame:
    """Read a LODO CSV manifest preserving string IDs and validating runtime paths."""
    p = Path(path).expanduser().resolve(strict=True)
    str_cols = {
        "image_id": str,
        "patient_id": str,
        "image_key": str,
        "patient_key": str,
        "dataset_key": str,
        "cohort": str,
        "fold_key": str,
        "native_path": str,
        "raw_full_path": str,
        "original_relative_path": str,
    }
    raw = pd.read_csv(p, dtype=str_cols)
    df = normalize_manifest_df(raw, patient_map=patient_map, images_root=images_root, context=p.name)
    if images_root is not None and verify_files:
        verify_images_readable(df, check_decode=False)
    return df


def verify_images_readable(
    df: pd.DataFrame,
    check_decode: bool = True,
    max_checks: Optional[int] = None,
) -> Dict[str, Any]:
    """Check file presence and OpenCV decode health; fail explicitly rather than skipping silently."""
    if "runtime_path" not in df.columns:
        raise ValueError("runtime_path column required to verify image files.")
    paths = df["runtime_path"].astype(str).tolist()
    if max_checks is not None:
        paths = paths[:max_checks]

    missing: List[str] = []
    unreadable: List[str] = []
    for p in paths:
        fp = Path(p)
        if not fp.is_file():
            missing.append(p)
            continue
        if check_decode:
            img = cv2.imread(str(fp))
            if img is None or img.size == 0:
                unreadable.append(p)

    if missing:
        raise FileNotFoundError(f"{len(missing)} missing images; first 3: {missing[:3]}")
    if unreadable:
        raise OSError(f"{len(unreadable)} unreadable/corrupt images; first 3: {unreadable[:3]}")
    return {"checked": len(paths), "missing": 0, "unreadable": 0}


def build_natural_source_train(
    folds_dir: Path,
    fold_id: int,
    patient_map: Optional[Path] = None,
    images_root: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Reconstruct natural-prevalence 85% source_train for fold_id from non-target test.csv - val.csv."""
    folds_dir = Path(folds_dir)
    if fold_id not in CANONICAL_FOLD_TO_COHORT:
        raise ValueError(f"Invalid fold_id={fold_id}")
    held_cohort = CANONICAL_FOLD_TO_COHORT[fold_id]

    va_path = folds_dir / f"fold_{fold_id}_{held_cohort}_val.csv"
    va_df = read_manifest(va_path, images_root=images_root, patient_map=patient_map, verify_files=False)

    source_parts: List[pd.DataFrame] = []
    input_hashes: Dict[str, str] = {va_path.name: sha256_file(va_path)}
    for src_fold, src_cohort in CANONICAL_FOLD_TO_COHORT.items():
        if src_fold == fold_id:
            continue
        tp = folds_dir / f"fold_{src_fold}_{src_cohort}_test.csv"
        input_hashes[tp.name] = sha256_file(tp)
        part = read_manifest(tp, images_root=images_root, patient_map=patient_map, verify_files=False)
        source_parts.append(part)

    pool_df = pd.concat(source_parts, ignore_index=True)
    if pool_df["image_key"].duplicated().any():
        raise ValueError(f"Duplicate image_key detected across source cohorts for fold {fold_id}.")

    va_keys = set(va_df["image_key"])
    outside = va_keys - set(pool_df["image_key"])
    if outside:
        raise ValueError(
            f"Fold {fold_id} source_val contains {len(outside)} image_key values absent from the 5-cohort source pool; "
            f"sample={sorted(outside)[:3]}"
        )
    nat_train = pool_df[~pool_df["image_key"].isin(va_keys)].copy().reset_index(drop=True)

    # Verify zero group overlap between reconstructed natural source_train and source_val
    nat_groups = set(nat_train["patient_key"])
    va_groups = set(va_df["patient_key"])
    overlap = nat_groups & va_groups
    if overlap:
        raise ValueError(f"Fold {fold_id} grouping-key overlap between natural source_train and val: {len(overlap)}")

    nat_counts = {int(k): int((nat_train["y_true"] == k).sum()) for k in range(5)}
    meta = {
        "fold_id": fold_id,
        "held_out_cohort": held_cohort,
        "pool_images": int(len(pool_df)),
        "natural_source_train_images": int(len(nat_train)),
        "source_val_images": int(len(va_df)),
        "realized_train_ratio": float(len(nat_train) / len(pool_df)),
        "natural_grade_counts": nat_counts,
        "input_manifest_sha256": input_hashes,
        "reconstructed_manifest_sha256": object_hash(
            {"image_keys": nat_train["image_key"].tolist(), "y_true": nat_train["y_true"].tolist()}
        ),
    }
    return nat_train, meta


def audit_lodo_manifests(
    folds_dir: Path,
    images_root: Optional[Path] = None,
    check_decode: bool = False,
    patient_map: Optional[Path] = None,
    max_decode_per_cohort: int = 10,
) -> Dict[str, Any]:
    """Comprehensive audit of LODO CSV manifests, group leakage, quota vs natural counts, and optional images."""
    folds_dir = Path(folds_dir)
    fold_reports: List[Dict[str, Any]] = []
    inventory_per_cohort: Dict[str, int] = {}
    identity_statuses: Dict[str, int] = {}

    for fold_id, cohort in CANONICAL_FOLD_TO_COHORT.items():
        p_tr = folds_dir / f"fold_{fold_id}_{cohort}_train.csv"
        p_va = folds_dir / f"fold_{fold_id}_{cohort}_val.csv"
        p_te = folds_dir / f"fold_{fold_id}_{cohort}_test.csv"
        for p in (p_tr, p_va, p_te):
            if not p.is_file():
                raise FileNotFoundError(f"Missing LODO manifest: {p}")

        tr = read_manifest(p_tr, images_root=images_root, patient_map=patient_map, verify_files=False)
        va = read_manifest(p_va, images_root=images_root, patient_map=patient_map, verify_files=False)
        te = read_manifest(p_te, images_root=images_root, patient_map=patient_map, verify_files=False)

        if set(te["cohort"].unique()) != {cohort}:
            raise ValueError(f"Fold {fold_id} test manifest cohort mismatch: {te['cohort'].unique().tolist()}")
        if cohort in set(tr["cohort"]) or cohort in set(va["cohort"]):
            raise ValueError(f"Held-out cohort '{cohort}' leaked into source train/val on fold {fold_id}.")

        for name_a, da, name_b, db in [("train", tr, "val", va), ("train", tr, "test", te), ("val", va, "test", te)]:
            img_ov = set(da["image_key"]) & set(db["image_key"])
            grp_ov = set(da["patient_key"]) & set(db["patient_key"])
            if img_ov or grp_ov:
                raise ValueError(
                    f"Fold {fold_id} overlap ({name_a} vs {name_b}): "
                    f"images={len(img_ov)}, groups={len(grp_ov)}"
                )

        nat_tr, nat_meta = build_natural_source_train(folds_dir, fold_id, patient_map=patient_map, images_root=images_root)
        tr_in_nat = set(tr["image_key"]).issubset(set(nat_tr["image_key"]))
        if not tr_in_nat:
            raise ValueError(f"Fold {fold_id} quota train is not a subset of natural source_train.")

        # Label consistency check across quota train and natural source_train
        merged_lbl = tr[["image_key", "y_true"]].merge(
            nat_tr[["image_key", "y_true"]], on="image_key", suffixes=("_quota", "_nat")
        )
        if not (merged_lbl["y_true_quota"] == merged_lbl["y_true_nat"]).all():
            raise ValueError(f"Fold {fold_id} label discrepancy between train.csv and test/pool manifests.")

        decode_info = None
        if images_root is not None:
            verify_images_readable(te, check_decode=False)
            if check_decode:
                decode_info = verify_images_readable(te, check_decode=True, max_checks=max_decode_per_cohort)

        for status_val, cnt in te["patient_identity_status"].value_counts().items():
            identity_statuses[str(status_val)] = identity_statuses.get(str(status_val), 0) + int(cnt)

        inventory_per_cohort[cohort] = int(len(te))
        fold_reports.append(
            {
                "fold_id": fold_id,
                "cohort": cohort,
                "quota_train_images": int(len(tr)),
                "quota_grade_counts": {int(k): int((tr["y_true"] == k).sum()) for k in range(5)},
                "natural_source_train_images": nat_meta["natural_source_train_images"],
                "natural_grade_counts": nat_meta["natural_grade_counts"],
                "source_val_images": int(len(va)),
                "target_images": int(len(te)),
                "target_g3_support": int((te["y_true"] == 3).sum()),
                "realized_natural_train_ratio": nat_meta["realized_train_ratio"],
                "quota_subset_of_natural": True,
                "image_files_verified": images_root is not None,
                "bounded_decode_checked": decode_info["checked"] if decode_info else 0,
                "sha256": {
                    "train": sha256_file(p_tr),
                    "val": sha256_file(p_va),
                    "test": sha256_file(p_te),
                },
            }
        )

    return {
        "total_target_evaluated_images": int(sum(inventory_per_cohort.values())),
        "target_counts_by_cohort": inventory_per_cohort,
        "patient_identity_status_counts": identity_statuses,
        "folds": fold_reports,
    }


def resolve_assets(
    fold_source: Path,
    image_source: Optional[Path],
    workspace: Path,
    *,
    manifest_root_override: Optional[Path] = None,
    image_root_override: Optional[Path] = None,
    patient_map: Optional[Path] = None,
    stage_dir_to_ssd: bool = False,
    check_decode_per_cohort: int = 5,
    folds: Sequence[int] = tuple(range(6)),
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Notebook 00-compatible staging and root discovery across 18 manifests and fundus images."""
    archives_dir = Path(workspace).expanduser().resolve() / "archives"
    archives_dir.mkdir(parents=True, exist_ok=True)

    staged_fold_dir, fold_stage_prov = stage_asset_with_provenance(
        fold_source, archives_dir, stage_dir_to_ssd=stage_dir_to_ssd, show_progress=show_progress
    )
    manifest_root = discover_manifest_root(staged_fold_dir, manifest_root_override=manifest_root_override)

    frames: Dict[Tuple[int, str], pd.DataFrame] = {}
    manifest_hashes: Dict[str, str] = {}
    required_relpaths_set = set()
    for fold_id in folds:
        cohort = CANONICAL_FOLD_TO_COHORT[fold_id]
        for suffix in ("train", "val", "test"):
            m_path = manifest_root / f"fold_{fold_id}_{cohort}_{suffix}.csv"
            manifest_hashes[m_path.name] = sha256_file(m_path)
            df = read_manifest(m_path, images_root=None, patient_map=patient_map, verify_files=False)
            frames[(fold_id, suffix)] = df
            if "original_relative_path" in df.columns:
                required_relpaths_set.update(df["original_relative_path"].astype(str).tolist())

    required_relpaths = sorted(required_relpaths_set)
    if not required_relpaths:
        raise ValueError(f"Manifests under {manifest_root} contain no resolvable image relative paths.")

    image_stage_prov: Optional[Dict[str, Any]] = None
    image_root: Optional[Path] = None
    decode_summary: Dict[str, Any] = {}
    if image_root_override is not None:
        image_root = find_unique_root(Path(image_root_override), required_relpaths)
        image_stage_prov = {
            "source_path": str(Path(image_root_override).resolve()),
            "source_type": "override_directory",
            "staged_path": str(image_root),
            "staged_to_ssd": False,
            "reused_cache": True,
            "archive_index_sha256": None,
            "uncompressed_bytes": None,
        }
    elif image_source is not None:
        staged_img_dir, image_stage_prov = stage_asset_with_provenance(
            image_source, archives_dir, stage_dir_to_ssd=stage_dir_to_ssd, show_progress=show_progress
        )
        image_root = find_unique_root(staged_img_dir, required_relpaths)

    if image_root is not None:
        # Check every target cohort exists cleanly and run bounded OpenCV decode verification
        for fold_id in folds:
            cohort = CANONICAL_FOLD_TO_COHORT[fold_id]
            te_df = normalize_manifest_df(frames[(fold_id, "test")], patient_map=patient_map, images_root=image_root)
            verify_images_readable(te_df, check_decode=False)
            dec = verify_images_readable(te_df, check_decode=True, max_checks=check_decode_per_cohort)
            decode_summary[cohort] = {"total_target_images": int(len(te_df)), "decoded_ok": int(dec["checked"])}

    return {
        "manifest_root": str(manifest_root),
        "images_root": str(image_root) if image_root is not None else None,
        "required_unique_images": int(len(required_relpaths)),
        "manifest_sha256": manifest_hashes,
        "fold_staging": fold_stage_prov,
        "image_staging": image_stage_prov,
        "bounded_decode_summary": decode_summary,
    }


def validate_p0_cache(
    p0_dir: Path,
    folds: Sequence[int] = tuple(range(6)),
    variants: Sequence[str] = ("V2", "V3"),
    splits: Sequence[str] = ("source_train", "source_val", "target"),
    require_features: bool = False,
) -> Dict[str, Any]:
    """Verify Notebook 00 P0 artifacts: 36 shards, COMPLETE.json SHA-256s, order, probabilities, and z.npy."""
    p0_dir = Path(p0_dir)
    lodo_dir = p0_dir / "lodo"
    if not lodo_dir.is_dir():
        raise FileNotFoundError(f"Missing P0 lodo/ directory at: {p0_dir}")

    checked_shards = 0
    expected_shards = len(variants) * len(folds) * len(splits)
    ckpt_hashes: Dict[str, str] = {}
    for variant in variants:
        for fold in folds:
            cohort = CANONICAL_FOLD_TO_COHORT[fold]
            unit_dir = lodo_dir / f"{variant}_fold_{fold}_{cohort}"
            for split in splits:
                shard_dir = unit_dir / split
                comp_path = shard_dir / "COMPLETE.json"
                if not comp_path.is_file():
                    raise ValueError(f"Incomplete P0 shard (missing COMPLETE.json): {shard_dir}")
                meta = json.loads(comp_path.read_text(encoding="utf-8"))
                ident = meta.get("identity", {})
                ckpt_sha = ident.get("checkpoint_sha256")
                unit_key = f"{variant}_fold_{fold}"
                if ckpt_sha is not None:
                    if unit_key in ckpt_hashes and ckpt_hashes[unit_key] != ckpt_sha:
                        raise ValueError(f"Mixed checkpoint_sha256 in {unit_key}/{split}")
                    ckpt_hashes[unit_key] = ckpt_sha

                files_meta = meta.get("files")
                if not isinstance(files_meta, dict) or not files_meta:
                    raise ValueError(f"COMPLETE.json missing recorded file digests in {shard_dir}")
                for rel_name, expected_digest in files_meta.items():
                    fp = shard_dir / rel_name
                    if not fp.is_file():
                        raise FileNotFoundError(f"Missing recorded file '{rel_name}' in {shard_dir}")
                    if sha256_file(fp) != expected_digest:
                        raise ValueError(f"Checksum mismatch for '{rel_name}' in {shard_dir}")

                pred_path = shard_dir / "predictions.csv"
                if not pred_path.is_file():
                    raise FileNotFoundError(f"Missing predictions.csv in {shard_dir}")

                df = pd.read_csv(pred_path, dtype={"image_key": str, "image_id": str, "patient_key": str})
                if df.empty or df["image_key"].duplicated().any():
                    raise ValueError(f"Empty or duplicate image_key in {pred_path}")
                if meta.get("image_keys") is not None and df["image_key"].tolist() != meta["image_keys"]:
                    raise ValueError(f"Prediction image_key order mismatch vs COMPLETE.json in {shard_dir}")
                if "variant" in df.columns and set(df["variant"].astype(str)) != {variant}:
                    raise ValueError(f"Wrong variant column values in {pred_path}: expected '{variant}'")
                if "fold_id" in df.columns and set(pd.to_numeric(df["fold_id"], errors="raise").astype(int)) != {int(fold)}:
                    raise ValueError(f"Wrong fold_id column values in {pred_path}: expected {fold}")
                if "split_role" in df.columns and set(df["split_role"].astype(str)) != {split}:
                    raise ValueError(f"Wrong split_role column values in {pred_path}: expected '{split}'")

                p = df[list(PROB_COLS)].to_numpy(dtype=np.float64)
                if not np.isfinite(p).all() or (p < 0.0).any() or not np.allclose(p.sum(axis=1), 1.0, atol=1e-6, rtol=0.0):
                    raise ValueError(f"Invalid probabilities in {pred_path}")

                z_path = shard_dir / "z.npy"
                if require_features or z_path.is_file():
                    if not z_path.is_file():
                        raise FileNotFoundError(f"Missing z.npy in {shard_dir}")
                    z = np.load(z_path, mmap_mode="r", allow_pickle=False)
                    if z.ndim != 2 or z.shape != (len(df), 512):
                        raise ValueError(f"Shape mismatch z.npy {z.shape} vs expected ({len(df)}, 512) in {shard_dir}")
                    # Chunked finite scan to avoid loading huge arrays into RAM
                    for start in range(0, len(df), 4096):
                        if not np.isfinite(np.asarray(z[start : start + 4096])).all():
                            raise ValueError(f"Non-finite values in {z_path} around row {start}")

                checked_shards += 1

    g0_info = None
    g0_path = p0_dir / "G0_STATUS.json"
    if g0_path.is_file():
        g0_info = json.loads(g0_path.read_text(encoding="utf-8"))

    return {
        "ok": True,
        "status": "VALIDATED",
        "p0_dir": str(p0_dir),
        "checked_shards": checked_shards,
        "expected_shards": expected_shards,
        "checkpoint_hashes": ckpt_hashes,
        "g0_status": g0_info,
    }


def audit_p0_cache_status(
    p0_dir: Optional[Path],
    require_features: bool = True,
) -> Dict[str, Any]:
    """Non-throwing audit of historical P0 cache reporting exact validation status and blocked workflows."""
    blocked = ["11_journal_decoders_and_probes (legacy P0 replay)", "15_journal_reports (P0 baseline tables)"]
    if p0_dir is None:
        return {
            "status": "MISSING",
            "ok": False,
            "p0_dir": None,
            "checked_shards": 0,
            "expected_shards": 36,
            "error": "No P0 directory configured.",
            "blocked_downstream_workflows": blocked,
        }
    p0_path = Path(p0_dir)
    if not p0_path.exists() or not (p0_path / "lodo").is_dir():
        return {
            "status": "MISSING",
            "ok": False,
            "p0_dir": str(p0_path),
            "checked_shards": 0,
            "expected_shards": 36,
            "error": f"P0 lodo/ directory missing at {p0_path}",
            "blocked_downstream_workflows": blocked,
        }
    try:
        res = validate_p0_cache(p0_path, require_features=require_features)
        res["blocked_downstream_workflows"] = []
        return res
    except FileNotFoundError as exc:
        return {
            "status": "INCOMPLETE",
            "ok": False,
            "p0_dir": str(p0_path),
            "checked_shards": 0,
            "expected_shards": 36,
            "error": str(exc),
            "blocked_downstream_workflows": blocked,
        }
    except Exception as exc:
        return {
            "status": "INVALID",
            "ok": False,
            "p0_dir": str(p0_path),
            "checked_shards": 0,
            "expected_shards": 36,
            "error": str(exc),
            "blocked_downstream_workflows": blocked,
        }


def save_predictions_table(df: pd.DataFrame, out_dir: Path, prefer_parquet: bool = True) -> Path:
    """Save canonical per-image predictions to compressed Parquet (with CSV fallback)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [c for c in REQUIRED_PREDICTION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Predictions DataFrame missing required columns: {missing}")

    p = df[list(PROB_COLS)].to_numpy(dtype=np.float64)
    if not np.isfinite(p).all() or (p < 0.0).any() or not np.allclose(p.sum(axis=1), 1.0, atol=1e-5, rtol=0.0):
        raise ValueError("Refusing to write corrupted non-simplex probabilities.")

    if prefer_parquet:
        try:
            target = out_dir / "predictions.parquet"
            tmp = out_dir / f"predictions.{uuid4().hex[:8]}.parquet.tmp"
            df.to_parquet(tmp, index=False, compression="snappy")
            os.replace(tmp, target)
            return target
        except Exception:
            pass

    target = out_dir / "predictions.csv"
    tmp = out_dir / f"predictions.{uuid4().hex[:8]}.csv.tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, target)
    return target


def load_predictions_table(directory_or_file: Path) -> pd.DataFrame:
    p = Path(directory_or_file)
    if p.is_dir():
        pq = p / "predictions.parquet"
        cs = p / "predictions.csv"
        p = pq if pq.is_file() else cs
    if not p.is_file():
        raise FileNotFoundError(f"Predictions table not found: {directory_or_file}")
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)


def save_feature_bundle(
    z: np.ndarray,
    image_keys: Sequence[str],
    out_dir: Path,
    dtype: str = "float32",
) -> Dict[str, Any]:
    """Write mmap-friendly z.npy + keyed z_manifest.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(z, dtype=dtype)
    if arr.ndim != 2 or arr.shape[0] != len(image_keys):
        raise ValueError(f"Feature shape {arr.shape} does not match {len(image_keys)} image keys.")
    if not np.isfinite(arr).all():
        raise ValueError("Refusing to cache non-finite latent feature array.")

    z_path = out_dir / "z.npy"
    tmp = out_dir / f"z.{uuid4().hex[:8]}.tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, z_path)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "feature_file": "z.npy",
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
        "sha256": sha256_file(z_path),
        "image_keys_sha256": object_hash(list(image_keys)),
    }
    atomic_write_json(out_dir / "z_manifest.json", manifest)
    return manifest

# %% [markdown]
# ### Embedded `experiments.mlwa.evaluator`

# %%
"""Authoritative MLWA evaluation engine: metrics, RDR screening, hierarchical aggregation, contrasts, and CIs."""


def compute_decision_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute exact 5-class decision metrics with explicit undefined handling (never silent zeros)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    if y.shape != p.shape or len(y) == 0:
        raise ValueError("y_true and y_pred must have matching non-empty 1D shape.")

    cm = confusion_matrix(y, p, labels=np.arange(5))
    support = cm.sum(axis=1)
    pred_counts = cm.sum(axis=0)
    recall = np.divide(cm.diagonal(), support, out=np.full(5, np.nan), where=support > 0)
    precision = np.divide(cm.diagonal(), pred_counts, out=np.full(5, np.nan), where=pred_counts > 0)

    full_support = bool((support > 0).all())
    macro_recall = float(np.mean(recall)) if full_support else np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        qwk = float(cohen_kappa_score(y, p, labels=np.arange(5), weights="quadratic"))

    n_total = len(y)
    n3 = int(support[3])
    pred3 = int(pred_counts[3])
    out: Dict[str, Any] = {
        "n": int(n_total),
        "qwk": qwk,
        "accuracy": float(np.mean(y == p)),
        "within1": float(np.mean(np.abs(y - p) <= 1)),
        "mae": float(np.mean(np.abs(y - p))),
        "macro_recall": macro_recall,
        "macro_recall_defined": full_support,
        "g3_precision": float(precision[3]),
        "g3_precision_defined": bool(pred3 > 0),
        "true_g3": n3,
        "predicted_g3": pred3,
        "true_g3_prevalence": float(n3 / n_total),
        "predicted_g3_prevalence": float(pred3 / n_total),
        "predicted_true_g3_ratio": float(pred3 / n3) if n3 > 0 else np.nan,
        "g3_to_2_count": int(cm[3, 2]),
        "g3_to_01_count": int(cm[3, 0] + cm[3, 1]),
        "g3_to_4_count": int(cm[3, 4]),
        "g3_to_2_fraction": float(cm[3, 2] / n3) if n3 > 0 else np.nan,
        "g3_to_01_fraction": float((cm[3, 0] + cm[3, 1]) / n3) if n3 > 0 else np.nan,
        "confusion_matrix": cm.tolist(),
    }
    for k in range(5):
        out[f"recall_g{k}"] = float(recall[k])
        out[f"precision_g{k}"] = float(precision[k])
        out[f"support_g{k}"] = int(support[k])
        out[f"precision_g{k}_defined"] = bool(pred_counts[k] > 0)
        out[f"recall_g{k}_defined"] = bool(support[k] > 0)
    return out


def compute_posterior_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    """Compute decoder-independent posterior quality metrics (NLL, RPS mean-4 / sum-4, 15-bin ECE, RDR AUROC)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape != (len(y), 5) or len(y) == 0:
        raise ValueError(f"Expected probs shape ({len(y)}, 5), got {p.shape}.")
    if not np.isfinite(p).all() or (p < 0.0).any() or not np.allclose(p.sum(axis=1), 1.0, atol=1e-6, rtol=0.0):
        raise ValueError("Invalid probabilities in compute_posterior_metrics.")

    p_y = p[np.arange(len(y)), y]
    nll_mean = float(-np.log(np.maximum(p_y, 1e-12)).mean())

    # Ranked Probability Score over 4 cumulative thresholds: explicit mean across 4 thresholds & sum
    cdf = p.cumsum(axis=1)[:, :4]
    target_cdf = (y[:, None] <= np.arange(4)[None, :]).astype(np.float64)
    sq_err = (cdf - target_cdf) ** 2
    rps_mean_4 = float(sq_err.mean())
    rps_sum_4 = float(sq_err.sum(axis=1).mean())

    # 15-bin ECE using top-probability confidence and argmax correctness
    confidence = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.float64)
    bins = np.minimum((confidence * 15.0).astype(int), 14)
    ece_15 = 0.0
    for b in range(15):
        mask = bins == b
        if mask.any():
            ece_15 += float(mask.mean() * abs(correct[mask].mean() - confidence[mask].mean()))

    y_rdr = (y >= 2).astype(int)
    risk_rdr = p[:, 2:].sum(axis=1)
    rdr_defined = bool(len(np.unique(y_rdr)) == 2)
    rdr_auroc = float(roc_auc_score(y_rdr, risk_rdr)) if rdr_defined else np.nan

    return {
        "nll_mean": nll_mean,
        "rps_mean_4": rps_mean_4,
        "rps_sum_4": rps_sum_4,
        "ece_15": float(ece_15),
        "rdr_auroc": rdr_auroc,
        "rdr_auroc_defined": rdr_defined,
    }


def calibrate_rdr_threshold(
    y_source_val: np.ndarray,
    p_source_val: np.ndarray,
    target_specificity: float = 0.95,
) -> float:
    """Select RDR (>=2) threshold strictly on source_val ROC at target specificity."""
    y_bin = (np.asarray(y_source_val, dtype=int) >= 2).astype(int)
    if len(np.unique(y_bin)) != 2:
        raise ValueError("Source validation must contain both RDR-negative and RDR-positive samples.")
    risk = np.asarray(p_source_val, dtype=np.float64)[:, 2:].sum(axis=1)
    fpr, tpr, thresholds = roc_curve(y_bin, risk, drop_intermediate=False)
    elig = np.flatnonzero(fpr <= 1.0 - float(target_specificity) + 1e-12)
    if len(elig) == 0:
        raise ValueError(f"No threshold achieved specificity >= {target_specificity} on source_val.")
    idx = max(elig, key=lambda j: (tpr[j], -fpr[j], thresholds[j]))
    return float(thresholds[idx])


def evaluate_rdr_screening(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, Any]:
    y_bin = np.asarray(y_true, dtype=int) >= 2
    pred_pos = np.asarray(probs, dtype=np.float64)[:, 2:].sum(axis=1) >= float(threshold)
    sens = float(pred_pos[y_bin].mean()) if y_bin.any() else np.nan
    spec = float((~pred_pos[~y_bin]).mean()) if (~y_bin).any() else np.nan
    return {
        "rdr_threshold": float(threshold),
        "rdr_sensitivity": sens,
        "rdr_specificity": spec,
        "rdr_sensitivity_defined": bool(y_bin.any()),
        "rdr_specificity_defined": bool((~y_bin).any()),
    }


def aggregate_cohort_seed_metrics(
    per_cohort_seed_df: pd.DataFrame,
    metric_cols: Sequence[str],
    group_cols: Sequence[str] = ("config_id", "decoder"),
) -> Dict[str, pd.DataFrame]:
    """Compute hierarchical summaries:
    (a) per_cohort: mean and sample SD (ddof=1) across seeds per cohort;
    (b) equal_cohort: per-seed 6-cohort mean, then mean and sample SD (ddof=1) across seed means.
    """
    required = list(group_cols) + ["fold_id", "cohort", "seed_train"] + list(metric_cols)
    missing = [c for c in required if c not in per_cohort_seed_df.columns]
    if missing:
        raise ValueError(f"Input table missing columns: {missing}")

    # (a) Per-cohort across training seeds
    per_cohort_rows: List[Dict[str, Any]] = []
    for keys, grp in per_cohort_seed_df.groupby(list(group_cols) + ["fold_id", "cohort"], sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(list(group_cols) + ["fold_id", "cohort"], keys))
        base["n_seeds"] = int(grp["seed_train"].nunique())
        base["aggregation"] = "per_cohort_across_seeds"
        for m in metric_cols:
            vals = grp[m].dropna().to_numpy(dtype=np.float64)
            base[f"{m}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
            base[f"{m}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
        per_cohort_rows.append(base)
    per_cohort_df = pd.DataFrame(per_cohort_rows)

    # (b) Per-seed equal-6-cohort mean, then mean & sample SD across seed means
    seed_mean_rows: List[Dict[str, Any]] = []
    for keys, grp in per_cohort_seed_df.groupby(list(group_cols) + ["seed_train"], sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(list(group_cols) + ["seed_train"], keys))
        base["n_cohorts"] = int(grp["cohort"].nunique())
        for m in metric_cols:
            vals = grp[m].to_numpy(dtype=np.float64)
            base[m] = float(np.mean(vals)) if (len(vals) == len(COHORT_ORDER) and np.isfinite(vals).all()) else np.nan
        seed_mean_rows.append(base)
    seed_means_df = pd.DataFrame(seed_mean_rows)

    eq_rows: List[Dict[str, Any]] = []
    for keys, grp in seed_means_df.groupby(list(group_cols), sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(list(group_cols), keys))
        base["n_seeds"] = int(grp["seed_train"].nunique())
        base["n_cohorts_expected"] = len(COHORT_ORDER)
        base["aggregation"] = "equal_cohort_mean_of_seed_means"
        for m in metric_cols:
            vals = grp[m].dropna().to_numpy(dtype=np.float64)
            base[f"{m}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
            base[f"{m}_sd_across_seeds"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
        eq_rows.append(base)
    equal_cohort_df = pd.DataFrame(eq_rows)

    return {
        "per_cohort": per_cohort_df,
        "per_seed_equal_cohort": seed_means_df,
        "equal_cohort": equal_cohort_df,
    }


def compute_factorial_contrasts(
    per_cell_df: pd.DataFrame,
    metric_cols: Sequence[str],
    cell_col: str = "cell",
    cell_map: Optional[Dict[str, str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute paired within-(fold_id, seed_train) 2x2 factorial contrasts before any rounding."""
    cmap = cell_map or {"A": "A", "B": "B", "C": "C", "D": "D"}
    pivoted: List[Dict[str, Any]] = []
    for (fold_id, cohort, seed_train), grp in per_cell_df.groupby(["fold_id", "cohort", "seed_train"], sort=True):
        by_c = {str(r[cell_col]): r for _, r in grp.iterrows()}
        if not all(cmap[k] in by_c for k in ("A", "B", "C", "D")):
            continue
        A, B, C, D = by_c[cmap["A"]], by_c[cmap["B"]], by_c[cmap["C"]], by_c[cmap["D"]]
        for m in metric_cols:
            va, vb, vc, vd = float(A[m]), float(B[m]), float(C[m]), float(D[m])
            head_main = 0.5 * ((vc - va) + (vd - vb))
            loss_main = 0.5 * ((vb - va) + (vd - vc))
            interaction = (vd - vc) - (vb - va)
            contrasts = {
                "head_main": ("0.5 * ((C - A) + (D - B))", head_main),
                "loss_main": ("0.5 * ((B - A) + (D - C))", loss_main),
                "interaction": ("(D - C) - (B - A)", interaction),
                "head_simple_ce": ("C - A", vc - va),
                "head_simple_qwk": ("D - B", vd - vb),
                "loss_simple_softmax": ("B - A", vb - va),
                "loss_simple_clm": ("D - C", vd - vc),
            }
            is_pct = m in ("recall_g3", "macro_recall", "within1", "accuracy", "g3_precision", "ece_15")
            for cname, (formula, val) in contrasts.items():
                pivoted.append(
                    {
                        "fold_id": int(fold_id),
                        "cohort": str(cohort),
                        "seed_train": int(seed_train),
                        "metric": m,
                        "contrast": cname,
                        "formula": formula,
                        "value_fraction": val,
                        "value_pp": val * 100.0 if is_pct else np.nan,
                        "units": "fraction_and_pp" if is_pct else "native_metric_units",
                    }
                )
    detail_df = pd.DataFrame(pivoted)
    if detail_df.empty:
        return detail_df, pd.DataFrame()

    # Summarize per-seed equal-cohort contrast and seed consistency across cohorts
    seed_level = (
        detail_df.groupby(["metric", "contrast", "formula", "units", "seed_train"], as_index=False)[["value_fraction", "value_pp"]]
        .mean()
    )
    summary_rows: List[Dict[str, Any]] = []
    for (metric, contrast, formula, units), grp in seed_level.groupby(["metric", "contrast", "formula", "units"], sort=False):
        vals = grp["value_fraction"].dropna().to_numpy(dtype=np.float64)
        pps = grp["value_pp"].dropna().to_numpy(dtype=np.float64)
        cohort_means = detail_df[(detail_df["metric"] == metric) & (detail_df["contrast"] == contrast)].groupby("cohort")["value_fraction"].mean()
        summary_rows.append(
            {
                "metric": metric,
                "contrast": contrast,
                "formula": formula,
                "units": units,
                "n_seeds": int(len(vals)),
                "mean_fraction": float(np.mean(vals)) if len(vals) else np.nan,
                "sd_across_seed_means_fraction": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                "mean_pp": float(np.mean(pps)) if len(pps) else np.nan,
                "sd_across_seed_means_pp": float(np.std(pps, ddof=1)) if len(pps) > 1 else np.nan,
                "n_cohorts_positive": int((cohort_means > 0.0).sum()),
                "n_cohorts_negative": int((cohort_means < 0.0).sum()),
                "aggregation": "equal_cohort_mean_of_seed_means",
            }
        )
    return detail_df, pd.DataFrame(summary_rows)


def paired_bootstrap_ci(
    df: pd.DataFrame,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    unit: str = "patient_cluster",
    metric: str = "recall_g3",
    reps: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap preserving multiplicity & prediction pairing; patient_cluster requires verified keys."""
    if unit not in ("patient_cluster", "grouping_key", "image"):
        raise ValueError(f"Unsupported bootstrap unit '{unit}'.")
    y = df["y_true"].to_numpy(dtype=int)
    a = np.asarray(pred_a, dtype=int)
    b = np.asarray(pred_b, dtype=int)
    pt = float(compute_decision_metrics(y, a)[metric] - compute_decision_metrics(y, b)[metric])

    statuses = set(df.get("patient_identity_status", pd.Series(["legacy_unverified"])).astype(str))
    if unit == "patient_cluster" and statuses != {"verified"}:
        return {
            "metric": metric,
            "unit": unit,
            "point_estimate": pt,
            "ci_low_95": np.nan,
            "ci_high_95": np.nan,
            "valid_reps": 0,
            "reps": int(reps),
            "status": "NOT_ESTIMABLE",
            "reason": "patient_identity_status != verified",
        }

    if unit == "image":
        groups = [np.array([i], dtype=int) for i in range(len(df))]
    else:
        groups = [
            np.asarray(idx, dtype=int)
            for idx in df.reset_index(drop=True).groupby("patient_key", sort=True).indices.values()
        ]

    rng = np.random.default_rng(seed)
    deltas = np.full(reps, np.nan, dtype=np.float64)
    for r in range(reps):
        chosen = rng.integers(0, len(groups), size=len(groups))
        ix = np.concatenate([groups[i] for i in chosen])
        ma = compute_decision_metrics(y[ix], a[ix])[metric]
        mb = compute_decision_metrics(y[ix], b[ix])[metric]
        deltas[r] = ma - mb

    fin = np.isfinite(deltas)
    n_valid = int(fin.sum())
    if n_valid / max(1, reps) < 0.95:
        return {
            "metric": metric,
            "unit": unit,
            "point_estimate": pt,
            "ci_low_95": np.nan,
            "ci_high_95": np.nan,
            "valid_reps": n_valid,
            "reps": int(reps),
            "status": "INSUFFICIENT_VALID_REPS",
        }

    return {
        "metric": metric,
        "unit": unit,
        "point_estimate": pt,
        "ci_low_95": float(np.quantile(deltas[fin], 0.025)),
        "ci_high_95": float(np.quantile(deltas[fin], 0.975)),
        "valid_reps": n_valid,
        "reps": int(reps),
        "status": "ESTIMABLE",
    }


def wilcoxon_six_cohort_summary(cohort_deltas: Sequence[float]) -> Dict[str, Any]:
    """Supporting paired Wilcoxon signed-rank test on n=6 cohort-level summaries (min p = 0.03125)."""
    vals = np.asarray(cohort_deltas, dtype=np.float64)
    if len(vals) != 6:
        raise ValueError(f"Expected n=6 cohort-level paired summaries, got {len(vals)}.")
    if np.allclose(vals, 0.0):
        return {"n_cohorts": 6, "statistic": 0.0, "p_value": 1.0, "note": "supporting_only_all_zero_deltas"}
    stat, pval = wilcoxon(vals, zero_method="wilcox", alternative="two-sided", method="exact")
    return {
        "n_cohorts": 6,
        "statistic": float(stat),
        "p_value": float(pval),
        "note": "supporting_only_not_primary_pseudoreplicate",
    }

# %% [markdown]
# ### Embedded `experiments.mlwa.decoders`

# %%
"""Deterministic Bayes decoders, versioned CIBD selectors, stability bootstrap, and latent region math."""


SELECTOR_IDS = (
    "legacy_within1_1pp_v1",
    "journal_dual_guardrail_v1",
    "journal_within1_05pp_v1",
)


def validate_probabilities(p: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Strictly validate N x 5 probability matrix without silent clipping or renormalization."""
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 5 or len(arr) == 0:
        raise ValueError(f"Expected non-empty N x 5 probabilities, got shape {arr.shape}.")
    if not np.isfinite(arr).all() or (arr < 0.0).any() or (arr > 1.0 + tol).any():
        raise ValueError("Invalid probability entries (non-finite, negative, or > 1); no silent repair.")
    if not np.allclose(arr.sum(axis=1), 1.0, atol=tol, rtol=0.0):
        raise ValueError("Probability rows do not sum to 1 within tolerance.")
    return arr


def prior_from_labels(y: np.ndarray, smoothing: float = 1.0) -> np.ndarray:
    """Estimate positive source_train class prior with explicit smoothing."""
    counts = np.bincount(np.asarray(y, dtype=int), minlength=5).astype(np.float64) + float(smoothing)
    return counts / counts.sum()


def decode_cibd(
    p: np.ndarray,
    prior: np.ndarray,
    alpha: float,
    tau: float,
    q: int,
) -> np.ndarray:
    """Cost-interpolated Bayes decoding with exact raw cost C(k, j) and lower-grade tie convention."""
    probs = validate_probabilities(p)
    pi = np.asarray(prior, dtype=np.float64)
    if pi.shape != (5,) or (pi <= 0.0).any() or not np.isfinite(pi).all():
        raise ValueError("CIBD requires strictly positive finite 5-class source prior.")
    if q not in (1, 2):
        raise ValueError(f"Unsupported CIBD distance power q={q}; expected 1 or 2.")

    r = probs / (pi[None, :] ** float(tau))
    r /= r.sum(axis=1, keepdims=True)

    d = np.abs(np.arange(5)[:, None] - np.arange(5)[None, :])
    cost = float(alpha) * (d ** q) + (1.0 - float(alpha)) * (d != 0)
    risk = r @ cost.T
    return (risk <= risk.min(axis=1, keepdims=True) + TIE_TOL).argmax(axis=1).astype(int)


def decode_argmax(p: np.ndarray) -> np.ndarray:
    probs = validate_probabilities(p)
    return decode_cibd(probs, np.full(5, 0.2), alpha=0.0, tau=0.0, q=1)


def decode_posterior_median(p: np.ndarray) -> np.ndarray:
    probs = validate_probabilities(p)
    return decode_cibd(probs, np.full(5, 0.2), alpha=1.0, tau=0.0, q=1)


def decode_rounded_expectation_bayes(p: np.ndarray) -> np.ndarray:
    """Exact risk-minimizing decoder for squared error |k - j|^2 (breaks half-integer ties downward)."""
    probs = validate_probabilities(p)
    return decode_cibd(probs, np.full(5, 0.2), alpha=1.0, tau=0.0, q=2)


def decode_native_legacy_round(p: np.ndarray) -> np.ndarray:
    """Legacy PyTorch round-to-even expected grade (preserved solely for historical P0 compatibility)."""
    probs = validate_probabilities(p)
    expected = probs @ np.arange(5, dtype=np.float64)
    return np.clip(np.rint(expected), 0, 4).astype(int)


def decode_cutpoint_latent(s: np.ndarray, thetas: np.ndarray) -> np.ndarray:
    """Raw CLM latent-cutpoint rule (valid ONLY when scalar s and 4 ordered cutpoints exist)."""
    s_arr = np.asarray(s, dtype=np.float64)
    th = np.asarray(thetas, dtype=np.float64)
    if th.ndim == 1:
        th = np.broadcast_to(th[None, :], (len(s_arr), 4))
    if s_arr.ndim != 1 or th.shape != (len(s_arr), 4):
        raise ValueError("Cutpoint decoding requires 1D scalar s and (N, 4) cutpoints.")
    if not np.isfinite(s_arr).all() or not np.isfinite(th).all():
        raise ValueError("Cutpoint decoding is undefined for non-CLM heads with missing s or theta.")
    if (np.diff(th, axis=1) <= 0.0).any():
        raise ValueError("Cutpoints must be strictly monotonic.")
    return (s_arr[:, None] > th).sum(axis=1).astype(int)


def decode_by_name(
    decoder_id: str,
    probs: np.ndarray,
    prior: Optional[np.ndarray] = None,
    cibd_params: Optional[Dict[str, Any]] = None,
    s: Optional[np.ndarray] = None,
    thetas: Optional[np.ndarray] = None,
    native_preds: Optional[np.ndarray] = None,
) -> np.ndarray:
    if decoder_id == "argmax":
        return decode_argmax(probs)
    if decoder_id == "posterior_median":
        return decode_posterior_median(probs)
    if decoder_id in ("rounded_expectation", "rounded_expectation_bayes"):
        return decode_rounded_expectation_bayes(probs)
    if decoder_id == "native_legacy_round":
        return decode_native_legacy_round(probs)
    if decoder_id == "native":
        if native_preds is not None:
            return np.asarray(native_preds, dtype=int)
        return decode_argmax(probs)
    if decoder_id == "cutpoint_latent":
        if s is None or thetas is None:
            raise ValueError("cutpoint_latent decoder is only defined for CLM heads exposing s and theta0..theta3.")
        return decode_cutpoint_latent(s, thetas)
    if decoder_id == "cibd_selected":
        if cibd_params is None or prior is None:
            raise ValueError("cibd_selected requires prior and selected cibd_params.")
        if cibd_params.get("fallback"):
            if native_preds is not None:
                return np.asarray(native_preds, dtype=int)
            return decode_argmax(probs)
        return decode_cibd(
            probs,
            prior,
            alpha=float(cibd_params["alpha"]),
            tau=float(cibd_params["tau"]),
            q=int(cibd_params["q"]),
        )
    raise ValueError(f"Unknown decoder_id '{decoder_id}'.")


def select_cibd(
    source_val_df: pd.DataFrame,
    prior: np.ndarray,
    selector_id: str = "legacy_within1_1pp_v1",
    baseline_col: str = "pred_native",
    alphas: Optional[Sequence[float]] = None,
    taus: Optional[Sequence[float]] = None,
    qs: Sequence[int] = (1, 2),
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Select CIBD (alpha, tau, q) strictly on source validation under an explicit versioned policy."""
    if selector_id not in SELECTOR_IDS:
        raise ValueError(f"Unknown selector_id '{selector_id}'. Expected one of {SELECTOR_IDS}.")
    if "target" in set(source_val_df.get("split_role", pd.Series(dtype=str)).astype(str)):
        raise ValueError("Refusing source CIBD selection on target split rows.")

    y = source_val_df["y_true"].to_numpy(dtype=int)
    p = validate_probabilities(source_val_df[list(PROB_COLS)].to_numpy(dtype=np.float64))
    if baseline_col in source_val_df.columns:
        base_pred = source_val_df[baseline_col].to_numpy(dtype=int)
    else:
        base_pred = decode_argmax(p)
    base_metrics = compute_decision_metrics(y, base_pred)

    alpha_grid = list(alphas) if alphas is not None else [round(x / 10.0, 1) for x in range(11)]
    tau_grid = list(taus) if taus is not None else [0.0, 0.25, 0.5, 0.75, 1.0]

    w1_budget = 0.005 if selector_id == "journal_within1_05pp_v1" else 0.01
    enforce_qwk = selector_id == "journal_dual_guardrail_v1"

    rows: List[Dict[str, Any]] = []
    for alpha in alpha_grid:
        for tau in tau_grid:
            for q in qs:
                pred = decode_cibd(p, prior, alpha=float(alpha), tau=float(tau), q=int(q))
                m = compute_decision_metrics(y, pred)
                w1_ok = bool(m["within1"] >= base_metrics["within1"] - w1_budget)
                qwk_ok = bool(m["qwk"] >= base_metrics["qwk"] - 0.01)
                eligible = (w1_ok and qwk_ok) if enforce_qwk else w1_ok
                rows.append(
                    {
                        "selector_id": selector_id,
                        "alpha": float(alpha),
                        "tau": float(tau),
                        "q": int(q),
                        "recall_g3": m["recall_g3"],
                        "macro_recall": m["macro_recall"],
                        "within1": m["within1"],
                        "qwk": m["qwk"],
                        "mae": m["mae"],
                        "g3_precision": m["g3_precision"],
                        "feasible": w1_ok,
                        "qwk_guardrail_met": qwk_ok,
                        "eligible": eligible,
                    }
                )
    grid = pd.DataFrame(rows)
    elig = grid[grid["eligible"] & grid["recall_g3"].notna()]
    if elig.empty:
        return {
            "selector_id": selector_id,
            "fallback": True,
            "reason": "NO_FEASIBLE_CANDIDATE",
            "within1_budget": w1_budget,
            "enforce_qwk_guardrail": enforce_qwk,
        }, grid

    best = elig.sort_values(
        ["recall_g3", "macro_recall", "within1", "qwk", "tau", "q", "alpha"],
        ascending=[False, False, False, False, True, True, True],
    ).iloc[0]
    return {
        "selector_id": selector_id,
        "alpha": float(best["alpha"]),
        "tau": float(best["tau"]),
        "q": int(best["q"]),
        "fallback": False,
        "within1_budget": w1_budget,
        "enforce_qwk_guardrail": enforce_qwk,
    }, grid


def bootstrap_cibd_selector_stability(
    source_val_df: pd.DataFrame,
    fixed_prior: np.ndarray,
    selector_id: str = "legacy_within1_1pp_v1",
    reps: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Source-validation grouping-key selector stability resampling with fixed source_train prior."""
    if "patient_key" not in source_val_df.columns:
        raise ValueError("source_val_df must include 'patient_key' grouping column.")
    statuses = set(source_val_df.get("patient_identity_status", pd.Series(["legacy_unverified"])).astype(str))
    unit = "patient_cluster" if statuses == {"verified"} else "grouping_key"

    groups = [
        np.asarray(idx, dtype=int)
        for idx in source_val_df.reset_index(drop=True).groupby("patient_key", sort=True).indices.values()
    ]
    rng = np.random.default_rng(seed)
    counts: Dict[str, int] = {}
    fallback_count = 0

    for _ in range(reps):
        sample_idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), size=len(groups))])
        sub_df = source_val_df.iloc[sample_idx].reset_index(drop=True)
        sel, _ = select_cibd(sub_df, fixed_prior, selector_id=selector_id)
        if sel.get("fallback"):
            fallback_count += 1
            key = "FALLBACK"
        else:
            key = f"a={sel['alpha']:.1f}|t={sel['tau']:.2f}|q={sel['q']}"
        counts[key] = counts.get(key, 0) + 1

    top_key, top_cnt = max(counts.items(), key=lambda kv: kv[1])
    return {
        "selector_id": selector_id,
        "resampling_unit": unit,
        "prior_kept_fixed": True,
        "reps": int(reps),
        "n_groups": int(len(groups)),
        "fallback_count": int(fallback_count),
        "top_config": top_key,
        "top_frequency": float(top_cnt / max(1, reps)),
        "config_counts": counts,
    }


def compute_clm_decision_regions(
    thetas: Sequence[float],
    link: str = "cloglog",
    cibd_params: Optional[Dict[str, Any]] = None,
    prior: Optional[np.ndarray] = None,
    grid_min: float = -6.0,
    grid_max: float = 6.0,
    n_grid: int = 24001,
) -> Dict[str, Any]:
    """Compute exact decision intervals over latent score s for fitted cutpoints and link."""
    th = np.asarray(thetas, dtype=np.float64)
    if th.shape != (4,) or (np.diff(th) <= 0.0).any():
        raise ValueError(f"Expected 4 strictly increasing cutpoints, got {th}.")

    s_grid = np.linspace(grid_min, grid_max, n_grid)
    u = th[None, :] - s_grid[:, None]
    if link == "cloglog":
        u_clip = np.clip(u, -30.0, 20.0)
        cdf = -np.expm1(-np.exp(u_clip))
        analytic_median = th - math.log(math.log(2.0))
    elif link == "logit":
        cdf = 1.0 / (1.0 + np.exp(-np.clip(u, -60.0, 60.0)))
        analytic_median = th.copy()
    elif link == "probit":
        cdf = ndtr(u)
        analytic_median = th.copy()
    else:
        raise ValueError(f"Unsupported link '{link}'.")

    cdf = np.clip(cdf, 0.0, 1.0)
    probs = np.column_stack([cdf[:, 0], np.diff(cdf, axis=1).clip(0.0), (1.0 - cdf[:, -1]).clip(0.0)])
    probs /= probs.sum(axis=1, keepdims=True)

    rules: Dict[str, np.ndarray] = {
        "cutpoint_latent": decode_cutpoint_latent(s_grid, th),
        "argmax": decode_argmax(probs),
        "posterior_median": decode_posterior_median(probs),
        "rounded_expectation_bayes": decode_rounded_expectation_bayes(probs),
    }
    if cibd_params is not None and prior is not None and not cibd_params.get("fallback"):
        rules["cibd_selected"] = decode_cibd(
            probs,
            prior,
            alpha=float(cibd_params["alpha"]),
            tau=float(cibd_params["tau"]),
            q=int(cibd_params["q"]),
        )

    intervals: List[Dict[str, Any]] = []
    for r_name, pred in rules.items():
        for g in range(5):
            mask = pred == g
            if mask.any():
                idx = np.flatnonzero(mask)
                intervals.append(
                    {
                        "rule": r_name,
                        "grade": g,
                        "left_s": float(s_grid[idx[0]]),
                        "right_s": float(s_grid[idx[-1]]),
                        "width": float(s_grid[idx[-1]] - s_grid[idx[0]]),
                    }
                )
            else:
                intervals.append({"rule": r_name, "grade": g, "left_s": np.nan, "right_s": np.nan, "width": 0.0})

    return {
        "link": link,
        "thetas": [float(x) for x in th.tolist()],
        "analytic_median_boundaries": [float(x) for x in analytic_median.tolist()],
        "intervals": intervals,
    }

# %% [markdown]
# ### Embedded `losses.qwk`

# %%
"""Differentiable approximation of Quadratic Weighted Kappa (QWK) Loss.

Computes continuous soft confusion matrices to directly optimize clinical
ordinal agreement:
    QWK = 1 - (sum(W * O) / sum(W * E))
    Loss = sum(W * O) / (sum(W * E) + eps)
"""


class ContinuousQWKLoss(nn.Module):
    """Differentiable approximation of Quadratic Weighted Kappa (QWK) Loss.

    Minimizing (sum(W * O) / sum(W * E)) directly maximizes Cohen's quadratic
    weighted kappa agreement between soft predicted distributions and targets.
    """

    def __init__(self, num_classes: int = 5, eps: float = 1e-7) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.eps = eps

        # Quadratic penalty matrix: W_ij = (i - j)^2 / (C - 1)^2
        w = torch.zeros((num_classes, num_classes), dtype=torch.float32)
        for i in range(num_classes):
            for j in range(num_classes):
                w[i, j] = ((i - j) ** 2) / ((num_classes - 1) ** 2)

        self.register_buffer("W", w)

    def forward(
        self,
        pred_probs: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Forward computation of differentiable QWK loss.

        Args:
            pred_probs: Continuous class probabilities (B, num_classes).
            targets: Integer class indices (B,) or one-hot distributions (B, num_classes).

        Returns:
            Scalar differentiable loss tensor.
        """
        device = pred_probs.device
        n = pred_probs.size(0)
        if n == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        if targets.ndim == 1:
            y_one_hot = F.one_hot(targets, num_classes=self.num_classes).float()
        else:
            y_one_hot = targets.float()

        # Normalize predicted probabilities to simplex
        pred_probs = pred_probs / (pred_probs.sum(dim=1, keepdim=True) + self.eps)

        # Soft observed confusion matrix: O = (P^T * Y) / N
        observed = torch.matmul(pred_probs.t(), y_one_hot) / (n + self.eps)

        # Expected confusion matrix under chance: E = hist_pred^T * hist_true
        hist_pred = pred_probs.sum(dim=0, keepdim=True) / (n + self.eps)
        hist_true = y_one_hot.sum(dim=0, keepdim=True) / (n + self.eps)
        expected = torch.matmul(hist_pred.t(), hist_true)

        penalty = self.W.to(device)
        num = torch.sum(penalty * observed)
        den = torch.sum(penalty * expected) + self.eps

        return num / den

# %% [markdown]
# ### Embedded `experiments.mlwa.objectives`

# %%
"""Training objectives, symmetric QWK warmup, Cui CB-CE, Menon logit adjustment, and Galdran CSR."""


@dataclass
class ObjectiveOutput:
    total_loss: torch.Tensor
    base_loss: float
    qwk_loss: float
    aux_loss: float
    active_qwk_weight: float
    metadata: Dict[str, Any] = field(default_factory=dict)


def compute_qwk_weight(epoch: int, spec: ObjectiveSpec) -> float:
    """Symmetric QWK lambda schedule shared identically by Softmax+QWK and CLM+QWK."""
    if not spec.use_qwk:
        return 0.0
    if spec.qwk_schedule_mode == "fixed":
        return float(spec.target_qwk_weight)
    warmup = max(1, int(spec.qwk_warmup_epochs))
    progress = min(1.0, max(1, int(epoch)) / float(warmup))
    return float(progress * spec.target_qwk_weight)


def compute_cui_effective_weights(
    class_counts: np.ndarray,
    beta: float = 0.9999,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Cui et al. (CVPR 2019) class-balanced weights inversely proportional to (1 - beta^n) / (1 - beta)."""
    counts = np.asarray(class_counts, dtype=np.float64)
    if counts.ndim != 1 or len(counts) != 5:
        raise ValueError(f"Expected 5-class natural source_train counts, got shape {counts.shape}.")
    if not (0.0 <= beta < 1.0):
        raise ValueError(f"beta must lie in [0, 1), got {beta}.")

    observed = counts > 0
    if not observed.any():
        raise ValueError("Cannot compute Cui effective-number weights with zero total samples.")

    weights = np.zeros_like(counts, dtype=np.float64)
    if beta == 0.0:
        weights[observed] = 1.0
        effective_nums = counts.copy()
    else:
        log_beta = np.log(beta)
        effective_nums = np.zeros_like(counts, dtype=np.float64)
        # Use -expm1(n * log(beta)) / (1 - beta) for high numerical accuracy near beta -> 1.
        effective_nums[observed] = -np.expm1(counts[observed] * log_beta) / (1.0 - beta)
        weights[observed] = 1.0 / effective_nums[observed]
        mean_obs = float(weights[observed].mean())
        weights[observed] = weights[observed] / mean_obs

    absent_classes = [int(i) for i in range(5) if not observed[i]]
    meta = {
        "beta": float(beta),
        "natural_counts": [int(c) for c in counts.tolist()],
        "absent_classes": absent_classes,
        "weights": [float(w) for w in weights.tolist()],
    }
    return weights.astype(np.float32), meta


def compute_menon_log_prior(class_counts: np.ndarray, smoothing: float = 0.0) -> np.ndarray:
    """Compute natural source_train class priors for Menon et al. (ICLR 2021) logit adjustment."""
    counts = np.asarray(class_counts, dtype=np.float64) + float(smoothing)
    if (counts < 0).any() or counts.sum() <= 0:
        raise ValueError("Invalid class counts for Menon prior computation.")
    probs = counts / counts.sum()
    return np.log(np.maximum(probs, 1e-12)).astype(np.float32)


class JournalObjective(nn.Module):
    """Typed objective evaluator keeping likelihood, QWK, and rebalancing mechanisms explicit."""

    def __init__(
        self,
        spec: ObjectiveSpec,
        natural_train_counts: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.qwk_loss_fn = ContinuousQWKLoss(num_classes=5)
        self.meta: Dict[str, Any] = {"objective_id": spec.objective_id}

        self.register_buffer("cui_weights", torch.ones(5, dtype=torch.float32))
        self.register_buffer("log_prior", torch.zeros(5, dtype=torch.float32))

        if spec.objective_id in ("cui_cb_ce", "clm_cui_weighted_nll"):
            if natural_train_counts is None:
                raise ValueError(f"Objective '{spec.objective_id}' requires natural source_train class counts.")
            w, w_meta = compute_cui_effective_weights(natural_train_counts, beta=spec.cui_beta)
            self.cui_weights.copy_(torch.from_numpy(w))
            self.meta["cui"] = w_meta

        if spec.objective_id in ("menon_logit_adj_ce", "clm_logprob_adjusted_nll"):
            if natural_train_counts is None:
                raise ValueError(f"Objective '{spec.objective_id}' requires natural source_train class counts.")
            # Smooth minimally only if an observed fold somehow lacks a class; natural counts > 0 here.
            smooth = 1.0 if (np.asarray(natural_train_counts) == 0).any() else 0.0
            lp = compute_menon_log_prior(natural_train_counts, smoothing=smooth)
            self.log_prior.copy_(torch.from_numpy(lp))
            self.meta["menon"] = {
                "tau_train": float(spec.logit_adj_tau_train),
                "log_prior": [float(x) for x in lp.tolist()],
                "smoothing_used": smooth,
            }

        # Precompute Galdran cost matrix M_{y, c} = |y - c|^p (with optional max-normalization)
        grid = torch.arange(5, dtype=torch.float32)
        cost_mat = torch.abs(grid.unsqueeze(1) - grid.unsqueeze(0)) ** float(spec.galdran_power)
        if spec.galdran_normalize_cost:
            cost_mat = cost_mat / cost_mat.max().clamp(min=1e-12)
        self.register_buffer("galdran_cost", cost_mat)
        if spec.objective_id == "galdran_cost_sensitive_ce":
            self.meta["galdran"] = {
                "lambda": float(spec.galdran_lambda),
                "power": int(spec.galdran_power),
                "normalize_cost": bool(spec.galdran_normalize_cost),
                "cost_matrix_max": float(cost_mat.max().item()),
                "reference": "Galdran et al. (MICCAI 2020, arXiv:2010.00291; agaldran/cost_sensitive_loss_classification)",
            }

    def compute(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        epoch: int = 1,
    ) -> ObjectiveOutput:
        oid = self.spec.objective_id
        targets = targets.long()
        active_qwk = compute_qwk_weight(epoch, self.spec)

        if oid == "softmax_ce":
            base = F.cross_entropy(outputs["logits"].float(), targets)
            return ObjectiveOutput(base, float(base.detach().item()), 0.0, 0.0, 0.0, self.meta)

        if oid == "softmax_ce_qwk":
            base = F.cross_entropy(outputs["logits"].float(), targets)
            qwk = self.qwk_loss_fn(outputs["probs"].float(), targets)
            total = base + active_qwk * qwk
            return ObjectiveOutput(total, float(base.detach().item()), float(qwk.detach().item()), 0.0, active_qwk, self.meta)

        if oid == "clm_nll":
            probs = outputs["probs"].float()
            p_y = probs[torch.arange(targets.size(0), device=targets.device), targets]
            base = -torch.log(torch.clamp(p_y, min=1e-12)).mean()
            return ObjectiveOutput(base, float(base.detach().item()), 0.0, 0.0, 0.0, self.meta)

        if oid == "clm_nll_qwk":
            probs = outputs["probs"].float()
            p_y = probs[torch.arange(targets.size(0), device=targets.device), targets]
            base = -torch.log(torch.clamp(p_y, min=1e-12)).mean()
            qwk = self.qwk_loss_fn(probs, targets)
            total = base + active_qwk * qwk
            return ObjectiveOutput(total, float(base.detach().item()), float(qwk.detach().item()), 0.0, active_qwk, self.meta)

        if oid == "cui_cb_ce":
            w = self.cui_weights.to(targets.device)
            per_sample = F.cross_entropy(outputs["logits"].float(), targets, reduction="none")
            sample_w = w[targets]
            denom = sample_w.sum().clamp(min=1e-12)
            base = (per_sample * sample_w).sum() / denom
            return ObjectiveOutput(base, float(base.detach().item()), 0.0, 0.0, 0.0, self.meta)

        if oid == "menon_logit_adj_ce":
            # Training-time logit adjustment adds +tau * log(pi) before CE (Menon et al., ICLR 2021).
            adj_logits = outputs["logits"].float() + float(self.spec.logit_adj_tau_train) * self.log_prior.to(targets.device).unsqueeze(0)
            base = F.cross_entropy(adj_logits, targets)
            return ObjectiveOutput(base, float(base.detach().item()), 0.0, 0.0, 0.0, self.meta)

        if oid == "clm_cui_weighted_nll":
            probs = outputs["probs"].float()
            p_y = probs[torch.arange(targets.size(0), device=targets.device), targets]
            per_sample = -torch.log(torch.clamp(p_y, min=1e-12))
            sample_w = self.cui_weights.to(targets.device)[targets]
            base = (per_sample * sample_w).sum() / sample_w.sum().clamp(min=1e-12)
            return ObjectiveOutput(base, float(base.detach().item()), 0.0, 0.0, 0.0, self.meta)

        if oid == "clm_logprob_adjusted_nll":
            log_probs = torch.log(torch.clamp(outputs["probs"].float(), min=1e-12))
            adj = log_probs + float(self.spec.logit_adj_tau_train) * self.log_prior.to(targets.device).unsqueeze(0)
            base = F.cross_entropy(adj, targets)
            return ObjectiveOutput(base, float(base.detach().item()), 0.0, 0.0, 0.0, self.meta)

        if oid == "galdran_cost_sensitive_ce":
            logits = outputs["logits"].float()
            probs = outputs["probs"].float()
            base = F.cross_entropy(logits, targets)
            cost_rows = self.galdran_cost.to(targets.device)[targets]
            reg = torch.sum(cost_rows * probs, dim=1).mean()
            total = base + float(self.spec.galdran_lambda) * reg
            return ObjectiveOutput(total, float(base.detach().item()), 0.0, float(reg.detach().item()), 0.0, self.meta)

        if oid == "coral_bce":
            rank_logits = outputs["rank_logits"].float()
            binary_targets = torch.stack([(targets > k).float() for k in range(4)], dim=1)
            base = F.binary_cross_entropy_with_logits(rank_logits, binary_targets, reduction="mean")
            return ObjectiveOutput(base, float(base.detach().item()), 0.0, 0.0, 0.0, self.meta)

        if oid == "corn_bce":
            cond_logits = outputs["cond_logits"].float()
            losses = []
            for k in range(4):
                mask = targets >= k
                if mask.any():
                    losses.append(F.binary_cross_entropy_with_logits(cond_logits[mask, k], (targets[mask] > k).float()))
            base = torch.stack(losses).mean() if losses else torch.tensor(0.0, device=targets.device, requires_grad=True)
            return ObjectiveOutput(base, float(base.detach().item()), 0.0, 0.0, 0.0, self.meta)

        raise ValueError(f"Unhandled objective_id '{oid}'.")

# %% [markdown]
# ### Embedded `experiments.mlwa.brc`

# %%
"""Gated E3 Bounded Residual Correction (BRC) and mandatory capacity/retraining controls."""


def evaluate_h3_gate(
    probe_df: pd.DataFrame,
    evidence_type: str = "retrospective_legacy",
    min_positive_cohorts: int = 5,
    min_mean_delta_g3_pp: float = 0.0,
) -> Dict[str, Any]:
    """Paired vector-vs-scalar H3 gate (never uses simplistic single-CI overlap)."""
    required_reps = {"z_v3", "s_v3"}
    reps_present = set(probe_df.get("representation", pd.Series(dtype=str)).astype(str))
    if not required_reps.issubset(reps_present):
        return {
            "gate_open": False,
            "status": STATUS_SKIPPED_GATE_NOT_MET,
            "reason": "Missing z_v3 or s_v3 probe rows.",
            "evidence_type": evidence_type,
        }

    zv = probe_df[probe_df["representation"] == "z_v3"].sort_values(["fold_id"])
    sv = probe_df[probe_df["representation"] == "s_v3"].sort_values(["fold_id"])
    key_cols = [c for c in ("fold_id", "seed_train") if c in zv.columns and c in sv.columns]
    merged = zv.merge(sv, on=key_cols, suffixes=("_z", "_s"))
    if merged.empty:
        return {
            "gate_open": False,
            "status": STATUS_SKIPPED_GATE_NOT_MET,
            "reason": "No paired z_v3 vs s_v3 rows.",
            "evidence_type": evidence_type,
        }

    merged["delta_g3_pp"] = (merged["recall_g3_z"] - merged["recall_g3_s"]) * 100.0
    merged["delta_macro_pp"] = (merged["macro_recall_z"] - merged["macro_recall_s"]) * 100.0
    cohort_means = merged.groupby("fold_id")[["delta_g3_pp", "delta_macro_pp"]].mean()

    mean_g3 = float(cohort_means["delta_g3_pp"].mean())
    mean_macro = float(cohort_means["delta_macro_pp"].mean())
    n_pos_g3 = int((cohort_means["delta_g3_pp"] > 0.0).sum())
    n_pos_macro = int((cohort_means["delta_macro_pp"] > 0.0).sum())

    # Require multi-seed journal evidence AND consistent paired superiority on both endpoints
    gate_open = bool(
        evidence_type == "journal_multiseed"
        and mean_g3 > min_mean_delta_g3_pp
        and mean_macro > 0.0
        and n_pos_g3 >= min_positive_cohorts
        and n_pos_macro >= min_positive_cohorts
    )
    return {
        "gate_open": gate_open,
        "status": "H3_GATE_OPEN" if gate_open else STATUS_SKIPPED_GATE_NOT_MET,
        "evidence_type": evidence_type,
        "mean_paired_delta_g3_pp": mean_g3,
        "mean_paired_delta_macro_pp": mean_macro,
        "n_cohorts_z_gt_s_g3": n_pos_g3,
        "n_cohorts_z_gt_s_macro": n_pos_macro,
    }


class BoundedResidualCorrectionHead(nn.Module):
    """Residual-corrected CLM: log p'_j(x) = log(p_clm_j(x)) + beta * tanh(W z + b), softmax-normalized.

    Initialized with W=0, b=0 so initial prediction equals baseline p_clm within tolerance.
    Output name is residual_corrected_clm (not pure CLM).
    """

    model_label = "residual_corrected_clm"

    def __init__(self, in_features: int = 512, num_classes: int = 5, beta: float = 0.5, eps: float = 1e-12) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.beta = float(beta)
        self.eps = float(eps)
        self.linear = nn.Linear(in_features, num_classes)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, p_clm: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        p_safe = torch.clamp(p_clm.float(), min=self.eps)
        log_base = torch.log(p_safe)
        residual = self.beta * torch.tanh(self.linear(features.float()))
        return F.softmax(log_base + residual, dim=1)


class UnboundedResidualHead(nn.Module):
    """Unbounded residual control on frozen features (2,565 params for 512->5)."""

    def __init__(self, in_features: int = 512, num_classes: int = 5, eps: float = 1e-12) -> None:
        super().__init__()
        self.eps = float(eps)
        self.linear = nn.Linear(in_features, num_classes)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, p_clm: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        log_base = torch.log(torch.clamp(p_clm.float(), min=self.eps))
        return F.softmax(log_base + self.linear(features.float()), dim=1)


def fit_temperature_scaling_source_val(
    p_val: np.ndarray,
    y_val: np.ndarray,
    eps: float = 1e-12,
) -> Tuple[float, np.ndarray]:
    """Fit scalar temperature T > 0 strictly on source_val NLL (Guo et al., 2017)."""
    log_p = torch.tensor(np.log(np.clip(p_val, eps, 1.0)), dtype=torch.float64)
    y_t = torch.tensor(y_val, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float64))
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(min=1e-3, max=100.0)
        loss = F.cross_entropy(log_p / temp, y_t)
        loss.backward()
        return loss

    opt.step(closure)
    temp_val = float(torch.exp(log_temp).clamp(min=1e-3, max=100.0).item())
    return temp_val, F.softmax(log_p / temp_val, dim=1).detach().numpy()


def apply_temperature_scaling(p: np.ndarray, temperature: float, eps: float = 1e-12) -> np.ndarray:
    log_p = np.log(np.clip(p, eps, 1.0)) / float(temperature)
    log_p -= log_p.max(axis=1, keepdims=True)
    ex = np.exp(log_p)
    return ex / ex.sum(axis=1, keepdims=True)


def _train_linear_control(
    forward_fn,
    params: Sequence[nn.Parameter],
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    p_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    p_va: torch.Tensor,
    sample_weights_tr: Optional[torch.Tensor] = None,
    epochs: int = 80,
    lr: float = 0.05,
    weight_decay: float = 1e-3,
    seed: int = 42,
) -> Tuple[Dict[str, torch.Tensor], int]:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(list(params), lr=lr, weight_decay=weight_decay)
    best_loss = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0

    for ep in range(1, epochs + 1):
        opt.zero_grad()
        probs = forward_fn(p_tr, x_tr)
        p_y = probs[torch.arange(len(y_tr)), y_tr].clamp(min=1e-12)
        nll = -torch.log(p_y)
        if sample_weights_tr is not None:
            loss = (nll * sample_weights_tr).sum() / sample_weights_tr.sum().clamp(min=1e-12)
        else:
            loss = nll.mean()
        loss.backward()
        opt.step()

        with torch.no_grad():
            vp = forward_fn(p_va, x_va)
            v_loss = float((-torch.log(vp[torch.arange(len(y_va)), y_va].clamp(min=1e-12))).mean().item())
        if v_loss < best_loss:
            best_loss = v_loss
            best_epoch = ep
            best_state = {f"p{i}": copy.deepcopy(par.detach()) for i, par in enumerate(params)}

    assert best_state is not None
    return best_state, best_epoch


def build_dfr_inspired_reweight_split(
    source_train_df: pd.DataFrame,
    reweight_frac: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Carve a grouped reweight subset strictly from source_train (never touching source_val)."""
    rng = np.random.default_rng(seed)
    groups = source_train_df["patient_key"].astype(str).unique()
    perm = rng.permutation(groups)
    n_rw = max(1, int(round(len(perm) * reweight_frac)))
    rw_groups = set(perm[:n_rw].tolist())
    mask_rw = source_train_df["patient_key"].astype(str).isin(rw_groups).to_numpy()

    # Compute inverse group-by-cohort-grade balancing weights on the carved reweight subset ONLY
    sub = source_train_df.loc[mask_rw].copy()
    sub["group_cell"] = sub["cohort"].astype(str) + "::" + sub["y_true"].astype(str)
    cell_counts = sub["group_cell"].value_counts().to_dict()
    weights = np.array([1.0 / max(1, cell_counts[c]) for c in sub["group_cell"]], dtype=np.float32)
    weights /= float(weights.mean())
    return mask_rw, weights


def run_e3_with_controls(
    z_train: np.ndarray,
    s_train: np.ndarray,
    p_train: np.ndarray,
    source_train_df: pd.DataFrame,
    z_val: np.ndarray,
    s_val: np.ndarray,
    p_val: np.ndarray,
    y_val: np.ndarray,
    z_target: np.ndarray,
    s_target: np.ndarray,
    p_target: np.ndarray,
    y_target: np.ndarray,
    beta_grid: Sequence[float] = (0.1, 0.25, 0.5, 1.0),
    seed: int = 42,
) -> pd.DataFrame:
    """Execute BRC and all 7 required controls (strictly source-fitted/selected, target evaluated once)."""
    y_tr = source_train_df["y_true"].to_numpy(dtype=int)
    zt = torch.tensor(z_train, dtype=torch.float32)
    st = torch.tensor(s_train[:, None], dtype=torch.float32)
    pt = torch.tensor(p_train, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)

    zv = torch.tensor(z_val, dtype=torch.float32)
    sv = torch.tensor(s_val[:, None], dtype=torch.float32)
    pv = torch.tensor(p_val, dtype=torch.float32)
    yv = torch.tensor(y_val, dtype=torch.long)

    zg = torch.tensor(z_target, dtype=torch.float32)
    sg = torch.tensor(s_target[:, None], dtype=torch.float32)
    pg = torch.tensor(p_target, dtype=torch.float32)

    records: List[Dict[str, Any]] = []

    def _record(name: str, output_family: str, param_count: int, p_out: np.ndarray, extra: str = "") -> None:
        pred = np.argmax(p_out, axis=1).astype(int)
        dm = compute_decision_metrics(y_target, pred)
        pm = compute_posterior_metrics(y_target, p_out)
        records.append(
            {
                "method": name,
                "output_family": output_family,
                "trainable_params": int(param_count),
                "note": extra,
                "recall_g3": dm["recall_g3"],
                "macro_recall": dm["macro_recall"],
                "within1": dm["within1"],
                "qwk": dm["qwk"],
                "mae": dm["mae"],
                "nll_mean": pm["nll_mean"],
                "rps_mean_4": pm["rps_mean_4"],
                "ece_15": pm["ece_15"],
            }
        )

    # 1. Native CLM
    _record("native_clm", "pure_clm", 0, p_target)

    # 2. Source-only temperature scaling
    temp_val, _ = fit_temperature_scaling_source_val(p_val, y_val)
    _record("temperature_scaling_source_only", "calibrated_clm", 1, apply_temperature_scaling(p_target, temp_val), f"T={temp_val:.4f}")

    # 3. Bounded residual on z (beta selected on source_val NLL)
    best_brc_head: Optional[BoundedResidualCorrectionHead] = None
    best_brc_val_nll = float("inf")
    best_beta = beta_grid[0]
    for b in beta_grid:
        head = BoundedResidualCorrectionHead(in_features=z_train.shape[1], beta=float(b))
        st_dict, _ = _train_linear_control(head.forward, list(head.parameters()), zt, yt, pt, zv, yv, pv, seed=seed)
        for i, par in enumerate(head.parameters()):
            par.data.copy_(st_dict[f"p{i}"])
        with torch.no_grad():
            vp = head(pv, zv).numpy()
        vnll = compute_posterior_metrics(y_val, vp)["nll_mean"]
        if vnll < best_brc_val_nll:
            best_brc_val_nll = vnll
            best_brc_head = head
            best_beta = float(b)
    assert best_brc_head is not None
    with torch.no_grad():
        p_brc = best_brc_head(pg, zg).numpy()
    _record("brc_vector_z", "residual_corrected_clm", best_brc_head.parameter_count(), p_brc, f"beta={best_beta}")

    # 4. Bounded residual on scalar s
    s_head = BoundedResidualCorrectionHead(in_features=1, beta=best_beta)
    st_s, _ = _train_linear_control(s_head.forward, list(s_head.parameters()), st, yt, pt, sv, yv, pv, seed=seed)
    for i, par in enumerate(s_head.parameters()):
        par.data.copy_(st_s[f"p{i}"])
    with torch.no_grad():
        p_sbrc = s_head(pg, sg).numpy()
    _record("brc_scalar_s", "residual_corrected_clm", s_head.parameter_count(), p_sbrc, f"beta={best_beta}")

    # 5. Unbounded residual on z
    ub_head = UnboundedResidualHead(in_features=z_train.shape[1])
    st_u, _ = _train_linear_control(ub_head.forward, list(ub_head.parameters()), zt, yt, pt, zv, yv, pv, seed=seed)
    for i, par in enumerate(ub_head.parameters()):
        par.data.copy_(st_u[f"p{i}"])
    with torch.no_grad():
        p_ub = ub_head(pg, zg).numpy()
    _record("unbounded_residual_z", "residual_corrected_clm", ub_head.parameter_count(), p_ub)

    # 6. Full linear retrain on frozen z + 7. cRT class-balanced retrain on frozen z
    for m_name, use_cb in [("full_linear_retrain_z", False), ("crt_class_balanced_retrain", True)]:
        lin = nn.Linear(z_train.shape[1], 5)
        w_tr = None
        if use_cb:
            counts = np.bincount(y_tr, minlength=5).astype(np.float64)
            w_np, _ = compute_cui_effective_weights(counts, beta=0.9999)
            w_tr = torch.tensor(w_np[y_tr], dtype=torch.float32)
        st_l, _ = _train_linear_control(lambda _p, feat: F.softmax(lin(feat), dim=1), list(lin.parameters()), zt, yt, pt, zv, yv, pv, sample_weights_tr=w_tr, seed=seed)
        for i, par in enumerate(lin.parameters()):
            par.data.copy_(st_l[f"p{i}"])
        with torch.no_grad():
            p_l = F.softmax(lin(zg), dim=1).numpy()
        _record(m_name, "retrained_linear_head", sum(p.numel() for p in lin.parameters()), p_l)

    # 8. DFR-inspired source_train reweight split control (leaves source_val untouched)
    mask_rw_np, rw_weights = build_dfr_inspired_reweight_split(source_train_df, seed=seed)
    mask_rw = torch.as_tensor(np.array(mask_rw_np, copy=True), dtype=torch.bool)
    dfr_lin = nn.Linear(z_train.shape[1], 5)
    st_d, _ = _train_linear_control(
        lambda _p, feat: F.softmax(dfr_lin(feat), dim=1),
        list(dfr_lin.parameters()),
        zt[mask_rw], yt[mask_rw], pt[mask_rw],
        zv, yv, pv,
        sample_weights_tr=torch.tensor(np.array(rw_weights, copy=True), dtype=torch.float32),
        seed=seed,
    )
    for i, par in enumerate(dfr_lin.parameters()):
        par.data.copy_(st_d[f"p{i}"])
    with torch.no_grad():
        p_dfr = F.softmax(dfr_lin(zg), dim=1).numpy()
    _record("dfr_inspired_reweight_split", "retrained_linear_head", sum(p.numel() for p in dfr_lin.parameters()), p_dfr, "DFR_INSPIRED_COHORT_GRADE_PROXY")

    return pd.DataFrame(records)

# %% [markdown]
# ## Experiment Workflow & Archive/P0 Integration

# %%
VARIANT_NAMES: Dict[str, str] = {
    'V2': 'V2_PlusGlobalContext_H2',
    'V3': 'V3_PlusOrdinalHead_H3_Champion',
}
COHORTS: List[str] = list(COHORT_ORDER)


def verify_p0_shard_dir(directory: Path) -> Dict[str, Any]:
    """Notebook 00-compatible COMPLETE.json digest verification for one LODO or pooled shard."""
    d = Path(directory)
    marker = d / 'COMPLETE.json'
    if not marker.is_file():
        raise ValueError(f'Incomplete P0 shard (missing COMPLETE.json): {d}')
    meta = json.loads(marker.read_text(encoding='utf-8'))
    files_map = meta.get('files', {})
    if not isinstance(files_map, dict) or not files_map:
        raise ValueError(f'COMPLETE.json missing file digests in {d}')
    for rel_name, expected_digest in files_map.items():
        fp = d / rel_name
        if not fp.is_file():
            raise FileNotFoundError(f'Missing recorded file {rel_name} in {d}')
        if sha256_file(fp) != expected_digest:
            raise ValueError(f'Artifact SHA-256 mismatch: {fp}')
    return meta


def load_p0_shard(
    p0_run: Path,
    variant: str,
    fold: int,
    split: str,
    features: bool = False,
) -> Tuple[pd.DataFrame, Optional[np.ndarray], Dict[str, Any]]:
    """Load one verified Notebook 00 LODO P0 shard (predictions.csv + mmap z.npy + COMPLETE.json)."""
    cohort = COHORT_ORDER[int(fold)]
    d = Path(p0_run) / 'lodo' / f'{variant}_fold_{fold}_{cohort}' / split
    meta = verify_p0_shard_dir(d)
    df = pd.read_csv(d / 'predictions.csv', dtype={'image_key': str, 'image_id': str, 'patient_key': str})
    if df['image_key'].duplicated().any() or (meta.get('image_keys') is not None and df['image_key'].tolist() != meta['image_keys']):
        raise ValueError(f'Image identity/order mismatch in {d}')
    if 'variant' in df.columns and set(df['variant'].astype(str)) != {variant}:
        raise ValueError(f'Wrong variant in {d}')
    if 'fold_id' in df.columns and set(pd.to_numeric(df['fold_id'], errors='raise').astype(int)) != {int(fold)}:
        raise ValueError(f'Wrong fold_id in {d}')
    if 'split_role' in df.columns and set(df['split_role'].astype(str)) != {split}:
        raise ValueError(f'Wrong split_role in {d}')
    p = df[list(PROB_COLS)].to_numpy(dtype=np.float64)
    if not np.isfinite(p).all() or (p < 0.0).any() or not np.allclose(p.sum(axis=1), 1.0, atol=1e-6, rtol=0.0):
        raise ValueError(f'Invalid probabilities in {d}')
    z_arr: Optional[np.ndarray] = None
    if features:
        z_arr = np.load(d / 'z.npy', mmap_mode='r', allow_pickle=False)
        if z_arr.ndim != 2 or z_arr.shape != (len(df), 512):
            raise ValueError(f'Feature shape mismatch in {d}: {z_arr.shape}')
        for start in range(0, len(df), 4096):
            if not np.isfinite(np.asarray(z_arr[start : start + 4096])).all():
                raise ValueError(f'Non-finite features in {d}')
    return df, z_arr, meta


def load_pooled_shard(p0_run: Path, head: str, split: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load one verified Notebook 00 pooled P0 shard."""
    d = Path(p0_run) / 'pooled' / head / split
    meta = verify_p0_shard_dir(d)
    df = pd.read_csv(d / 'predictions.csv', dtype={'image_key': str, 'image_id': str, 'patient_key': str})
    if df['image_key'].duplicated().any() or (meta.get('image_keys') is not None and df['image_key'].tolist() != meta['image_keys']):
        raise ValueError(f'Pooled image identity/order mismatch in {d}')
    if 'protocol_id' in df.columns and set(df['protocol_id'].astype(str)) != {'pooled_head_benchmark'}:
        raise ValueError(f'Wrong pooled protocol_id in {d}')
    if 'variant' in df.columns and set(df['variant'].astype(str)) != {head}:
        raise ValueError(f'Wrong pooled variant in {d}')
    if 'split_role' in df.columns and set(df['split_role'].astype(str)) != {split}:
        raise ValueError(f'Wrong pooled split_role in {d}')
    return df, meta


def _verify_journal_split_artifacts(
    split_dir: Path,
    split_name: str,
    *,
    expected_ckpt_sha: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify predictions table + aligned, finite z.npy + z_manifest.json for one Journal split."""
    sdir = Path(split_dir)
    if not sdir.is_dir():
        raise FileNotFoundError(f'Missing {split_name} split directory: {sdir}')
    df = load_predictions_table(sdir)
    if df.empty:
        raise ValueError(f'Empty predictions table in {sdir}')
    if 'image_key' not in df.columns or df['image_key'].isna().any() or df['image_key'].duplicated().any():
        raise ValueError(f'Invalid or duplicated image_key in {sdir}')
    if not set(PROB_COLS).issubset(df.columns):
        raise ValueError(f'Missing probability columns in {sdir}')
    probs = df[list(PROB_COLS)].to_numpy(dtype=np.float64)
    if not np.isfinite(probs).all() or (probs < 0.0).any() or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5, rtol=0.0):
        raise ValueError(f'Corrupted probability simplex in {sdir}')
    if expected_ckpt_sha and 'checkpoint_sha256' in df.columns:
        ck_vals = set(df['checkpoint_sha256'].astype(str))
        if ck_vals != {expected_ckpt_sha}:
            raise ValueError(f'Checkpoint digest mismatch in {sdir}/predictions: {sorted(ck_vals)} != {expected_ckpt_sha}')

    z_path = sdir / 'z.npy'
    z_man_path = sdir / 'z_manifest.json'
    if not z_path.is_file():
        raise FileNotFoundError(f'Missing {split_name}/z.npy in {sdir}')
    if not z_man_path.is_file():
        raise FileNotFoundError(f'Missing {split_name}/z_manifest.json in {sdir}')

    z_arr = np.load(z_path, mmap_mode='r', allow_pickle=False)
    if z_arr.ndim != 2 or int(z_arr.shape[0]) != len(df):
        raise ValueError(f'Feature row mismatch in {sdir}: z.shape={z_arr.shape} vs n_rows={len(df)}')
    for start in range(0, len(df), 4096):
        if not np.isfinite(np.asarray(z_arr[start : start + 4096])).all():
            raise ValueError(f'Non-finite latent features in {sdir}/z.npy')

    z_meta = json.loads(z_man_path.read_text(encoding='utf-8'))
    if z_meta.get('shape') != list(z_arr.shape):
        raise ValueError(f'z_manifest shape mismatch in {sdir}: {z_meta.get("shape")} vs {list(z_arr.shape)}')
    if z_meta.get('sha256') != sha256_file(z_path):
        raise ValueError(f'z.npy SHA-256 mismatch against z_manifest.json in {sdir}')
    img_keys_sha = object_hash(df['image_key'].astype(str).tolist())
    if z_meta.get('image_keys_sha256') != img_keys_sha:
        raise ValueError(f'image_keys_sha256 mismatch between predictions and z_manifest.json in {sdir}')
    return {'n_samples': int(len(df)), 'z_shape': list(z_arr.shape), 'image_keys_sha256': img_keys_sha}


def audit_journal_units_detailed(
    journal_roots: Sequence[Path],
    *,
    exclude_test_only: bool = True,
) -> Dict[str, Any]:
    """Scan persistent Journal output dirs and strictly verify completion markers, digests, and feature/row alignment."""
    verified: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    seen_dirs: set = set()
    for root in journal_roots:
        rpath = Path(root)
        if not rpath.is_dir():
            continue
        for marker in sorted(rpath.rglob('COMPLETE.json')):
            udir = marker.parent
            if udir.name in ('source_train', 'source_val', 'target', 'parts'):
                continue
            resolved_u = str(udir.resolve())
            if resolved_u in seen_dirs:
                continue
            seen_dirs.add(resolved_u)
            try:
                meta = json.loads(marker.read_text(encoding='utf-8'))
            except Exception as exc:
                rejected.append({'unit_dir': str(udir), 'reason': f'unreadable_root_COMPLETE_json: {exc}'})
                continue

            status = str(meta.get('status', ''))
            if exclude_test_only and (status == STATUS_TEST_ONLY or 'TEST_ONLY' in resolved_u or 'mlwa_journal_benchmarks' in resolved_u):
                continue
            if status != STATUS_COMPLETE:
                rejected.append({'unit_dir': str(udir), 'reason': f'unexpected_root_status:{status}'})
                continue

            try:
                root_files = meta.get('files')
                if not isinstance(root_files, dict) or not root_files:
                    raise ValueError('root COMPLETE.json missing recorded files SHA-256 map')
                for rel_name, exp_digest in root_files.items():
                    fp = udir / rel_name
                    if not fp.is_file():
                        raise FileNotFoundError(f'missing root artifact {rel_name}')
                    if sha256_file(fp) != exp_digest:
                        raise ValueError(f'root artifact SHA-256 mismatch for {rel_name}')

                ckpt_p = udir / 'checkpoint_params.json'
                best_ckpt_p = udir / 'checkpoint_best.pth'
                if not ckpt_p.is_file() or not best_ckpt_p.is_file():
                    raise FileNotFoundError('missing checkpoint_params.json or checkpoint_best.pth')
                cp_meta = json.loads(ckpt_p.read_text(encoding='utf-8'))
                cp_ckpt_sha = str(cp_meta.get('checkpoint_sha256') or '')
                if not cp_ckpt_sha or sha256_file(best_ckpt_p) != cp_ckpt_sha:
                    raise ValueError('checkpoint_best.pth SHA-256 mismatch against checkpoint_params.json')
                if meta.get('best_checkpoint_sha256') and str(meta['best_checkpoint_sha256']) != cp_ckpt_sha:
                    raise ValueError('best_checkpoint_sha256 mismatch between COMPLETE.json and checkpoint_params.json')

                tgt_c = udir / 'target' / 'COMPLETE.json'
                if not tgt_c.is_file():
                    raise FileNotFoundError('missing target/COMPLETE.json')
                tc_meta = json.loads(tgt_c.read_text(encoding='utf-8'))
                if str(tc_meta.get('status', '')) != status:
                    raise ValueError(f"target/COMPLETE.json status mismatch: {tc_meta.get('status')!r} != {status!r}")
                tc_files = tc_meta.get('files')
                if not isinstance(tc_files, dict) or not tc_files:
                    raise ValueError('target/COMPLETE.json missing recorded files SHA-256 map')
                for rel_name, exp_digest in tc_files.items():
                    fp = udir / 'target' / rel_name
                    if not fp.is_file():
                        raise FileNotFoundError(f'missing target artifact {rel_name}')
                    if sha256_file(fp) != exp_digest:
                        raise ValueError(f'target artifact SHA-256 mismatch for {rel_name}')
                if tc_meta.get('best_checkpoint_sha256') and str(tc_meta['best_checkpoint_sha256']) != cp_ckpt_sha:
                    raise ValueError('target/COMPLETE.json best_checkpoint_sha256 mismatch')

                split_audits = {
                    sp: _verify_journal_split_artifacts(udir / sp, sp, expected_ckpt_sha=cp_ckpt_sha)
                    for sp in ('source_train', 'source_val', 'target')
                }
                if tc_meta.get('image_keys_sha256') and tc_meta['image_keys_sha256'] != split_audits['target']['image_keys_sha256']:
                    raise ValueError('target/COMPLETE.json image_keys_sha256 mismatch against predictions')
                if tc_meta.get('n_samples') is not None and int(tc_meta['n_samples']) != split_audits['target']['n_samples']:
                    raise ValueError('target/COMPLETE.json n_samples mismatch against predictions')

                ident: Dict[str, Any] = dict(meta.get('identity', {}))
                for k in ('config_id', 'fold_id', 'cohort', 'seed_train'):
                    if k in cp_meta:
                        ident[k] = cp_meta[k]
                ident.update({k: v for k, v in tc_meta.get('identity', {}).items() if v is not None})
                cfg_id_str = str(ident.get('config_id') or udir.parents[1].name)
                ident.setdefault('config_id', cfg_id_str)
                if 'experiment' not in ident:
                    ident['experiment'] = cfg_id_str.split('_')[0]
                if 'head_type' not in ident:
                    ident['head_type'] = 'clm' if 'clm' in cfg_id_str.lower() else 'softmax'
                verified.append({
                    'unit_dir': str(udir),
                    'unit_id': cfg_id_str if udir.name.startswith('seed_') else udir.name,
                    'identity': ident,
                    'meta': meta,
                    'split_audits': split_audits,
                })
            except Exception as exc:
                rejected.append({'unit_dir': str(udir), 'reason': str(exc)})
                continue

    return {'verified': verified, 'rejected': rejected}


def discover_verified_journal_units(journal_roots: Sequence[Path], *, exclude_test_only: bool = True) -> List[Dict[str, Any]]:
    """Return strictly verified Journal training units (rejecting incomplete or corrupted artifacts)."""
    return audit_journal_units_detailed(journal_roots, exclude_test_only=exclude_test_only)['verified']

# %%
# Notebook 12: E3 Gated Bounded Residual Correction (Strict H3 Gate Evaluation & Controls)

def run_e3_smoke(output_dir: Path) -> Dict[str, Any]:
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(99)
    def _mk(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        z = rng.normal(size=(n, 16)).astype(np.float32)
        s = z[:, 0]
        raw = rng.normal(size=(n, 5))
        e = np.exp(raw - raw.max(axis=1, keepdims=True))
        p = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
        y = rng.integers(0, 5, size=n)
        y[:5] = np.arange(5)
        return z, s, p, pd.DataFrame({'y_true': y, 'patient_key': [f'pat_{i // 2}' for i in range(n)], 'cohort': ['aptos' if i % 2 == 0 else 'idrid' for i in range(n)]})
    z_tr, s_tr, p_tr, df_tr = _mk(90)
    z_va, s_va, p_va, df_va = _mk(50)
    z_tg, s_tg, p_tg, df_tg = _mk(50)
    ctrl_df = run_e3_with_controls(z_tr, s_tr, p_tr, df_tr, z_va, s_va, p_va, df_va['y_true'].to_numpy(), z_tg, s_tg, p_tg, df_tg['y_true'].to_numpy(), beta_grid=(0.1, 0.5), seed=42)
    ctrl_df.to_csv(out / 'e3_smoke_controls.csv', index=False)
    closed_gate = evaluate_h3_gate(pd.DataFrame([
        {'fold_id': 0, 'representation': 'z_v3', 'recall_g3': 0.51, 'macro_recall': 0.50},
        {'fold_id': 0, 'representation': 's_v3', 'recall_g3': 0.54, 'macro_recall': 0.52},
    ]), evidence_type='retrospective_legacy')
    status = {'status': STATUS_TEST_ONLY, 'closed_gate_check': closed_gate, 'n_controls': len(ctrl_df)}
    atomic_write_json(out / 'status.json', status)
    return status


def _is_test_only_artifact_path(csv_path: Path) -> bool:
    if 'TEST_ONLY' in str(csv_path):
        return True
    es = csv_path.parent / 'execution_status.json'
    if es.is_file():
        if json.loads(es.read_text(encoding='utf-8')).get('status') == STATUS_TEST_ONLY:
            return True
    st = csv_path.parent / 'status.json'
    if st.is_file():
        if json.loads(st.read_text(encoding='utf-8')).get('status') in (STATUS_TEST_ONLY, 'COMPLETE_SMOKE_TEST_ONLY'):
            return True
    return False


def execute_notebook_12(runtime_cfg: Dict[str, Any]) -> Dict[str, Any]:
    mode = runtime_cfg['mode']
    out = Path(runtime_cfg['mode_output_dir']).resolve()
    _assert_drive_mounted_for_path(out)
    out.mkdir(parents=True, exist_ok=True)
    j_root = Path(runtime_cfg['journal_root'])
    probe_csv = Path(PROBE_CSV_OVERRIDE) if PROBE_CSV_OVERRIDE else (j_root / 'e0_e1_refreshed' / 'e1_probe_metrics.csv')
    e2_dir = Path(E2_RUNS_DIR_OVERRIDE) if E2_RUNS_DIR_OVERRIDE else (j_root / 'e2_factorial')
    resolved_assets = {'probe_csv': str(probe_csv), 'e2_dir': str(e2_dir)}

    try:
        if mode == 'list_jobs':
            rows = [{'experiment': 'E3_BRC', 'gate': 'H3', 'status': STATUS_SKIPPED_GATE_NOT_MET, 'evidence_type': EVIDENCE_TYPE}]
            pd.DataFrame(rows).to_csv(out / 'e3_job_matrix.csv', index=False)
            payload = {'status': 'LIST_JOBS_OK', 'gate': 'H3', 'gate_status': STATUS_SKIPPED_GATE_NOT_MET}
            atomic_write_json(out / 'e3_list_jobs_summary.json', payload)
        elif mode == 'resource_benchmark':
            payload = {
                'status': 'RESOURCE_BENCHMARK_CPU_ONLY',
                'allow_draft_plan_benchmark': True,
                'gate_status': STATUS_SKIPPED_GATE_NOT_MET,
                'vcpu_count': int(os.cpu_count() or 1),
                'ram_snapshot': _get_process_ram_mb(),
            }
            atomic_write_json(out / 'e3_resource_benchmark.json', payload)
        elif mode == 'smoke':
            payload = run_e3_smoke(out)
        else:
            if not probe_csv.is_file():
                payload = {'gate_open': False, 'status': STATUS_SKIPPED_GATE_NOT_MET, 'reason': f'E1 probe CSV not found at {probe_csv}'}
                atomic_write_json(out / 'h3_gate_status.json', payload)
                write_nb_provenance_bundle(out, runtime_cfg, resolved_assets, payload, STATUS_SKIPPED_GATE_NOT_MET)
                return payload
            if _is_test_only_artifact_path(probe_csv):
                raise ValueError(f'Refusing to compute H3 gate from TEST_ONLY smoke artifact: {probe_csv}')

            probe_df = pd.read_csv(probe_csv)
            gate = evaluate_h3_gate(probe_df, evidence_type=EVIDENCE_TYPE)
            atomic_write_json(out / 'h3_gate_status.json', gate)
            if mode == 'preflight' or not gate.get('gate_open'):
                payload = gate
            else:
                plan_p = Path(runtime_cfg['plan_path'])
                lock_p = Path(runtime_cfg['plan_lock_path']) if runtime_cfg.get('plan_lock_path') else None
                verify_frozen_plan(plan_p, lock_p, allow_test_only=False)
                clm_units = [
                    u for u in discover_verified_journal_units([e2_dir], exclude_test_only=True)
                    if u['identity'].get('head_type') == 'clm' and (Path(u['unit_dir']) / 'target' / 'z.npy').is_file()
                ]
                if not clm_units:
                    payload = {'status': STATUS_PENDING_ASSETS, 'gate': gate, 'reason': f'H3 gate open but no verified multi-seed CLM units with z.npy in {e2_dir}'}
                    write_nb_provenance_bundle(out, runtime_cfg, resolved_assets, payload, STATUS_PENDING_ASSETS)
                    return payload
                all_rows = []
                for uinfo in clm_units:
                    udir = Path(uinfo['unit_dir'])
                    ident = uinfo['identity']
                    tr_df = load_predictions_table(udir / 'source_train')
                    va_df = load_predictions_table(udir / 'source_val')
                    tg_df = load_predictions_table(udir / 'target')
                    z_tr = np.asarray(np.load(udir / 'source_train' / 'z.npy', mmap_mode='r', allow_pickle=False))
                    z_va = np.asarray(np.load(udir / 'source_val' / 'z.npy', mmap_mode='r', allow_pickle=False))
                    z_tg = np.asarray(np.load(udir / 'target' / 'z.npy', mmap_mode='r', allow_pickle=False))
                    cdf = run_e3_with_controls(
                        z_train=z_tr, s_train=tr_df['s'].to_numpy(dtype=np.float32), p_train=tr_df[list(PROB_COLS)].to_numpy(dtype=np.float32), source_train_df=tr_df,
                        z_val=z_va, s_val=va_df['s'].to_numpy(dtype=np.float32), p_val=va_df[list(PROB_COLS)].to_numpy(dtype=np.float32), y_val=va_df['y_true'].to_numpy(dtype=int),
                        z_target=z_tg, s_target=tg_df['s'].to_numpy(dtype=np.float32), p_target=tg_df[list(PROB_COLS)].to_numpy(dtype=np.float32), y_target=tg_df['y_true'].to_numpy(dtype=int),
                        seed=int(ident.get('seed_train', 0)) + 42,
                    )
                    cdf['unit_id'] = uinfo['unit_id']
                    cdf['fold_id'] = int(ident['fold_id'])
                    cdf['cohort'] = str(ident['cohort'])
                    cdf['seed_train'] = int(ident['seed_train'])
                    all_rows.append(cdf)
                out_df = pd.concat(all_rows, ignore_index=True)
                out_df.to_csv(out / 'e3_brc_controls_metrics.csv', index=False)
                payload = {'status': STATUS_COMPLETE, 'gate': gate, 'n_units': len(clm_units), 'n_rows': len(out_df)}

        write_nb_provenance_bundle(out, runtime_cfg, resolved_assets, payload, str(payload['status']))
        return payload
    except BaseException as exc:
        write_nb_provenance_bundle(out, runtime_cfg, resolved_assets, None, STATUS_FAILED, error_repr=repr(exc))
        raise

# %% [markdown]
# ## Execute Notebook & Display Persistent Outputs

# %%
_EXECUTION_RESULT = execute_notebook_12(RUNTIME_CONFIG)
print('\n=== NOTEBOOK 12 EXECUTION COMPLETE ===')
print('Persistent output directory:', RUNTIME_CONFIG['mode_output_dir'])
print(json.dumps({'status': _EXECUTION_RESULT.get('status'), 'output_dir': RUNTIME_CONFIG['mode_output_dir']}, indent=2, default=str))
display(_EXECUTION_RESULT)

