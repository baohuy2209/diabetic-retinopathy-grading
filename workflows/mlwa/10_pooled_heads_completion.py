# %% [markdown]
# # 10 · Historical Pooled Five-Head Audit & Inference (Standalone Colab)
# 
# - **Protocol**: `historical_pooled_heads_v1` (`Softmax_CE`, `Softmax_QWK`, `CORAL`, `CORN`, `CLM_QWK`) strictly preserving `main_head_ablation_stem_proj_v1` and `green_bilateral_bilinear512`.
# - **Contract**: Requires explicit `POOLED_HEAD_MAP` and `POOLED_MANIFESTS`; never guesses checkpoint-to-head mappings from filenames and never retrains pooled models (`PENDING_ASSETS` when unset).
# - **Persistent Outputs**: `outputs/mlwa_journal/pooled_heads/` (`production`).

# %%
NOTEBOOK_CODE_SHA256 = '53be3320496809d1628e287b0998ebf342e8fb6b816966dba9bcd88630d0faa1'

# %% [markdown]
# ## Master Imports & Environment Bootstrap (Single Import Cell)

# %%
# ==============================================================================
# MASTER IMPORTS (SINGLE IMPORT CELL FOR ENTIRE NOTEBOOK)
# Execution order: stdlib -> runtime detect -> dep check/install -> 3p -> Colab
# ==============================================================================

# 1. Python standard library imports
import copy
import ctypes
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import gc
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
        "tqdm": "tqdm",
        "cv2": "opencv-python-headless",
        "torch": "torch",
        "torchvision": "torchvision"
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
from torchvision import models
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

# Pooled Head Ablation Explicit Audit Contracts (initially None per Notebook 00)
POOLED_HEAD_CHECKPOINT_ZIP: Optional[str] = None
POOLED_HEAD_MAP: Optional[Dict[str, Dict[str, Any]]] = None
POOLED_MANIFESTS: Optional[Dict[str, Dict[str, Any]]] = None

BENCHMARK_HEADS: Optional[List[str]] = None  # defaults to all POOLED_HEADS
BENCHMARK_SPLIT: str = 'source_val'
BENCHMARK_BATCH_SIZE: int = 32
BENCHMARK_MAX_IMAGES: int = 64
ALLOW_CPU_BENCHMARK_DIAGNOSTIC: bool = os.environ.get('DR_ALLOW_CPU_BENCHMARK_DIAGNOSTIC', '0').lower() in ('1', 'true', 'yes')

STAGE_DRIVE_DIR_TO_SSD: bool = False
SHOW_PROGRESS: bool = True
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


RUNTIME_CONFIG: Dict[str, Any] = resolve_notebook_runtime_paths('pooled_heads', mode=MODE, run_tag=RUN_TAG)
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
# ### Embedded `data.preprocessing`

# %%
"""Fundus image preprocessing: circular ROI cropping and green channel enhancement."""


def crop_fundus_roi(
    img: np.ndarray,
    tolerance: int = 7,
) -> np.ndarray:
    """Automatically removes non-diagnostic black borders surrounding the retinal aperture.

    Args:
        img: Input image array in BGR or RGB format (H, W, 3) or grayscale (H, W).
        tolerance: Pixel intensity threshold below which pixels are treated as black background.

    Returns:
        Cropped image array bounded tightly around the retinal area.
    """
    if img is None or img.size == 0:
        return img

    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    mask = gray > tolerance
    if not np.any(mask):
        return img

    row_mask = np.any(mask, axis=1)
    col_mask = np.any(mask, axis=0)
    ymin, ymax = np.where(row_mask)[0][[0, -1]]
    xmin, xmax = np.where(col_mask)[0][[0, -1]]

    cropped = img[ymin : ymax + 1, xmin : xmax + 1]
    return cropped if cropped.size > 0 else img


def extract_green_channel(
    img: np.ndarray,
    as_three_channel: bool = False,
) -> np.ndarray:
    """Extracts the green channel (index 1 in RGB) offering highest vascular/lesion contrast.

    Args:
        img: Image array of shape (H, W, 3).
        as_three_channel: If True, replicates green channel across all 3 channels.

    Returns:
        Green channel array (H, W) or (H, W, 3).
    """
    if img is None or img.ndim != 3:
        return img

    green = img[:, :, 1]
    if as_three_channel:
        return np.stack([green, green, green], axis=-1)
    return green


def apply_green_channel_ablation(
    img_rgb: np.ndarray,
    ablation_mode: str = "ben_graham_green",
) -> np.ndarray:
    """Applies fundus image preprocessing ablations centered on the green channel.

    Modes:
        - 'ben_graham_green': Gaussian background subtraction on bilateral-denoised green channel.
        - 'clahe_green': Contrast Limited Adaptive Histogram Equalization.
        - 'raw_green' (or fallback): Replicates raw green channel across 3 channels.

    Args:
        img_rgb: Input RGB image array of shape (H, W, 3).
        ablation_mode: 'ben_graham_green', 'clahe_green', or 'raw_green'.

    Returns:
        Processed 3-channel RGB image array of shape (H, W, 3).
    """
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    denoised = cv2.bilateralFilter(bgr, d=9, sigmaColor=75, sigmaSpace=75)
    b, g, r = cv2.split(denoised)

    if ablation_mode == "ben_graham_green":
        blurred = cv2.GaussianBlur(g, (0, 0), 30)
        adjusted = cv2.addWeighted(g, 4, blurred, -4, 128)
        processed = cv2.merge([adjusted, adjusted, adjusted])
    elif ablation_mode == "clahe_green":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_g = clahe.apply(g)
        processed = cv2.merge([enhanced_g, enhanced_g, enhanced_g])
    else:
        processed = cv2.merge([g, g, g])

    return cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)


def apply_ben_graham_enhancement(img_rgb: np.ndarray, sigma: int = 30) -> np.ndarray:
    """Applies classic Ben Graham Gaussian subtraction on RGB or green channel."""
    return apply_green_channel_ablation(img_rgb, ablation_mode="ben_graham_green")


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Applies Contrast Limited Adaptive Histogram Equalization."""
    if img.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe.apply(img)
    return apply_green_channel_ablation(img, ablation_mode="clahe_green")

# %% [markdown]
# ### Embedded `models.fusion`

# %%
"""Multi-scale dual-branch feature fusion module.

Combines high-level global context representations (e.g., from ResNet-50)
with fine-grained local lesion features (e.g., from EfficientNet-B0 MIL)
using a robust projection MLP with LayerNorm to prevent batch-size-1 instability.
"""


class DualBranchFusion(nn.Module):
    """Fuses global context and local lesion bag representations into a shared latent space.

    Architecture:
        [f_global, f_local] -> Linear(in_dim, fusion_dim) -> LayerNorm -> Mish
        -> Dropout(p) -> Linear(fusion_dim, fusion_dim) -> LayerNorm

    LayerNorm is used instead of BatchNorm to ensure numerical stability even
    when the batch size is 1 (e.g. at the end of a dataset or during inference).
    """

    def __init__(
        self,
        global_dim: int = 4096,
        local_dim: int = 2560,
        fusion_dim: int = 512,
        use_local_branch: bool = True,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()
        self.global_dim = global_dim
        self.local_dim = local_dim
        self.fusion_dim = fusion_dim
        self.use_local_branch = use_local_branch

        combined_dim = global_dim + local_dim if use_local_branch else global_dim

        self.projection = nn.Sequential(
            nn.Linear(combined_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.Mish(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(fusion_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )

    def forward(
        self,
        f_global: torch.Tensor,
        f_local: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Projects and fuses features from global and local branches.

        Args:
            f_global: Tensor of shape (B, global_dim).
            f_local: Optional tensor of shape (B, local_dim). Required if
                use_local_branch is True.

        Returns:
            Latent representation tensor of shape (B, fusion_dim).
        """
        if self.use_local_branch and f_local is not None:
            f_fused = torch.cat([f_global, f_local], dim=1)
        else:
            f_fused = f_global

        return self.projection(f_fused)

# %% [markdown]
# ### Embedded `models.attention.cbam`

# %%
"""Convolutional Block Attention Module (CBAM) for feature refinement."""


class ChannelAttention(nn.Module):
    """Channel Attention Module for CBAM (Woo et al., 2018).

    Exploits inter-channel relationships of features by combining spatial Average
    Pooling and Max Pooling descriptors through a shared bottleneck MLP.
    """

    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        hidden_dim = max(8, in_channels // reduction_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, in_channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)  # [B, in_channels, 1, 1]


class SpatialAttention(nn.Module):
    """Spatial Attention Module for CBAM (Woo et al., 2018).

    Captures spatial relationships by pooling across channels (avg & max),
    followed by a large receptive field 7x7 convolution.
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(combined)
        return self.sigmoid(out)  # [B, 1, H, W]


class CBAM(nn.Module):
    """Sequential Channel and Spatial Attention (CBAM)."""

    def __init__(self, in_channels: int, reduction_ratio: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_att = ChannelAttention(in_channels, reduction_ratio=reduction_ratio)
        self.spatial_att = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_att(x)
        x = x * self.spatial_att(x)
        return x

# %% [markdown]
# ### Embedded `models.attention.non_local`

# %%
"""Non-Local Neural Networks block for long-range spatial relational reasoning."""


class NonLocalBlock2D(nn.Module):
    """Embedded Gaussian Non-local block (Wang et al., 2018).

    Computes self-attention between all spatial positions in the feature map,
    enabling comparison of lesion signals across distant quadrants.
    The output projection is initialized to zeros so the block begins as an
    identity mapping (residual connection), preventing initial fine-tuning instability.
    """

    def __init__(self, in_channels: int, reduction: int = 2):
        super().__init__()
        self.in_channels = in_channels
        self.inter_channels = max(1, in_channels // reduction)

        self.theta = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1)
        self.phi = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1)
        self.g = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1)
        self.out_conv = nn.Conv2d(self.inter_channels, in_channels, kernel_size=1)

        # Zero-initialize the output projection
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        theta = self.theta(x).view(B, self.inter_channels, -1).permute(0, 2, 1)  # [B, HW, C']
        phi = self.phi(x).view(B, self.inter_channels, -1)                     # [B, C', HW]
        g = self.g(x).view(B, self.inter_channels, -1).permute(0, 2, 1)          # [B, HW, C']

        attn = torch.softmax(torch.bmm(theta, phi) / (self.inter_channels ** 0.5), dim=-1)  # [B, HW, HW]
        y = torch.bmm(attn, g)                                                  # [B, HW, C']
        y = y.permute(0, 2, 1).contiguous().view(B, self.inter_channels, H, W)
        y = self.out_conv(y)
        return x + y  # Residual connection

# %% [markdown]
# ### Embedded `models.attention.quadrant_tokens`

# %%
"""Quadrant Token Aggregator for clinical retinal quadrant relational reasoning."""


class QuadrantTokenAggregator(nn.Module):
    """Explicit 4-quadrant relational aggregation matching the ICDR 4-2-1 convention.

    Splits the final feature map into 4 spatial quadrants (top-left, top-right,
    bottom-left, bottom-right). Each quadrant is pooled into a token with learned
    quadrant positional embeddings, and a Transformer encoder layer allows cross-quadrant
    relational comparison before aggregation.
    """

    def __init__(self, in_channels: int = 2048, num_heads: int = 4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=in_channels,
            nhead=num_heads,
            dim_feedforward=in_channels * 2,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # Learned positional embedding for 4 quadrants
        self.quadrant_pos_embed = nn.Parameter(torch.zeros(1, 4, in_channels))
        nn.init.trunc_normal_(self.quadrant_pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h_mid, w_mid = H // 2, W // 2
        quadrants = [
            x[:, :, :h_mid, :w_mid],   # Top-left
            x[:, :, :h_mid, w_mid:],   # Top-right
            x[:, :, h_mid:, :w_mid],   # Bottom-left
            x[:, :, h_mid:, w_mid:],   # Bottom-right
        ]
        tokens = torch.stack([self.pool(q).flatten(1) for q in quadrants], dim=1)  # [B, 4, C]
        tokens = tokens + self.quadrant_pos_embed
        tokens = self.encoder(tokens)
        quadrant_summary = tokens.mean(dim=1)  # [B, C]
        return quadrant_summary

# %% [markdown]
# ### Embedded `models.streams.global_context`

# %%
"""Global Context stream for macroscopic retinal fundus feature representation."""


class GlobalBranch(nn.Module):
    """Global Context Branch for whole-fundus feature extraction.

    Architecture:
      - Input: Whole-fundus image tensor [Batch, 3, 512, 512]
      - Backbone: Pre-trained ResNet-50 (conv1 -> layer4)
      - Attention: NonLocalBlock2D -> CBAM on layer4 feature maps (2048 channels)
      - Pooling: Global Average Pooling (2048-d) concatenated with Quadrant Token Aggregator (2048-d)
      - Output: Global feature vector F_Global of dimension 4096 (if use_quadrant_tokens) else 2048
    """

    def __init__(
        self,
        pretrained: bool = True,
        use_cbam: bool = True,
        use_nonlocal: bool = True,
        use_quadrant_tokens: bool = True,
    ):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        base_resnet = models.resnet50(weights=weights)

        # ResNet stem and stages
        self.conv1 = base_resnet.conv1
        self.bn1 = base_resnet.bn1
        self.relu = base_resnet.relu
        self.maxpool = base_resnet.maxpool
        self.layer1 = base_resnet.layer1
        self.layer2 = base_resnet.layer2
        self.layer3 = base_resnet.layer3
        self.layer4 = base_resnet.layer4

        self.use_nonlocal = use_nonlocal
        if use_nonlocal:
            self.non_local = NonLocalBlock2D(in_channels=2048)

        self.use_cbam = use_cbam
        if use_cbam:
            self.cbam = CBAM(in_channels=2048, reduction_ratio=16)

        self.use_quadrant_tokens = use_quadrant_tokens
        if use_quadrant_tokens:
            self.quadrant_agg = QuadrantTokenAggregator(in_channels=2048)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.out_dim = 2048 + (2048 if use_quadrant_tokens else 0)

        # Cache for Grad-CAM activations
        self.last_feature_map: Optional[torch.Tensor] = None

    def extract_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial feature map through layer4 with optional attention."""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        if self.use_nonlocal:
            x = self.non_local(x)
        if self.use_cbam:
            x = self.cbam(x)

        self.last_feature_map = x
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass generating F_Global vector [B, out_dim]."""
        feat_map = self.extract_feature_map(x)
        gap_feat = torch.flatten(self.gap(feat_map), 1)

        if self.use_quadrant_tokens:
            quad_feat = self.quadrant_agg(feat_map)
            out = torch.cat([gap_feat, quad_feat], dim=1)
        else:
            out = gap_feat

        return out


# Public canonical alias
GlobalContextStream = GlobalBranch

# %% [markdown]
# ### Embedded `models.streams.local_mil`

# %%
"""Local Multi-Instance Learning (MIL) stream with Dual Pooling."""


class GatedAttentionPool(nn.Module):
    """Gated Attention Mechanism for Multiple Instance Learning (Ilse et al., 2018).

    Learns instance-level attention weights:
        a_k = softmax(w^T (tanh(V h_k) * sigmoid(U h_k)))
    Enables lesion counting and spatial density aggregation.
    """

    def __init__(self, in_features: int = 1280, hidden_dim: int = 128):
        super().__init__()
        self.attention_v = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.Tanh())
        self.attention_u = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.Sigmoid())
        self.attention_weights = nn.Linear(hidden_dim, 1)
        self.last_attention_weights: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, patch_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Patch features [B, K, in_features]
            patch_mask: Optional boolean tensor [B, K] (True = valid foreground patch)
        Returns:
            weighted_out: Bag-level representation [B, in_features]
        """
        a_v = self.attention_v(x)
        a_u = self.attention_u(x)
        a = self.attention_weights(a_v * a_u)  # [B, K, 1]

        if patch_mask is not None:
            mask_3d = patch_mask.bool().unsqueeze(-1)  # [B, K, 1]
            a = a.masked_fill(~mask_3d, -1e4)

        a = torch.softmax(a, dim=1)  # [B, K, 1]
        self.last_attention_weights = a.detach()

        weighted_out = torch.sum(x * a, dim=1)  # [B, in_features]
        return weighted_out


class LocalMILBranch(nn.Module):
    """Local Multi-Instance Learning Branch with Dual Pooling.

    Processes K native-resolution foreground patches:
      - Patch Backbone: Pre-trained EfficientNet-B0
      - Pooling per patch: AdaptiveAvgPool2d -> [B, K, 1280]
      - Dual Aggregation:
          1. 1D Max-Pooling (extreme focal lesion detector) -> [B, 1280]
          2. Gated Attention Pooling (lesion density aggregator) -> [B, 1280]
      - Output: F_Local vector of dimension 2560 (1280 + 1280) if use_dual_pooling else 1280
    """

    def __init__(self, pretrained: bool = True, use_dual_pooling: bool = True):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        base_effnet = models.efficientnet_b0(weights=weights)

        self.features = base_effnet.features
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.patch_dim = 1280
        self.use_dual_pooling = use_dual_pooling

        if use_dual_pooling:
            self.gated_pool = GatedAttentionPool(in_features=self.patch_dim, hidden_dim=128)
            self.out_dim = self.patch_dim * 2  # 2560
        else:
            self.gated_pool = None
            self.out_dim = self.patch_dim      # 1280

    def forward(self, patches: torch.Tensor, patch_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            patches: Tensor of shape [B, K, 3, H_p, W_p]
            patch_mask: Optional boolean tensor [B, K]
        Returns:
            f_local: Aggregated local feature vector [B, out_dim]
        """
        B, K, C, H, W = patches.shape
        flat_patches = patches.view(B * K, C, H, W)
        patch_feats = self.features(flat_patches)
        patch_feats = self.gap(patch_feats)
        patch_feats = torch.flatten(patch_feats, 1)
        patch_feats = patch_feats.view(B, K, self.patch_dim)

        # 1. 1D Max-Pooling (focal lesions)
        if patch_mask is not None:
            bool_mask = patch_mask.bool()
            masked_feats = patch_feats.masked_fill(~bool_mask.unsqueeze(-1), -1e4)
            max_pooled, _ = torch.max(masked_feats, dim=1)
        else:
            max_pooled, _ = torch.max(patch_feats, dim=1)

        if self.use_dual_pooling and self.gated_pool is not None:
            # 2. Gated Attention Pooling (lesion density)
            att_pooled = self.gated_pool(patch_feats, patch_mask=patch_mask)
            f_local = torch.cat([max_pooled, att_pooled], dim=1)
        else:
            f_local = max_pooled

        return f_local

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
# ### Embedded `models.heads.clm`

# %%
"""Cumulative Link Model (CLM) ordinal head with complementary log-log link.

Mathematical Formulation:
    - Latent Severity Score: s(x) = W^T x
    - Strictly Monotonic Cutpoints: theta_1 < theta_2 < theta_3 < theta_4 parameterized
      via softplus increments: theta_k = theta_{k-1} + softplus(alpha_k) + 1e-4
    - Complementary Log-Log (clog-log) link: F(z) = 1 - exp(-exp(z))
    - Cumulative Probability: P(Y <= k) = 1 - exp(-exp(theta_k - s(x)))
    - Rank Probability: P(Y > k) = 1 - P(Y <= k)
    - Interval Probability: P(Y = k) = P(Y <= k) - P(Y <= k-1)
    - Loss: Negative Log-Likelihood (NLL) + lambda * Continuous_QWK_Loss
"""


class CumulativeLinkModelQWKHead(nn.Module):
    """Cumulative Link Model (CLM) head with softplus cutpoints and clog-log link.
    
    Guarantees strict numerical stability under bfloat16/float16 mixed precision by executing
    monotonic cutpoints, clog-log link calculations, and NLL losses in full FP32.
    """

    def __init__(
        self,
        in_features: int = 512,
        num_classes: int = 5,
        qwk_weight: float = 0.4,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.num_cutpoints = num_classes - 1
        self.target_qwk_weight = qwk_weight
        self.current_qwk_weight = qwk_weight

        self.score_fc = nn.Linear(in_features, 1, bias=False)
        nn.init.zeros_(self.score_fc.weight)

        self.first_cutpoint = nn.Parameter(torch.tensor(-1.5))
        self.cutpoint_increments = nn.Parameter(torch.ones(self.num_cutpoints - 1) * -0.5)

        self.qwk_loss = ContinuousQWKLoss(num_classes=num_classes)

    def set_qwk_weight(self, weight: float) -> None:
        """Dynamically updates the lambda weight for continuous QWK loss during warmup."""
        self.current_qwk_weight = float(weight)

    def _get_monotonic_cutpoints(self) -> torch.Tensor:
        """Constructs strictly monotonic cutpoints using softplus increments."""
        increments = F.softplus(self.cutpoint_increments) + 1e-4
        cutpoints = [self.first_cutpoint]
        for i in range(len(increments)):
            cutpoints.append(cutpoints[-1] + increments[i])
        return torch.stack(cutpoints)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass computing severity scores, cumulative probabilities, and predictions."""
        device_type = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(device_type, enabled=False):
            x_f32 = x.float()
            b = x_f32.size(0)
            severity_score = self.score_fc(x_f32).squeeze(1)  # (B,)
            cutpoints = self._get_monotonic_cutpoints()       # (4,)

            z = cutpoints.unsqueeze(0) - severity_score.unsqueeze(1)  # (B, 4)
            z_safe = torch.clamp(z, min=-15.0, max=15.0)

            # S(z) = exp(-exp(z)), P(Y <= k) = 1 - S(z)
            surv = torch.exp(-torch.exp(z_safe))
            cum_probs = 1.0 - surv
            rank_probs = surv

            probs = torch.zeros(b, self.num_classes, device=x.device, dtype=torch.float32)
            probs[:, 0] = cum_probs[:, 0]
            for k in range(1, self.num_cutpoints):
                probs[:, k] = F.relu(cum_probs[:, k] - cum_probs[:, k - 1])
            probs[:, -1] = F.relu(1.0 - cum_probs[:, -1])

            probs_sum = probs.sum(dim=1, keepdim=True)
            probs = torch.where(probs_sum > 0, probs / probs_sum, torch.full_like(probs, 1.0 / self.num_classes))

            class_indices = torch.arange(self.num_classes, device=x.device, dtype=torch.float32)
            expected_grade = torch.sum(probs * class_indices, dim=1)
            preds = torch.round(expected_grade).clamp(0, self.num_classes - 1).long()

        return {
            "severity_score": severity_score,
            "latent_score": severity_score,
            "cutpoints": cutpoints,
            "thetas": cutpoints,
            "cum_probs": cum_probs,
            "rank_probs": rank_probs,
            "probs": probs,
            "expected_grade": expected_grade,
            "preds": preds,
        }

    def loss_fn(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes hybrid loss: NLL + lambda * Continuous_QWK."""
        probs = outputs["probs"].float()
        b = targets.size(0)
        eps = 1e-12

        target_probs = probs[torch.arange(b, device=targets.device), targets]
        nll_loss = -torch.log(torch.clamp(target_probs, min=eps))

        if class_weights is not None:
            weights_per_sample = class_weights[targets].float()
            nll_loss = (nll_loss * weights_per_sample).mean()
        else:
            nll_loss = nll_loss.mean()

        qwk = self.qwk_loss(probs, targets)
        return nll_loss + self.current_qwk_weight * qwk

# %% [markdown]
# ### Embedded `losses.ordinal`

# %%
"""Ordinal classification and ranking loss functions.

Includes:
- CORAL loss: Multi-task binary cross-entropy across rank indicators.
- CORN loss: Conditional subset binary cross-entropy across forward transitions.
- Ordinal NLL loss: Negative log-likelihood over reconstructed categorical probabilities.
"""


def coral_loss(
    rank_logits: torch.Tensor,
    targets: torch.Tensor,
    num_thresholds: int = 4,
) -> torch.Tensor:
    """Computes binary cross-entropy loss for Consistent Rank Logits (CORAL).

    Args:
        rank_logits: Tensor of shape (B, num_thresholds).
        targets: Integer target tensor of shape (B,).
        num_thresholds: Number of binary cutpoints (num_classes - 1).

    Returns:
        Scalar binary cross-entropy loss.
    """
    batch_size = targets.size(0)
    device = targets.device

    binary_targets = torch.zeros(batch_size, num_thresholds, device=device)
    for k in range(num_thresholds):
        binary_targets[:, k] = (targets > k).float()

    return F.binary_cross_entropy_with_logits(rank_logits, binary_targets, reduction="mean")


def corn_loss(
    cond_logits: torch.Tensor,
    targets: torch.Tensor,
    num_thresholds: int = 4,
) -> torch.Tensor:
    """Computes conditional binary cross-entropy loss for CORN.

    Each sub-task k only considers samples where target >= k.

    Args:
        cond_logits: Tensor of shape (B, num_thresholds).
        targets: Integer target tensor of shape (B,).
        num_thresholds: Number of conditional tasks (num_classes - 1).

    Returns:
        Scalar conditional binary cross-entropy loss.
    """
    loss = torch.tensor(0.0, device=targets.device)
    valid_tasks = 0

    for k in range(num_thresholds):
        mask = targets >= k
        if mask.sum() > 0:
            subset_logits = cond_logits[mask, k]
            subset_targets = (targets[mask] > k).float()
            task_loss = F.binary_cross_entropy_with_logits(subset_logits, subset_targets)
            loss = loss + task_loss
            valid_tasks += 1

    return loss / max(1, valid_tasks)


def ordinal_nll_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Computes negative log-likelihood on ordinal categorical probabilities.

    Args:
        probs: Categorical probabilities (B, num_classes).
        targets: Integer labels (B,).
        class_weights: Optional per-class weight tensor (num_classes,).
        eps: Minimum probability value for clamping to prevent log(0).

    Returns:
        Scalar NLL loss.
    """
    batch_size = targets.size(0)
    target_probs = probs[torch.arange(batch_size, device=targets.device), targets]
    nll = -torch.log(torch.clamp(target_probs, min=eps))

    if class_weights is not None:
        weights = class_weights[targets]
        return (nll * weights).mean()
    return nll.mean()


class CORALLoss(nn.Module):
    """Module wrapper for CORAL ordinal binary cross-entropy loss."""

    def __init__(self, num_thresholds: int = 4) -> None:
        super().__init__()
        self.num_thresholds = num_thresholds

    def forward(self, rank_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return coral_loss(rank_logits, targets, num_thresholds=self.num_thresholds)


class CORNLoss(nn.Module):
    """Module wrapper for CORN conditional binary cross-entropy loss."""

    def __init__(self, num_thresholds: int = 4) -> None:
        super().__init__()
        self.num_thresholds = num_thresholds

    def forward(self, cond_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return corn_loss(cond_logits, targets, num_thresholds=self.num_thresholds)


class OrdinalNLLLoss(nn.Module):
    """Module wrapper for ordinal negative log-likelihood loss."""

    def __init__(self, class_weights: Optional[torch.Tensor] = None, eps: float = 1e-7) -> None:
        super().__init__()
        self.class_weights = class_weights
        self.eps = eps

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return ordinal_nll_loss(probs, targets, class_weights=self.class_weights, eps=self.eps)

# %% [markdown]
# ### Embedded `models.heads.coral`

# %%
"""Consistent Rank Logits (CORAL) head for ordinal regression.

Reference:
    Cao, Mirjalili, & Raschka (2020). Rank consistent ordinal regression for neural networks.
    Pattern Recognition Letters, 140, 325-331.
"""


class CORALHead(nn.Module):
    """Consistent Rank Logits (CORAL) output head.

    Features:
        - Shared weight vector W across all binary threshold tasks (parallel hyperplanes).
        - Independent learnable threshold biases b_1, b_2, ..., b_{K-1}.
        - Cumulative probability formulation: P(y > k) = sigmoid(W^T x + b_k).
        - Interval probabilities reconstructed via consecutive differences with ReLU.
    """

    def __init__(self, in_features: int = 512, num_classes: int = 5) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.num_thresholds = num_classes - 1

        self.linear = nn.Linear(in_features, 1, bias=False)
        self.biases = nn.Parameter(torch.zeros(self.num_thresholds))

        # Guide monotonic training by initializing descending thresholds
        with torch.no_grad():
            self.biases.copy_(torch.linspace(2.0, -2.0, self.num_thresholds))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Computes rank logits, cumulative threshold probabilities, and class predictions."""
        base_logit = self.linear(x)  # (B, 1)
        rank_logits = base_logit + self.biases  # (B, num_thresholds)
        rank_probs = torch.sigmoid(rank_logits)  # P(y > k) in [0, 1]

        # Discrete prediction: count exceeded 0.5 thresholds
        preds = torch.sum(rank_probs > 0.5, dim=1).long()

        # Reconstruct interval probabilities: P(y = k) = P(y > k-1) - P(y > k)
        b = x.size(0)
        probs = torch.zeros(b, self.num_classes, device=x.device)
        probs[:, 0] = 1.0 - rank_probs[:, 0]
        for k in range(1, self.num_thresholds):
            probs[:, k] = F.relu(rank_probs[:, k - 1] - rank_probs[:, k])
        probs[:, -1] = rank_probs[:, -1]
        probs = probs / (probs.sum(dim=1, keepdim=True) + 1e-7)

        return {
            "rank_logits": rank_logits,
            "rank_probs": rank_probs,
            "probs": probs,
            "preds": preds,
        }

    def loss_fn(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes multi-task binary cross-entropy loss across threshold indicators."""
        return coral_loss(outputs["rank_logits"], targets, num_thresholds=self.num_thresholds)

# %% [markdown]
# ### Embedded `models.heads.corn`

# %%
"""Conditional Ordinal Regression Neural Network (CORN) head.

Reference:
    Shi, Cao, & Raschka (2021). Deep neural networks for rank-consistent ordinal
    regression based on conditional probabilities. Pattern Recognition Letters, 152, 1-8.
"""


class CORNHead(nn.Module):
    """Conditional Ordinal Regression Neural Network (CORN) output head.

    Features:
        - Models forward conditional transition probabilities: P(y > k | y >= k) = sigmoid(g(x)_k).
        - Chain rule multiplication: P(y > k) = prod_{j=0}^k P(y > j | y >= j).
        - Non-increasing cumulative probabilities guaranteed by cumulative product.
    """

    def __init__(self, in_features: int = 512, num_classes: int = 5) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.num_thresholds = num_classes - 1

        self.fc = nn.Linear(in_features, self.num_thresholds)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Computes conditional logits, cumulative probabilities, and discrete predictions."""
        cond_logits = self.fc(x)  # (B, num_thresholds)
        cond_probs = torch.sigmoid(cond_logits)  # P(y > k | y >= k)
        cum_probs = torch.cumprod(cond_probs, dim=1)  # P(y > k)

        preds = torch.sum(cum_probs > 0.5, dim=1).long()

        b = x.size(0)
        probs = torch.zeros(b, self.num_classes, device=x.device)
        probs[:, 0] = 1.0 - cum_probs[:, 0]
        for k in range(1, self.num_thresholds):
            probs[:, k] = F.relu(cum_probs[:, k - 1] - cum_probs[:, k])
        probs[:, -1] = cum_probs[:, -1]
        probs = probs / (probs.sum(dim=1, keepdim=True) + 1e-7)

        return {
            "cond_logits": cond_logits,
            "cond_probs": cond_probs,
            "cum_probs": cum_probs,
            "probs": probs,
            "preds": preds,
        }

    def loss_fn(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes conditional binary cross-entropy loss."""
        return corn_loss(outputs["cond_logits"], targets, num_thresholds=self.num_thresholds)

# %% [markdown]
# ### Embedded `models.heads.softmax`

# %%
"""Softmax classification heads for diabetic retinopathy grading.

Includes:
- SoftmaxCEHead: Baseline unconstrained categorical head with standard Cross-Entropy.
- SoftmaxQWKHead: Multi-task categorical head with CE + continuous QWK loss and expected grade rounding.
"""


class SoftmaxCEHead(nn.Module):
    """Standard Categorical Classification Baseline Head.

    Architecture:
        Linear(in_features, num_classes) -> Softmax
    Loss:
        Categorical Cross-Entropy (treats grades as independent nominal classes).
    """

    def __init__(self, in_features: int = 512, num_classes: int = 5) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Computes categorical logits, probabilities, and class predictions.

        Args:
            x: Latent representation tensor of shape (B, in_features).

        Returns:
            Dict containing 'logits', 'probs', and 'preds'.
        """
        logits = self.fc(x)
        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        return {
            "logits": logits,
            "probs": probs,
            "preds": preds,
        }

    def loss_fn(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes categorical cross-entropy loss."""
        return F.cross_entropy(outputs["logits"], targets, weight=class_weights)


class SoftmaxQWKHead(nn.Module):
    """Categorical Head with Hybrid Cross-Entropy and Continuous QWK Loss.

    Inference computes the expected continuous severity:
        E[y] = sum_{k=0}^{C-1} k * P(y = k)
    and rounds to the nearest integer grade clamped to [0, C - 1].
    """

    def __init__(
        self,
        in_features: int = 512,
        num_classes: int = 5,
        qwk_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.qwk_weight = qwk_weight

        self.fc = nn.Linear(in_features, num_classes)
        self.qwk_loss = ContinuousQWKLoss(num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Computes probabilities and expected continuous severity values."""
        logits = self.fc(x)
        probs = F.softmax(logits, dim=1)

        class_indices = torch.arange(self.num_classes, device=x.device, dtype=torch.float32)
        continuous_pred = torch.sum(probs * class_indices, dim=1)
        preds = torch.round(continuous_pred).clamp(0, self.num_classes - 1).long()

        return {
            "logits": logits,
            "probs": probs,
            "preds": preds,
            "continuous_preds": continuous_pred,
        }

    def loss_fn(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes composite multitask loss: CE + lambda * Continuous_QWK."""
        ce_loss = F.cross_entropy(outputs["logits"], targets, weight=class_weights)
        qwk = self.qwk_loss(outputs["probs"], targets)
        return ce_loss + self.qwk_weight * qwk

# %% [markdown]
# ### Embedded `experiments.mlwa.models_adapters`

# %%
"""Decoupled model, head, link, and checkpoint adapters for MLWA journal experiments."""


LegacyCLMHead = CumulativeLinkModelQWKHead
LegacyCORALHead = CORALHead
LegacyCORNHead = CORNHead
LegacySoftmaxCEHead = SoftmaxCEHead
LegacySoftmaxQWKHead = SoftmaxQWKHead


class JournalSoftmaxHead(nn.Module):
    """Pure Softmax categorical output head (probabilities only; decoder externalized)."""

    def __init__(self, in_features: int = 512, num_classes: int = 5) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        device_type = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(device_type, enabled=False):
            logits = self.fc(x.float())
            probs = F.softmax(logits, dim=1)
        return {
            "logits": logits,
            "probs": probs,
            "preds": torch.argmax(probs, dim=1),
        }


def _safe_clm_cdf(u: torch.Tensor, link: str) -> torch.Tensor:
    """Evaluate strictly valid FP32 CDF F(u) = P(Y <= k | u = theta_k - s) with finite gradients."""
    if link == "logit":
        return torch.sigmoid(u)
    if link == "cloglog":
        # Stable 1 - exp(-exp(u)): -expm1(-exp(u)) avoids cancellation near u -> -inf,
        # while smooth clamping keeps exp(u) finite cleanly without NaN gradients.
        u_safe = torch.clamp(u, min=-30.0, max=4.0)
        return -torch.expm1(-torch.exp(u_safe))
    if link == "probit":
        return 0.5 * (1.0 + torch.erf(u / math.sqrt(2.0)))
    raise ValueError(f"Unsupported CLM link '{link}'. Expected 'cloglog', 'logit', or 'probit'.")


class JournalCLMHead(nn.Module):
    """Cumulative Link Model head with explicit link separation (cloglog | logit | probit) in FP32."""

    def __init__(self, in_features: int = 512, num_classes: int = 5, link: str = "cloglog") -> None:
        super().__init__()
        if link not in ("cloglog", "logit", "probit"):
            raise ValueError(f"Unsupported CLM link '{link}'.")
        self.in_features = in_features
        self.num_classes = num_classes
        self.num_cutpoints = num_classes - 1
        self.link = link

        self.score_fc = nn.Linear(in_features, 1, bias=False)
        nn.init.zeros_(self.score_fc.weight)

        self.first_cutpoint = nn.Parameter(torch.tensor(-1.5))
        self.cutpoint_increments = nn.Parameter(torch.ones(self.num_cutpoints - 1) * -0.5)

    def get_monotonic_cutpoints(self) -> torch.Tensor:
        increments = F.softplus(self.cutpoint_increments.float()) + 1e-4
        pts = [self.first_cutpoint.float()]
        for inc in increments:
            pts.append(pts[-1] + inc)
        return torch.stack(pts)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        device_type = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(device_type, enabled=False):
            x_f32 = x.float()
            s = self.score_fc(x_f32).squeeze(1)
            cutpoints = self.get_monotonic_cutpoints()
            u = cutpoints.unsqueeze(0) - s.unsqueeze(1)
            cum_probs = _safe_clm_cdf(u, self.link)
            cum_probs = torch.clamp(cum_probs, min=0.0, max=1.0)
            rank_probs = 1.0 - cum_probs

            # Compute exact non-negative interval differences without altering ordering
            cols = [cum_probs[:, 0:1]]
            for k in range(1, self.num_cutpoints):
                cols.append((cum_probs[:, k : k + 1] - cum_probs[:, k - 1 : k]).clamp(min=0.0))
            cols.append((1.0 - cum_probs[:, -1:]).clamp(min=0.0))
            probs = torch.cat(cols, dim=1)
            probs_sum = probs.sum(dim=1, keepdim=True)
            probs = torch.where(probs_sum > 0.0, probs / probs_sum, torch.full_like(probs, 1.0 / self.num_classes))

            expected_grade = (probs * torch.arange(self.num_classes, device=x.device, dtype=torch.float32)).sum(dim=1)
            preds_round = torch.round(expected_grade).clamp(0, self.num_classes - 1).long()

        return {
            "severity_score": s,
            "latent_score": s,
            "cutpoints": cutpoints,
            "thetas": cutpoints,
            "cum_probs": cum_probs,
            "rank_probs": rank_probs,
            "probs": probs,
            "expected_grade": expected_grade,
            "preds": preds_round,
        }


class JournalCORALHead(nn.Module):
    """CORAL head that explicitly reports threshold crossings instead of silently masking them."""

    def __init__(self, in_features: int = 512, num_classes: int = 5) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.num_thresholds = num_classes - 1
        self.linear = nn.Linear(in_features, 1, bias=False)
        self.biases = nn.Parameter(torch.linspace(2.0, -2.0, self.num_thresholds))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        device_type = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(device_type, enabled=False):
            rank_logits = self.linear(x.float()) + self.biases.float()
            raw_rank_probs = torch.sigmoid(rank_logits)
            preds = torch.sum(raw_rank_probs > 0.5, dim=1).long()

            # Compute raw consecutive differences BEFORE any repair
            cols = [1.0 - raw_rank_probs[:, 0:1]]
            for k in range(1, self.num_thresholds):
                cols.append(raw_rank_probs[:, k - 1 : k] - raw_rank_probs[:, k : k + 1])
            cols.append(raw_rank_probs[:, -1:])
            raw_interval_diffs = torch.cat(cols, dim=1)

            crossing_amount = (-torch.diff(raw_rank_probs, dim=1)).clamp(min=0.0)
            # Note: valid non-increasing sequence has P(y > k) <= P(y > k-1) => diff <= 0
            positive_jump = torch.diff(raw_rank_probs, dim=1) > 1e-6
            has_crossing = positive_jump.any(dim=1)
            probs = raw_interval_diffs.clamp(min=0.0)
            probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-12)

        return {
            "rank_logits": rank_logits,
            "rank_probs": raw_rank_probs,
            "raw_interval_diffs": raw_interval_diffs,
            "crossing_amount": crossing_amount,
            "has_threshold_crossing": has_crossing,
            "monotonicity_violation_rate": has_crossing.float().mean(),
            "probs": probs,
            "preds": preds,
        }


class JournalCORNHead(nn.Module):
    """CORN conditional ordinal head preserving strict rank consistency."""

    def __init__(self, in_features: int = 512, num_classes: int = 5) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.num_thresholds = num_classes - 1
        self.fc = nn.Linear(in_features, self.num_thresholds)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        device_type = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(device_type, enabled=False):
            cond_logits = self.fc(x.float())
            cond_probs = torch.sigmoid(cond_logits)
            cum_probs = torch.cumprod(cond_probs, dim=1)
            preds = torch.sum(cum_probs > 0.5, dim=1).long()

            cols = [1.0 - cum_probs[:, 0:1]]
            for k in range(1, self.num_thresholds):
                cols.append(cum_probs[:, k - 1 : k] - cum_probs[:, k : k + 1])
            cols.append(cum_probs[:, -1:])
            raw_interval_diffs = torch.cat(cols, dim=1)

            positive_jump = torch.diff(cum_probs, dim=1) > 1e-6
            has_crossing = positive_jump.any(dim=1)
            probs = raw_interval_diffs.clamp(min=0.0)
            probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-12)

        return {
            "cond_logits": cond_logits,
            "cond_probs": cond_probs,
            "cum_probs": cum_probs,
            "rank_probs": cum_probs,
            "raw_interval_diffs": raw_interval_diffs,
            "has_threshold_crossing": has_crossing,
            "monotonicity_violation_rate": has_crossing.float().mean(),
            "probs": probs,
            "preds": preds,
        }


class JournalDualBranchEncoder(nn.Module):
    """4096-D global + 2560-D local -> 6656-D -> 512-D encoder with whole-bag patch chunking."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.architecture_id = spec.architecture_id
        self.use_local_branch = spec.use_local_branch
        self.latent_dim = spec.fusion_dim
        self.eval_patch_chunk_size = spec.eval_patch_chunk_size

        self.global_branch = GlobalBranch(
            pretrained=spec.pretrained,
            use_cbam=spec.use_cbam,
            use_nonlocal=spec.use_nonlocal,
            use_quadrant_tokens=spec.use_quadrant_tokens,
        )
        if spec.use_local_branch:
            self.local_mil_branch = LocalMILBranch(pretrained=spec.pretrained, use_dual_pooling=True)
            local_dim = self.local_mil_branch.out_dim
        else:
            self.local_mil_branch = None
            local_dim = 0

        self.fusion = DualBranchFusion(
            global_dim=self.global_branch.out_dim,
            local_dim=local_dim,
            fusion_dim=spec.fusion_dim,
            use_local_branch=spec.use_local_branch,
            dropout_rate=spec.dropout,
        )

    def _encode_local_whole_bag(
        self,
        local_patches: torch.Tensor,
        patch_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Encode patches in chunks while keeping whole-bag max and gated-attention pooling intact."""
        mil = self.local_mil_branch
        assert mil is not None
        bsz, k_patches, c, h, w = local_patches.shape
        flat_patches = local_patches.view(bsz * k_patches, c, h, w)
        chunk = flat_patches.shape[0] if self.eval_patch_chunk_size is None else max(1, int(self.eval_patch_chunk_size))

        if not self.training and flat_patches.shape[0] > chunk:
            chunks = []
            for start in range(0, flat_patches.shape[0], chunk):
                feats = mil.features(flat_patches[start : start + chunk])
                chunks.append(torch.flatten(mil.gap(feats), 1))
            patch_feats = torch.cat(chunks, dim=0)
        else:
            patch_feats = torch.flatten(mil.gap(mil.features(flat_patches)), 1)

        patch_feats = patch_feats.view(bsz, k_patches, mil.patch_dim)
        if patch_mask is not None:
            masked_feats = patch_feats.masked_fill(~patch_mask.unsqueeze(-1), -1e4)
            max_pooled, _ = torch.max(masked_feats, dim=1)
        else:
            max_pooled, _ = torch.max(patch_feats, dim=1)

        if mil.use_dual_pooling:
            att_pooled = mil.gated_pool(patch_feats, patch_mask=patch_mask)
            return torch.cat([max_pooled, att_pooled], dim=1)
        return max_pooled

    def forward(
        self,
        global_img: torch.Tensor,
        local_patches: Optional[torch.Tensor] = None,
        patch_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        f_global = self.global_branch(global_img)
        if self.use_local_branch and self.local_mil_branch is not None:
            if local_patches is None:
                raise ValueError("local_patches is required when use_local_branch=True.")
            f_local = self._encode_local_whole_bag(local_patches, patch_mask=patch_mask)
            return self.fusion(f_global, f_local)
        return self.fusion(f_global, None)


class JournalGlobalResNet50Encoder(nn.Module):
    """Single-branch ResNet-50 + 512-D projection (for explicit fallback tier only)."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.architecture_id = spec.architecture_id
        self.latent_dim = spec.fusion_dim
        weights = models.ResNet50_Weights.DEFAULT if spec.pretrained else None
        base = models.resnet50(weights=weights)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Sequential(
            nn.Linear(2048, spec.fusion_dim),
            nn.LayerNorm(spec.fusion_dim),
            nn.Mish(),
            nn.Dropout(0.2),
        )

    def forward(
        self,
        global_img: torch.Tensor,
        local_patches: Optional[torch.Tensor] = None,
        patch_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.stem(global_img)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        return self.proj(self.gap(out).flatten(1))


class JournalGradingModel(nn.Module):
    """Complete decoupled journal model pairing an encoder adapter and output head."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self.architecture_id = spec.architecture_id
        self.preprocessing_id = spec.preprocessing_id
        self.forward_id = f"{spec.architecture_id}__{spec.head_type}_{spec.clm_link}"

        if spec.architecture_id == "dual_branch_mil_v1":
            self.encoder: nn.Module = JournalDualBranchEncoder(spec)
        elif spec.architecture_id == "global_resnet50_v1":
            self.encoder = JournalGlobalResNet50Encoder(spec)
        else:
            raise ValueError(f"Unsupported architecture_id '{spec.architecture_id}'.")

        if spec.head_type == "softmax":
            self.head: nn.Module = JournalSoftmaxHead(in_features=spec.fusion_dim, num_classes=5)
        elif spec.head_type == "clm":
            self.head = JournalCLMHead(in_features=spec.fusion_dim, num_classes=5, link=spec.clm_link)
        elif spec.head_type == "coral":
            self.head = JournalCORALHead(in_features=spec.fusion_dim, num_classes=5)
        elif spec.head_type == "corn":
            self.head = JournalCORNHead(in_features=spec.fusion_dim, num_classes=5)
        else:
            raise ValueError(f"Unsupported head_type '{spec.head_type}'.")

    def shared_encoder_digest(self) -> str:
        """SHA-256 of encoder state_dict tensors so shared initialization across cells is verifiable."""
        h = hashlib.sha256()
        for name, tensor in sorted(self.encoder.state_dict().items()):
            h.update(name.encode("utf-8"))
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def forward(
        self,
        global_img: torch.Tensor,
        local_patches: Optional[torch.Tensor] = None,
        patch_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        latent = self.encoder(global_img, local_patches=local_patches, patch_mask=patch_mask)
        out = self.head(latent)
        out["latent"] = latent
        return out


class PooledResNet50StemProjAdapter(nn.Module):
    """Strict adapter for historical pooled head ablation checkpoints using stem/layer1..4/proj keys."""

    architecture_id = "pooled_resnet50_stem_proj_v1"
    preprocessing_id = "ben_graham_green_512"

    def __init__(self, head_type: str) -> None:
        super().__init__()
        self.head_type = head_type
        base = models.resnet50(weights=None)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Sequential(
            nn.Linear(2048, 512),
            nn.LayerNorm(512),
            nn.Mish(),
            nn.Dropout(0.2),
        )
        mapping = {
            "Softmax_CE": lambda: LegacySoftmaxCEHead(512, 5),
            "Softmax_QWK": lambda: LegacySoftmaxQWKHead(512, 5, qwk_weight=0.4),
            "CORAL": lambda: LegacyCORALHead(512, 5),
            "CORN": lambda: LegacyCORNHead(512, 5),
            "CLM_QWK": lambda: LegacyCLMHead(512, 5, qwk_weight=0.4),
        }
        if head_type not in mapping:
            raise ValueError(f"Unknown pooled head_type '{head_type}'.")
        self.head = mapping[head_type]()

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        z = self.proj(self.gap(out).flatten(1))
        res = self.head(z)
        res["latent"] = z
        return res

# %% [markdown]
# ## Experiment Workflow & Archive/P0 Integration

# %%
VARIANT_NAMES: Dict[str, str] = {
    'V2': 'V2_PlusGlobalContext_H2',
    'V3': 'V3_PlusOrdinalHead_H3_Champion',
}
COHORTS: List[str] = list(COHORT_ORDER)


def stage_archive(
    source: Any,
    workspace: Any,
    *,
    stage_dir_to_ssd: bool = STAGE_DRIVE_DIR_TO_SSD,
    show_progress: bool = SHOW_PROGRESS,
) -> Path:
    """Notebook 00-compatible alias wrapping safe archive/directory staging."""
    if source is None:
        raise FileNotFoundError('Asset source path is None.')
    return stage_archive_safe(
        Path(source),
        Path(workspace),
        stage_dir_to_ssd=stage_dir_to_ssd,
        show_progress=show_progress,
    )

# %%
# Notebook 10: Historical Pooled Five-Head Audit & Inference (Strict Constructor + Preprocessing Contracts)

POOLED_HEADS: Tuple[str, ...] = ('Softmax_CE', 'Softmax_QWK', 'CORAL', 'CORN', 'CLM_QWK')


def _prepare_pooled_image_u8(image_path: str) -> torch.Tensor:
    """Historical pooled preprocessing contract: green_bilateral_bilinear512."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise ValueError(f'Cannot decode pooled image: {image_path}')
    raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    processed = apply_green_channel_ablation(raw, ablation_mode='ben_graham_green')
    resized = cv2.resize(processed, (512, 512), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(resized).permute(2, 0, 1).contiguous()


def _normalize_pooled_batch(batch_u8: torch.Tensor, device: str) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return batch_u8.to(device=device, dtype=torch.float32).div_(255.0).sub_(mean).div_(std)


def audit_pooled_assets(
    pooled_checkpoints_root: Optional[Path],
    pooled_head_map: Optional[Dict[str, Dict[str, Any]]],
    pooled_manifests: Optional[Dict[str, Dict[str, Any]]],
    output_dir: Path,
) -> Dict[str, Any]:
    """Audit historical pooled checkpoints and explicit map/manifest contracts without guessing mappings."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    candidates: List[Dict[str, Any]] = []
    if pooled_checkpoints_root is not None and Path(pooled_checkpoints_root).is_dir():
        for p in sorted(Path(pooled_checkpoints_root).rglob('*.pth')):
            candidates.append({'path': str(p), 'bytes': int(p.stat().st_size), 'sha256': sha256_file(p)})

    map_ok = bool(pooled_head_map) and set(pooled_head_map.keys()) == set(POOLED_HEADS)
    man_ok = bool(pooled_manifests) and set(pooled_manifests.keys()) == {'source_train', 'source_val', 'target'}

    head_audits: Dict[str, Any] = {}
    missing_items: List[str] = []
    if not map_ok:
        missing_items.append('POOLED_HEAD_MAP (explicit head->path+sha256+impl+preproc mapping not configured)')
    else:
        assert pooled_head_map is not None
        for h_name in POOLED_HEADS:
            entry = pooled_head_map[h_name]
            cp = Path(entry['path'])
            if not cp.is_file():
                missing_items.append(f'{h_name}: missing {cp}')
                head_audits[h_name] = {'status': STATUS_PENDING_ASSETS, 'reason': 'checkpoint_missing'}
                continue
            actual_sha = sha256_file(cp)
            if actual_sha != entry.get('sha256'):
                missing_items.append(f'{h_name}: sha256 mismatch')
                head_audits[h_name] = {'status': STATUS_FAILED, 'reason': 'sha256_mismatch', 'actual_sha256': actual_sha}
                continue
            if entry.get('model_implementation') != 'main_head_ablation_stem_proj_v1' or entry.get('preprocessing') != 'green_bilateral_bilinear512':
                missing_items.append(f'{h_name}: implementation/preprocessing contract mismatch')
                head_audits[h_name] = {'status': STATUS_FAILED, 'reason': 'contract_mismatch'}
                continue
            ck = torch.load(cp, map_location='cpu', weights_only=False)
            sd = ck.get('model_state_dict', ck) if isinstance(ck, dict) else ck
            ep = ck.get('epoch') if isinstance(ck, dict) else None
            adapter = PooledResNet50StemProjAdapter(h_name)
            try:
                adapter.load_state_dict(sd, strict=True)
                strict_ok, strict_err = True, None
            except Exception as exc:
                strict_ok, strict_err = False, str(exc)[:300]
            if not strict_ok:
                missing_items.append(f'{h_name}: strict load error')
            head_audits[h_name] = {
                'status': 'VERIFIED' if strict_ok else STATUS_FAILED,
                'checkpoint': str(cp),
                'sha256': actual_sha,
                'epoch': ep,
                'strict_load_stem_proj_v1': strict_ok,
                'strict_error': strict_err,
            }

    manifest_audits: Dict[str, Any] = {}
    if not man_ok:
        missing_items.append('POOLED_MANIFESTS (explicit source_train/source_val/target paths+sha256 not configured)')
    else:
        assert pooled_manifests is not None
        for sp, entry in pooled_manifests.items():
            mp = Path(entry['path'])
            if not mp.is_file():
                missing_items.append(f'manifest_{sp}: missing {mp}')
                manifest_audits[sp] = {'exists': False}
            else:
                sh = sha256_file(mp)
                ok_sh = sh == entry.get('sha256')
                if not ok_sh:
                    missing_items.append(f'manifest_{sp}: sha256 mismatch')
                manifest_audits[sp] = {'exists': True, 'sha256': sh, 'matches': ok_sh}

    ready = len(missing_items) == 0
    report = {
        'protocol_id': 'historical_pooled_heads_v1',
        'status': 'READY_FOR_POOLED_INFERENCE' if ready else STATUS_PENDING_ASSETS,
        'missing_or_incomplete': missing_items,
        'candidates_discovered': candidates,
        'manifests': manifest_audits,
        'heads': head_audits,
        'note': 'Historical pooled 5-head evaluation is strictly separate from the 6-fold LODO protocol.',
    }
    atomic_write_json(out / 'POOLED_HEADS_STATUS.json', report)
    return report


@torch.no_grad()
def run_pooled_inference(
    output_dir: Path,
    images_root: Path,
    pooled_head_map: Dict[str, Dict[str, Any]],
    pooled_manifests: Dict[str, Dict[str, Any]],
    patient_map: Optional[Path] = None,
    device: str = 'auto',
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Run verified Notebook 00-compatible pooled inference (pooled/<head>/<split>/predictions.csv + z.npy + COMPLETE.json)."""
    dev = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    frames: Dict[str, pd.DataFrame] = {}
    for split, entry in pooled_manifests.items():
        mp = Path(entry['path'])
        if sha256_file(mp) != entry['sha256']:
            raise ValueError(f'Pooled {split} manifest SHA-256 mismatch: {mp}')
        frames[split] = read_manifest(mp, images_root=images_root, patient_map=patient_map, verify_files=True)
    for a, b in [('source_train', 'source_val'), ('source_train', 'target'), ('source_val', 'target')]:
        if set(frames[a]['image_key']) & set(frames[b]['image_key']) or set(frames[a]['patient_key']) & set(frames[b]['patient_key']):
            raise ValueError(f'Pooled historical split overlap between {a} and {b}')

    code_sha = str(globals().get('NOTEBOOK_CODE_SHA256', '0' * 64))
    completed_shards = 0
    for h_name in POOLED_HEADS:
        entry = pooled_head_map[h_name]
        if entry.get('model_implementation') != 'main_head_ablation_stem_proj_v1' or entry.get('preprocessing') != 'green_bilateral_bilinear512':
            raise ValueError(f'Contract check failed for {h_name}')
        cp = Path(entry['path'])
        if sha256_file(cp) != entry['sha256']:
            raise ValueError(f'Checkpoint SHA-256 mismatch for {h_name}: {cp}')
        ck = torch.load(cp, map_location='cpu', weights_only=False)
        sd = ck.get('model_state_dict', ck) if isinstance(ck, dict) else ck
        ep = int(ck.get('epoch', -1)) if isinstance(ck, dict) else -1
        model = PooledResNet50StemProjAdapter(h_name)
        model.load_state_dict(sd, strict=True)
        model.eval().to(dev)
        try:
            for split, frame in frames.items():
                dest = out / 'pooled' / h_name / split
                comp = dest / 'COMPLETE.json'
                if comp.is_file():
                    old_meta = json.loads(comp.read_text(encoding='utf-8'))
                    if all((dest / k).is_file() and sha256_file(dest / k) == v for k, v in old_meta.get('files', {}).items()):
                        completed_shards += 1
                        continue
                dest.mkdir(parents=True, exist_ok=True)
                recs: List[Dict[str, Any]] = []
                feats: List[np.ndarray] = []
                for start in range(0, len(frame), batch_size):
                    sub = frame.iloc[start : start + batch_size]
                    imgs_u8 = torch.stack([_prepare_pooled_image_u8(p) for p in sub['runtime_path']], dim=0)
                    res = model(_normalize_pooled_batch(imgs_u8, dev))
                    probs = res['probs'].detach().cpu().numpy().astype(np.float64)
                    preds = res['preds'].detach().cpu().numpy().astype(int)
                    z = res['latent'].detach().cpu().numpy().astype(np.float32)
                    feats.append(z)
                    for row_i, r in enumerate(sub.itertuples(index=False)):
                        rec = {
                            'protocol_id': 'pooled_head_benchmark',
                            'variant': h_name,
                            'fold_id': -1,
                            'cohort': str(r.cohort),
                            'split_role': split,
                            'image_id': str(r.image_id),
                            'image_key': str(r.image_key),
                            'patient_key': str(r.patient_key),
                            'patient_identity_status': str(r.patient_identity_status),
                            'y_true': int(r.y_true),
                            'pred_native': int(preds[row_i]),
                            'epoch': ep,
                            'checkpoint_sha256': entry['sha256'],
                            'manifest_sha256': pooled_manifests[split]['sha256'],
                            'code_sha256': code_sha,
                            'forward_implementation_id': f'main_head_ablation_{h_name}',
                            'preprocessing_id': 'green_bilateral_bilinear512',
                        }
                        for k in range(5):
                            rec[f'p{k}'] = float(probs[row_i, k])
                        recs.append(rec)
                pred_df = pd.DataFrame(recs)
                z_all = np.concatenate(feats, axis=0).astype(np.float32)
                pred_df.to_csv(dest / 'predictions.csv', index=False)
                np.save(dest / 'z.npy', z_all)
                files_map = {
                    'predictions.csv': sha256_file(dest / 'predictions.csv'),
                    'z.npy': sha256_file(dest / 'z.npy'),
                }
                atomic_write_json(comp, {
                    'status': STATUS_COMPLETE,
                    'identity': {'variant': h_name, 'split': split, 'checkpoint_sha256': entry['sha256'], 'epoch': ep},
                    'image_keys': pred_df['image_key'].tolist(),
                    'files': files_map,
                })
                completed_shards += 1
        finally:
            model.to('cpu')
            del model, ck, sd
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return {'status': STATUS_COMPLETE, 'completed_shards': completed_shards, 'heads': list(POOLED_HEADS)}


def _nb10_update_mem_peaks(peaks: Dict[str, Any], snap: Dict[str, Any]) -> None:
    if snap.get('main_rss_mb') is not None:
        peaks['peak_main_rss_mb'] = max(float(peaks.get('peak_main_rss_mb') or 0.0), float(snap['main_rss_mb']))
    if snap.get('process_tree_rss_mb') is not None:
        peaks['peak_process_tree_rss_mb'] = max(float(peaks.get('peak_process_tree_rss_mb') or 0.0), float(snap['process_tree_rss_mb']))
    if snap.get('system_ram_used_mb') is not None:
        peaks['peak_system_ram_used_mb'] = max(float(peaks.get('peak_system_ram_used_mb') or 0.0), float(snap['system_ram_used_mb']))
    if snap.get('total_system_ram_mb') is not None:
        peaks['total_system_ram_mb'] = float(snap['total_system_ram_mb'])
    if snap.get('process_lifetime_hwm_mb') is not None:
        peaks['process_lifetime_hwm_mb'] = float(snap['process_lifetime_hwm_mb'])
    peaks['max_worker_process_count'] = max(int(peaks.get('max_worker_process_count') or 0), int(snap.get('worker_process_count') or 0))
    peaks['process_tree_tracked'] = bool(peaks.get('process_tree_tracked') or snap.get('process_tree_tracked'))


@torch.no_grad()
def benchmark_pooled_real_inference(
    output_dir: Path,
    images_root: Path,
    pooled_head_map: Dict[str, Dict[str, Any]],
    pooled_manifests: Dict[str, Dict[str, Any]],
    *,
    patient_map: Optional[Path] = None,
    device: str = 'auto',
    heads: Optional[Sequence[str]] = None,
    split: str = 'source_val',
    batch_size: int = 32,
    max_images: int = 64,
    staging_seconds: float = 0.0,
) -> Dict[str, Any]:
    """Bounded real-source-data pooled inference benchmark measuring init, decode/preprocess, forward, RAM/VRAM, and serialization."""
    dev = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    is_cuda = torch.cuda.is_available() and ('cuda' in str(dev))
    if not is_cuda and not globals().get('ALLOW_CPU_BENCHMARK_DIAGNOSTIC', False):
        raise RuntimeError(
            'resource_benchmark requires a CUDA GPU unless ALLOW_CPU_BENCHMARK_DIAGNOSTIC=True '
            '(CPU diagnostic must never be projected to GPU cost).'
        )

    if split not in pooled_manifests:
        raise ValueError(f'Unknown pooled benchmark split {split!r}; expected one of {sorted(pooled_manifests.keys())}')
    mp = Path(pooled_manifests[split]['path'])
    if sha256_file(mp) != pooled_manifests[split]['sha256']:
        raise ValueError(f'Pooled {split} manifest SHA-256 mismatch: {mp}')

    t_man0 = time.perf_counter()
    full_frame = read_manifest(mp, images_root=images_root, patient_map=patient_map, verify_files=True)
    manifest_load_s = time.perf_counter() - t_man0
    n_split_full = int(len(full_frame))
    bench_frame = full_frame.iloc[: max(1, min(int(max_images), n_split_full))].copy()
    n_bench = int(len(bench_frame))

    selected_heads = list(heads) if heads is not None else list(POOLED_HEADS)
    total_vram_mb = float(torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 2)) if is_cuda else 0.0
    gpu_name = torch.cuda.get_device_name(0) if is_cuda else 'CPU_DIAGNOSTIC_NOT_FOR_GPU_COST'

    out = Path(output_dir).resolve()
    _assert_drive_mounted_for_path(out)
    out.mkdir(parents=True, exist_ok=True)
    bench_json = out / 'pooled_resource_benchmark.json'
    head_reports: List[Dict[str, Any]] = []
    excluded_heads: List[Dict[str, Any]] = []
    valid_run_secs: List[float] = []

    for h_name in selected_heads:
        entry = pooled_head_map[h_name]
        cp = Path(entry['path'])
        model = None
        ck = None
        sd = None
        oom_info = None
        err_info = None
        init_s = 0.0
        decode_s_list: List[float] = []
        fwd_s_list: List[float] = []
        batch_s_list: List[float] = []
        ser_s = 0.0
        artifact_size_mb = 0.0
        artifact_size_bytes = 0
        peak_alloc = 0.0
        peak_res = 0.0
        mem_peaks: Dict[str, Any] = {}
        ram_start = _get_process_ram_mb()
        _nb10_update_mem_peaks(mem_peaks, ram_start)

        if is_cuda:
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)

        try:
            t_init0 = time.perf_counter()
            if sha256_file(cp) != entry['sha256']:
                raise ValueError(f'Checkpoint SHA-256 mismatch for {h_name}: {cp}')
            ck = torch.load(cp, map_location='cpu', weights_only=False)
            sd = ck.get('model_state_dict', ck) if isinstance(ck, dict) else ck
            ep = int(ck.get('epoch', -1)) if isinstance(ck, dict) else -1
            model = PooledResNet50StemProjAdapter(h_name)
            model.load_state_dict(sd, strict=True)
            model.eval().to(dev)
            if is_cuda:
                torch.cuda.synchronize(dev)
            init_s = time.perf_counter() - t_init0
            _nb10_update_mem_peaks(mem_peaks, _get_process_ram_mb())

            recs: List[Dict[str, Any]] = []
            feats: List[np.ndarray] = []
            for start in range(0, n_bench, max(1, int(batch_size))):
                sub = bench_frame.iloc[start : start + max(1, int(batch_size))]
                t_dec0 = time.perf_counter()
                imgs_u8 = torch.stack([_prepare_pooled_image_u8(p) for p in sub['runtime_path']], dim=0)
                d_dt = time.perf_counter() - t_dec0

                if is_cuda:
                    torch.cuda.synchronize(dev)
                t_fwd0 = time.perf_counter()
                batch_t = _normalize_pooled_batch(imgs_u8, dev)
                res = model(batch_t)
                probs = res['probs'].detach().cpu().numpy().astype(np.float64)
                preds = res['preds'].detach().cpu().numpy().astype(int)
                z = res['latent'].detach().cpu().numpy().astype(np.float32)
                if is_cuda:
                    torch.cuda.synchronize(dev)
                f_dt = time.perf_counter() - t_fwd0

                decode_s_list.append(d_dt)
                fwd_s_list.append(f_dt)
                batch_s_list.append(d_dt + f_dt)
                _nb10_update_mem_peaks(mem_peaks, _get_process_ram_mb())

                feats.append(z)
                for row_i, r in enumerate(sub.itertuples(index=False)):
                    rec = {
                        'variant': h_name,
                        'split_role': split,
                        'image_key': str(r.image_key),
                        'y_true': int(r.y_true),
                        'pred_native': int(preds[row_i]),
                        'epoch': ep,
                    }
                    for k in range(5):
                        rec[f'p{k}'] = float(probs[row_i, k])
                    recs.append(rec)

            pred_df = pd.DataFrame(recs)
            z_all = np.concatenate(feats, axis=0).astype(np.float32)
            tmp_dir = out / '_bench_artifacts' / h_name
            tmp_dir.mkdir(parents=True, exist_ok=True)
            t_ser0 = time.perf_counter()
            csv_p = tmp_dir / 'predictions.csv'
            npy_p = tmp_dir / 'z.npy'
            pred_df.to_csv(csv_p, index=False)
            np.save(npy_p, z_all)
            ser_s = time.perf_counter() - t_ser0
            artifact_size_bytes = int(csv_p.stat().st_size + npy_p.stat().st_size)
            artifact_size_mb = float(artifact_size_bytes / (1024.0 ** 2))
        except Exception as exc:
            msg = str(exc).lower()
            if isinstance(exc, torch.cuda.OutOfMemoryError) or ('out of memory' in msg):
                oom_info = str(exc)
            else:
                err_info = repr(exc)
        finally:
            peak_alloc = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if is_cuda else 0.0
            peak_res = float(torch.cuda.max_memory_reserved(dev) / (1024.0 ** 2)) if is_cuda else 0.0
            ram_end = _get_process_ram_mb()
            _nb10_update_mem_peaks(mem_peaks, ram_end)
            if model is not None:
                model.to('cpu')
            del model, ck, sd
            gc.collect()
            if is_cuda:
                torch.cuda.empty_cache()

        st = (
            'CUDA_OOM' if oom_info
            else ('FAILED' if err_info else ('DIAGNOSTIC_CPU_ONLY' if not is_cuda else 'BENCHMARK_OK'))
        )
        total_batch_s = float(sum(batch_s_list))
        proj_valid = bool(st == 'BENCHMARK_OK' and len(batch_s_list) > 0)
        proj_split_s: Optional[float] = (
            float(init_s + (total_batch_s / max(1, n_bench)) * n_split_full + (ser_s / max(1, n_bench)) * n_split_full)
            if proj_valid else None
        )
        if proj_valid and proj_split_s is not None:
            valid_run_secs.append(proj_split_s)
        else:
            excluded_heads.append({'head': h_name, 'status': st})

        head_reports.append({
            'head': h_name,
            'benchmark_kind': 'REAL_SOURCE_DATA_INFERENCE',
            'is_real_asset_benchmark': True,
            'split': split,
            'status': st,
            'oom_error': oom_info,
            'error': err_info,
            'measured': {
                'device': gpu_name,
                'vcpu_count': int(os.cpu_count() or 1),
                'cpu_util_percent': None,
                'gpu_util_percent': None,
                'estimated_unit_storage_mb': round(artifact_size_mb if artifact_size_mb > 0 else 120.0, 2),
                'total_vram_mb': total_vram_mb,
                'peak_vram_allocated_mb': peak_alloc,
                'peak_vram_reserved_mb': peak_res,
                'main_rss_start_mb': ram_start.get('main_rss_mb'),
                'main_rss_end_mb': ram_end.get('main_rss_mb'),
                'peak_main_rss_mb': mem_peaks.get('peak_main_rss_mb'),
                'process_tree_rss_start_mb': ram_start.get('process_tree_rss_mb'),
                'process_tree_rss_end_mb': ram_end.get('process_tree_rss_mb'),
                'peak_process_tree_rss_mb': mem_peaks.get('peak_process_tree_rss_mb'),
                'process_tree_tracked': bool(mem_peaks.get('process_tree_tracked')),
                'process_lifetime_hwm_mb': mem_peaks.get('process_lifetime_hwm_mb'),
                'total_system_ram_mb': mem_peaks.get('total_system_ram_mb'),
                'peak_system_ram_used_mb': mem_peaks.get('peak_system_ram_used_mb'),
                'batch_size': int(batch_size),
                'n_split_images_full': n_split_full,
                'n_benchmarked_images': n_bench if st in ('BENCHMARK_OK', 'DIAGNOSTIC_CPU_ONLY') else 0,
                'measured_batches': len(batch_s_list),
                'dataset_staging_seconds': float(staging_seconds),
                'manifest_load_seconds': float(manifest_load_s),
                'model_init_and_ckpt_load_seconds': float(init_s),
                'image_decode_and_preprocess_seconds': float(sum(decode_s_list)),
                'forward_seconds': float(sum(fwd_s_list)),
                'mean_batch_seconds': float(np.mean(batch_s_list)) if batch_s_list else 0.0,
                'median_batch_seconds': float(np.median(batch_s_list)) if batch_s_list else 0.0,
                'p95_batch_seconds': float(np.percentile(batch_s_list, 95)) if batch_s_list else 0.0,
                'images_per_sec': float(n_bench / total_batch_s) if (total_batch_s > 0 and batch_s_list) else 0.0,
                'batches_per_sec': float(len(batch_s_list) / total_batch_s) if (total_batch_s > 0 and batch_s_list) else 0.0,
                'artifact_serialization_seconds': float(ser_s),
                'artifact_size_bytes': artifact_size_bytes,
                'artifact_size_mb': artifact_size_mb,
            },
            'projected': {
                'is_projection': True,
                'projection_valid': proj_valid,
                'projection_excluded_reason': None if proj_valid else st,
                'projected_split_seconds': proj_split_s,
            },
        })

        n_ok = sum(1 for r in head_reports if r['status'] == 'BENCHMARK_OK')
        n_oom = sum(1 for r in head_reports if r['status'] == 'CUDA_OOM')
        n_fail = sum(1 for r in head_reports if r['status'] == 'FAILED')
        n_cpu = sum(1 for r in head_reports if r['status'] == 'DIAGNOSTIC_CPU_ONLY')
        if n_oom > 0 and n_ok == 0 and n_cpu == 0:
            overall_status = 'CUDA_OOM'
        elif n_fail > 0 and n_ok == 0 and n_oom == 0 and n_cpu == 0:
            overall_status = 'FAILED'
        elif n_oom > 0 or n_fail > 0 or n_cpu > 0 or len(head_reports) < len(selected_heads):
            overall_status = 'RESOURCE_BENCHMARK_PARTIAL'
        else:
            overall_status = 'RESOURCE_BENCHMARK_COMPLETE'

        report = {
            'status': overall_status,
            'benchmark_kind': 'REAL_SOURCE_DATA_INFERENCE',
            'is_real_asset_benchmark': True,
            'expected_heads': len(selected_heads),
            'completed_heads': len(head_reports),
            'head_benchmarks': head_reports,
            'excluded_heads': excluded_heads,
            'campaign_projection': {
                'projection_valid': bool(overall_status == 'RESOURCE_BENCHMARK_COMPLETE' and valid_run_secs),
                'projected_total_seconds_split': float(sum(valid_run_secs)) if overall_status == 'RESOURCE_BENCHMARK_COMPLETE' else None,
            },
        }
        atomic_write_json(bench_json, report)

    return report


@torch.no_grad()
def benchmark_pooled_synthetic_forward(output_dir: Path, device: str = 'auto') -> Dict[str, Any]:
    """Clearly segregated synthetic-only forward diagnostic when real pooled assets are missing (never projected to campaign cost)."""
    dev = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    is_cuda = torch.cuda.is_available() and ('cuda' in str(dev))
    out = Path(output_dir).resolve()
    _assert_drive_mounted_for_path(out)
    out.mkdir(parents=True, exist_ok=True)
    h0 = POOLED_HEADS[0]
    m = None
    dt = 0.0
    oom_info = None
    ram_before = _get_process_ram_mb()
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    try:
        t0 = time.perf_counter()
        m = PooledResNet50StemProjAdapter(h0).eval().to(dev)
        x = torch.randn(4, 3, 512, 512, device=dev)
        _ = m(x)
        if is_cuda:
            torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
    except Exception as exc:
        msg = str(exc).lower()
        if isinstance(exc, torch.cuda.OutOfMemoryError) or ('out of memory' in msg):
            oom_info = str(exc)
        else:
            raise
    finally:
        peak_alloc = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if is_cuda else 0.0
        peak_res = float(torch.cuda.max_memory_reserved(dev) / (1024.0 ** 2)) if is_cuda else 0.0
        ram_after = _get_process_ram_mb()
        if m is not None:
            m.to('cpu')
        del m
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

    diag = {
        'benchmark_kind': 'SYNTHETIC_FORWARD_ONLY_NOT_REAL_ASSETS',
        'is_real_asset_benchmark': False,
        'projection_valid': False,
        'head': h0,
        'device': dev,
        'vcpu_count': int(os.cpu_count() or 1),
        'cpu_util_percent': None,
        'gpu_util_percent': None,
        'estimated_unit_storage_mb': 120.0,
        'status': 'CUDA_OOM' if oom_info else ('SYNTHETIC_DIAGNOSTIC_ONLY'),
        'oom_error': oom_info,
        'synthetic_batch4_512_latency_seconds': float(dt),
        'peak_vram_allocated_mb': peak_alloc,
        'peak_vram_reserved_mb': peak_res,
        'ram_before': ram_before,
        'ram_after': ram_after,
    }
    atomic_write_json(out / 'pooled_synthetic_forward_diagnostic.json', diag)
    return diag


def execute_notebook_10(runtime_cfg: Dict[str, Any]) -> Dict[str, Any]:
    mode = runtime_cfg['mode']
    out = Path(runtime_cfg['mode_output_dir']).resolve()
    _assert_drive_mounted_for_path(out)
    out.mkdir(parents=True, exist_ok=True)
    ws = Path(runtime_cfg['archive_workspace'])
    resolved_assets: Optional[Dict[str, Any]] = None

    try:
        if mode == 'list_jobs':
            rows = [{'head': h, 'protocol_id': 'historical_pooled_heads_v1', 'status': STATUS_PENDING_ASSETS} for h in POOLED_HEADS]
            pd.DataFrame(rows).to_csv(out / 'pooled_job_matrix.csv', index=False)
            payload = {'status': 'LIST_JOBS_OK', 'heads': list(POOLED_HEADS), 'n_jobs': len(rows)}
            atomic_write_json(out / 'pooled_list_jobs_summary.json', payload)
        elif mode == 'smoke':
            rows = []
            x = torch.randn(2, 3, 64, 64)
            for h_name in POOLED_HEADS:
                m = PooledResNet50StemProjAdapter(h_name).eval()
                o = m(x)
                rows.append({'head': h_name, 'probs_shape': list(o['probs'].shape), 'row_sums': o['probs'].sum(1).tolist()})
            atomic_write_json(out / 'POOLED_SMOKE_TEST_ONLY.json', {'status': STATUS_TEST_ONLY, 'heads': rows})
            payload = {'status': STATUS_TEST_ONLY, 'heads': len(rows)}
        else:
            ckpt_root = Path(runtime_cfg['pooled_head_checkpoint_root']) if runtime_cfg.get('pooled_head_checkpoint_root') else None
            if POOLED_HEAD_CHECKPOINT_ZIP is not None and Path(POOLED_HEAD_CHECKPOINT_ZIP).exists():
                ckpt_root = stage_archive(POOLED_HEAD_CHECKPOINT_ZIP, ws)
            elif ckpt_root is not None and ckpt_root.is_file() and ckpt_root.suffix.lower() == '.zip':
                ckpt_root = stage_archive(ckpt_root, ws)

            audit = audit_pooled_assets(ckpt_root, POOLED_HEAD_MAP, POOLED_MANIFESTS, out)
            img_ovr = Path(runtime_cfg['image_root_override']) if runtime_cfg.get('image_root_override') else None
            img_src = Path(runtime_cfg['image_source']) if runtime_cfg.get('image_source') else None
            images_root: Optional[Path] = None
            img_staging_s = 0.0
            img_err: Optional[str] = None

            if audit['status'] == 'READY_FOR_POOLED_INFERENCE':
                if img_ovr is not None and img_ovr.is_dir():
                    images_root = img_ovr
                elif img_src is not None and img_src.exists():
                    t_st0 = time.perf_counter()
                    staged_img = stage_archive(img_src, ws)
                    first_df = read_manifest(Path(POOLED_MANIFESTS['target']['path']), images_root=None, verify_files=False)
                    rels = sorted(set(first_df['original_relative_path'].tolist()))[:5]
                    images_root = find_unique_root(staged_img, rels) if rels else staged_img
                    img_staging_s = time.perf_counter() - t_st0
                else:
                    img_err = f'Missing pooled image source: {img_src}'

            real_assets_ready = (audit['status'] == 'READY_FOR_POOLED_INFERENCE') and (images_root is not None)
            if real_assets_ready:
                resolved_assets = {'images_root': str(images_root), 'checkpoints_root': str(ckpt_root), 'staging_seconds': img_staging_s}

            if mode == 'preflight':
                if not real_assets_ready:
                    payload = audit if audit['status'] != 'READY_FOR_POOLED_INFERENCE' else {'status': STATUS_PENDING_ASSETS, 'reason': img_err, 'audit': audit}
                else:
                    payload = {'status': STATUS_PREFLIGHT_OK, 'audit': audit, 'images_root': str(images_root)}
            elif mode == 'resource_benchmark':
                if not real_assets_ready:
                    synth = benchmark_pooled_synthetic_forward(out, device=DEVICE)
                    bench_doc = {
                        'status': STATUS_PENDING_ASSETS,
                        'benchmark_kind': 'SYNTHETIC_FORWARD_ONLY_NOT_REAL_ASSETS',
                        'is_real_asset_benchmark': False,
                        'reason': img_err or '; '.join(audit.get('missing_or_incomplete', [])),
                        'audit': audit,
                        'real_asset_benchmarks': [],
                        'synthetic_diagnostic_only': synth,
                    }
                    atomic_write_json(out / 'pooled_resource_benchmark.json', bench_doc)
                    payload = bench_doc
                else:
                    pmap = Path(runtime_cfg['patient_map']) if runtime_cfg.get('patient_map') else None
                    assert images_root is not None and POOLED_HEAD_MAP is not None and POOLED_MANIFESTS is not None
                    payload = benchmark_pooled_real_inference(
                        out,
                        images_root,
                        POOLED_HEAD_MAP,
                        POOLED_MANIFESTS,
                        patient_map=pmap,
                        device=DEVICE,
                        heads=BENCHMARK_HEADS,
                        split=BENCHMARK_SPLIT,
                        batch_size=BENCHMARK_BATCH_SIZE,
                        max_images=BENCHMARK_MAX_IMAGES,
                        staging_seconds=img_staging_s,
                    )
            elif mode == 'production':
                if not real_assets_ready:
                    payload = audit if audit['status'] != 'READY_FOR_POOLED_INFERENCE' else {'status': STATUS_PENDING_ASSETS, 'reason': img_err, 'audit': audit}
                    write_nb_provenance_bundle(out, runtime_cfg, resolved_assets, payload, STATUS_PENDING_ASSETS)
                    return payload
                pmap = Path(runtime_cfg['patient_map']) if runtime_cfg.get('patient_map') else None
                assert images_root is not None and POOLED_HEAD_MAP is not None and POOLED_MANIFESTS is not None
                payload = run_pooled_inference(out, images_root, POOLED_HEAD_MAP, POOLED_MANIFESTS, patient_map=pmap, device=DEVICE)
            else:
                raise ValueError(f'Unsupported MODE={mode!r}')

        write_nb_provenance_bundle(out, runtime_cfg, resolved_assets, payload, str(payload['status']))
        return payload
    except BaseException as exc:
        write_nb_provenance_bundle(out, runtime_cfg, resolved_assets, None, STATUS_FAILED, error_repr=repr(exc))
        raise

# %% [markdown]
# ## Execute Notebook & Display Persistent Outputs

# %%
_EXECUTION_RESULT = execute_notebook_10(RUNTIME_CONFIG)
print('\n=== NOTEBOOK 10 EXECUTION COMPLETE ===')
print('Persistent output directory:', RUNTIME_CONFIG['mode_output_dir'])
print(json.dumps({'status': _EXECUTION_RESULT.get('status'), 'output_dir': RUNTIME_CONFIG['mode_output_dir']}, indent=2, default=str))
display(_EXECUTION_RESULT)

