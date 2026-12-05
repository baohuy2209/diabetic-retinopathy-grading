# %% [markdown]
# # 14 · E6 Opt-In Generality (G2 Allocation Gate & Exposure Audits, Standalone Colab)
# 
# - **Experiment**: `E6` post-lock `G2` allocation gate evaluation and mandatory encoder domain-exposure audits (`KNOWN_ENCODER_AUDITS`), disabled by default (`ENABLE_E6 = False`).
# - **Persistent Outputs**: `outputs/mlwa_journal/e6_generality/`.

# %%
NOTEBOOK_CODE_SHA256 = 'd1d6ab623d2da5f55258a1fd1b4ce0012f4ec5e74b1c90fb6b011f8e0b281b6c'

# %% [markdown]
# ## Master Imports & Environment Bootstrap (Single Import Cell)

# %%
# ==============================================================================
# MASTER IMPORTS (SINGLE IMPORT CELL FOR ENTIRE NOTEBOOK)
# Execution order: stdlib -> runtime detect -> dep check/install -> 3p -> Colab
# ==============================================================================

# 1. Python standard library imports
from abc import ABC, abstractmethod
import ctypes
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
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
        "cv2": "opencv-python-headless"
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

# E6 Explicit Opt-In & Post-Lock Gate Input Paths
ENABLE_E6: bool = os.environ.get('DR_ENABLE_E6', '0').lower() in ('1', 'true', 'yes')
INTERVENTION_CSV_OVERRIDE: Optional[str] = None
BASELINE_CSV_OVERRIDE: Optional[str] = None
E4_BEST_G3_MEAN: Optional[float] = None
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


RUNTIME_CONFIG: Dict[str, Any] = resolve_notebook_runtime_paths('e6_generality', mode=MODE, run_tag=RUN_TAG)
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
# ### Embedded `experiments.mlwa.generality`

# %%
"""E6 Generality (G2 Allocation Gate, Frozen Encoder & External Ordinal Dataset Interfaces)."""


@dataclass(frozen=True)
class PretrainingExposureAudit:
    """Explicit domain-exposure audit required before running any alternative frozen encoder in E6."""

    encoder_id: str
    pretrained_sources: Tuple[str, ...]
    overlaps_lodo_cohorts: Tuple[str, ...]
    exposure_risk: str
    approved_for_clean_generalization: bool
    notes: str = ""

    def validate(self) -> None:
        if self.overlaps_lodo_cohorts and self.approved_for_clean_generalization:
            raise ValueError(
                f"Encoder '{self.encoder_id}' overlaps LODO cohorts {self.overlaps_lodo_cohorts}; "
                "cannot claim clean cross-domain generalization."
            )


KNOWN_ENCODER_AUDITS: Dict[str, PretrainingExposureAudit] = {
    "convnext_tiny_imagenet1k": PretrainingExposureAudit(
        encoder_id="convnext_tiny_imagenet1k",
        pretrained_sources=("ImageNet-1K",),
        overlaps_lodo_cohorts=(),
        exposure_risk="LOW_NO_RETINAL_OVERLAP",
        approved_for_clean_generalization=True,
        notes="General-purpose vision backbone with zero retinal cohort exposure.",
    ),
    "retfound_cfp_v1": PretrainingExposureAudit(
        encoder_id="retfound_cfp_v1",
        pretrained_sources=("MEH-MIDAS", "EyePACS"),
        overlaps_lodo_cohorts=("eyepacs",),
        exposure_risk="HIGH_EYEPACS_PRETRAINING_EXPOSURE",
        approved_for_clean_generalization=False,
        notes="Pretrained on EyePACS; excluded from primary MLWA study per supervisor plan.",
    ),
    "retfound_green_v1": PretrainingExposureAudit(
        encoder_id="retfound_green_v1",
        pretrained_sources=("DDR", "FundusMix"),
        overlaps_lodo_cohorts=("ddr",),
        exposure_risk="HIGH_DDR_PRETRAINING_EXPOSURE",
        approved_for_clean_generalization=False,
        notes="Pretrained with DDR exposure; excluded from primary MLWA study.",
    ),
}


def evaluate_g2_gate(
    intervention_per_cohort: pd.DataFrame,
    baseline_per_cohort: pd.DataFrame,
    e4_best_g3_mean: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate supervisor G2 resource-allocation gate (non-tuning, post-lock gate only)."""
    req = {"fold_id", "cohort", "seed_train", "recall_g3", "within1", "qwk"}
    if not req.issubset(intervention_per_cohort.columns) or not req.issubset(baseline_per_cohort.columns):
        return {"gate_open": False, "status": STATUS_SKIPPED_GATE_NOT_MET, "reason": "MISSING_REQUIRED_COLUMNS"}

    m = intervention_per_cohort.merge(
        baseline_per_cohort, on=["fold_id", "cohort", "seed_train"], suffixes=("_int", "_base")
    )
    if m.empty:
        return {"gate_open": False, "status": STATUS_SKIPPED_GATE_NOT_MET, "reason": "NO_PAIRED_ROWS"}

    m["d_g3_pp"] = (m["recall_g3_int"] - m["recall_g3_base"]) * 100.0
    m["d_w1_pp"] = (m["within1_int"] - m["within1_base"]) * 100.0
    m["d_qwk"] = m["qwk_int"] - m["qwk_base"]

    per_cohort = m.groupby("cohort")[["d_g3_pp", "d_w1_pp", "d_qwk"]].mean()
    n_improved = int((per_cohort["d_g3_pp"] > 0.0).sum())
    seed_consistent = bool((m.groupby("cohort")["d_g3_pp"].apply(lambda s: (s > 0).all())).sum() >= 5)

    seed_eq_g3 = float(m.groupby("seed_train")["d_g3_pp"].mean().mean())
    seed_eq_w1 = float(m.groupby("seed_train")["d_w1_pp"].mean().mean())
    seed_eq_qwk = float(m.groupby("seed_train")["d_qwk"].mean().mean())
    int_g3_abs = float(m.groupby("seed_train")["recall_g3_int"].mean().mean())

    beats_e4 = True if e4_best_g3_mean is None else bool(int_g3_abs > float(e4_best_g3_mean))
    c_recall = seed_eq_g3 >= 5.0
    c_cohorts = n_improved >= 5
    c_w1 = seed_eq_w1 >= -1.0
    c_qwk = seed_eq_qwk >= -0.01

    gate_open = bool(c_recall and c_cohorts and seed_consistent and c_w1 and c_qwk and beats_e4)
    return {
        "gate_open": gate_open,
        "status": "G2_GATE_OPEN" if gate_open else STATUS_SKIPPED_GATE_NOT_MET,
        "mean_delta_g3_pp": seed_eq_g3,
        "mean_delta_within1_pp": seed_eq_w1,
        "mean_delta_qwk": seed_eq_qwk,
        "n_cohorts_improved": n_improved,
        "seed_consistent_5of6": seed_consistent,
        "beats_e4_baselines": beats_e4,
        "criteria": {
            "g3_ge_5pp": c_recall,
            "cohorts_ge_5_of_6": c_cohorts,
            "seed_consistent": seed_consistent,
            "within1_ge_minus1pp": c_w1,
            "qwk_ge_minus001": c_qwk,
            "beats_e4": beats_e4,
        },
    }


class FrozenEncoderAdapter(ABC):
    """Plugin interface for alternative frozen vision encoders in optional E6."""

    encoder_id: str
    feature_dim: int
    exposure_audit: PretrainingExposureAudit

    @abstractmethod
    def extract_features(self, images: np.ndarray) -> np.ndarray:
        """Return deterministic (N, D) float32 embeddings without finetuning or weight download."""


@dataclass(frozen=True)
class ExternalDatasetContract:
    """Explicit schema for any secondary non-DR ordinal dataset in optional E6."""

    dataset_id: str
    num_classes: int
    grade_names: Tuple[str, ...]
    target_class_index: int
    primary_endpoint_name: str
    population_description: str

    def validate(self) -> None:
        if self.num_classes < 3 or len(self.grade_names) != self.num_classes:
            raise ValueError("grade_names length must equal num_classes >= 3.")
        if not (0 <= self.target_class_index < self.num_classes):
            raise ValueError("target_class_index out of bounds.")


class ExternalOrdinalDatasetAdapter(ABC):
    """Plugin interface for a second ordinal dataset (separate from DR Grade 3 contract)."""

    contract: ExternalDatasetContract

    @abstractmethod
    def load_splits(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Return (source_train_df, source_val_df, target_df) with y_true, image_key, patient_key."""

# %% [markdown]
# ## Experiment Workflow & Archive/P0 Integration

# %%
# Notebook 14: E6 Opt-In Generality (G2 Allocation Gate & Pretraining Exposure Audit)

class _SmokeFrozenEncoder(FrozenEncoderAdapter):
    encoder_id = 'convnext_tiny_imagenet1k'
    feature_dim = 16
    exposure_audit = KNOWN_ENCODER_AUDITS['convnext_tiny_imagenet1k']

    def extract_features(self, images: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(7)
        return rng.normal(size=(len(images), self.feature_dim)).astype(np.float32)


class _SmokeExternalDataset(ExternalOrdinalDatasetAdapter):
    contract = ExternalDatasetContract(
        dataset_id='synthetic_kl_knee_oa_smoke',
        num_classes=5,
        grade_names=('KL-0', 'KL-1', 'KL-2', 'KL-3', 'KL-4'),
        target_class_index=3,
        primary_endpoint_name='KL_3_recall',
        population_description='Synthetic smoke fixture (TEST_ONLY)',
    )

    def load_splits(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        self.contract.validate()
        df = pd.DataFrame({'y_true': [0, 1, 2, 3, 4], 'image_key': [f'k{i}' for i in range(5)], 'patient_key': [f'p{i}' for i in range(5)]})
        return df, df.copy(), df.copy()


def run_e6_smoke(output_dir: Path) -> Dict[str, Any]:
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for audit in KNOWN_ENCODER_AUDITS.values():
        audit.validate()
    rows_int, rows_base = [], []
    for f, c in enumerate(COHORT_ORDER):
        for s in (0, 1, 2):
            rows_base.append({'fold_id': f, 'cohort': c, 'seed_train': s, 'recall_g3': 0.30, 'within1': 0.90, 'qwk': 0.70})
            rows_int.append({'fold_id': f, 'cohort': c, 'seed_train': s, 'recall_g3': 0.36, 'within1': 0.895, 'qwk': 0.695})
    g2_open = evaluate_g2_gate(pd.DataFrame(rows_int), pd.DataFrame(rows_base), e4_best_g3_mean=0.34)
    feats = _SmokeFrozenEncoder().extract_features(np.zeros((4, 3, 8, 8), dtype=np.float32))
    ext = _SmokeExternalDataset()
    ext.load_splits()
    status = {
        'status': STATUS_TEST_ONLY,
        'external_generality_implementation_status': 'GATE_ONLY_AWAITING_SCIENTIFIC_SPEC',
        'implementation_note': 'E6 currently implements G2 allocation gate evaluation and encoder domain-exposure audits only.',
        'g2_open_check': g2_open,
        'known_encoder_audits': {k: asdict(v) for k, v in KNOWN_ENCODER_AUDITS.items()},
        'smoke_feature_shape': list(feats.shape),
        'external_contract_id': ext.contract.dataset_id,
    }
    atomic_write_json(out / 'status.json', status)
    return status


def execute_notebook_14(runtime_cfg: Dict[str, Any]) -> Dict[str, Any]:
    mode = runtime_cfg['mode']
    out = Path(runtime_cfg['mode_output_dir']).resolve()
    _assert_drive_mounted_for_path(out)
    out.mkdir(parents=True, exist_ok=True)
    int_csv = Path(INTERVENTION_CSV_OVERRIDE) if INTERVENTION_CSV_OVERRIDE else None
    base_csv = Path(BASELINE_CSV_OVERRIDE) if BASELINE_CSV_OVERRIDE else None
    resolved_assets = {
        'enable_e6': bool(ENABLE_E6),
        'intervention_csv': str(int_csv) if int_csv else None,
        'baseline_csv': str(base_csv) if base_csv else None,
        'external_generality_implementation_status': 'GATE_ONLY_AWAITING_SCIENTIFIC_SPEC',
    }
    try:
        if mode == 'list_jobs':
            rows = [{'experiment': 'E6', 'gate': 'G2', 'status': 'GATE_ONLY_AWAITING_SCIENTIFIC_SPEC', 'enable_e6': bool(ENABLE_E6)}]
            pd.DataFrame(rows).to_csv(out / 'e6_job_matrix.csv', index=False)
            payload = {'status': 'LIST_JOBS_OK', 'gate': 'G2', 'external_generality_implementation_status': 'GATE_ONLY_AWAITING_SCIENTIFIC_SPEC'}
            atomic_write_json(out / 'e6_list_jobs_summary.json', payload)
        elif mode == 'resource_benchmark':
            payload = {
                'status': 'RESOURCE_BENCHMARK_CPU_ONLY',
                'allow_draft_plan_benchmark': True,
                'external_generality_implementation_status': 'GATE_ONLY_AWAITING_SCIENTIFIC_SPEC',
                'vcpu_count': int(os.cpu_count() or 1),
                'ram_snapshot': _get_process_ram_mb(),
            }
            atomic_write_json(out / 'e6_resource_benchmark.json', payload)
        elif mode == 'smoke':
            payload = run_e6_smoke(out)
        else:
            for audit in KNOWN_ENCODER_AUDITS.values():
                audit.validate()
            audits = {k: asdict(v) for k, v in KNOWN_ENCODER_AUDITS.items()}
            atomic_write_json(out / 'encoder_exposure_audits.json', audits)
            if not ENABLE_E6 or int_csv is None or base_csv is None or not int_csv.is_file() or not base_csv.is_file():
                payload = {
                    'status': 'OPT_IN_OR_GATE_INPUTS_NOT_SUPPLIED',
                    'external_generality_implementation_status': 'GATE_ONLY_AWAITING_SCIENTIFIC_SPEC',
                    'note': 'Notebook 14 is gate-only (awaiting E6 scientific specification). Remains disabled unless ENABLE_E6=True and post-lock intervention & baseline CSVs are provided.',
                    'known_encoder_audits': audits,
                }
                atomic_write_json(out / 'status.json', payload)
            else:
                if 'TEST_ONLY' in str(int_csv) or 'TEST_ONLY' in str(base_csv):
                    raise ValueError('Refusing TEST_ONLY inputs for G2 gate evaluation.')
                gate = evaluate_g2_gate(pd.read_csv(int_csv), pd.read_csv(base_csv), e4_best_g3_mean=E4_BEST_G3_MEAN)
                gate['external_generality_implementation_status'] = 'GATE_ONLY_AWAITING_SCIENTIFIC_SPEC'
                gate['note'] = 'G2 allocation gate evaluated; external generality execution awaits post-gate scientific specification.'
                gate['known_encoder_audits'] = audits
                atomic_write_json(out / 'g2_gate_status.json', gate)
                payload = gate

        write_nb_provenance_bundle(out, runtime_cfg, resolved_assets, payload, str(payload['status']))
        return payload
    except BaseException as exc:
        write_nb_provenance_bundle(out, runtime_cfg, resolved_assets, None, STATUS_FAILED, error_repr=repr(exc))
        raise

# %% [markdown]
# ## Execute Notebook & Display Persistent Outputs

# %%
_EXECUTION_RESULT = execute_notebook_14(RUNTIME_CONFIG)
print('\n=== NOTEBOOK 14 EXECUTION COMPLETE ===')
print('Persistent output directory:', RUNTIME_CONFIG['mode_output_dir'])
print(json.dumps({'status': _EXECUTION_RESULT.get('status'), 'output_dir': RUNTIME_CONFIG['mode_output_dir']}, indent=2, default=str))
display(_EXECUTION_RESULT)

