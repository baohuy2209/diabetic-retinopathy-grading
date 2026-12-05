"""Shared Colab/local dataset, smoke-fixture, and workflow runner helpers for 06-15 scripts."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from data.datasets import FundusDualBranchDataset
from experiments.mlwa.config import (
    JournalExperimentConfig,
    ModelSpec,
    ObjectiveSpec,
    SeedConfig,
    TrainingSpec,
)
from experiments.mlwa.constants import CANONICAL_FOLD_TO_COHORT, COHORT_ORDER
from experiments.mlwa.data_contract import (
    atomic_write_json,
    build_natural_source_train,
    normalize_manifest_df,
    object_hash,
    read_manifest,
    verify_images_readable,
)
from experiments.mlwa.models_adapters import JournalGradingModel
from experiments.mlwa.objectives import JournalObjective
from experiments.mlwa.trainer import RNGStreams, initialize_shared_encoder_state, train_single_unit


class SyntheticDRDataset(Dataset):
    """Deterministic tiny in-memory synthetic dataset used strictly in TEST_ONLY smoke/unit runs."""

    def __init__(
        self,
        n_samples: int = 20,
        cohort: str = "aptos",
        split_role: str = "source_train",
        seed: int = 42,
        include_patches: bool = True,
        img_size: int = 64,
        n_patches: int = 4,
        patch_size: int = 32,
    ) -> None:
        self.n_samples = n_samples
        self.cohort = cohort
        self.split_role = split_role
        self.include_patches = include_patches
        rng = np.random.default_rng(seed)
        self.labels = np.tile(np.arange(5), (n_samples + 4) // 5)[:n_samples].astype(int)
        # Slightly shift class-dependent intensity patterns cleanly
        self.imgs = np.clip(
            rng.normal(110.0 + self.labels[:, None, None, None] * 10.0, 20.0, (n_samples, 3, img_size, img_size)),
            0,
            255,
        ).astype(np.uint8)
        self.patches = (
            np.clip(
                rng.normal(110.0 + self.labels[:, None, None, None, None] * 10.0, 20.0, (n_samples, n_patches, 3, patch_size, patch_size)),
                0,
                255,
            ).astype(np.uint8)
            if include_patches
            else None
        )
        self.image_keys = [f"{cohort}::syn_{split_role}_{i:04d}" for i in range(n_samples)]
        self.patient_keys = [f"{cohort}::syn_pat_{i // 2:04d}" for i in range(n_samples)]

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "global_img": torch.from_numpy(self.imgs[idx].copy()),
            "label": torch.tensor(int(self.labels[idx]), dtype=torch.long),
            "image_key": self.image_keys[idx],
            "image_id": self.image_keys[idx].split("::")[-1],
            "cohort": self.cohort,
            "patient_key": self.patient_keys[idx],
            "patient_identity_status": "legacy_unverified",
        }
        if self.patches is not None:
            item["local_patches"] = torch.from_numpy(self.patches[idx].copy())
            item["patch_mask"] = torch.ones(self.patches.shape[1], dtype=torch.bool)
        return item


class ManifestDualBranchAdapter(Dataset):
    """Wraps FundusDualBranchDataset to expose canonical image_key/patient_key/cohort contract fields."""

    def __init__(self, df: pd.DataFrame, split: str = "train", max_patches_eval: int = 256) -> None:
        self.df = df.reset_index(drop=True)
        self.inner = FundusDualBranchDataset(
            records=self.df.assign(
                dataset_key=self.df["cohort"],
                diagnosis=self.df["y_true"],
                native_path=self.df["runtime_path"],
            ),
            split=split,
            max_patches_eval=max_patches_eval,
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        out = self.inner[idx]
        row = self.df.iloc[idx]
        out["image_key"] = str(row["image_key"])
        out["image_id"] = str(row["image_id"])
        out["cohort"] = str(row["cohort"])
        out["patient_key"] = str(row["patient_key"])
        out["patient_identity_status"] = str(row["patient_identity_status"])
        return out


def pad_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate variable-K local patch bags deterministically."""
    out: Dict[str, Any] = {
        "global_img": torch.stack([b["global_img"] for b in batch], dim=0),
        "label": torch.stack([b["label"] for b in batch], dim=0),
        "image_key": [b["image_key"] for b in batch],
        "image_id": [b["image_id"] for b in batch],
        "cohort": [b["cohort"] for b in batch],
        "patient_key": [b["patient_key"] for b in batch],
        "patient_identity_status": [b["patient_identity_status"] for b in batch],
    }
    if "local_patches" in batch[0]:
        max_k = max(b["local_patches"].shape[0] for b in batch)
        c, h, w = batch[0]["local_patches"].shape[1:]
        padded = torch.zeros((len(batch), max_k, c, h, w), dtype=batch[0]["local_patches"].dtype)
        masks = torch.zeros((len(batch), max_k), dtype=torch.bool)
        for i, b in enumerate(batch):
            k = b["local_patches"].shape[0]
            padded[i, :k] = b["local_patches"]
            masks[i, :k] = b["patch_mask"]
        out["local_patches"] = padded
        out["patch_mask"] = masks
    return out


def get_code_identity() -> str:
    """Compute SHA-256 fingerprint across core experiments/mlwa modules or standalone notebook code."""
    nb_sha = globals().get("NOTEBOOK_CODE_SHA256")
    if isinstance(nb_sha, str) and len(nb_sha) == 64 and nb_sha != "0" * 64:
        return nb_sha
    if "__file__" in globals():
        root = Path(__file__).resolve().parent
        if (root / "constants.py").is_file():
            h = hashlib.sha256()
            for p in sorted(root.glob("*.py")):
                h.update(p.name.encode("utf-8"))
                h.update(p.read_bytes())
            return h.hexdigest()
    return str(nb_sha or "standalone_notebook")


def run_smoke_training_job(
    experiment: str,
    config_id: str,
    model_spec: ModelSpec,
    objective_spec: ObjectiveSpec,
    output_dir: Path,
    fold_id: int = 0,
    seed_train: int = 0,
    run_id: str = "smoke_test_only",
) -> Dict[str, Any]:
    """Execute a bounded CPU TEST_ONLY smoke training unit using tiny synthetic fixtures."""
    cohort = CANONICAL_FOLD_TO_COHORT[fold_id]
    tiny_model_spec = ModelSpec(
        architecture_id="global_resnet50_v1" if model_spec.architecture_id == "global_resnet50_v1" else "dual_branch_mil_v1",
        head_type=model_spec.head_type,
        clm_link=model_spec.clm_link,
        pretrained=False,
        use_local_branch=False if model_spec.architecture_id == "global_resnet50_v1" else model_spec.use_local_branch,
        use_nonlocal=False if model_spec.architecture_id == "global_resnet50_v1" else False,
        use_quadrant_tokens=False if model_spec.architecture_id == "global_resnet50_v1" else False,
        use_cbam=False if model_spec.architecture_id == "global_resnet50_v1" else False,
        fusion_dim=model_spec.fusion_dim,
        dropout=0.1,
        eval_patch_chunk_size=2,
        preprocessing_id="TEST_ONLY_SYNTHETIC",
    )
    train_spec = TrainingSpec(
        epochs=2,
        batch_size=5,
        cosine_t_max=2,
        patience=2,
        amp_mode="none",
        sampling_policy="natural_source_train",
    )
    cfg = JournalExperimentConfig(
        study_id="TEST_ONLY_SMOKE",
        protocol_id="TEST_ONLY_SMOKE",
        run_id=run_id,
        experiment=experiment,
        config_id=config_id,
        fold_id=fold_id,
        cohort=cohort,
        seeds=SeedConfig(seed_train=seed_train),
        model=tiny_model_spec,
        objective=objective_spec,
        training=train_spec,
        is_test_only=True,
    )
    cfg.validate()

    include_patches = tiny_model_spec.architecture_id == "dual_branch_mil_v1"
    ds_tr = SyntheticDRDataset(n_samples=10, cohort="idrid", split_role="source_train", seed=101 + seed_train, include_patches=include_patches)
    ds_va = SyntheticDRDataset(n_samples=10, cohort="ddr", split_role="source_val", seed=202 + fold_id, include_patches=include_patches)
    streams = RNGStreams.from_seed_train(seed_train)
    gen = torch.Generator().manual_seed(streams.data_order_seed)
    tr_loader = DataLoader(ds_tr, batch_size=5, shuffle=True, generator=gen, collate_fn=pad_collate_fn)
    va_loader = DataLoader(ds_va, batch_size=5, shuffle=False, collate_fn=pad_collate_fn)

    model = JournalGradingModel(tiny_model_spec)
    initialize_shared_encoder_state(model, seed_train=seed_train)
    nat_counts = np.bincount(ds_tr.labels, minlength=5)
    objective = JournalObjective(objective_spec, natural_train_counts=nat_counts)

    return train_single_unit(
        cfg=cfg,
        model=model,
        objective=objective,
        source_train_loader=tr_loader,
        source_val_loader=va_loader,
        output_dir=output_dir,
        source_train_manifest_sha256=object_hash(ds_tr.image_keys),
        source_val_manifest_sha256=object_hash(ds_va.image_keys),
        code_sha256=get_code_identity(),
        plan_sha256="TEST_ONLY",
        device="cpu",
        loader_generator=gen,
        max_steps_per_epoch=2,
        resume=False,
    )


def prepare_real_fold_loaders(
    folds_dir: Path,
    images_root: Path,
    cfg: JournalExperimentConfig,
    batch_size: Optional[int] = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    patient_map: Optional[Path] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, np.ndarray, Dict[str, str], torch.Generator]:
    """Prepare source_train, source_val, and held-out target DataLoaders from verified manifests."""
    fold_id = cfg.fold_id
    cohort = cfg.cohort
    nat_tr_df, _ = build_natural_source_train(
        folds_dir, fold_id, patient_map=patient_map, images_root=images_root
    )
    va_df = read_manifest(
        folds_dir / f"fold_{fold_id}_{cohort}_val.csv",
        images_root=images_root,
        patient_map=patient_map,
        verify_files=True,
    )
    te_df = read_manifest(
        folds_dir / f"fold_{fold_id}_{cohort}_test.csv",
        images_root=images_root,
        patient_map=patient_map,
        verify_files=True,
    )

    natural_counts = np.array([(nat_tr_df["y_true"] == k).sum() for k in range(5)], dtype=np.int64)
    if cfg.training.sampling_policy == "quota_balanced":
        tr_df = read_manifest(
            folds_dir / f"fold_{fold_id}_{cohort}_train.csv",
            images_root=images_root,
            patient_map=patient_map,
            verify_files=True,
        )
    else:
        tr_df = nat_tr_df
        verify_images_readable(tr_df, check_decode=False)

    bs = batch_size or cfg.training.batch_size
    streams = RNGStreams.from_seed_train(cfg.seeds.seed_train)
    gen = torch.Generator().manual_seed(streams.data_order_seed)

    ds_tr = ManifestDualBranchAdapter(tr_df, split="train")
    ds_va = ManifestDualBranchAdapter(va_df, split="eval")
    ds_te = ManifestDualBranchAdapter(te_df, split="eval")

    dl_kwargs: Dict[str, Any] = {
        "num_workers": int(num_workers),
        "pin_memory": bool(pin_memory),
        "collate_fn": pad_collate_fn,
    }
    if int(num_workers) > 0:
        dl_kwargs["persistent_workers"] = True

    tr_loader = DataLoader(ds_tr, batch_size=bs, shuffle=True, generator=gen, **dl_kwargs)
    va_loader = DataLoader(ds_va, batch_size=bs, shuffle=False, **dl_kwargs)
    te_loader = DataLoader(ds_te, batch_size=bs, shuffle=False, **dl_kwargs)

    hashes = {
        "source_train": object_hash(tr_df["image_key"].tolist()),
        "source_val": object_hash(va_df["image_key"].tolist()),
        "target": object_hash(te_df["image_key"].tolist()),
    }
    return tr_loader, va_loader, te_loader, natural_counts, hashes, gen


def run_real_dataloader_sanity_check(
    folds_dir: Path,
    images_root: Path,
    folds: Sequence[int] = (4, 1),
    batch_size: int = 4,
    num_workers: int = 0,
    pin_memory: bool = False,
    patient_map: Optional[Path] = None,
) -> Dict[str, Any]:
    """Inspect one real batch per fold to confirm tensor geometry, labels, patch masks, and paths."""
    reports: List[Dict[str, Any]] = []
    for fid in folds:
        cohort = CANONICAL_FOLD_TO_COHORT[fid]
        cfg = JournalExperimentConfig(
            run_id="dataloader_sanity_check",
            experiment="PILOT",
            config_id="E2_D_clm_cloglog_nll_qwk",
            fold_id=fid,
            cohort=cohort,
            seeds=SeedConfig(seed_train=0),
            model=ModelSpec(head_type="clm", clm_link="cloglog", pretrained=False),
            objective=ObjectiveSpec(objective_id="clm_nll_qwk", use_qwk=True, target_qwk_weight=0.4, qwk_warmup_epochs=15),
            training=TrainingSpec(epochs=30, batch_size=batch_size, amp_mode="none"),
        )
        tr_loader, _, _, nat_counts, hashes, _ = prepare_real_fold_loaders(
            folds_dir=folds_dir,
            images_root=images_root,
            cfg=cfg,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            patient_map=patient_map,
        )
        batch = next(iter(tr_loader))
        g_img = batch["global_img"]
        l_patches = batch["local_patches"]
        p_mask = batch["patch_mask"]
        labels = batch["label"]

        if g_img.ndim != 4 or g_img.shape[1:] != (3, 512, 512) or g_img.dtype != torch.uint8:
            raise ValueError(f"Unexpected global_img tensor: shape={tuple(g_img.shape)}, dtype={g_img.dtype}")
        if l_patches.ndim != 5 or l_patches.shape[2:] != (3, 128, 128) or l_patches.dtype != torch.uint8:
            raise ValueError(f"Unexpected local_patches tensor: shape={tuple(l_patches.shape)}, dtype={l_patches.dtype}")
        if p_mask.ndim != 2 or p_mask.shape != l_patches.shape[:2] or p_mask.dtype != torch.bool:
            raise ValueError(f"Unexpected patch_mask tensor: shape={tuple(p_mask.shape)}, dtype={p_mask.dtype}")
        if not (p_mask.sum(dim=1) >= 1).all():
            raise ValueError(f"Fold {fid} batch contains image with zero valid MIL patches.")
        if not ((labels >= 0) & (labels <= 4)).all():
            raise ValueError(f"Fold {fid} batch contains label outside 0..4: {labels.tolist()}")

        valid_per_img = p_mask.sum(dim=1).tolist()
        tr_df = tr_loader.dataset.df
        key_to_path = dict(zip(tr_df["image_key"].astype(str), tr_df["runtime_path"].astype(str)))
        sample_paths = [key_to_path[k] for k in batch["image_key"][:2] if k in key_to_path]

        reports.append(
            {
                "fold_id": fid,
                "cohort": cohort,
                "global_img_shape": list(g_img.shape),
                "global_img_dtype": str(g_img.dtype),
                "local_patches_shape": list(l_patches.shape),
                "local_patches_dtype": str(l_patches.dtype),
                "patch_mask_shape": list(p_mask.shape),
                "valid_patches_per_image": [int(x) for x in valid_per_img],
                "padded_patch_slots": int(l_patches.shape[1]),
                "batch_labels": [int(x) for x in labels.tolist()],
                "natural_source_train_counts": [int(x) for x in nat_counts.tolist()],
                "sample_resolved_paths": sample_paths,
                "source_train_hash": hashes["source_train"],
            }
        )
    return {"status": "SANITY_OK", "folds_checked": list(folds), "batches": reports}


def get_vcpu_count() -> int:
    """Return effective vCPU count, honoring Linux cgroup CPU quota when present."""
    host_cpus = int(os.cpu_count() or 1)
    if platform.system().lower() == "linux":
        try:
            cg2 = Path("/sys/fs/cgroup/cpu.max")
            if cg2.is_file():
                parts = cg2.read_text(encoding="utf-8").strip().split()
                if len(parts) == 2 and parts[0] != "max":
                    quota = int(parts[0])
                    period = max(1, int(parts[1]))
                    if quota > 0:
                        return max(1, min(host_cpus, int(round(quota / float(period)))))
            q_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
            p_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
            if q_p.is_file() and p_p.is_file():
                quota = int(q_p.read_text(encoding="utf-8").strip())
                period = max(1, int(p_p.read_text(encoding="utf-8").strip()))
                if quota > 0:
                    return max(1, min(host_cpus, int(round(quota / float(period)))))
        except Exception:
            pass
    return host_cpus


def _read_linux_proc_stat_totals() -> Optional[Tuple[int, int]]:
    try:
        line = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0]
        parts = [int(x) for x in line.split()[1:]]
        idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
        total = sum(parts)
        return idle, total
    except Exception:
        return None


def _read_windows_system_times() -> Optional[Tuple[int, int]]:
    try:
        class _FILETIME(ctypes.Structure):
            _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

        def _ft_to_int(ft: _FILETIME) -> int:
            return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)

        k32 = ctypes.windll.kernel32
        k32.GetSystemTimes.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        k32.GetSystemTimes.restype = ctypes.c_int
        ft_idle, ft_kernel, ft_user = _FILETIME(), _FILETIME(), _FILETIME()
        ok = k32.GetSystemTimes(ctypes.byref(ft_idle), ctypes.byref(ft_kernel), ctypes.byref(ft_user))
        if not ok:
            return None
        idle = _ft_to_int(ft_idle)
        total = _ft_to_int(ft_kernel) + _ft_to_int(ft_user)
        return idle, total
    except Exception:
        return None


def sample_cpu_utilization_percent(interval_sec: float = 0.05) -> Dict[str, Any]:
    """Sample host CPU utilization percentage using stdlib/ctypes with zero extra dependencies."""
    vcpus = get_vcpu_count()
    sys_name = platform.system().lower()
    sleep_s = max(0.01, float(interval_sec))
    if sys_name == "linux":
        s1 = _read_linux_proc_stat_totals()
        time.sleep(sleep_s)
        s2 = _read_linux_proc_stat_totals()
        if s1 is not None and s2 is not None and s2[1] > s1[1]:
            d_idle = max(0, s2[0] - s1[0])
            d_tot = s2[1] - s1[1]
            pct = max(0.0, min(100.0, 100.0 * (1.0 - (d_idle / float(d_tot)))))
            return {"vcpu_count": vcpus, "cpu_util_percent": round(pct, 2), "method": "linux_proc_stat"}
    elif sys_name == "windows":
        s1 = _read_windows_system_times()
        time.sleep(sleep_s)
        s2 = _read_windows_system_times()
        if s1 is not None and s2 is not None and s2[1] > s1[1]:
            d_idle = max(0, s2[0] - s1[0])
            d_tot = s2[1] - s1[1]
            pct = max(0.0, min(100.0, 100.0 * (1.0 - (d_idle / float(d_tot)))))
            return {"vcpu_count": vcpus, "cpu_util_percent": round(pct, 2), "method": "windows_get_system_times"}
    return {"vcpu_count": vcpus, "cpu_util_percent": None, "method": "unavailable"}


def _linux_pid_rss_mb(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return kb / 1024.0
    except Exception:
        pass
    return 0.0


def _linux_process_tree_pids(root_pid: int) -> List[int]:
    seen: List[int] = [root_pid]
    frontier: List[int] = [root_pid]
    for _ in range(64):
        if not frontier:
            break
        nxt: List[int] = []
        for pid in frontier:
            task_dir = Path(f"/proc/{pid}/task")
            if not task_dir.is_dir():
                continue
            for tid_dir in task_dir.iterdir():
                ch_file = tid_dir / "children"
                if ch_file.is_file():
                    try:
                        for tok in ch_file.read_text(encoding="utf-8").split():
                            cpid = int(tok)
                            if cpid not in seen:
                                seen.append(cpid)
                                nxt.append(cpid)
                    except Exception:
                        pass
        frontier = nxt
    return seen


def sample_host_ram_mb() -> Dict[str, Any]:
    """Return process RSS, process-tree RSS, and host system RAM metrics in MB."""
    sys_name = platform.system().lower()
    pid = os.getpid()
    if sys_name == "linux":
        proc_rss = _linux_pid_rss_mb(pid)
        tree_pids = _linux_process_tree_pids(pid)
        tree_rss = sum(_linux_pid_rss_mb(p) for p in tree_pids)
        tot_mb: Optional[float] = None
        avail_mb: Optional[float] = None
        used_mb: Optional[float] = None
        try:
            kv: Dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                parts = line.split(":")
                if len(parts) == 2:
                    kv[parts[0].strip()] = int(parts[1].strip().split()[0])
            if "MemTotal" in kv:
                tot_mb = kv["MemTotal"] / 1024.0
            if "MemAvailable" in kv:
                avail_mb = kv["MemAvailable"] / 1024.0
            if tot_mb is not None and avail_mb is not None:
                used_mb = max(0.0, tot_mb - avail_mb)
        except Exception:
            pass
        return {
            "process_rss_mb": round(proc_rss, 2),
            "process_tree_rss_mb": round(max(proc_rss, tree_rss), 2),
            "process_tree_count": len(tree_pids),
            "system_ram_used_mb": round(used_mb, 2) if used_mb is not None else None,
            "system_ram_total_mb": round(tot_mb, 2) if tot_mb is not None else None,
            "system_ram_available_mb": round(avail_mb, 2) if avail_mb is not None else None,
        }
    if sys_name == "windows":
        proc_rss = 0.0
        tot_mb = None
        avail_mb = None
        used_mb = None
        try:
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                proc_rss = float(pmc.WorkingSetSize) / (1024.0 * 1024.0)

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            k32.GlobalMemoryStatusEx.argtypes = [ctypes.c_void_p]
            k32.GlobalMemoryStatusEx.restype = ctypes.c_int
            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(ms)
            if k32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                tot_mb = float(ms.ullTotalPhys) / (1024.0 * 1024.0)
                avail_mb = float(ms.ullAvailPhys) / (1024.0 * 1024.0)
                used_mb = max(0.0, tot_mb - avail_mb)
        except Exception:
            pass
        return {
            "process_rss_mb": round(proc_rss, 2),
            "process_tree_rss_mb": round(proc_rss, 2),
            "process_tree_count": 1,
            "system_ram_used_mb": round(used_mb, 2) if used_mb is not None else None,
            "system_ram_total_mb": round(tot_mb, 2) if tot_mb is not None else None,
            "system_ram_available_mb": round(avail_mb, 2) if avail_mb is not None else None,
        }
    return {
        "process_rss_mb": 0.0,
        "process_tree_rss_mb": 0.0,
        "process_tree_count": 1,
        "system_ram_used_mb": None,
        "system_ram_total_mb": None,
        "system_ram_available_mb": None,
    }


def query_gpu_telemetry() -> Dict[str, Any]:
    """Query CUDA peak memory and best-effort nvidia-smi GPU utilization percent."""
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    alloc_peak = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if cuda_ok else None
    res_peak = float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)) if cuda_ok else None
    gpu_util: Optional[float] = None
    mem_used: Optional[float] = None
    mem_total: Optional[float] = None
    method = "torch_cuda_only" if cuda_ok else "no_cuda"
    if cuda_ok:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
                stderr=subprocess.DEVNULL,
            ).strip()
            first = out.splitlines()[0] if out else ""
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 3:
                gpu_util = float(parts[0])
                mem_used = float(parts[1])
                mem_total = float(parts[2])
                method = "torch_cuda_and_nvidia_smi"
        except Exception:
            pass
    return {
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "gpu_util_percent": round(gpu_util, 2) if gpu_util is not None else None,
        "gpu_mem_used_mb": round(mem_used, 2) if mem_used is not None else None,
        "gpu_mem_total_mb": round(mem_total, 2) if mem_total is not None else None,
        "torch_allocated_peak_mb": round(alloc_peak, 2) if alloc_peak is not None else None,
        "torch_reserved_peak_mb": round(res_peak, 2) if res_peak is not None else None,
        "query_method": method,
    }


def estimate_unit_storage_mb(
    arch_id: str,
    n_epochs: int = 30,
    n_val_images: int = 8000,
    n_target_images: int = 10000,
    feature_dim: int = 512,
) -> Dict[str, Any]:
    """Deterministic analytical storage estimate per completed training unit (in MB)."""
    params_m = 24.6 if arch_id == "global_resnet50_v1" else 52.0
    ckpt_best_mb = params_m * 4.0
    ckpt_last_mb = params_m * 12.0
    val_epochs_mb = (max(1, int(n_epochs)) * max(1, int(n_val_images)) * 140.0) / (1024.0 * 1024.0)
    z_cache_mb = ((max(1, int(n_val_images)) + max(1, int(n_target_images))) * int(feature_dim) * 4.0) / (1024.0 * 1024.0)
    final_preds_mb = ((max(1, int(n_val_images)) + max(1, int(n_target_images))) * 180.0) / (1024.0 * 1024.0)
    provenance_mb = 1.0
    total_mb = ckpt_best_mb + ckpt_last_mb + val_epochs_mb + z_cache_mb + final_preds_mb + provenance_mb
    return {
        "arch_id": arch_id,
        "checkpoint_best_mb": round(ckpt_best_mb, 2),
        "checkpoint_last_mb": round(ckpt_last_mb, 2),
        "source_val_epochs_mb": round(val_epochs_mb, 2),
        "feature_cache_z_mb": round(z_cache_mb, 2),
        "final_predictions_mb": round(final_preds_mb, 2),
        "provenance_json_mb": round(provenance_mb, 2),
        "estimated_unit_storage_mb": round(total_mb, 2),
        "estimation_basis": "analytical_formula_pending_measured_serialization",
    }


def build_diagnostic_sweep_configs(
    base_cfg: JournalExperimentConfig,
    sweep_pairs: Sequence[Tuple[int, int]],
) -> List[Dict[str, Any]]:
    """Build non-mutating diagnostic (batch_size, num_workers) sweep configs from a production config."""
    out: List[Dict[str, Any]] = []
    for bs, nw in sweep_pairs:
        bs_i = int(bs)
        nw_i = int(nw)
        if bs_i <= 0 or nw_i < 0:
            raise ValueError(f"Invalid diagnostic sweep pair (batch_size={bs_i}, num_workers={nw_i}).")
        cloned_train = replace(base_cfg.training, batch_size=bs_i)
        cloned_cfg = replace(
            base_cfg,
            run_id=f"{base_cfg.run_id}__diag_bs{bs_i}_nw{nw_i}",
            training=cloned_train,
            is_test_only=True,
        )
        cloned_cfg.validate()
        out.append(
            {
                "batch_size": bs_i,
                "num_workers": nw_i,
                "config": cloned_cfg,
                "diagnostic_only": True,
                "production_batch_size": int(base_cfg.training.batch_size),
            }
        )
    return out
