"""Canonical constants, status codes, and portable environment resolution for MLWA journal experiments."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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
