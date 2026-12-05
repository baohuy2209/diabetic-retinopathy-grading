"""Machine-readable experiment registry and expanded job matrix builder (unique jobs & reuse map)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from experiments.mlwa.constants import (
    COHORT_ORDER,
    STATUS_COMPLETE,
    STATUS_DIAGNOSTIC_REPLAY,
    STATUS_PENDING_ASSETS,
    STATUS_PLANNED,
    STATUS_SKIPPED_GATE_NOT_MET,
)


def build_expanded_job_matrix(
    include_fallback: bool = False,
    seeds: Sequence[int] = (0, 1, 2),
    confirm_seeds: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    """Enumerate every unique training/evaluation job with explicit reuse links and priority tier."""
    rows: List[Dict[str, Any]] = []
    confirm_seed_list = tuple(confirm_seeds) if confirm_seeds is not None else tuple(seeds)

    def _add_lodo_jobs(
        experiment: str,
        config_id: str,
        priority: str,
        arch_tier: str,
        head_type: str,
        objective_id: str,
        clm_link: str,
        reuses_config_id: str = "",
        status: str = STATUS_PLANNED,
        job_seeds: Optional[Sequence[int]] = None,
    ) -> None:
        use_seeds = tuple(job_seeds) if job_seeds is not None else tuple(seeds)
        for fold_id, cohort in enumerate(COHORT_ORDER):
            for seed in use_seeds:
                rows.append(
                    {
                        "job_id": f"{config_id}__f{fold_id}_{cohort}__s{seed}",
                        "experiment": experiment,
                        "config_id": config_id,
                        "priority": priority,
                        "architecture_tier": arch_tier,
                        "head_type": head_type,
                        "objective_id": objective_id,
                        "clm_link": clm_link,
                        "fold_id": fold_id,
                        "cohort": cohort,
                        "seed_train": int(seed),
                        "reuses_config_id": reuses_config_id,
                        "is_unique_training_job": (reuses_config_id == ""),
                        "compute_type": "gpu_train",
                        "status": status,
                    }
                )

    # Pilots (smallest natural source_train fold 4 eyepacs, largest fold 1 idrid)
    for fid, c in [(4, "eyepacs"), (1, "idrid")]:
        rows.append(
            {
                "job_id": f"PILOT__{c}__s0",
                "experiment": "PILOT",
                "config_id": "E2_D_clm_cloglog_nll_qwk",
                "priority": "mandatory_preflight",
                "architecture_tier": "primary_dual_branch",
                "head_type": "clm",
                "objective_id": "clm_nll_qwk",
                "clm_link": "cloglog",
                "fold_id": fid,
                "cohort": c,
                "seed_train": 0,
                "reuses_config_id": "",
                "is_unique_training_job": False,
                "compute_type": "gpu_profile",
                "status": STATUS_PLANNED,
            }
        )

    # E2 Mandatory 2x2 factorial (4 x 6 x 3 = 72 unique runs)
    _add_lodo_jobs("E2", "E2_A_softmax_ce", "mandatory", "primary_dual_branch", "softmax", "softmax_ce", "none")
    _add_lodo_jobs("E2", "E2_B_softmax_ce_qwk", "mandatory", "primary_dual_branch", "softmax", "softmax_ce_qwk", "none")
    _add_lodo_jobs("E2", "E2_C_clm_cloglog_nll", "mandatory", "primary_dual_branch", "clm", "clm_nll", "cloglog")
    _add_lodo_jobs("E2", "E2_D_clm_cloglog_nll_qwk", "mandatory", "primary_dual_branch", "clm", "clm_nll_qwk", "cloglog")

    # E2b Recommended Link Ablation (+18 unique runs; D reused)
    _add_lodo_jobs("E2b", "E2b_clm_logit_nll_qwk", "recommended", "primary_dual_branch", "clm", "clm_nll_qwk", "logit")

    # E4 Mandatory Imbalance Baselines (+36 unique runs; A reused)
    _add_lodo_jobs("E4", "E4_cui_cb_ce", "mandatory", "primary_dual_branch", "softmax", "cui_cb_ce", "none")
    _add_lodo_jobs("E4", "E4_menon_logit_adj_ce", "mandatory", "primary_dual_branch", "softmax", "menon_logit_adj_ce", "none")

    # E4 Optional Supplementary comparators (disabled by default; exp_mse quarantined as BLOCKED_BY_REFERENCE)
    _add_lodo_jobs("E4_supp", "E4_galdran_csr_ce", "recommended_optional", "primary_dual_branch", "softmax", "galdran_cost_sensitive_ce", "none")

    if include_fallback:
        _add_lodo_jobs("E2_fallback", "E2_FB_A_softmax_ce", "fallback", "global_resnet50_v1", "softmax", "softmax_ce", "none")
        _add_lodo_jobs("E2_fallback", "E2_FB_B_softmax_ce_qwk", "fallback", "global_resnet50_v1", "softmax", "softmax_ce_qwk", "none")
        _add_lodo_jobs("E2_fallback", "E2_FB_C_clm_cloglog_nll", "fallback", "global_resnet50_v1", "clm", "clm_nll", "cloglog")
        _add_lodo_jobs("E2_fallback", "E2_FB_D_clm_cloglog_nll_qwk", "fallback", "global_resnet50_v1", "clm", "clm_nll_qwk", "cloglog")
        _add_lodo_jobs(
            "E2_fallback_confirm",
            "E2_FB_CONFIRM_V2",
            "fallback",
            "primary_dual_branch",
            "softmax",
            "softmax_ce",
            "none",
            job_seeds=confirm_seed_list,
        )
        _add_lodo_jobs(
            "E2_fallback_confirm",
            "E2_FB_CONFIRM_V3",
            "fallback",
            "primary_dual_branch",
            "clm",
            "clm_nll_qwk",
            "cloglog",
            job_seeds=confirm_seed_list,
        )

    return pd.DataFrame(rows)


def audit_historical_seed42_compatibility() -> Dict[str, Any]:
    """Formal audit proving historical DMIP seed=42 checkpoints cannot substitute for confirmation seeds."""
    return {
        "verdict": "INCOMPATIBLE_WITH_CONFIRMATION_SEEDS",
        "historical_seed": 42,
        "journal_seeds": [0, 1, 2],
        "historical_seed42_reusable": False,
        "mismatches": [
            {
                "key": "sampling_policy",
                "historical_dmip_seed42": "quota_balanced (fold_*_train.csv balanced subsets)",
                "mlwa_journal_protocol": "natural_source_train (patient-grouped 85/15 natural prevalence)",
            },
            {
                "key": "objective_and_clm_numerics",
                "historical_dmip_seed42": "legacy CLM clamp(-10, 4) and patched QWK schedule (1.2 -> 0.4)",
                "mlwa_journal_protocol": "FP32 -expm1(-exp(u)) cloglog and symmetric 15-epoch linear QWK warmup (0.0 -> 0.4)",
            },
            {
                "key": "per_epoch_source_val_and_g0",
                "historical_dmip_seed42": "missing per-epoch source_val probabilities; P0 replay G0_STATUS=DIAGNOSTIC (118 PASS / 74 DISCREPANCY of 192 checks)",
                "mlwa_journal_protocol": "per-epoch source_val probabilities saved after every epoch for post-hoc selection studies",
            },
            {
                "key": "architecture_and_shared_init",
                "historical_dmip_seed42": "legacy fusion_layer attribute without shared initial encoder+fusion SHA-256 across paired cells",
                "mlwa_journal_protocol": "JournalDualBranchEncoder with identical verified shared encoder+fusion SHA-256 per (fold_id, seed_train)",
            },
        ],
    }


def build_workload_scenarios() -> Dict[str, Any]:
    """Build non-fabricated Scenarios A-D plus separate non-training workload categories."""
    df_default = build_expanded_job_matrix(include_fallback=True, seeds=(0, 1, 2), confirm_seeds=(0, 1, 2))
    df_sec73 = build_expanded_job_matrix(include_fallback=True, seeds=(0, 1, 2), confirm_seeds=(0, 1))

    e2_runs = int(len(df_default[df_default["experiment"] == "E2"]))
    e2b_runs = int(len(df_default[df_default["experiment"] == "E2b"]))
    e4_mandatory_runs = int(len(df_default[df_default["experiment"] == "E4"]))
    e4_galdran_runs = int(len(df_default[df_default["config_id"] == "E4_galdran_csr_ce"]))
    e4_expmse_blocked_runs = 18
    fb_global_runs = int(len(df_default[df_default["experiment"] == "E2_fallback"]))
    fb_confirm_2seed_runs = int(len(df_sec73[df_sec73["experiment"] == "E2_fallback_confirm"]))
    fb_confirm_3seed_runs = int(len(df_default[df_default["experiment"] == "E2_fallback_confirm"]))

    return {
        "schema": "mlwa_workload_inventory_v1",
        "benchmark_basis": "NOT_YET_BENCHMARKED_ON_TARGET_GPU",
        "cost_policy": "NO_FABRICATED_GPU_HOURS_OR_USD",
        "training_scenarios": {
            "scenario_a_minimal_core": {
                "label": "Scenario A — Minimal Core (E2 + E4 Mandatory)",
                "components": {
                    "E2_2x2_factorial_primary": e2_runs,
                    "E4_mandatory_softmax_cui_menon": e4_mandatory_runs,
                },
                "reused_runs": {"E2_A_softmax_ce_reused_by_E4": 18},
                "unique_gpu_training_runs": e2_runs + e4_mandatory_runs,
                "executable_now_runs": e2_runs + e4_mandatory_runs,
                "blocked_by_reference_runs": 0,
                "gpu_hours_estimate": "PENDING_GPU_BENCHMARK",
                "estimated_cost_usd": "PENDING_GPU_BENCHMARK",
            },
            "scenario_b_recommended": {
                "label": "Scenario B — Recommended (E2 + E2b + E4 Mandatory)",
                "components": {
                    "E2_2x2_factorial_primary": e2_runs,
                    "E2b_clm_logit_ablation": e2b_runs,
                    "E4_mandatory_softmax_cui_menon": e4_mandatory_runs,
                },
                "reused_runs": {"E2_A_reused_by_E4": 18, "E2_D_reused_by_E2b": 18},
                "unique_gpu_training_runs": e2_runs + e2b_runs + e4_mandatory_runs,
                "executable_now_runs": e2_runs + e2b_runs + e4_mandatory_runs,
                "blocked_by_reference_runs": 0,
                "gpu_hours_estimate": "PENDING_GPU_BENCHMARK",
                "estimated_cost_usd": "PENDING_GPU_BENCHMARK",
            },
            "scenario_c_extended": {
                "label": "Scenario C — Extended (Scenario B + Optional Distance-Aware E4 Baselines)",
                "components": {
                    "E2_2x2_factorial_primary": e2_runs,
                    "E2b_clm_logit_ablation": e2b_runs,
                    "E4_mandatory_softmax_cui_menon": e4_mandatory_runs,
                    "E4_optional_galdran_csr_ce": e4_galdran_runs,
                    "E4_optional_exp_mse_BLOCKED_BY_REFERENCE": e4_expmse_blocked_runs,
                },
                "unique_gpu_training_runs": e2_runs + e2b_runs + e4_mandatory_runs + e4_galdran_runs + e4_expmse_blocked_runs,
                "executable_now_runs": e2_runs + e2b_runs + e4_mandatory_runs + e4_galdran_runs,
                "blocked_by_reference_runs": e4_expmse_blocked_runs,
                "blocked_note": "Stelter et al. (NLDL 2026) exp_MSE (+18 runs) is BLOCKED_BY_REFERENCE until primary equation/code is verified.",
                "gpu_hours_estimate": "PENDING_GPU_BENCHMARK",
                "estimated_cost_usd": "PENDING_GPU_BENCHMARK",
            },
            "scenario_d_fallback": {
                "label": "Scenario D — Computational Fallback (Global ResNet-50 + Full-Arch Confirmation)",
                "components": {
                    "E2_fallback_global_resnet50": fb_global_runs,
                    "E2_fallback_confirm_2seed_sec73": fb_confirm_2seed_runs,
                    "E2_fallback_confirm_3seed_plan31": fb_confirm_3seed_runs,
                },
                "unique_gpu_training_runs_sec73_2seed": fb_global_runs + fb_confirm_2seed_runs,
                "unique_gpu_training_runs_plan31_3seed": fb_global_runs + fb_confirm_3seed_runs,
                "historical_seed42_reusable": False,
                "historical_seed42_verdict": "INCOMPATIBLE_WITH_CONFIRMATION_SEEDS",
                "gpu_hours_estimate": "PENDING_GPU_BENCHMARK",
                "estimated_cost_usd": "PENDING_GPU_BENCHMARK",
            },
        },
        "non_training_categories": {
            "inference_and_feature_extraction": {
                "description": "Per-checkpoint target/source_val inference, probability caching, and 512-D latent feature extraction (z.npy) + pooled 5-head replay (PENDING_ASSETS).",
                "notebooks": ["06_journal_preflight_and_pilot.ipynb", "07..09 (post-train eval)", "10_pooled_heads_completion.ipynb"],
                "compute_device": "GPU preferred (CPU fallback possible for small caches)",
                "gpu_hours_estimate": "PENDING_GPU_BENCHMARK",
                "estimated_cost_usd": "PENDING_GPU_BENCHMARK",
            },
            "head_only_training_e3": {
                "description": "E3 Bounded Residual Correction (BRC) on frozen 512-D latent z — strictly gated by H3 (currently SKIPPED_GATE_NOT_MET).",
                "notebooks": ["12_E3_bounded_residual.ipynb"],
                "compute_device": "CPU or lightweight GPU (cached z.npy)",
                "gate_status": STATUS_SKIPPED_GATE_NOT_MET,
                "gpu_hours_estimate": "PENDING_GPU_BENCHMARK",
                "estimated_cost_usd": "PENDING_GPU_BENCHMARK",
            },
            "statistical_and_cpu_analyses_e0_e1_e5_reports": {
                "description": "Journal E0 decoders/CIBD, E1 linear probes + permutation controls, opt-in E5 Saerens EM/BBSE, hierarchical aggregation, bootstrap CIs, and manuscript reports.",
                "notebooks": [
                    "11_journal_decoders_and_probes.ipynb",
                    "13_E5_unlabelled_prior_adaptation.ipynb",
                    "15_journal_reports.ipynb",
                ],
                "compute_device": "CPU-only (no GPU training)",
                "gpu_hours_estimate": "PENDING_GPU_BENCHMARK",
                "estimated_cost_usd": "PENDING_GPU_BENCHMARK",
            },
            "conditional_or_gated_e6": {
                "description": "E6 External Ordinal Generality (gated by G2; currently GATE_ONLY_AWAITING_SCIENTIFIC_SPEC).",
                "notebooks": ["14_E6_generality.ipynb"],
                "compute_device": "Conditional (not allocated until G2 opens and external spec approved)",
                "gate_status": "GATE_ONLY_AWAITING_SCIENTIFIC_SPEC",
                "gpu_hours_estimate": "PENDING_GPU_BENCHMARK",
                "estimated_cost_usd": "PENDING_GPU_BENCHMARK",
            },
        },
    }


def build_experiment_registry(include_fallback: bool = False) -> Dict[str, Any]:
    df = build_expanded_job_matrix(include_fallback=include_fallback)
    summary_counts = {
        "e2_mandatory_unique_jobs": int(len(df[df["experiment"] == "E2"])),
        "e2b_recommended_unique_jobs": int(len(df[df["experiment"] == "E2b"])),
        "e4_mandatory_unique_jobs": int(len(df[df["experiment"] == "E4"])),
        "e4_supp_optional_jobs": int(len(df[df["experiment"] == "E4_supp"])),
        "e4_blocked_by_reference_jobs": 18,
        "pilot_jobs": int(len(df[df["experiment"] == "PILOT"])),
        "total_mandatory_primary_gpu_jobs": int(len(df[(df["priority"] == "mandatory") & df["is_unique_training_job"]])),
    }
    return {
        "schema": "mlwa_experiment_registry_v1",
        "counts": summary_counts,
        "verified_optional_baselines": {
            "galdran_cost_sensitive_ce": {
                "status": "VERIFIED_OPT_IN_DISABLED_BY_DEFAULT",
                "reference": "Galdran et al. (MICCAI 2020, arXiv:2010.00291)",
                "official_repo": "agaldran/cost_sensitive_loss_classification",
                "planned_runs": 18,
                "supports_normalize_cost": True,
            }
        },
        "blocked_optional_baselines": {
            "exp_mse": {
                "status": "BLOCKED_BY_REFERENCE",
                "reference": "Stelter et al. (NLDL 2026, PMLR Vol. 307, pp. 388-414)",
                "official_repo": "Trustworthy-AI-UU-NKI/Ordinal-DR-Grading (utils/losses.py)",
                "planned_runs_if_unblocked": 18,
                "blocked_reason": "Verbatim equation and raw utils/losses.py unavailable offline; secondary summaries conflict.",
            }
        },
        "fallback_audit": audit_historical_seed42_compatibility(),
        "workload_scenarios": build_workload_scenarios(),
        "legacy_completed": {
            "P0_LODO": {"status": STATUS_DIAGNOSTIC_REPLAY, "run_dir": "result/p0_fp32_main_lodo_v1", "seed": 42},
            "P0_POOLED_5HEADS": {"status": STATUS_PENDING_ASSETS, "reason": "Missing trained 25-epoch checkpoints (local files are epoch=1 smoke)"},
            "E0_LEGACY": {"status": STATUS_COMPLETE, "run_dir": "result/p0_fp32_main_lodo_v1_e0_resume_v2"},
            "E1_LEGACY": {"status": STATUS_COMPLETE, "run_dir": "result/p0_fp32_main_lodo_v1_e1_resume_v2"},
        },
        "gated_or_opt_in_post_gpu": {
            "E3_BRC": {"status": STATUS_SKIPPED_GATE_NOT_MET, "reason": "Legacy E1 s_v3 (0.5409) > z_v3 (0.5109); awaits journal E1 multi-seed check."},
            "E5_PRIOR_ADAPTATION": {"status": "OPT_IN_CPU", "flag": "--enable-e5"},
            "E6_GENERALITY": {"status": STATUS_SKIPPED_GATE_NOT_MET, "flag": "--enable-e6"},
        },
    }


def write_registry_artifacts(docs_dir: Path) -> Tuple[Path, Path]:
    docs_dir = Path(docs_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)
    reg = build_experiment_registry(include_fallback=False)
    reg_path = docs_dir / "experiment_registry.json"
    reg_path.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    jm = build_expanded_job_matrix(include_fallback=True)
    jm_path = docs_dir / "job_matrix.csv"
    jm.to_csv(jm_path, index=False)
    return reg_path, jm_path
