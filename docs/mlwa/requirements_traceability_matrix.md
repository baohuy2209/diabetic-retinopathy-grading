# MLWA Journal Extension — Requirements Traceability Matrix

**Generated**: `2026-12-05`  
**Machine-Readable Source**: [requirements_traceability_matrix.csv](file:///d:/Github/diabetic-retinopathy-grading/docs/mlwa/requirements_traceability_matrix.csv)  
**Primary Specification**: `G-12.10.26.pdf` (§4.3, §5.2–§5.5, §6, §7.1–§7.5, §9, Appendix B) & [analysis_plan.md](file:///d:/Github/diabetic-retinopathy-grading/docs/mlwa/analysis_plan.md) (`status: DRAFT`)

---

## Status Taxonomy (Strictly Separated)

1. **Implemented**: Code modules, interfaces, and guardrails exist in `experiments/mlwa/` and standalone notebooks `06`–`15`.
2. **Smoke-Tested**: Exercised end-to-end on CPU using `TEST_ONLY` synthetic fixtures in clean-kernel execution or `pytest`.
3. **Benchmarked**: Profiled on target hardware (`resource_benchmark` mode) with measured VRAM, GPU%, CPU%, vCPU, RAM, DataLoader latency, throughput, and storage estimates.
4. **Production-Completed**: Executed on full real LODO/pooled assets under a **frozen** `analysis_plan.md` + `analysis_plan.lock.json`.
5. **Scientifically Validated**: Statistical/hypothesis conclusions audited and verified without unresolved protocol blockers or discrepancies.

---

## Traceability Table Across All 11 Experimental Groups + Section 4.3 Diagnostic Checks

| Req ID | Group | PDF Ref | Entry Point | Implemented | Smoke-Tested | Benchmarked | Production | Scientific Status | GPU Runs | Notes / Blockers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `REQ-P0` | Historical P0 LODO Replay (`V2`, `V3`, `seed=42`) | §4, §7.1 | `00_P0_historical_reproduction.*` | Implemented | Verified | Historical Done | Complete (`DIAGNOSTIC`) | Diagnostic Anchored (`118/192` pass) | 0 new | `G0_STATUS=DIAGNOSTIC` (74 discrepancies); downstream anchors on `pred_native` |
| `REQ-SEC43` | Section 4.3 Historical Diagnostic Checks (`A`–`G`, Within-1, Figures) | §4.3 | `03_*`, `04_*`, `05_*` | Implemented | Verified | CPU Only | Complete (CPU) | Validated (`Analysis C` partial) | 0 | Archived NPZs omit image IDs -> per-image agreement `NOT_ESTIMABLE` |
| `REQ-POOLED` | Historical Five-Head Pooled Replay | §4, §7.1 | `10_pooled_heads_completion.ipynb` | Implemented | Smoke-Tested | Pending (`NB10`) | Blocked (`PENDING_ASSETS`) | Blocked | 0 train | Local files are `epoch=1` smoke checkpoints (`val_qwk=0.0`) |
| `REQ-E0` | E0 Decision Layer (CIBD & Bayes Decoders) | §5.2, §7.1 | `01_E0_*` / `11_journal_decoders_and_probes.ipynb` | Implemented | Smoke-Tested | CPU Only | Legacy Complete / Journal Ready | Legacy Validated (`NOT_ESTIMABLE` patient CIs) | 0 | Grouping-key bootstrap provided separately (`2,000` reps, `seed=42`) |
| `REQ-E1` | E1 Linear Probes (`z_nominal`, `z_ordinal`, `s_ordinal` + controls) | §5.3, §7.1 | `02_E1_*` / `11_journal_decoders_and_probes.ipynb` | Implemented | Smoke-Tested | CPU Only | Legacy Complete / Journal Ready | Legacy Validated (`s_v3 > z_v3`) | 0 | `s_v3=54.09% > z_v3=51.09%`; QWK selection preserves ordering (`53.25% > 51.20%`) |
| `REQ-E2` | E2 Controlled 2×2 Factorial (`Cells A–D`) | §5.4, §7.1 | `07_E2_factorial_training.ipynb` | Implemented | Smoke-Tested | `PENDING_GPU_BENCHMARK` | Not Started | Pending GPU Runs | 72 | Optional fallback (`72` Global ResNet-50 + `24`/`36` confirm) audited in Scenario D |
| `REQ-E2B` | E2b CLM Link Ablation (`logit` vs `cloglog`) | §5.4, §7.1 | `08_E2b_link_ablation.ipynb` | Implemented | Smoke-Tested | `PENDING_GPU_BENCHMARK` | Not Started | Pending GPU Runs | 18 | Reuses 18 `E2-D` (`cloglog`) runs |
| `REQ-E3` | E3 Bounded Residual Correction (`H3` Gated) | §6, §7.1 | `12_E3_bounded_residual.ipynb` | Implemented | Smoke-Tested | Gated (H3 Closed) | `SKIPPED_GATE_NOT_MET` | Blocked by H3 Gate | 0 | Head-only on cached `z.npy`; unlocks only if journal E1 reverses legacy ordering |
| `REQ-E4` | E4 Mandatory Imbalance Baselines (`Cui`, `Menon`) | §5.5, App. B | `09_E4_imbalance_baselines.ipynb` | Implemented | Smoke-Tested | `PENDING_GPU_BENCHMARK` | Not Started | Pending E4 Option Approval | 36 | Softmax-vs-CLM (`Appendix B`) ambiguity documented with Options A–D |
| `REQ-E4-GALDRAN` | E4 Optional Galdran CSR (MICCAI 2020) | §7.2 | `09_E4_imbalance_baselines.ipynb` | Implemented (Opt-In) | Smoke-Tested | `PENDING_GPU_BENCHMARK` | Disabled by Default | Equation Verified; Untrained | 18 | Verified against `arXiv:2010.00291` & `agaldran/cost_sensitive_loss_classification` |
| `REQ-E4-EXPMSE` | E4 Optional Stelter `exp_MSE` (NLDL 2026) | §7.2 | `experiments/mlwa/config.py`, `NB09` | **Blocked (`BLOCKED_BY_REFERENCE`)** | Fail-Closed Refusal Verified | Blocked | Blocked | Blocked (`7` Missing Spec Details) | 18 (Blocked) | `Trustworthy-AI-UU-NKI/Ordinal-DR-Grading: utils/losses.py` unavailable offline |
| `REQ-E5` | E5 Unlabelled Prior Adaptation (Saerens EM, BBSE) | §7.4 | `13_E5_unlabelled_prior_adaptation.ipynb` | Implemented (Opt-In) | Smoke-Tested | CPU Only | Disabled by Default | Pending Production Outputs | 0 | Outputs strictly segregated as `TRANSDUCTIVE_ADAPTATION` |
| `REQ-E6` | E6 External Ordinal Generality (`G2` Gate) | §7.5 | `14_E6_generality.ipynb` | Implemented (Gate-Only) | Smoke-Tested | Conditional | `GATE_ONLY_AWAITING_SCIENTIFIC_SPEC` | Pending G2 & Protocol Spec | 0 | No weight/data scraping until G2 opens |
| `REQ-STATS` | Confirmatory Statistics, Uncertainty & Reports | §4, §9 | `15_journal_reports.ipynb` | Implemented | Smoke-Tested | CPU Only | Ready for E2/E4 | Ready | 0 | Computes 3-seed equal-cohort SDs, pairwise CIs, `n=6` Wilcoxon |
