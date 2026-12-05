# MLWA Experimental Architecture & Codebase Documentation — Index

**Audit Timestamp (UTC)**: `2026-12-05T14:25:47Z`  
**Repository Root**: `d:\Github\diabetic-retinopathy-grading`  
**Git Branch**: `main`  
**Git Commit**: `fd34a1d4bc7077de4d3f31bd2a38d8796fbf08fc` (working tree clean at audit start)  
**Scope**: Read-only, evidence-grounded technical documentation of all DMIP, Graduation Thesis, and MLWA Journal Extension architectures, data pipelines, training engines, evaluation statistics, notebook execution workflows, computational resource bottlenecks, fallback trade-offs, and cost models.

> [!IMPORTANT]
> **Audit Boundaries**: This documentation suite describes the codebase **as actually implemented** at commit `fd34a1d4bc7077de4d3f31bd2a38d8796fbf08fc`. No production GPU training runs were launched, no scientific results were modified, and [`docs/mlwa/analysis_plan.md`](../analysis_plan.md) remains `DRAFT` (`analysis_plan.lock.json` is absent). All GPU-hour and USD cost numbers remain strictly `PENDING_GPU_BENCHMARK` until real CUDA hardware benchmarking completes.

---

## 1. Evidence Classification Taxonomy

Every technical claim across documents `00`–`19` and [`artifacts/`](artifacts/architecture_inventory.json) is tagged using one of eight strict evidence statuses:

| Status | Definition |
| --- | --- |
| `IMPLEMENTED` | Supported directly by authoritative Python/notebook source code in the repository |
| `TESTED` | Verified by automated unit/integration tests (`tests/`) or static checks |
| `BENCHMARKED` | Supported by valid runtime hardware measurements (distinguishing CPU synthetic vs. CUDA GPU) |
| `EXECUTED` | Supported by completed experiment outputs under `result/` or `outputs/` |
| `VALIDATED` | Meets the formal scientific or protocol acceptance gate (e.g., `G0`, `H3`, `G2`, or frozen lock) |
| `PLANNED` | Specified in [`docs/mlwa/analysis_plan.md`](../analysis_plan.md) or governance docs, not yet executed |
| `CONDITIONAL` | Execution depends on an explicit scientific gate (`H3`, `G2`, or opt-in flag) or supervisor decision |
| `UNKNOWN` | Insufficient offline evidence (e.g., Stelter `exp_MSE` equation, missing live CUDA GPU metrics) |

---

## 2. Recommended Reading Order

### 2.1 Supervisor & GPU-Rental Decision Priority Order
If you are deciding between **Primary Dual-Branch MIL (`Scenario A/B/C`)** and **Global ResNet-50 Fallback (`Scenario D`)** under a **15,000,000 VND** budget before renting GPUs:

1. [03_MODEL_ARCHITECTURE.md](03_MODEL_ARCHITECTURE.md) — Exact neural network architectures, parameter counts, and tensor shapes
2. [07_EXPERIMENTAL_DESIGN.md](07_EXPERIMENTAL_DESIGN.md) — Complete experimental matrix (`P0`, `E0`–`E6`, Pooled 5-Head, Fallback)
3. [05_CLASSIFICATION_HEADS_AND_LOSSES.md](05_CLASSIFICATION_HEADS_AND_LOSSES.md) — Exact mathematical formulations of heads, losses, and QWK batch coupling
4. [11_PRIMARY_VS_FALLBACK_ARCHITECTURE.md](11_PRIMARY_VS_FALLBACK_ARCHITECTURE.md) — Side-by-side comparison of Dual-Branch MIL vs. Global ResNet-50 fallback
5. [10_COMPUTATIONAL_RESOURCE_ARCHITECTURE.md](10_COMPUTATIONAL_RESOURCE_ARCHITECTURE.md) — CPU/RAM/GPU bottlenecks, missing cache & fallback patch extraction bug, and benchmark inventory
6. [13_EXPERIMENTAL_COST_MODEL.md](13_EXPERIMENTAL_COST_MODEL.md) — Job counts, parametric GPU-hour formulas, break-even thresholds, and 15M VND budget feasibility
7. [15_TECHNICAL_RISK_AND_GAP_ANALYSIS.md](15_TECHNICAL_RISK_AND_GAP_ANALYSIS.md) — Prioritized technical/scientific risk register and gaps
8. [19_EXECUTIVE_ARCHITECTURE_SUMMARY.md](19_EXECUTIVE_ARCHITECTURE_SUMMARY.md) — Supervisor-ready briefing and pending decision checklist

### 2.2 Complete Documentation Suite (`00`–`19`)

| # | Document | Primary Focus |
| --- | --- | --- |
| `00` | [00_INDEX.md](00_INDEX.md) | Master navigation, commit provenance, evidence taxonomy, reading order |
| `01` | [01_REPOSITORY_ARCHITECTURE.md](01_REPOSITORY_ARCHITECTURE.md) | Directory map, authoritative vs. generated files, module dependencies |
| `02` | [02_RESEARCH_EVOLUTION.md](02_RESEARCH_EVOLUTION.md) | DMIP -> Graduation Thesis -> MLWA Journal evolution and artifact reuse |
| `03` | [03_MODEL_ARCHITECTURE.md](03_MODEL_ARCHITECTURE.md) | V0–V3, Primary Dual-Branch MIL, Global ResNet-50, Pooled Adapter, E3 BRC |
| `04` | [04_DATA_PIPELINE_ARCHITECTURE.md](04_DATA_PIPELINE_ARCHITECTURE.md) | 6 cohorts, denominator reconciliation, LODO, natural vs. quota sampling, DataLoader cost |
| `05` | [05_CLASSIFICATION_HEADS_AND_LOSSES.md](05_CLASSIFICATION_HEADS_AND_LOSSES.md) | Softmax, CORAL, CORN, CLM (`cloglog`/`logit`), Cui, Menon, Galdran, quarantined `exp_MSE` |
| `06` | [06_TRAINING_ENGINE_ARCHITECTURE.md](06_TRAINING_ENGINE_ARCHITECTURE.md) | `train_single_unit` vs. legacy `DRTrainer`, AMP, AdamW, cosine LR, atomic resume |
| `07` | [07_EXPERIMENTAL_DESIGN.md](07_EXPERIMENTAL_DESIGN.md) | Standardized 15-field specification for every experiment (`P0`–`E6`, Pooled, Fallback) |
| `08` | [08_EVALUATION_AND_STATISTICS.md](08_EVALUATION_AND_STATISTICS.md) | Metrics, RDR screening, CIBD decoders, E1 probes, hierarchical aggregation, bootstrap |
| `09` | [09_NOTEBOOK_EXECUTION_ARCHITECTURE.md](09_NOTEBOOK_EXECUTION_ARCHITECTURE.md) | All 27 notebooks, 5 canonical modes, standalone generation, inline-tool drift |
| `10` | [10_COMPUTATIONAL_RESOURCE_ARCHITECTURE.md](10_COMPUTATIONAL_RESOURCE_ARCHITECTURE.md) | Hardware tiers, CPU/RAM/GPU/SSD bottlenecks, synthetic vs. GPU evidence, NB06 crash |
| `11` | [11_PRIMARY_VS_FALLBACK_ARCHITECTURE.md](11_PRIMARY_VS_FALLBACK_ARCHITECTURE.md) | Dual-Branch MIL vs. Global ResNet-50 fallback mechanics, gaps, and scientific limits |
| `12` | [12_PARALLEL_EXECUTION_AND_DEPLOYMENT.md](12_PARALLEL_EXECUTION_AND_DEPLOYMENT.md) | Colab & Vast.ai sharding, recovery, multi-host staging, SHA-256 sync |
| `13` | [13_EXPERIMENTAL_COST_MODEL.md](13_EXPERIMENTAL_COST_MODEL.md) | Scenarios A–D counts, parametric GPU-hour & VND cost model, 15M VND break-even |
| `14` | [14_REPRODUCIBILITY_AND_SCIENTIFIC_CONTRACTS.md](14_REPRODUCIBILITY_AND_SCIENTIFIC_CONTRACTS.md) | `DRAFT` plan status, lock enforcement, provenance schemas, amendment workflow |
| `15` | [15_TECHNICAL_RISK_AND_GAP_ANALYSIS.md](15_TECHNICAL_RISK_AND_GAP_ANALYSIS.md) | Categorized findings (`CRITICAL` to `INFORMATIONAL`) with evidence and impact |
| `16` | [16_SOURCE_CODE_TRACEABILITY_MATRIX.md](16_SOURCE_CODE_TRACEABILITY_MATRIX.md) | End-to-end mapping from requirements & experiments to symbols, tests, and outputs |
| `17` | [17_ARCHITECTURE_DIAGRAMS.md](17_ARCHITECTURE_DIAGRAMS.md) | Consolidated Mermaid diagram reference across models, data, training, and deployment |
| `18` | [18_GLOSSARY.md](18_GLOSSARY.md) | Standardized definitions of clinical, architectural, statistical, and governance terms |
| `19` | [19_EXECUTIVE_ARCHITECTURE_SUMMARY.md](19_EXECUTIVE_ARCHITECTURE_SUMMARY.md) | Executive summary for supervisor review and pre-rental gating decisions |

### 2.3 Machine-Readable Artifacts (`docs/mlwa/architecture/artifacts/`)

- [experiment_inventory.csv](artifacts/experiment_inventory.csv)
- [model_inventory.csv](artifacts/model_inventory.csv)
- [notebook_inventory.csv](artifacts/notebook_inventory.csv)
- [source_traceability.csv](artifacts/source_traceability.csv)
- [artifact_dependency_matrix.csv](artifacts/artifact_dependency_matrix.csv)
- [resource_benchmark_inventory.csv](artifacts/resource_benchmark_inventory.csv)
- [technical_risk_register.csv](artifacts/technical_risk_register.csv)
- [architecture_inventory.json](artifacts/architecture_inventory.json)
