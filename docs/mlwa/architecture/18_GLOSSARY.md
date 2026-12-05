# 18 · Glossary of Research, Architectural, and Governance Terms

**Status**: `IMPLEMENTED`  

| Term / Identifier | Definition & Code Anchor |
| --- | --- |
| **`analysis_plan.md` / `analysis_plan.lock.json`** | Prespecified MLWA experimental/statistical protocol (`docs/mlwa/analysis_plan.md`, currently `DRAFT`) and its immutable SHA-256 freeze lock (`experiments/mlwa/plan.py`). |
| **`ARCH_TIER`** | Notebook `07` selector choosing `"primary_dual_branch"` (`dual_branch_mil_v1`) vs. `"fallback_global_resnet50"` (`global_resnet50_v1`). |
| **`BLOCKED_BY_REFERENCE`** | Quarantine status raised as `NotImplementedError` when a proposed literature baseline (`exp_MSE`, Stelter et al. NLDL 2026) lacks verified offline primary equations/code (`experiments/mlwa/config.py#L99-L104`). |
| **`BRC` (`BoundedResidualCorrectionHead`)** | Gated `E3` module adding $\beta \tanh(Wz + b)$ to $\log p_{\mathrm{clm}}$ followed by softmax (`experiments/mlwa/brc.py#L77-L104`). |
| **`CBAM`** | Convolutional Block Attention Module combining Channel + 7×7 Spatial attention on `GlobalBranch` `layer4` (`models/attention/cbam.py`). |
| **`CIBD`** | Cost-Interpolated Bayes Decoding: $r_j \propto p_j \hat{\pi}_j^{-\tau}$, minimizing expected cost $C_\alpha(k,j) = \alpha |k-j|^q + (1-\alpha)\mathbb{I}[k\neq j]$ (`experiments/mlwa/decoders.py#L39-L60`). |
| **`CLM` (`cloglog` / `logit`)** | Cumulative Link Model with strictly monotonic softplus cutpoints $\theta_0 < \theta_1 < \theta_2 < \theta_3$ and scalar severity score $s(x)$ (`experiments/mlwa/models_adapters.py#L61-L120`). |
| **`ContinuousQWKLoss`** | Differentiable soft-confusion-matrix approximation of Quadratic Weighted Kappa (`losses/qwk.py#L14-L73`). |
| **`CORAL` / `CORN`** | Consistent Rank Logits (shared weight, independent biases; `JournalCORALHead`) and Conditional Ordinal Regression Neural Network (`JournalCORNHead`). |
| **`Cui CB-CE` (`cui_cb_ce`)** | Effective-number class-balanced cross-entropy $w_j \propto (1-\beta)/(1-\beta^{n_j})$ using natural `source_train` counts (`experiments/mlwa/objectives.py#L38-L73`). |
| **`DualBranchMILModel` (`dual_branch_mil_v1`)** | Primary `74.02M`-param architecture pairing `GlobalBranch` (`4096-D`) + `LocalMILBranch` (`2560-D`) -> `DualBranchFusion` (`512-D`). |
| **`E0`–`E6`** | MLWA experiment family: `E0` (decision rules/CIBD), `E1` (linear probes), `E2` (2×2 factorial), `E2b` (link ablation), `E3` (gated BRC), `E4` (imbalance baselines), `E5` (prior adaptation), `E6` (generality). |
| **`G0` (`DIAGNOSTIC` vs. `BENCHMARK_REPRODUCED`)** | Historical P0 replay gate comparing reproduced metrics against archived DMIP reference (`result/p0_fp32_main_lodo_v1/G0_STATUS.json`). |
| **`G2` Gate** | Strict post-lock resource allocation gate for `E6` (`>= +5 pp` G3 recall, `>= 5/6` cohorts seed-consistent, `Within-1 >= -1 pp`, `QWK >= -0.01`, beats `E4`; `experiments/mlwa/generality.py#L62-L115`). |
| **`Galdran CSR` (`galdran_cost_sensitive_ce`)** | Verified opt-in Softmax cost-sensitive regularizer (`CE + lambda * sum_c |y-c|^p * p_c`, `objectives.py#L198-L205`). |
| **`GatedAttentionPool`** | Ilse et al. (2018) gated MIL instance attention pooling (`models/streams/local_mil.py#L9-L44`). |
| **`H3` Gate** | Scientific gate for `E3` requiring paired `z_v3 > s_v3` superiority on `>= 5/6` cohorts under `journal_multiseed` evidence (`experiments/mlwa/brc.py#L20-L74`). |
| **`ICDR` Grades** | 5-class International Clinical Diabetic Retinopathy severity scale (`0`=No DR, `1`=Mild, `2`=Moderate, `3`=Severe, `4`=Proliferative). |
| **`legacy_unverified`** | Default `patient_identity_status` when cohort grouping keys come from filename heuristics rather than verified clinical patient linkage (`data_contract.py#L386-L387`). |
| **`LODO`** | Leave-One-Dataset-Out 6-fold cross-domain evaluation (`0=aptos`, `1=idrid`, `2=messidor2`, `3=ddr`, `4=eyepacs`, `5=deepdrid`). |
| **`Menon Logit Adj` (`menon_logit_adj_ce`)** | Training-time logit adjustment $\mathrm{CE}(\mathbf{f}(x) + \tau_{\mathrm{train}}\log\boldsymbol{\pi}, y)$ (`objectives.py#L178-L182`). |
| **`natural_source_train`** | Patient-grouped 85% source training split preserving natural clinical prevalence, reconstructed from non-target `test.csv - val.csv` (`data_contract.py#L473-L532`). |
| **`NonLocalBlock2D`** | Embedded Gaussian spatial self-attention over `(16×16)` `layer4` feature maps (`models/attention/non_local.py`). |
| **`PENDING_GPU_BENCHMARK`** | Sentinel string enforcing zero fabricated GPU hours/USD prior to live CUDA `resource_benchmark` execution (`workload_inventory.json`). |
| **`QuadrantTokenAggregator`** | Splits `(16×16)` feature map into 4 quadrants + 1-layer Transformer encoder (`33.59M` params; `models/attention/quadrant_tokens.py`). |
| **`quota_balanced`** | Historical DMIP subsampled training policy (`7,159–10,352` images/fold in `fold_*_train.csv`), excluded from primary MLWA training. |
| **`RDR`** | Referable Diabetic Retinopathy (`Grade >= 2`), evaluated via `sum(p2..p4)` AUROC and `source_val`-calibrated `95%`-specificity sensitivity. |
| **`TRANSDUCTIVE_ADAPTATION`** | Isolated output tier for `E5` (`Saerens EM` / `BBSE`), strictly separated from supervised source-only domain generalization. |
| **`Within-1` Accuracy** | Ordinal proximity metric $\frac{1}{N}\sum_i \mathbb{I}[\lvert y_i - \hat{y}_i \rvert \le 1]$. |
