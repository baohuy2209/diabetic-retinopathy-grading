# 05 · Classification Heads, Ordinal Formulations, and Loss Functions

**Status**: `IMPLEMENTED` / `TESTED` (except `exp_MSE`: `UNKNOWN` / `BLOCKED_BY_REFERENCE`)  
**Primary Evidence**: [`models/heads/`](../../../models/heads/clm.py), [`losses/`](../../../losses/qwk.py), [`experiments/mlwa/models_adapters.py`](../../../experiments/mlwa/models_adapters.py), [`experiments/mlwa/objectives.py`](../../../experiments/mlwa/objectives.py), [`experiments/mlwa/brc.py`](../../../experiments/mlwa/brc.py), [`experiments/mlwa/config.py`](../../../experiments/mlwa/config.py)

---

## 1. Classification & Ordinal Output Heads (`K = 5` Grades, `0..4`)

All MLWA journal heads receive the `512-D` latent vector $\mathbf{z} \in \mathbb{R}^{B \times 512}$ and execute inside `torch.amp.autocast(device_type, enabled=False)` in full **FP32** ([`experiments/mlwa/models_adapters.py#L26-L206`](../../../experiments/mlwa/models_adapters.py#L26-L206)):

### 1.1 Softmax Categorical Head (`JournalSoftmaxHead`, `2,565` params)
- **Parameters**: $\mathbf{W} \in \mathbb{R}^{5 \times 512}$, $\mathbf{b} \in \mathbb{R}^5$ (`512 × 5 + 5 = 2,565`).
- **Formulation**: $\boldsymbol{\ell} = \mathbf{W}\mathbf{z} + \mathbf{b} \in \mathbb{R}^5$, $p_k = \frac{\exp(\ell_k)}{\sum_{j=0}^{4} \exp(\ell_j)}$.
- **Native `preds`**: `argmax(probs, dim=1)` in `JournalSoftmaxHead` and legacy `SoftmaxCEHead`; legacy `SoftmaxQWKHead` ([`models/heads/softmax.py#L87-L89`](../../../models/heads/softmax.py#L87-L89)) uses `torch.round(sum_k k * p_k)`.

### 1.2 Cumulative Link Model (`JournalCLMHead`, `516` params)
- **Parameters**: Weight vector $\mathbf{w} \in \mathbb{R}^{512}$ (`bias=False`), `first_cutpoint` $\theta_0 \in \mathbb{R}$ (init `-1.5`), and `cutpoint_increments` $\boldsymbol{\alpha} \in \mathbb{R}^3$ (init `-0.5`) $\Rightarrow 512 + 1 + 3 = 516$ params.
- **Strict Monotonicity Parameterization** ([`models_adapters.py#L79-L84`](../../../experiments/mlwa/models_adapters.py#L79-L84)):
  $$\theta_k = \theta_{k-1} + \operatorname{softplus}(\alpha_k) + 10^{-4} \quad (k = 1, 2, 3), \qquad \theta_0 < \theta_1 < \theta_2 < \theta_3$$
- **Latent Score & Cumulative CDF**: $s(\mathbf{z}) = \mathbf{w}^\top \mathbf{z}$, $u_k = \theta_k - s(\mathbf{z})$, and $P(Y \le k \mid \mathbf{z}) = F(u_k)$:
  - **`cloglog`** (`_safe_clm_cdf`, lines 51–55): $u_{\text{safe}} = \operatorname{clamp}(u, -30, 4)$, $F(u) = -\operatorname{expm1}(-\exp(u_{\text{safe}})) = 1 - \exp(-\exp(u_{\text{safe}}))$. *(Legacy [`models/heads/clm.py#L73`](../../../models/heads/clm.py#L73) used `clamp(-15, 15)`; [`checkpoint_reference/losses_and_heads.py`](../../../evaluation/checkpoint_reference/losses_and_heads.py) used `clamp(-10, 4)`.)*
  - **`logit`** (line 50): $F(u) = \sigma(u) = (1 + e^{-u})^{-1}$.
  - **`probit`** (line 57): $F(u) = \frac{1}{2}\left(1 + \operatorname{erf}(u / \sqrt{2})\right)$.
- **Interval Probabilities**: $p_0 = F(u_0)$, $p_k = \max(0, F(u_k) - F(u_{k-1}))$ for $k=1..3$, $p_4 = \max(0, 1 - F(u_3))$, renormalized by $\sum_j p_j$.
- **Native `preds` vs. Locked Journal Selection**: Head returns `torch.round(sum_k k * p_k)` (`native_legacy_round`), whereas MLWA checkpoint selection and primary factorial tables lock **`argmax(probs)`** (`TrainingSpec.checkpoint_selection_decoder = "argmax"`).

### 1.3 CORAL (`JournalCORALHead`, `516` params) & Legacy `CORALHead`
- **Parameters**: Shared $\mathbf{w} \in \mathbb{R}^{512}$ (`bias=False`) + 4 independent biases $\mathbf{b} \in \mathbb{R}^4$ (init `linspace(2.0, -2.0, 4)` in `JournalCORALHead` & [`models/heads/coral.py`](../../../models/heads/coral.py#L38); `linspace(1.5, -1.5, 4)` in [`checkpoint_reference/losses_and_heads.py#L224`](../../../evaluation/checkpoint_reference/losses_and_heads.py#L224)).
- **Formulation**: $P(Y > k \mid \mathbf{z}) = \sigma(\mathbf{w}^\top \mathbf{z} + b_k)$. Because $b_k$ are unconstrained, crossing can occur; `JournalCORALHead` computes `raw_interval_diffs` and logs `has_threshold_crossing` + `monotonicity_violation_rate` **before** clamping `probs = raw_interval_diffs.clamp(min=0.0)` ([`models_adapters.py#L140-L162`](../../../experiments/mlwa/models_adapters.py#L140-L162)).
- **Native `preds`**: $\sum_{k=0}^{3} \mathbb{I}[P(Y > k) > 0.5]$.

### 1.4 CORN (`JournalCORNHead`, `2,052` params)
- **Parameters**: $\mathbf{W} \in \mathbb{R}^{4 \times 512}$, $\mathbf{b} \in \mathbb{R}^4$ (`512 × 4 + 4 = 2,052`).
- **Formulation**: Conditional logits $\mathbf{g}(\mathbf{z}) = \mathbf{W}\mathbf{z} + \mathbf{b}$, conditional transitions $P(Y > k \mid Y \ge k, \mathbf{z}) = \sigma(g_k)$, cumulative rank probabilities $P(Y > k \mid \mathbf{z}) = \prod_{j=0}^{k} \sigma(g_j)$, ensuring non-increasing cumulative rank probabilities by construction ([`models_adapters.py#L176-L205`](../../../experiments/mlwa/models_adapters.py#L176-L205)).

### 1.5 E3 Bounded Residual Correction (`BoundedResidualCorrectionHead`, `2,565` params)
- **Source**: [`experiments/mlwa/brc.py#L77-L104`](../../../experiments/mlwa/brc.py#L77-L104) (`CONDITIONAL`, gated by `H3`).
- **Formulation**: Given frozen CLM probabilities $\mathbf{p}_{\text{clm}}$ and frozen `512-D` features $\mathbf{z}$, initialized at $\mathbf{W}_{\text{res}} = \mathbf{0}, \mathbf{b}_{\text{res}} = \mathbf{0}$:
  $$\mathbf{p}'(\mathbf{z}) = \operatorname{softmax}\!\Big(\log\max(\mathbf{p}_{\text{clm}}, 10^{-12}) + \beta \tanh(\mathbf{W}_{\text{res}}\mathbf{z} + \mathbf{b}_{\text{res}})\Big), \qquad \beta \in \{0.1, 0.25, 0.5, 1.0\}$$

---

## 2. Implemented Training Objectives (`JournalObjective`)

Defined in [`experiments/mlwa/objectives.py`](../../../experiments/mlwa/objectives.py#L85-L223) and validated in [`experiments/mlwa/config.py#L98-L160`](../../../experiments/mlwa/config.py#L98-L160):

| Objective ID | Formula (Implemented in `JournalObjective.compute`) | Required Head | Architecture Compat | Status |
| --- | --- | --- | --- | --- |
| `softmax_ce` | $\mathrm{CE}(\boldsymbol{\ell}, y)$ | `softmax` | Primary & Fallback | `IMPLEMENTED`, `TESTED` |
| `softmax_ce_qwk` | $\mathrm{CE}(\boldsymbol{\ell}, y) + \lambda(t)\,\mathcal{L}_{\mathrm{QWK}}(\mathbf{p}, y)$ | `softmax` | Primary & Fallback | `IMPLEMENTED`, `TESTED` |
| `clm_nll` | $-\frac{1}{B}\sum_{i=1}^B \log\max(p_{i, y_i}, 10^{-12})$ | `clm` | Primary & Fallback | `IMPLEMENTED`, `TESTED` |
| `clm_nll_qwk` | $-\frac{1}{B}\sum_{i=1}^B \log\max(p_{i, y_i}, 10^{-12}) + \lambda(t)\,\mathcal{L}_{\mathrm{QWK}}(\mathbf{p}, y)$ | `clm` | Primary & Fallback | `IMPLEMENTED`, `TESTED` |
| `cui_cb_ce` | $\frac{\sum_i w_{y_i}\mathrm{CE}(\boldsymbol{\ell}_i, y_i)}{\sum_i w_{y_i}},\; w_c \propto \frac{1-\beta}{1-\beta^{n_c}}\;(\beta=0.9999,\text{ mean }w=1)$ | `softmax` | Primary (`NB09` lacks fallback flag) | `IMPLEMENTED`, `TESTED` |
| `menon_logit_adj_ce` | $\mathrm{CE}(\boldsymbol{\ell} + \tau_{\text{train}}\log \boldsymbol{\pi}_{\text{nat}}, y)\;(\tau_{\text{train}}=1.0)$ | `softmax` | Primary (`NB09` lacks fallback flag) | `IMPLEMENTED`, `TESTED` |
| `galdran_cost_sensitive_ce` | $\mathrm{CE}(\boldsymbol{\ell}, y) + \lambda_{\text{gal}}\cdot \frac{1}{B}\sum_i \sum_{c=0}^4 M_{y_i,c} p_{i,c},\; M_{y,c}=|y-c|^p$ | `softmax` | Primary (Opt-in `NB09`) | `IMPLEMENTED`, `TESTED` |
| `clm_cui_weighted_nll` | Cui-weighted CLM NLL (supplementary typed arm) | `clm` | Primary (Opt-in `NB09`) | `IMPLEMENTED`, `TESTED` |
| `clm_logprob_adjusted_nll` | $\mathrm{CE}(\log\max(\mathbf{p}, 10^{-12}) + \tau_{\text{train}}\log \boldsymbol{\pi}_{\text{nat}}, y)$ | `clm` | Primary (Opt-in `NB09`) | `IMPLEMENTED`, `TESTED` |
| `coral_bce` | $\frac{1}{4B}\sum_{i,k} \mathrm{BCEWithLogits}(z_{i,k}, \mathbb{I}[y_i > k])$ | `coral` | Primary & Fallback | `IMPLEMENTED`, `TESTED` |
| `corn_bce` | Mean over active $k$ with $\{i: y_i \ge k\}$ of $\mathrm{BCEWithLogits}(g_{i,k}, \mathbb{I}[y_i > k])$ | `corn` | Primary & Fallback | `IMPLEMENTED`, `TESTED` |
| `exp_mse` | Raises `NotImplementedError("BLOCKED_BY_REFERENCE ...")` | N/A | Quarantined | `UNKNOWN` (`BLOCKED`) |

### 2.1 Differentiable Continuous QWK Loss & Symmetric Warmup
In [`losses/qwk.py#L14-L73`](../../../losses/qwk.py#L14-L73), `ContinuousQWKLoss` computes over a physical mini-batch of size $B$:
$$W_{i,j} = \frac{(i-j)^2}{16}, \quad O = \frac{1}{B+\epsilon} P^\top Y_{\text{onehot}}, \quad E = \left(\frac{\mathbf{1}^\top P}{B+\epsilon}\right)^\top \left(\frac{\mathbf{1}^\top Y_{\text{onehot}}}{B+\epsilon}\right), \quad \mathcal{L}_{\mathrm{QWK}} = \frac{\sum_{i,j} W_{i,j} O_{i,j}}{\sum_{i,j} W_{i,j} E_{i,j} + \epsilon}$$
In [`experiments/mlwa/objectives.py#L27-L35`](../../../experiments/mlwa/objectives.py#L27-L35), both Cell B (`softmax_ce_qwk`) and Cell D (`clm_nll_qwk`) share the identical warmup schedule:
$$\lambda(t) = \min\!\left(1.0, \frac{\max(1, t)}{15}\right) \cdot 0.4 \quad (\text{reaches } 0.4 \text{ at epoch } 15)$$
*(In legacy [`training/optimization.py#L89-L106`](../../../training/optimization.py#L89-L106), `SoftmaxQWKHead` lacked `set_qwk_weight`, silently leaving Softmax QWK un-warmed while CLM warmed up.)*

---

## 3. Physical Batch Size, Gradient Accumulation, and QWK Non-Equivalence

> [!IMPORTANT]
> **Mathematical Non-Equivalence**: Unlike linear cross-entropy/NLL where $\nabla \left(\frac{1}{M}\sum_{m=1}^M \mathcal{L}_{\text{CE}}^{(m)}\right)$ over $M$ micro-batches equals a single physical batch of size $M \cdot B_{\text{phys}}$, **gradient accumulation is NOT mathematically equivalent to a larger physical batch for `ContinuousQWKLoss` or `BatchNorm2d`**.

1. **Batch-Coupled Nonlinearity in `ContinuousQWKLoss`**: $\mathcal{L}_{\mathrm{QWK}}(P, Y) = \frac{\langle W, O(P, Y)\rangle}{\langle W, E(P, Y)\rangle}$ is a nonlinear ratio of batch-level soft confusion matrices computed strictly across the **physical batch** inside `JournalObjective.compute` (`trainer.py:439`). Averaging $M$ micro-batch QWK ratios $\frac{1}{M}\sum_m \frac{\text{num}_m}{\text{den}_m}$ differs from $\frac{\sum_m \text{num}_m}{\sum_m \text{den}_m}$, and small physical batches (e.g., `B=4` or `12`) exhibit higher variance and frequent absent minority grades (Grade 3 prevalence is only `~2–5%`) where $E_{3,3} \approx 0$.
2. **`BatchNorm2d` Running Statistics**: Both ResNet-50 (`GlobalBranch` / `JournalGlobalResNet50Encoder`) and EfficientNet-B0 (`LocalMILBranch`) use `BatchNorm2d` layers whose batch mean/variance depend strictly on **physical batch size** (for `LocalMILBranch`, batch size in BN is `B_phys × K_train` patches), unaffected by `grad_accum_steps`.
3. **Protocol Guardrail (`TrainingSpec.validate`)**: [`experiments/mlwa/config.py#L192-L196`](../../../experiments/mlwa/config.py#L192-L196) **refuses** `grad_accum_steps > 1` unless `allow_grad_accum_qwk_mismatch=True` is explicitly set. Changing physical `batch_size` (default `12`) alters QWK expectation/variance, BN statistics, and optimization steps per epoch, requiring an explicit protocol amendment (`APPR-PLAN-02`).
