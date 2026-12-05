# 03 · Complete Neural Network & Model Architecture

**Status**: `IMPLEMENTED` / `TESTED` (exact parameter counts and shapes measured on CPU `pretrained=False`)  
**Primary Evidence**: [`models/full_model.py`](../../../models/full_model.py), [`models/streams/global_context.py`](../../../models/streams/global_context.py), [`models/streams/local_mil.py`](../../../models/streams/local_mil.py), [`models/attention/`](../../../models/attention/cbam.py), [`models/fusion.py`](../../../models/fusion.py), [`models/variants/`](../../../models/variants/__init__.py), [`evaluation/checkpoint_reference/models.py`](../../../evaluation/checkpoint_reference/models.py), [`experiments/mlwa/models_adapters.py`](../../../experiments/mlwa/models_adapters.py), [`experiments/mlwa/brc.py`](../../../experiments/mlwa/brc.py)

---

## 1. Input Specification & Tensor Geometry

| Stream / Tensor | Authoritative Source | Shape (`B` = Batch) | Dtype & Normalization | Notes |
| --- | --- | --- | --- | --- |
| `global_img` | `data/datasets.py` (`img_size=512`), `transforms.py` | `(B, 3, 512, 512)` | Dataset emits `uint8`; normalized on device via ImageNet mean/std | Ben Graham green-channel enhanced (`sigma=30` after `bilateralFilter d=9`) |
| `local_patches` (Train) | `data/datasets.py` (`patch_size=128`, `stride=96`, `num_patches_train=64`) | `(B, K_tr, 3, 128, 128)` (`K_tr <= 64`) | `uint8` -> ImageNet float32 on device | Random foreground anchors (`fov_thresh >= 0.5`); `pad_collate_fn` pads to batch `max_k` |
| `local_patches` (Eval) | `data/datasets.py` (`max_patches_eval=256`) | `(B, K_ev, 3, 128, 128)` (`K_ev <= 256`) | `uint8` -> ImageNet float32 on device | Uniform `np.linspace` over valid FOV anchors; chunked during eval (`eval_patch_chunk_size=32`) |
| `patch_mask` | `experiments/mlwa/runner_utils.py#L144-L150` | `(B, K)` | `torch.bool` | `True` = valid foreground patch; padded slots masked with `-1e4` before pooling |

---

## 2. Measured Parameter Counts & Submodule Breakdown

All counts below were measured directly by instantiating each PyTorch class on CPU (`pretrained=False`, commit `fd34a1d4`) and summing `p.numel()` (`trainable == total` for all training architectures; `0` frozen layers by default):

| Model / Variant | Entry Point | `total_params` | `trainable_params` | Global Branch | Local MIL | Fusion / Proj | Head |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **DMIP V0** (`Softmax_CE`) | `models/variants/v0.py:build_v0_model` | **`24,824,389`** | `24,824,389` | `23,508,032` | `0` (Disabled) | `1,313,792` | `2,565` |
| **DMIP V1** (`Softmax_CE`) | `models/variants/v1.py:build_v1_model` | **`30,470,722`** | `30,470,722` | `23,508,032` | `4,335,613` | `2,624,512` | `2,565` |
| **DMIP V2** (`Softmax_CE`) | `models/variants/v2.py:build_v2_model` | **`74,022,564`** | `74,022,564` | `66,011,298` | `4,335,613` | `3,673,088` | `2,565` |
| **DMIP V3** (`CLM_QWK`) | `models/variants/v3.py:build_v3_model` | **`74,020,515`** | `74,020,515` | `66,011,298` | `4,335,613` | `3,673,088` | `516` |
| **Ckpt-Ref DualBranch** (backbone only) | `evaluation/checkpoint_reference/models.py` | **`74,019,999`** | `74,019,999` | `66,011,298` | `4,335,613` | `3,673,088` (`fusion_layer`) | `—` |
| **MLWA Primary** (`dual_branch_mil_v1` + Softmax) | `JournalGradingModel` | **`74,022,564`** | `74,022,564` | `66,011,298` | `4,335,613` | `3,673,088` | `2,565` |
| **MLWA Primary** (`dual_branch_mil_v1` + CLM / CORAL) | `JournalGradingModel` | **`74,020,515`** | `74,020,515` | `66,011,298` | `4,335,613` | `3,673,088` | `516` |
| **MLWA Primary** (`dual_branch_mil_v1` + CORN) | `JournalGradingModel` | **`74,022,051`** | `74,022,051` | `66,011,298` | `4,335,613` | `3,673,088` | `2,052` |
| **MLWA Fallback** (`global_resnet50_v1` + Softmax) | `JournalGradingModel` | **`24,560,709`** | `24,560,709` | `23,508,032` | `0` (Removed) | `1,050,112` (`proj`) | `2,565` |
| **MLWA Fallback** (`global_resnet50_v1` + CLM / CORAL) | `JournalGradingModel` | **`24,558,660`** | `24,558,660` | `23,508,032` | `0` (Removed) | `1,050,112` (`proj`) | `516` |
| **MLWA Fallback** (`global_resnet50_v1` + CORN) | `JournalGradingModel` | **`24,560,196`** | `24,560,196` | `23,508,032` | `0` (Removed) | `1,050,112` (`proj`) | `2,052` |
| **Pooled / Ablation ResNet50** (`Softmax_CE` / `QWK`) | `ResNet50AblationModel` / `PooledResNet50StemProjAdapter` | **`24,560,709`** | `24,560,709` | `23,508,032` | `0` | `1,050,112` (`proj`) | `2,565` |
| **Pooled / Ablation ResNet50** (`CLM_QWK` / `CORAL`) | `ResNet50AblationModel` / `PooledResNet50StemProjAdapter` | **`24,558,660`** | `24,558,660` | `23,508,032` | `0` | `1,050,112` (`proj`) | `516` |
| **E3 BRC / Unbounded Head** | `experiments/mlwa/brc.py` | **`2,565`** | `2,565` (on frozen `z`) | — | — | — | `2,565` |

### 2.1 Component-Level Parameter Attribution (`JournalDualBranchEncoder`, `74,019,999` params)
- **ResNet-50 Base (`conv1..layer4`)**: `23,508,032` (`31.8%`)
- **`QuadrantTokenAggregator`** (`models/attention/quadrant_tokens.py`): **`33,585,152`** (**`45.4%`** of entire model — dominated by 1-layer `TransformerEncoderLayer(d_model=2048, nhead=4, dim_feedforward=4096)`)
- **`NonLocalBlock2D`** (`models/attention/non_local.py`): `8,393,728` (`11.3%`)
- **`CBAM`** (`models/attention/cbam.py`): `524,386` (`0.7%`)
- **`LocalMILBranch`**: `4,335,613` (`5.9%`: EfficientNet-B0 `features` = `4,007,548` + `GatedAttentionPool` = `328,065`)
- **`DualBranchFusion`** (`models/fusion.py`): `3,673,088` (`5.0%`: `6656->512` linear + `LayerNorm(512)` + `Mish` + `Dropout(0.3)` + `512->512` linear + `LayerNorm(512)`)

---

## 3. Branch-by-Branch Architecture & Verified Tensor Shapes

### 3.1 Global Context Branch (`models/streams/global_context.py`)
1. **Backbone**: `torchvision.models.resnet50(weights=ResNet50_Weights.DEFAULT)` (`conv1..layer4`). Given `(B, 3, 512, 512)`, `layer4` outputs **`(B, 2048, 16, 16)`**.
2. **`NonLocalBlock2D`** (`in_channels=2048, reduction=2`): Projects to `inter_channels=1024` via 1×1 convs (`theta`, `phi`, `g`), computes `(B, 256, 256)` softmax self-attention over `H*W = 16×16 = 256` spatial tokens, and adds zero-initialized `out_conv` residual -> `(B, 2048, 16, 16)`.
3. **`CBAM`** (`in_channels=2048, reduction_ratio=16, kernel_size=7`): Sequential `ChannelAttention` (`AvgPool + MaxPool` -> shared `2048->128->2048` 1×1 MLP -> sigmoid) and `SpatialAttention` (`[mean, max]` channel pool -> `7×7` conv -> sigmoid) -> `(B, 2048, 16, 16)`.
4. **Dual Spatial Aggregation**:
   - `AdaptiveAvgPool2d(1)` -> `(B, 2048)`.
   - `QuadrantTokenAggregator` (enabled in `V2`/`V3`/`Primary`): Splits `(B, 2048, 16, 16)` into 4 `8×8` quadrants, pools each to `2048-D`, adds `quadrant_pos_embed` `(1, 4, 2048)`, runs 1-layer Transformer encoder (`4` heads, `GELU`, `dim_feedforward=4096`), averages the 4 tokens -> `(B, 2048)`.
   - Concatenated `F_global` = **`(B, 4096)`** (or `(B, 2048)` in `V0`/`V1`).

### 3.2 Local MIL Branch (`models/streams/local_mil.py` & `models_adapters.py#_encode_local_whole_bag`)
1. **Patch Encoding**: Flattens `(B, K, 3, 128, 128)` -> `(B*K, 3, 128, 128)`, passes through `efficientnet_b0.features` -> **`(B*K, 1280, 4, 4)`** (measured for `128×128`), then `AdaptiveAvgPool2d(1)` -> `(B, K, 1280)`.
   - *Chunking behavior*: `JournalDualBranchEncoder._encode_local_whole_bag` chunks along `B*K` by `eval_patch_chunk_size=32` **only when `not self.training`** (`models_adapters.py#L251`); during training (`model.train()`), all `B × K` patches (`12 × 64 = 768`) run in a single tensor forward+backward pass!
2. **Dual Bag Pooling**:
   - **1D Max-Pooling**: Masks invalid slots (`~patch_mask` filled with `-1e4`), takes `max(dim=1)` -> `(B, 1280)`.
   - **Masked Gated Attention (`GatedAttentionPool`, Ilse et al. 2018)**: `a_v = tanh(Linear(1280->128))`, `a_u = sigmoid(Linear(1280->128))`, attention logits `Linear(128->1)`, masked `-1e4` where `~patch_mask`, softmax over `K`, weighted sum -> `(B, 1280)`.
   - Concatenated `F_local` = **`(B, 2560)`**.

### 3.3 Fusion & Global Fallback Encoder
- **Primary (`DualBranchFusion`)**: `[F_global (4096), F_local (2560)] -> Linear(6656, 512) -> LayerNorm(512) -> Mish -> Dropout(0.3) -> Linear(512, 512) -> LayerNorm(512)` -> **`z` `(B, 512)`**.
- **Fallback (`JournalGlobalResNet50Encoder`)**: Single-branch `ResNet-50` (`stem -> layer1..4 -> GAP(2048)`) -> `Linear(2048, 512) -> LayerNorm(512) -> Mish -> Dropout(0.2)` -> **`z` `(B, 512)`** (identical in structure to `ResNet50AblationModel` and `PooledResNet50StemProjAdapter`, NOT `V0` which used `DualBranchFusion(2048->512->512)`).

---

## 4. Architecture Diagrams

```mermaid
flowchart LR
    G["global_img (B, 3, 512, 512)"] --> R50["ResNet-50 conv1..layer4 (B, 2048, 16, 16)"]
    R50 --> NL["NonLocalBlock2D (B, 2048, 16, 16)"]
    NL --> CB["CBAM Channel+Spatial (B, 2048, 16, 16)"]
    CB --> GAP_G["GAP (B, 2048)"]
    CB --> QUAD["QuadrantTokenAggregator 4x 8x8 -> Transformer (B, 2048)"]
    GAP_G --> FG["F_global (B, 4096)"]
    QUAD --> FG

    L["local_patches (B, K, 3, 128, 128) + patch_mask"] --> EFF["EfficientNet-B0 features+GAP (B, K, 1280)"]
    EFF --> MAXP["Masked 1D MaxPool (B, 1280)"]
    EFF --> ATTP["Masked GatedAttentionPool (B, 1280)"]
    MAXP --> FL["F_local (B, 2560)"]
    ATTP --> FL

    FG --> CAT["Concat (B, 6656)"]
    FL --> CAT
    CAT --> FUS["DualBranchFusion 6656->512->512 (LayerNorm+Mish+Dropout 0.3)"]
    FUS --> Z["Shared Latent z (B, 512)"]
    Z --> HEAD["Head: Softmax | CLM(cloglog/logit) | CORAL | CORN"]
```

```mermaid
flowchart LR
    G2["global_img (B, 3, 512, 512)"] --> R50F["ResNet-50 stem..layer4 (B, 2048, 16, 16)"]
    R50F --> GAPF["AdaptiveAvgPool2d (B, 2048)"]
    GAPF --> PROJF["proj: Linear(2048,512) -> LayerNorm -> Mish -> Dropout(0.2)"]
    PROJF --> ZF["Latent z (B, 512)"]
    ZF --> HEADF["Shared Journal Heads: Softmax | CLM(cloglog/logit) | CORAL | CORN"]
```
