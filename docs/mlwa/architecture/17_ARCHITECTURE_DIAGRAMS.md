# 17 · Consolidated Architecture & Workflow Diagrams (Mermaid)

**Status**: `IMPLEMENTED` (verified against source code at `fd34a1d4bc7077de4d3f31bd2a38d8796fbf08fc`; conditional/planned branches explicitly tagged)

---

## 1. Overall Experimental System Architecture

```mermaid
flowchart TB
    PLAN["Research Config (analysis_plan.md DRAFT, SeedConfig, build_expanded_job_matrix)"]
    DATA["Data Pipeline (6 Cohorts, natural_source_train, FundusDualBranchDataset, pad_collate_fn)"]
    PLAN --> DATA

    DATA --> PRIM["Primary: dual_branch_mil_v1 (74.02M params, Global + Local MIL)"]
    DATA -->|"Note: still extracts unused patches on CPU"| FALL["Fallback: global_resnet50_v1 (24.56M params, Global only)"]

    PRIM --> HEADS["Heads & Objectives (Softmax | CLM cloglog/logit | CORAL | CORN; CE/NLL/QWK/Cui/Menon/Galdran)"]
    FALL --> HEADS

    HEADS --> ENG["Training Engine (train_single_unit: AMP, AdamW, Cosine LR, Epoch-Boundary Resume)"]
    ENG --> OUTS["Outputs (predictions.parquet, z.npy, source_val_epochs/, COMPLETE.json)"]

    OUTS --> SCI["Scientific Analysis (NB11 E0/CIBD & E1 Probes; CONDITIONAL NB12 E3, NB13 E5, NB14 E6)"]
    OUTS --> RES["Resource Analysis (NB06-09 Telemetry & Workload Inventory: PENDING_GPU_BENCHMARK)"]

    SCI --> REP["MLWA Journal Reporting (NB15 Verified-Only Tables & Figures)"]
    RES --> REP
```

---

## 2. Historical DMIP Variants (`V0`–`V3`)

### 2.1 `V0` (`V0BaselineModel`, `24,824,389` params)
```mermaid
flowchart LR
    X0["global_img (B, 3, 512, 512)"] --> R0["ResNet-50 + GAP (B, 2048)"]
    R0 --> F0["DualBranchFusion 2048->512->512 (B, 512)"]
    F0 --> H0["SoftmaxCEHead -> probs (B, 5)"]
```

### 2.2 `V1` (`V1LocalMILModel`, `30,470,722` params)
```mermaid
flowchart LR
    XG1["global_img (B, 3, 512, 512)"] --> R1["ResNet-50 + GAP (B, 2048)"]
    XP1["local_patches (B, K, 3, 128, 128)"] --> L1["EfficientNet-B0 + Max & GatedAttn (B, 2560)"]
    R1 --> C1["Concat (B, 4608)"]
    L1 --> C1
    C1 --> F1["DualBranchFusion 4608->512->512 (B, 512)"]
    F1 --> H1["SoftmaxCEHead -> probs (B, 5)"]
```

### 2.3 `V2` (`V2GlobalContextModel`, `74,022,564` params) & `V3` (`V3OrdinalCLMModel`, `74,020,515` params)
```mermaid
flowchart LR
    XG2["global_img (B, 3, 512, 512)"] --> R2["ResNet-50 layer4 (B, 2048, 16, 16)"]
    R2 --> NL2["NonLocalBlock2D -> CBAM"]
    NL2 --> GAP2["GAP (B, 2048)"]
    NL2 --> Q2["QuadrantTokenAggregator (B, 2048)"]
    GAP2 --> FG2["F_global (B, 4096)"]
    Q2 --> FG2

    XP2["local_patches (B, K, 3, 128, 128)"] --> L2["EfficientNet-B0 + DualPool (B, 2560)"]

    FG2 --> C2["Concat (B, 6656)"]
    L2 --> C2
    C2 --> F2["DualBranchFusion 6656->512->512 (B, 512)"]
    F2 -->|"V2"| H2V2["SoftmaxCEHead (2,565 params)"]
    F2 -->|"V3"| H2V3["CumulativeLinkModelQWKHead (516 params)"]
```

---

## 3. Primary Dual-Branch MIL vs. Global ResNet-50 Fallback (`JournalGradingModel`)

```mermaid
flowchart TB
    subgraph Primary["Primary: dual_branch_mil_v1 (74,020,515 - 74,022,564 params)"]
        direction LR
        PG["global_img (B,3,512,512)"] --> PR["ResNet-50 + NonLocal + CBAM + GAP/Quadrant -> 4096-D"]
        PL["local_patches (B,K,3,128,128)"] --> PE["EfficientNet-B0 + Max/GatedAttn -> 2560-D"]
        PR --> PF["DualBranchFusion 6656->512->512 (Dropout 0.3)"]
        PE --> PF
        PF --> PZ["Latent z (B, 512)"]
    end

    subgraph Fallback["Fallback: global_resnet50_v1 (24,558,660 - 24,560,709 params)"]
        direction LR
        FG["global_img (B,3,512,512)"] --> FR["ResNet-50 stem..layer4 + GAP -> 2048-D"]
        FR --> FP["proj 2048->512 (LayerNorm + Mish + Dropout 0.2)"]
        FP --> FZ["Latent z (B, 512)"]
    end

    PZ --> SH["Shared Journal Heads (FP32)"]
    FZ --> SH
```

---

## 4. Shared Representation, Classification Heads & CLM Probability Generation

```mermaid
flowchart LR
    Z["Latent z (B, 512) -> FP32 autocast disabled"]
    Z --> SFM["JournalSoftmaxHead: Linear(512,5) -> logits -> softmax -> probs (B,5)"]
    Z --> CLM["JournalCLMHead: score_fc(512,1) -> s (B,)"]
    Z --> CRL["JournalCORALHead: Linear(512,1) + biases(4) -> sigmoid -> raw_rank_probs (B,4)"]
    Z --> CRN["JournalCORNHead: Linear(512,4) -> sigmoid -> cumprod -> cum_probs (B,4)"]

    subgraph CLM_GEN["CLM Probability Generation (JournalCLMHead)"]
        direction LR
        TH["first_cutpoint + cumsum(softplus(alpha) + 1e-4) -> theta0 < theta1 < theta2 < theta3"]
        TH --> U["u_k = theta_k - s"]
        U -->|"cloglog"| CDF1["F(u) = -expm1(-exp(clamp(u,-30,4)))"]
        U -->|"logit"| CDF2["F(u) = sigmoid(u)"]
        CDF1 --> INT["p_0 = F(u_0), p_k = max(0, F(u_k)-F(u_{k-1})), p_4 = max(0, 1-F(u_3))"]
        CDF2 --> INT
        INT --> NORM["Normalize probs / sum(probs) -> (B,5)"]
    end
```

---

## 5. `E3` Bounded Residual Correction (`CONDITIONAL`, `H3` Gate Closed)

```mermaid
flowchart LR
    GATE{"evaluate_h3_gate (journal_multiseed, >=5/6 cohorts z_v3 > s_v3)"}
    GATE -->|"False (Current Legacy State)"| SKIP["SKIPPED_GATE_NOT_MET (NB12 has no production mode)"]
    GATE -->|"True (CONDITIONAL)"| BRC["BoundedResidualCorrectionHead (2,565 params on frozen z)"]
    Z_FRZ["Frozen z (N, 512)"] --> LIN["W_res z + b_res (zero-init)"]
    LIN --> TANH["beta * tanh(...) (beta in {0.1, 0.25, 0.5, 1.0})"]
    P_CLM["Frozen p_clm (N, 5)"] --> LOGP["log(clamp(p_clm, 1e-12))"]
    LOGP --> ADD["+"]
    TANH --> ADD
    ADD --> SM["softmax -> p_corrected (residual_corrected_clm)"]
    BRC -.->|"paired with 7 controls"| CTRL["Temp Scaling, Unbounded, s-only, BRC-s, BRC-z, DFR 20%"]
```

---

## 6. Deployment & Parallel Sharding Architecture (`Colab` / `Vast.ai`)

```mermaid
flowchart TB
    ASSETS["Source Assets (native_cropped.zip + 18 LODO CSVs + FROZEN analysis_plan.lock.json)"]
    ASSETS -->|"Stage once per host NVMe/SSD"| W0["Worker 0: Fold 0-1 GPU"]
    ASSETS -->|"Stage once per host NVMe/SSD"| W1["Worker 1: Fold 2-3 GPU"]
    ASSETS -->|"Stage once per host NVMe/SSD"| W2["Worker 2: Fold 4-5 GPU"]

    W0 -->|"Atomic epoch-boundary sync + COMPLETE.json"| STORE["Persistent Output Root (Drive / Remote Store)"]
    W1 -->|"Atomic epoch-boundary sync + COMPLETE.json"| STORE
    W2 -->|"Atomic epoch-boundary sync + COMPLETE.json"| STORE

    STORE -->|"CPU Post-Train Analysis"| DOWN["NB11 E0/E1 -> NB13 E5 (Opt-In) -> NB15 Reports"]
```
