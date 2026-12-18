# Machonk Theoretical Ceilings (Apple M5 Pro 20C GPU, 64 GB Unified RAM)

Measured directly on Apple M5 Pro (macOS 26.2+, Metal 4, 20-core GPU, 20 NAX, `maxBufferLength = 38.88 GiB`, `recommendedMaxWorkingSetSize = 60.80 GiB`).

## 1. Measured Hardware Limits (Never Trust Spec Sheets)

| Hardware Metric | Spec Sheet | Measured (Metal 4) | Notes |
|---|---:|---:|---|
| Read Bandwidth (512 MiB) | 307.2 GB/s | **294.11 GB/s** | 95.7% of spec |
| Copy Bandwidth (512 MiB) | 307.2 GB/s | **276.85 GB/s** | R+W combined |
| NAX INT8×INT8 (`4096³`) | ~60 TOPS | **58.20 TOPS** | **2.45×** faster than FP16! |
| NAX FP16×FP16 (`4096³`) | ~24 TFLOPS | **23.71 TFLOPS** | |

## 2. Model Active Bytes per Token (`models/nemochonk-95b.mchk`, 44.499 GB)

| Component | Total Size (GB) | Active Bytes / M=1 Token (GB) |
|---|---:|---:|
| Trunk Routed Experts (28 layers × 512, MXFP4/MXFP3) | 38.217 | 0.746 (10/512) |
| Dense Trunk (GDP 1.066 + Shared 0.374 + Router/Latent 0.353 + DSA 0.244 + Dense FFN 0.160 + Norms 0.001) | 2.200 | 2.200 |
| LM Head (`output.weight`, INT8_BLK32, V=262,144) | 0.856 | 0.856 |
| GDP Recurrent State R+W (32 layers × 24 × 64 × 128 × FP32 × 2) | — | 0.050 |
| **Total M=1 Target (`B_target`)** | — | **3.852 GB** |
| MTP Draft Step (1 layer + 10/512 MTP experts + Full LM head) | 1.434 | 0.959 GB (**0.856 GB is LM head!**) |
| MTP Draft Step with Pruned Top-32K Draft Head (lossless!) | +0.107 | **0.207 GB** (4.6× smaller!) |
| Embeddings (`tok_embeddings.weight`, INT8_ROW) | 0.856 | 0.000003 |
| Vision Encoder (`vit.*`) | 0.937 | 0 (text-only) |

## 3. Single-User (C=1) Theoretical Ceilings (at 294.11 GB/s Measured Read BW)

| Mode | Active GB / Emitted Token | Theoretical Ceiling | Practical Target (80% BW) |
|---|---:|---:|---:|
| Raw M=1 Decode (short ctx) | 3.852 GB | **76.35 tok/s** (13.1 ms/tok) | **~61 tok/s** |
| MTP K=3 (full LM head, a=3.0) | `(5.4 + 3×0.96)/3.0 = 2.76 GB` | **106.5 tok/s** | **~85 tok/s** |
| MTP K=3 (pruned 32K draft head, a=3.0) | `(5.4 + 3×0.21)/3.0 = 2.01 GB` | **146.3 tok/s** | **~115 tok/s** |
| MTP K=4 (pruned 32K draft head, a=3.6) | `(6.1 + 4×0.21)/3.6 = 1.93 GB` | **152.4 tok/s** | **~122 tok/s** |
| MTP K=5 (pruned 32K draft head, a=4.2) | `(6.8 + 5×0.21)/4.2 = 1.87 GB` | **157.3 tok/s** | **~126 tok/s** |

*Note on KV cache at long context*: NemoChonk-Nano only has **8 DSA MQA layers** (`n_kv_heads = 1`, `head_dim = 256`, `topk = 2048`!) + 1 MTP layer. Even at 128K context, sparse top-2048 reads at most `8 × 2048 × 512 × 2 B = 16.8 MB` of KV per token (or `8.4 MB` in INT8 KV)! The 32 GDP layers are O(1) recurrent state (`50 MB` total R+W)! That means C=1 decode speed stays **nearly flat from 512 to 128K context**!

## 4. Prefill Theoretical Ceilings (Compute-Bound, 58.20 TOPS NAX INT8)

- Active FLOPs per token (short context): `2 × 6.7B = 13.4 GFLOPs/token`.
- Practical ceiling at 50% of measured NAX INT8 peak (`29.1 TOPS`): **`~2,170 tok/s`**!
- Practical ceiling at 35% (accounting for MoE grouping + GDP recurrent + norms): **`~1,500 tok/s`**!
- At 128K context: DSA indexer (`4 × 128 × 128K`) + Sparse MQA (`topk=2048` constant!) keeps long-context prefill O(L) for GDP/MoE and O(L·2048) for MQA + lightweight O(L²) only for 4-head 128-dim indexer!
