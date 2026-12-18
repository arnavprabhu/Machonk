# Machonk Theoretical Ceilings (Apple M5 Pro 20C GPU, 64 GB Unified RAM)

Measured directly on Apple M5 Pro (`Mac17,9`, macOS 26.2+, Metal 4, 18 CPU cores, 20-core GPU, 20 NAX, `maxBufferLength = 38.88 GiB`, `recommendedMaxWorkingSetSize = 60.80 GiB`, `iogpu.wired_limit_mb = 62259`).

## 1. Measured Hardware Limits

| Hardware Metric | Spec Sheet | Measured (Metal 4) | Notes |
|---|---:|---:|---|
| Read Bandwidth (512 MiB) | 307.2 GB/s | **294.11 GB/s** | 95.7% of spec |
| Copy Bandwidth (512 MiB) | 307.2 GB/s | **276.85 GB/s** | R+W combined |
| NAX INT8×INT8 (`4096³`) | ~60 TOPS | **58.20 TOPS** | **2.45×** faster than FP16 |
| NAX FP16×FP16 (`4096³`) | ~24 TFLOPS | **23.71 TFLOPS** | |
| NVMe Sequential Read (`F_NOCACHE`, 8 threads) | — | **13.8–13.9 GB/s** | Measured during MWRM warm-start |

## 2. Memory & Bandwidth Budget for 100% Native MXFP4 + 1M FP16 KV (4 × 256K)

### Persistent Unified Memory Footprint (Cap: `60.80 GiB` working set)
| Component | `d0` (INT8 Dense, Speed) | `d3_i8lm` (FP16 Trunk + INT8 LM) | `d3` (100% FP16 Dense, Ultra-Fidelity) |
|---|---:|---:|---:|
| Dense Text Weights | 5.88 GiB (w/ ViT) | 8.76 GiB | 9.46 GiB |
| 1M FP16 KV Pool (8 DSA layers, 16,384 × 64-tok pages, K+V+K_idx) | 11.25 GiB | 11.25 GiB | 11.25 GiB |
| Scratch / GDP 4-Slot State / Activations | 0.29 GiB | 0.29 GiB | 0.29 GiB |
| Native MXFP4 Expert Cache (`<= 4 GB` pools, zero residency cliff) | 33.5–37.3 GiB (`36–40 GB`, 72–80% of all 14,848 experts) | 33.5 GiB (`36 GB`, 72% experts) | 31.7 GiB (`34 GB`, 68% experts) |
| **Total GPU Allocation** | **51.8–55.6 GiB** | **54.7 GiB** | **53.6 GiB** |

### Active Bytes per Decode Step (at 294.11 GB/s Measured Read BW)
| Mode | Dense Trunk + LM Head | Active Native MXFP4 Experts (8/512 per tok) | GDP + Sparse Top-2048 FP16 KV | Total Bytes / Step | Theoretical BW Ceiling | Achieved (`0337d1c`) | % of Ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`d0` `C=1` (ctx 2K–4K)** | 4.95 GB | 0.75 GB (`28×8×3.34 MB`) | 0.08 GB | **5.78 GB** | **50.9 tok/s** (19.6 ms) | **40.25 tok/s med** (24.85 ms) | **79.1%** |
| **`d0` `C=4` (ctx 2K–4K)** | 4.95 GB (4× amortized!) | ~2.60 GB (~28 unique/layer) | 0.27 GB | **7.82 GB** | **150.4 agg tok/s** (26.6 ms) | **112.63 med / 109.51 mean** (35.5 ms; GPU kernel 29.7 ms) | **74.9% wall / 89.6% GPU** |
| **`d0` `C=4` @ `4×256K=1M`** | 4.95 GB | ~2.60 GB | 0.27 GB + 2.15 GB indexer | **9.97 GB** | **118.0 agg tok/s** (33.9 ms) | **103.28 agg tok/s** (38.7 ms) | **87.5%** |
| **`d0` `C=1` @ `1×1M`** | 4.95 GB | 0.75 GB | 0.08 GB + 2.15 GB indexer | **7.93 GB** | **37.1 tok/s** (27.0 ms) | **26.43 tok/s** (37.8 ms) | **71.2%** |
| **`d3` `C=4` (100% FP16 dense)** | 8.55 GB (4× amortized!) | ~2.60 GB | 0.27 GB | **11.42 GB** | **103.0 agg tok/s** (38.8 ms) | **83.33 med / 82.11 mean** (48.0 ms) | **80.9%** |
| **In-RAM Control `C=4` (MXFP3/4)** | 4.95 GB | ~2.10 GB | 0.27 GB | **7.32 GB** | **160.7 agg tok/s** (24.9 ms) | **125.00 med / 124.69 mean** (32.0 ms) | **77.8%** |

## 3. Why 1M-Token Context Scales Almost Flat on NemoChonk-Nano
- Only **8 of 40** blocks are DSA MQA (`n_kv_heads = 1`, `head_dim = 256`, `topk = 2048`), while **32 of 40** blocks are O(1)-state Gated Delta Product (GDP).
- At **1,048,576 tokens** (`4 × 256K` or `1 × 1M`), 100% FP16 KV + FP16 Lightning Indexer keys take only **`11.25 GiB`** total (`8 × 1,048,576 × (256+256+128) × 2 B = 10.0 GiB` + 1M MTP layer = `11.25 GiB`).
- Per-token attention reads a constant `topk = 2048` keys (`16.8 MB` across all 8 DSA layers), while the Lightning Indexer scans `8 × L × 128 × 2 B` (`2.15 GB` at 1M, `537 MB` at 256K) across all 20 GPU cores via our 64-key/page register-staged scorer and 64-TG parallel split-K radix top-k.
- Expert routing frequency in `eval/calib_stats.npz` is heavily Zipf-skewed: top 65% / 72% / 80% / 85% of experts cover **97.97% / 99.00% / 99.60% / 99.85%** of all routing mass, enabling `99.0–99.5%` steady-state cache hit rates in 36–40 GB RAM with zero residency cliffs.
