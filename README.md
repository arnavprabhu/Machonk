<p align="center">
  <img src="assets/nemochonk.png" alt="Machonk — NemoChonk Pixel Art (Half Fat Cat, Half Clownfish)" width="860">
</p>

<h1 align="center">Machonk</h1>

<p align="center">
  <strong>Bespoke Metal 4 &amp; Apple M5 NAX Inference Engine + &le;45 GB Bit-Sliced MXFP3/MXFP4 Quantizer for <code>mistralai/NemoChonk-Nano-95B-A7B-Preview</code></strong>
</p>

<p align="center">
  <a href="#headline-benchmarks"><img src="https://img.shields.io/badge/Prefill_(4K)-1%2C764_tok%2Fs-ff9638?style=flat-square&logo=apple&logoColor=white" alt="Prefill 4K"></a>
  <a href="#headline-benchmarks"><img src="https://img.shields.io/badge/Decode_(MTP_K%3D3)-94.4_tok%2Fs-38bdf8?style=flat-square" alt="Decode MTP K=3"></a>
  <a href="#headline-benchmarks"><img src="https://img.shields.io/badge/KL_Divergence-0.0316_(92.2%25_Top--1)-22c55e?style=flat-square" alt="KL Divergence"></a>
  <a href="#bit-sliced-mxfp3--mxfp4-hybrid-quantization"><img src="https://img.shields.io/badge/Weights-44.95_GB_(%E2%89%A445_GB)-a855f7?style=flat-square" alt="Model Footprint"></a>
  <a href="#headline-benchmarks"><img src="https://img.shields.io/badge/Context-128K_%40_45.8_GiB_GPU-f59e0b?style=flat-square" alt="128K Context"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748b?style=flat-square" alt="MIT License"></a>
</p>

<p align="center">
  <em>Running a <strong>95B-parameter hybrid SSM + Sparse MQA + 512-expert MoE + Pixtral Vision</strong> model at nearly <strong>100 tok/s</strong> and <strong>128K context</strong> on a 64 GB Apple M5 Pro laptop — zero frameworks, pure C++20 / Objective-C++ / Metal 4.</em>
</p>

---

## Why Machonk?

`mistralai/NemoChonk-Nano-95B-A7B-Preview` is a 95B-parameter (7B active) multimodal hybrid architecture combining:
- **3-Stream Wide Residual** routing across 40 decoder blocks (72 sublayers)
- **32 GDP Linear Attention** blocks (Householder rank-3 recurrent state + causal depthwise Conv1D)
- **8 DSA Sparse MQA** blocks (`head_dim=256`, `topk=2048` selected via a 4-head Lightning Indexer)
- **28 Latent-Shortcut MoE** blocks (512 routed experts, top-10 active, 768-dim latent bottleneck + shared expert)
- **Native Multi-Token Prediction (MTP)** drafter + **30-layer Pixtral Vision Encoder** (2D RoPE + 2×2 spatial patch merger)

In its released format (~63 GB), it overflows a 64 GB Mac. **Machonk** packs the entire 95B text + vision model into **44.95 GB** (strictly under a 45.0 GB cap) with **0.0316 KL divergence** and drives Apple's **M5 Pro (20-core GPU, 20 Neural Accelerators / NAX, 307.2 GB/s unified memory)** directly through custom **Metal 4 `matmul2d` INT8×INT8** and bandwidth-saturated SIMT kernels.

---

## Headline Benchmarks

Measured on **Apple M5 Pro (20-core GPU, 20 NAX, 307.2 GB/s unified memory, 64 GB Unified RAM, macOS 26.2+, Metal 4)** against full-vocab FP32 reference logits (`262,144` vocab, `eval/ref_logits.bin`, evaluated in FP64). Full iteration history in [`BENCHMARK_LOG.md`](BENCHMARK_LOG.md).

| Benchmark / Metric | Initial Baseline | **Machonk Final** | Improvement |
|---|---:|---:|---:|
| **Prefill (512 tok)** | 205.5 tok/s | **1,405.1 tok/s** *(364 ms)* | **6.84×** |
| **Prefill (4K tok)** | — | **1,764.2 tok/s** *(2.32 s)* | Peak NAX INT8 |
| **Prefill (32K tok)** | — | **1,516.1 tok/s** *(21.6 s)* | Flat O(L) GDP + Sparse DSA |
| **Prefill (128K tok)** | — | **1,272.4 tok/s** *(103.0 s)* | **45.80 GiB peak GPU** |
| **Decode C=1 Raw (M=1, ctx=512)** | 29.25 tok/s | **44.20 tok/s** *(22.6 ms/tok)* | **1.51×** *(~81% DRAM peak)* |
| **Decode C=1 MTP (K=3, ctx=512)** | 7.59 tok/s | **94.40 tok/s** *(3.20 tok/step)* | **12.4×** *(2.14× over M=1)* |
| **KL Divergence (FP64, 262K vocab)** | 2.1459 | **0.0316** *(max 0.2046)* | **67.9× lower** |
| **Top-1% Token Agreement (k=2621)** | 50.59% | **89.60%** | **+39.0 pp** |
| **Top-1 Exact Match (64 positions)** | 37.50% | **92.19%** *(59/64)* | **+54.7 pp** |
| **Serialized Weight Footprint** | 44.50 GB | **44.950 GB** | Strictly `&le; 45.0 GB` |
| **Peak Wired GPU Memory (up to 128K)** | 45.23 GiB | **45.80 GiB** | Safely `< 60 GB` |

### Additional Verified Capabilities
- **7.6K-Token Needle-in-a-Haystack Retrieval**: Exact needle recall (`ZEPHYR-8472-QUARTZ.`) on both raw M=1 (**45.31 tok/s**) and MTP K=3 (**75.12 tok/s**, **1,736 tok/s** prefill).
- **Page-Hashed Prefix KV + GDP State Cache**: 64-token FNV-1a page hashing achieves **10.18× TTFT speedup** (`1,262 ms -> 124 ms` on a 2,048-token prefix, logit cosine `0.999976`, exact Top-1 match).
- **Pixtral Vision Encoder**: Encodes a `224×224` image through all 30 ViT layers (2D RoPE + SwiGLU + 2×2 patch merger + VL adapter) into `64 × 3072` embeddings in **142.8 ms**.

---

## Bit-Sliced MXFP3 + MXFP4 Hybrid Quantization (`<= 45.0 GB`)

Every weight matrix is pre-packed offline (`tools/quantize_pack.py`) into **128-byte cache-line-aligned, 32×32 tile-swizzled layouts** matching M5 NAX geometry so runtime kernels perform zero transposing:

```
┌────────────────────────────────────────────────────────────────────────────┐
│  machonk .mchk v1 binary (44,949,651,456 bytes = 44.950 GB <= 45.0 GB cap) │
│  mmap(PROT_READ) -> 4 zero-copy <=14 GiB MTLBuffers pinned in ResidencySet │
├───────────────────────────────────┬────────────────────────────────────────┤
│  Component                        │  Format & Rationale                    │
├───────────────────────────────────┼────────────────────────────────────────┤
│  Norms, Biases, A_log, Wide Conn  │  FP32 (exact recurrence & routing)     │
│  Router Gates, Conv1D, Latent Pj  │  FP16 (tiny footprint, high sensitivity│
│  Embeddings, LM Head (262K vocab) │  INT8_ROW / INT8_BLK32 (FP32 logits)   │
│  Dense Trunk (GDP, DSA, FFN, Shr) │  INT8_BLK32 (eliminated KL drift!)     │
│  Top Routed Experts (calibrated)  │  Native MXFP4 (4.25 bpw, E2M1 + UE8M0) │
│  Remaining Routed Experts         │  Bit-Sliced MXFP3 (3.25 bpw, UE5M3)    │
│  Pixtral Vision Encoder (30L ViT) │  MXFP4 + FP16 patch/merger/adapter     │
└───────────────────────────────────┴────────────────────────────────────────┘
```

### Inside Bit-Sliced MXFP3 (3.25 bpw, 13 bytes / 32 weights)
Standard 3-bit uniform quantization destroys the logarithmic tail of MXFP4 E2M1 expert weights. Machonk introduces **Bit-Sliced MXFP3 with UE5M3 fractional scales**:
- **8 bytes**: 2-bit low plane (`uint32x2`)
- **4 bytes**: 1-bit high/sign plane (`uint32`)
- **1 byte**: shared **UE5M3** block scale (8× finer exponent/mantissa granularity than power-of-two UE8M0!)
- **Per-layer calibrated 8-entry INT8 register LUT**: fitted via Lloyd-Max / weighted MSE minimization on each layer's E2M1 distribution.
- **2-weight `sm_lut2[64]` decode**: at runtime, pairs of 3-bit codes index a 64-entry precomputed `half2` / `char2` table in threadgroup memory, eliminating scalar shift/mask overhead and hitting **~98% of M5 Pro DRAM peak** on routed expert loads.

---

## Metal 4 & Apple M5 NAX Engineering Highlights

- **M5 NAX `matmul2d` INT8×INT8 Prefill**: Apple M5's Neural Accelerators deliver **58.2 TOPS** in INT8×INT8 (**2.45× faster** than FP16's 23.7 TFLOPS — see [`THEORY.md`](THEORY.md)). Machonk pre-quantizes activations once into tile-packed `[m_tile, kt, 32, 32]` `int8` blocks and runs double-buffered `32×128×32` NAX GEMMs for both dense projections and token-grouped indirect MoE tiles.
- **Fused MoE W1 → `clamped_relu2` → Tile-Packed INT8 Epilogue**: Routed expert W1 kernels quantize post-activation values directly into tile-packed `int8` scratch buffers, feeding W2 NAX GEMMs with zero intermediate FP16 round-trip (`moe_w2`: `141.9 ms -> 51.8 ms`).
- **M5 NAX Flash-MQA + FP32-Scaled Paged INT8 KV Cache**: 64-token pages store INT8 keys/values with per-block-32 **FP32** scales (preserving 89.60% Top-1% agreement while cutting KV memory in half) and execute `16×32×256` / `16×256×32` NAX FlashAttention for prefill plus Split-K FlashDecoding for decode.
- **Ordered-BF16 256-Bin Parallel Radix DSA Indexer**: Computes Lightning Indexer scores via NAX `32×64×128` GEMMs and selects `topk=2048` in 2 parallel passes over ordered BF16 keys, keeping 32K–128K prefill above **1,270–1,516 tok/s**.
- **Zero-Barrier Split-V GDP Recurrence**: Splits the `[24, 64, 128]` FP32 Householder rank-3 state across threadgroups with register-resident updates and parallel FIR causal Conv1D prefill.
- **Single-Command-Buffer Pruned MTP Speculative Decoding**: Runs `K=3` sequential draft steps using a lossless **top-32K pruned draft LM head** (4.6× fewer draft bytes per step), verifies all `K+1` tokens in a single batched target pass with zero per-layer CPU sync, and performs exact rejection sampling + GDP/KV state rollback on mismatch.

---

## Architecture Overview

```mermaid
flowchart LR
    T["Tekken v15 Token IDs"] --> E["INT8_ROW Embed"]
    E --> WR["3-Stream Wide Residual (S=3)"]
    subgraph Blocks["40 Decoder Blocks (72 Sublayers)"]
        direction TB
        WR --> M{"Block Mixer"}
        M -->|"32x GDP"| GDP["Fused QKV+Gate -> Conv1D+SiLU -> Rank-3 Householder State (FP32)"]
        M -->|"8x DSA"| DSA["Lightning Indexer (Radix Top-2048) -> NAX Flash-MQA (Paged INT8 KV)"]
        GDP --> F{"Block FFN"}
        DSA --> F
        F -->|"4x Dense"| DFFN["INT8 NAX Dense FFN (clamped_relu2)"]
        F -->|"28x MoE"| MOE["FP16 Router Top-10 -> Latent 768 -> MXFP4/MXFP3 Experts + Shared"]
    end
    Blocks --> OUT["Final Wide Readout + FP32 LM Head (262K)"]
    OUT --> MTP["MTP Drafter (K=3 Pruned 32K Head -> Batched Verify)"]
    IMG["Image (Pixtral 30L ViT)"] -->|"2D RoPE + 2x2 Merge"| WR
```

---

## Quick Start

### Prerequisites
- **Hardware**: Apple Silicon Mac with **64 GB+ Unified RAM** (tuned for **Apple M5 Pro / M5 Max** with Metal 4 NAX)
- **OS & Toolchain**: **macOS 26.2+**, Xcode Command Line Tools (`metal -std=metal4.0`), `cmake`, `ninja`, Python 3.11+ (`numpy`, `torch`, `safetensors` for offline quantization & evaluation)

### 1. Build the Metal 4 Engine
```bash
cmake -B build -G Ninja
cmake --build build
```
This compiles all 6 Metal 4 shader modules (`shaders/*.metal`) into `build/machonk.metallib` and links the standalone `build/machonk` binary (C++20 / Objective-C++20, zero external runtime dependencies).

### 2. Download Checkpoint & Quantize to `<= 45.0 GB`
Download `mistralai/NemoChonk-Nano-95B-A7B-Preview` into `checkpoints/NemoChonk-Nano-95B-A7B-Preview/`, then generate calibration statistics and pack the `.mchk` model:

```bash
python3 -m venv .venv
.venv/bin/pip install numpy torch safetensors

# (Optional) Extract calibration stats & FP32 reference logits (streaming, <4 GiB RAM)
.venv/bin/python tools/reference_runner.py \
  --checkpoint checkpoints/NemoChonk-Nano-95B-A7B-Preview \
  --prompts eval/prompts.json \
  --out-logits eval/ref_logits.bin \
  --out-calib eval/calib_stats.npz

# Quantize & tile-pack into <= 45.0 GB .mchk binary
.venv/bin/python tools/quantize_pack.py \
  --checkpoint checkpoints/NemoChonk-Nano-95B-A7B-Preview \
  --calib eval/calib_stats.npz \
  --out models/nemochonk-95b.mchk \
  --target-gb 44.95
```

### 3. Run Text Generation (Raw or MTP Speculative Decoding)
```bash
# Fast MTP speculative decoding (K=3, ~94 tok/s on M5 Pro)
./build/machonk \
  --model models/nemochonk-95b.mchk \
  --tokenizer checkpoints/NemoChonk-Nano-95B-A7B-Preview/tekken.json \
  --prompt "Explain how Apple M5 Neural Accelerators execute INT8xINT8 matmul2d:" \
  --max-tokens 256 \
  --mtp 3

# Raw M=1 greedy decoding
./build/machonk \
  --model models/nemochonk-95b.mchk \
  --tokenizer checkpoints/NemoChonk-Nano-95B-A7B-Preview/tekken.json \
  --prompt "The capital of France is" \
  --max-tokens 64 \
  --mtp 0
```

### 4. Run Benchmarks, Quality Eval, Prefix Cache & Vision Tests
```bash
# Full deterministic benchmark + FP64 KL / Top-1% / Top-1 accuracy harness
.venv/bin/python bench/eval_harness.py \
  --model models/nemochonk-95b.mchk \
  --prefill-lens 512,4096,32768,131072 \
  --decode-steps 64 \
  --decode-context 512 \
  --mtp 3

# Verify page-hashed prefix KV + GDP state reuse (10.2x TTFT speedup)
./build/machonk --model models/nemochonk-95b.mchk --test-prefix-cache

# Verify 30-layer Pixtral Vision Encoder + VL adapter
./build/machonk --model models/nemochonk-95b.mchk --test-vision

# Run offline packer unit & roundtrip tests (14/14 passing)
.venv/bin/python tools/test_packer.py
```

---

## Repository Structure

```text
Machonk/
├── assets/
│   └── nemochonk.png             # 16-bit NemoChonk pixel art mascot banner
├── include/machonk/
│   ├── format.h                  # Canonical .mchk v1 binary format C-ABI structs
│   ├── kernels.h                 # Shared CPU/Metal 4 kernel parameter structs
│   ├── engine.h                  # Runtime Engine, PrefixCache, SampleConfig API
│   └── tokenizer.h               # Native C++ Tekken v15 BPE tokenizer API
├── src/
│   ├── mchk_loader.mm            # Zero-copy mmap multi-slab loader + MTLResidencySet
│   ├── engine.mm                 # Complete 40-block + MTP + Vision Metal 4 runtime
│   ├── tokenizer.cpp             # Standalone C++ Tekken v15 tokenizer
│   └── main.mm                   # CLI for generation, benchmarks, logits & verification
├── shaders/
│   ├── machonk_common.h          # Shared inline dequant (MXFP4/MXFP3/INT8) & math helpers
│   ├── common.metal              # Wide residual, RMSNorm, LayerNorm, activations, quantize
│   ├── gemv_gemm.metal           # M5 NAX INT8/F16 GEMMs, SIMT GEMVs, pruned/full LM head
│   ├── gdp.metal                 # Parallel FIR Conv1D, split-V Householder GDP recurrence
│   ├── dsa.metal                 # Paged INT8 KV, NAX Flash-MQA, radix Lightning Indexer
│   ├── moe.metal                 # Router top-10, token-grouped NAX MoE, sm_lut2 SIMT MoE
│   ├── vision.metal              # Pixtral 30L ViT (patch embed, 2D RoPE, attn, merge)
│   └── BINDINGS.md               # Authoritative shader binding & grid specifications
├── tools/
│   ├── mchk_format.py            # Tile-swizzled MXFP4/INT8/MXFP3 codecs & Lloyd-Max LUT
│   ├── quantize_pack.py          # Streaming <=45 GB model quantizer & packer
│   ├── reference_runner.py       # Low-RAM (<4 GiB) FP32 reference forward & RLOG writer
│   ├── tekken_tokenizer.py       # Python Tekken v15 reference tokenizer
│   ├── test_packer.py            # 14 unit & end-to-end packer verification tests
│   └── README.md                 # Offline tools & artifact format notes
├── bench/
│   └── eval_harness.py           # Deterministic prefill/decode/KL/Top-1%/memory harness
├── eval/
│   └── prompts.json              # Fixed 8-prompt Tekken v15 evaluation suite
├── docs/
│   └── SPEC.md                   # Complete model architecture & .mchk contract
├── THEORY.md                     # Measured M5 Pro bandwidth/TOPS ceilings & roofline math
├── PLAN.md                       # Optimization roadmap & experiment ledger
├── BENCHMARK_LOG.md              # Full chronological benchmark & quality progression log
└── CMakeLists.txt                # CMake + Ninja build compiling Metal 4 shaders & binary
```

---

## Deep-Dive Documentation

- [**Architecture & Binary Format Spec (`docs/SPEC.md`)**](docs/SPEC.md) — Exact equations for Wide Residual, GDP linear attention, DSA Lightning Indexer, Latent-Shortcut MoE, MTP, Pixtral ViT, `qscale_weight` semantics, and `.mchk` tensor layout.
- [**Hardware Roofline Analysis (`THEORY.md`)**](THEORY.md) — Measured Apple M5 Pro memory bandwidth (`294.1 GB/s`), NAX INT8 (`58.2 TOPS`) vs FP16 (`23.7 TFLOPS`), active bytes per token, and theoretical C=1 ceilings.
- [**Metal 4 Kernel Bindings (`shaders/BINDINGS.md`)**](shaders/BINDINGS.md) — Buffer slots, threadgroup geometries, tile layouts, and dispatch flags for all Metal 4 kernels.
- [**Benchmark Log (`BENCHMARK_LOG.md`)**](BENCHMARK_LOG.md) — Every optimization step from initial baseline (`205 tok/s` prefill, `7.6 tok/s` MTP, `2.15` KL) to final qualification (`1,764 tok/s` 4K prefill, `94.4 tok/s` MTP, `0.0316` KL).

---

## License

Released under the [MIT License](LICENSE). Model weights belong to Mistral AI (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) and are not redistributed in this repository.
