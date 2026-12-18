<p align="center">
  <img src="assets/nemochonk.png" alt="Machonk — NemoChonk Pixel Art (Half Fat Cat, Half Clownfish)" width="860">
</p>

<h1 align="center">Machonk</h1>

<p align="center">
  <strong>Bespoke Metal 4 &amp; Apple M5 NAX Inference Engine for <code>mistralai/NemoChonk-Nano-95B-A7B-Preview</code></strong>
</p>

<p align="center">
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Prefill_(4K)-1%2C808_tok%2Fs-ff9638?style=flat-square&logo=apple&logoColor=white" alt="Prefill 4K"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/C%3D4_Decode-109.5_agg_tok%2Fs-38bdf8?style=flat-square" alt="C=4 Decode"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/KL_Divergence-8.0e--4_(98.4%25_Top--1)-22c55e?style=flat-square" alt="KL Divergence"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/KV_Pool-4%C3%97256K_%3D_1M_FP16-f59e0b?style=flat-square" alt="1M FP16 KV"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748b?style=flat-square" alt="MIT License"></a>
</p>

<p align="center">
  Pure C++20 / Objective-C++ / Metal 4. Zero frameworks. 100% native MXFP4 experts, 4&times;256K (1M) paged FP16 KV with zero-copy prefix sharing, continuous batching (<code>C=1..4</code>), and MTP speculative decoding on Apple Silicon.
</p>

---

<details>
<summary><strong>Want your AI agent to set it up?</strong></summary>

Copy-paste this prompt into your coding agent (Claude Code, Codex, Antigravity, etc.):

```text
Set up and verify Machonk (https://github.com/arnavprabhu/Machonk) on this Mac for mistralai/NemoChonk-Nano-95B-A7B-Preview.

1. Inspect this machine first:
   - Check unified RAM (`sysctl -n hw.memsize`), Apple Silicon chip (`sysctl -n machdep.cpu.brand_string`), macOS version (`sw_vers`, Metal 4 requires macOS 26.2+), and free disk space (`df -h .`).
   - Clone/enter the Machonk repo, build the Metal 4 binary (`cmake -B build -G Ninja && cmake --build build -j`), and create `.venv` with `numpy`, `torch`, `safetensors`, `huggingface_hub`.

2. Download the checkpoint if `checkpoints/NemoChonk-Nano-95B-A7B-Preview/` is missing, then pack the required artifacts:
   - Always pack 100% native MXFP4 routed experts (49.6 GB, bit-exact):
     `.venv/bin/python tools/pack_mexp.py --checkpoint checkpoints/NemoChonk-Nano-95B-A7B-Preview --out models/nemochonk-95b-mxfp4.mexp`
   - If `eval/calib_stats.npz` exists (or after running `tools/reference_runner.py`), build the 29 KB warm-start table:
     `python3 tools/build_warm_table.py`
   - Pack the dense trunk `.mchk` matched to this Mac's RAM tier (below).

3. Tune profile, `--offload-cache-gb`, `--max-seq-len`, and KV precision strictly by detected RAM so peak GPU allocation stays safely below `recommendedMaxWorkingSetSize` with 0 swapouts:
   - 32 GB RAM:
     Pack `d0` dense (or `quantize_pack.py` / `d1` dense ~6 GB) + `--offload-experts models/nemochonk-95b-mxfp4.mexp --offload-cache-gb 14 --max-seq-len 262144 --max-slots 4` (INT8 KV default; or `MACHONK_KV_FP16=1 --max-seq-len 131072`).
   - 48 GB RAM:
     Use `d0` dense + `--offload-experts models/nemochonk-95b-mxfp4.mexp --offload-warm models/nemochonk-95b-mxfp4.mexp.warm --offload-cache-gb 24 --max-seq-len 524288 --max-slots 4` with `MACHONK_KV_FP16=1` (or `--max-seq-len 1048576` with default INT8 KV).
   - 64 GB RAM:
     Use `MACHONK_KV_FP16=1 --max-seq-len 1048576 --max-slots 4` (4x256K = 1M FP16 KV, 11.25 GiB) + `--offload-experts models/nemochonk-95b-mxfp4.mexp --offload-warm models/nemochonk-95b-mxfp4.mexp.warm`:
       * Speed profile: `models/nemochonk-95b.mchk` + `--offload-cache-gb 36` (or `40` max speed)
       * Balanced high-fidelity (`KL 8.8e-4`, `98.4%` Top-1): pack `--tier d3_i8lm` via `tools/pack_dense.py` + `--offload-cache-gb 36`
       * Max-fidelity (`KL 8.0e-4`, `98.4%` Top-1): pack `--tier d3` via `tools/pack_dense.py` + `--offload-cache-gb 34`
   - 96 GB RAM:
     Pack full FP16 dense (`tools/pack_dense.py --tier d3 --out models/nemochonk-95b-dense-d3.mchk`) + `--offload-experts models/nemochonk-95b-mxfp4.mexp --offload-warm models/nemochonk-95b-mxfp4.mexp.warm --offload-cache-gb 50 --max-seq-len 1048576 --max-slots 4` with `MACHONK_KV_FP16=1` (100% of all 14,848 MXFP4 experts fit in RAM -> 100% hit rate, 0 SSD reads).
   - 128+ GB RAM:
     Same full FP16 `d3` + `--offload-cache-gb 50` (all 14,848 MXFP4 experts 100% resident in RAM) + `MACHONK_KV_FP16=1 --max-seq-len 1048576 --max-slots 4` (or scale `--max-seq-len` up to `2097152` if desired).

4. Verify with `--bench-cb` (confirm 64/64 exact C=4 match, 0 swapouts via `vm_stat`) and `--test-long-context` (confirm 4/4 NIAH PASS and full-pool finite logits), then print the exact ready-to-run command for this Mac.
```

</details>

---

## Benchmarks

Measured on **Apple M5 Pro (20-core GPU, 20 NAX, 307.2 GB/s, 64 GB RAM, macOS 26.2+)** against full-vocab FP32 reference logits (`262,144` vocab, FP64 KL). All runs verified with **0 swapouts** and **64/64 (100%)** exact `C=4 vs C=1` greedy parity.

| Profile | 4K Prefill | `C=1` Decode | `C=4` Agg Decode | `C=4` @ `4×256K=1M` | `C=1` @ `1×1M` | Expert Hit (`C=4`) | `KL(FP64)` | Top-1 Exact | Peak GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **High-Speed Native MXFP4** (`d0` + 1M FP16 KV, 40 GB warm) | **1,808 tok/s** | **39.5** *(40.3 med)* | **109.5** *(112.6 med)* | **103.3 tok/s** | **26.4 tok/s** | **99.5%** | `3.98e-3` | `95.3%` (61/64) | `55.6 GiB` |
| **Sweet Spot** (`d3_i8lm` + 1M FP16 KV, 36 GB warm) | `~1,250 tok/s` | `28.1` *(28.9 med)* | **87.3** *(88.8 med)* | — | — | **99.1%** | **`8.80e-4`** | **`98.4%`** (63/64) | `54.7 GiB` |
| **Ultra-Fidelity** (`d3` 100% FP16 Dense + 1M FP16 KV, 34 GB warm) | `1,226 tok/s` | `25.9` *(26.8 med)* | **82.1** *(83.3 med)* | **79.9 tok/s** | **18.4 tok/s** | **98.9%** | **`8.01e-4`** | **`98.4%`** (63/64) | `53.6 GiB` |
| **In-RAM Compact** (`nemochonk-95b.mchk`, `<=45 GB`, 128K) | `1,764 tok/s` | **44.2** *(94.4 MTP)* | **124.7** *(125.0 med)* | n/a | n/a | `100%` | `3.16e-2` | `92.2%` (59/64) | `45.8 GiB` |

- **4-Agent Shared Prefix Cache**: **17–27.5× TTFT speedup** (`32/36` physical KV pages shared zero-copy + shared GDP checkpoints).
- **4-Agent 8K Needle-in-a-Haystack**: **4/4 (100%) PASS** on both `d0` and `d3`.
- **MTP Speculative Decoding (K=3)**: **94.4 tok/s** in-RAM (`a=3.20`) / **46.8 tok/s** warm median (`53.0 max`) on 1M FP16 KV native MXFP4.
- **Pixtral 30L Vision Encoder**: `224×224` image → `64×3072` embeddings in **142.8 ms**.

---

## RAM Sizing Guide

| Mac RAM | Dense `.mchk` | `--offload-cache-gb` | `--max-seq-len` (`4` slots) | KV Precision | Notes |
|---:|---|---:|---:|---|---|
| **32 GB** | `d0` (INT8) | `14` | `262144` (`4×64K`) | INT8 (default) | Fits cleanly with ~26 GiB GPU alloc |
| **48 GB** | `d0` (INT8) | `24` | `524288` (`4×128K`) | `MACHONK_KV_FP16=1` | Or `1048576` with INT8 KV |
| **64 GB** | `d0`, `d3_i8lm`, or `d3` | `34–40` | `1048576` (`4×256K`) | `MACHONK_KV_FP16=1` | `99.0–99.5%` hit rate, 0 swapouts |
| **96 GB** | `d3` (100% FP16) | `50` | `1048576` (`4×256K`) | `MACHONK_KV_FP16=1` | All 14,848 MXFP4 experts 100% in RAM |
| **128+ GB** | `d3` (100% FP16) | `50` | `1048576+` | `MACHONK_KV_FP16=1` | Zero SSD misses, max fidelity + headroom |

---

## Quick Start

**Requirements**: Apple Silicon Mac, **macOS 26.2+** (Metal 4), Xcode CLT, `cmake`, `ninja`, Python 3.11+ (`numpy`, `torch`, `safetensors`).

### 1. Build
```bash
cmake -B build -G Ninja && cmake --build build -j
```

### 2. Pack Model Weights
Download `mistralai/NemoChonk-Nano-95B-A7B-Preview` to `checkpoints/NemoChonk-Nano-95B-A7B-Preview/`, then pack:

```bash
python3 -m venv .venv && .venv/bin/pip install numpy torch safetensors

# Pack 100% native MXFP4 routed experts (49.6 GB, bit-exact) + 29 KB warm-start table
.venv/bin/python tools/pack_mexp.py --out models/nemochonk-95b-mxfp4.mexp
python3 tools/build_warm_table.py

# Pack dense trunk (choose one):
#   Ultra-fidelity (100% FP16 dense, 9.5 GiB, KL 8.0e-4)
.venv/bin/python tools/pack_dense.py --tier d3 --out models/nemochonk-95b-dense-d3.mchk
#   Sweet spot (FP16 trunk + INT8 lm_head, 8.8 GiB, KL 8.8e-4)
.venv/bin/python tools/pack_dense.py --tier d3_i8lm --out models/nemochonk-95b-dense-d3-i8lm.mchk
#   Or <=45 GB standalone in-RAM / high-speed d0 dense:
.venv/bin/python tools/quantize_pack.py --calib eval/calib_stats.npz --out models/nemochonk-95b.mchk --target-gb 44.95
```

### 3. Run
```bash
# Native MXFP4 + 1M FP16 KV generation (64 GB example)
MACHONK_KV_FP16=1 ./build/machonk \
  --model models/nemochonk-95b-dense-d3-i8lm.mchk \
  --tokenizer checkpoints/NemoChonk-Nano-95B-A7B-Preview/tekken.json \
  --offload-experts models/nemochonk-95b-mxfp4.mexp \
  --offload-warm models/nemochonk-95b-mxfp4.mexp.warm \
  --offload-cache-gb 36 --max-seq-len 1048576 \
  --prompt "Explain Apple M5 NAX matmul2d:" --max-tokens 256 --mtp 3

# 4-agent continuous batching + shared prefix cache benchmark
MACHONK_KV_FP16=1 ./build/machonk \
  --model models/nemochonk-95b.mchk \
  --tokenizer checkpoints/NemoChonk-Nano-95B-A7B-Preview/tekken.json \
  --offload-experts models/nemochonk-95b-mxfp4.mexp \
  --offload-warm models/nemochonk-95b-mxfp4.mexp.warm \
  --offload-cache-gb 40 --max-seq-len 1048576 --max-slots 4 --bench-cb

# Full 4x256K=1M & 1x1M validation + 4-agent 8K NIAH
MACHONK_KV_FP16=1 ./build/machonk \
  --model models/nemochonk-95b-dense-d3.mchk \
  --tokenizer checkpoints/NemoChonk-Nano-95B-A7B-Preview/tekken.json \
  --offload-experts models/nemochonk-95b-mxfp4.mexp \
  --offload-warm models/nemochonk-95b-mxfp4.mexp.warm \
  --offload-cache-gb 34 --max-seq-len 1048576 --max-slots 4 --test-long-context
```

---

## Docs
- [Architecture & `.mchk` Spec](docs/SPEC.md)
- [Hardware Roofline & Memory Math](THEORY.md)
- [Benchmark & Quality Log](BENCHMARK_LOG.md) · [Optimization Ledger](PLAN.md)
- [Offline Tools](tools/README.md) · [Metal 4 Shader Bindings](shaders/BINDINGS.md)

## License
[MIT](LICENSE). Model weights belong to Mistral AI (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) and are not redistributed here.
