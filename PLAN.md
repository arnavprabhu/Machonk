# Machonk Optimization Plan & Experiment Ledger

Systematic performance, quality, and multi-agent continuous-batching hillclimb targeting Apple M5 Pro (20-core GPU, 20 NAX, 307.2 GB/s unified memory, 64 GB Unified RAM, `recommendedMaxWorkingSetSize = 60.80 GiB`).

## Constraints & Objectives
- Preserve **100% native MXFP4 fidelity** across all 29 MoE layers × 512 routed experts (`models/nemochonk-95b-mxfp4.mexp`, 49.628 GB, zero MXFP3 degradation).
- Maintain a **high-precision 1M-token (`1,048,576`) FP16 KV pool** (`16,384` pages × `64` tok/page = `11.25 GiB`) serving **4 concurrent agent slots × ~256K context** with zero-copy content-addressed prefix caching + GDP checkpoint sharing.
- Support **true continuous batching (`C = 1..4`)** without regressing `C = 1` or the in-RAM 44.95 GB `.mchk` control.
- Avoid Apple M5 Metal residency cliffs (stay safely below `60.80 GiB`, zero swapouts).
- Minimize `KL(FP64)` against `eval/ref_logits.bin` (64 positions × 262,144 vocab), maximize `Top-1` exact match & `Top-1%` token agreement, and validate full-context (`4 × 256K = 1M` and `1 × 1M`) correctness.

## Completed Hillclimb Iterations (Session 2 — Native MXFP4, 4×256K=1M KV, Continuous Batching, Ultra-Fidelity)

1. **Iter 8a (`c63c381`) — 100% Native MXFP4 `.mexp` + Metal Residency-Cliff Fix [KEEP]**
   - Packed `models/nemochonk-95b-mxfp4.mexp` (all 14,848 routed experts bit-exact native MXFP4, 16 KiB aligned).
   - Root-caused the Apple M5 36–990 ms offload stall to `[queue addResidencySet:]` revalidation on large writable shared buffers; eliminated it via `<= 4 GB` `newBufferWithLength:` pools + pre-encoded chained CBs + ARM64 `yield` spin-wait + residency-set bypass in offload mode.
   - Impact: `KL(FP64)` dropped **8.7×** (`0.03159 → 0.00364`), `Top-1%` `89.60% → 96.26%`, `Top-1` `92.19% → 95.31%`; 1M FP16 KV offload decode jumped `10.13 → 38.87 tok/s` (cold `9.67 → 35.21 tok/s`).

2. **Iter 8b (`c80d5ce`) — 4×256K=1M Paged KV Pool + Zero-Copy Prefix Cache + `C=1..4` Continuous Batching + M5 NAX FP16 Flash-MQA [KEEP]**
   - Implemented `PagedKvPool` (16,384 × 64-tok pages, O(1) refcounting + FNV-1a page-hash zero-copy sharing + LRU eviction), shared `SlotGdpCheckpoint` LRU cache, batched multi-slot GDP & paged DSA kernels, and `dsa_sparse_mqa_nax_paged_f16`.
   - Impact: `64/64 (100%)` exact `C=4 vs C=1` greedy equivalence, `26.15×` shared-prefix TTFT speedup (`32/36` pages shared zero-copy), `C=4 = 102.11 agg tok/s` (Native MXFP4 1M FP16 KV) / `123.01 agg tok/s` (in-RAM control), 1M FP16 KV 4K prefill `1492 → 1629 tok/s` (+9.1%).

3. **Iter 8c (`88fe178`) — Native MXFP4 Kernel Optimization (Experiment D1) [KEEP]**
   - Added threadgroup `sm_e2m1_f2[256]` (`float2`) and `sm_e2m1_i8[256]` (`char2`) byte-pair LUTs across all MXFP4 SIMT & NAX kernels, plus register-only `m_tot == 1/2` and single-decode `m_tot >= 3` grouped MoE paths in `shaders/moe.metal`.
   - Impact: 1M FP16 KV 4K prefill `1628.6 → 1720.8 tok/s` (+5.7%), `C=4` `102.11 → 103.56 agg tok/s`, `T=4` MoE kernel time `8.67 ms` (10.8% faster than old MXFP3's `9.61 ms`!).

4. **Iter 8d (`2636ea4`) — Proportional Pools, Frequency-Guarded SLRU, Direct 1-Miss `pread`, and `MWRM` Warm-Start (Experiment D2) [KEEP]**
   - Fixed 4-layer vs 2-layer pool capacity imbalance via layer-proportional slot allocation; added W-TinyLFU-style hit-count protection + periodic aging to SLRU; bypassed worker wakeup for `n_miss == 1` + caller work-stealing for `n_miss >= 2`; added `tools/build_warm_table.py` (`--offload-warm`, 13.9 GB/s startup preloader).
   - Impact: Cold `32 GB` `C=4` jumped `103.56 → 107.79 agg tok/s` (+4.1%, SSD read -14.6%); Warm `40 GB` hit **`C=1 = 39.45 tok/s` (med `40.25`, `99.0%` hit)**, **`C=4 = 109.51 agg tok/s` (med `112.63`, `99.5%` expert hit)**, and **2.18× faster cold TTFT** (`4215 → 1933 ms`).

5. **Iter 8e (`3ccd6e9`) — M5 NAX `FP16×FP16` Grouped MoE + FP16 Dense Trunk Tiers (Experiment D3) [KEEP]**
   - Root-caused remaining KL (`2.36e-3`) on full-FP16 dense trunk to prefill INT8 quantization of squared `ReLU²` MoE activations.
   - Built double-buffered `moe_grouped_w1_act_nax_f16` / `moe_grouped_w2_nax_f16` (`mode::multiply_accumulate`, zero activation quantization), `embed_lookup_f16`, FP16 `lm_head`, and `tools/pack_dense.py` (`d3` & `d3_i8lm`).
   - Impact: **`d3` (100% FP16 Dense + Native MXFP4 + 1M FP16 KV)** achieved **`KL_mean = 8.01e-04` (39.5× reduction vs baseline)**, **`KL_max = 6.63e-03` (30.8× reduction)**, **`Top-1% = 97.98%`**, **`Top-1 = 98.44% (63/64)`** at full `chunk=2048` (`C=4 = 82.1 agg tok/s`, `53.56 GiB`). **`d3_i8lm`** sweet spot achieved **`KL_mean = 8.80e-04`**, **`Top-1 = 98.44% (63/64)`**, **`C=4 = 87.3 agg tok/s` (med `88.8`, `99.1%` hit)** in `54.72 GiB`.

6. **Iter 8f (`0337d1c`) — Long-Context 256K–1M Lightning Indexer & 64-TG Split-K Radix Top-K + Full Validation Suite (Experiment D4) [KEEP]**
   - Rewrote `dsa_indexer_scores_smallm_paged` to process 1 full 64-token physical page per TG with register-staged `q_idx[0..3]` / `w_proj[0..3]` (64× fewer PT lookups, 8× fewer TG launches/device loads).
   - Added 64-TG parallel split-K radix top-k (`dsa_radix_{hist1,reduce_bin1,emit1_hist2,reduce_bin2,emit2}_paged`) saturating all 20 GPU cores for `total_len > 16384`.
   - Impact: **4/4 (100%) 8K concurrent 4-agent NIAH PASS** (both `d0` and `d3`), **`C=4 @ 32K = 123.78 agg tok/s`**, **`C=4 @ 4×256K (1M active!) = 103.28 agg tok/s` (`25.82 tok/s/agent`)**, **`C=1 @ 1,048,576 = 26.43 tok/s`** (`d0`, `51.84 GiB`) / **`18.40 tok/s`** (`d3`, `53.56 GiB`), zero swapouts, zero NaN/Inf.
