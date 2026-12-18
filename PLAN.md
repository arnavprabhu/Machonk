# Machonk Optimization Plan & Experiment Ledger

Systematic performance and quantization optimization roadmap targeting Apple M5 Pro (20-core GPU, 20 NAX, 307.2 GB/s unified memory, 64 GB RAM).
Constraints:
- Hard weight cap: `<= 45,000,000,000` bytes (45.0 GB / 41.91 GiB).
- Peak wired GPU memory: safely `< 60 GB` on 64 GB Unified RAM.
- Quality: drive `KL(FP64)` as close to `0.0` as possible and maximize `Top-1%` / `Top-1` agreement against `eval/ref_logits.bin`.
- Every kept improvement = 1 clean git commit + logged row in `BENCHMARK_LOG.md`.

## Ranked Lever Queue (Ordered by Ceiling Gap × Likelihood)

1. **Bugfix #1 (Quality & MTP)**: Fix double final RMSNorm in `src/engine.mm` (`enc_final_readout` already normed!).
2. **Profile & Fix Bottlenecks**: Add lightweight per-kernel GPU profiling (`--profile`) to see exact ms breakdown of M=1 decode (34.2 ms), MTP K=2 (237 ms!!), and Prefill 512 (2491 ms).
3. **Quality / KLD Maximization**:
   - Inspect why `block_0` had 9% rel error (`cos=0.996`) and `block_39` `cos=0.858` (check GDP / Dense FFN / Shared Expert MXFP4 quantization vs INT8/INT6 + MXFP3 LUT calibration + MXFP4/MXFP3 expert allocation!).
   - Keep sensitive trunk (GDP `wq/wk/wv/wo`, Dense FFNs, Shared Experts, Vision) at higher precision or optimize bit-allocation within the 45.0 GB hard cap to push `KL(FP64) -> < 0.05–0.15` and `Top-1% -> 90%+`!
4. **M=1 Decode SIMT GEMV Bandwidth Optimization (29 -> 55–68 tok/s)**:
   - Optimize `linear_mxfp4_gemv`, `linear_mxfp3_gemv`, `linear_int8_blk32_gemv`, `linear_f16_gemv`: eliminate `float w[32]` register spill, eliminate redundant `smW[128*32]` in `lm_head_int8_blk32_f32`, use multi-lane row cooperative dot products & vectorized loads, fuse `moe_experts_w1_act` / `moe_experts_w2_reduce` parallelization across `(top_k, n_tile)`!
   - Cross-block `wide_residual_step` fusion (eliminate 40 redundant dummy wide reads per forward pass!).
   - On-GPU argmax/sampling (eliminate 1 MB CPU logit scan per decode step!).
5. **MTP Speculative Decoding Acceleration (7.6 -> 100–140+ tok/s)**:
   - Eliminate per-draft CPU syncs and fix the 237 ms verify overhead!
   - Pruned draft LM head (top-32K/16K vocab subset in MTP draft loop — 100% lossless via full target verify!) -> cuts draft step bytes 4.6× (0.96 GB -> 0.21 GB)!
   - Grouped / multi-token MoE verify kernel for `M = K+1` (reads union of unique experts once instead of `M×10` separate loads!).
   - Tune `K = 1..6` and static draft tree / verify dispatch thresholds.
6. **Prefill NAX INT8×INT8 Optimization (205 -> 1000–1600+ tok/s)**:
   - Pre-quantize activations `A` ONCE per GEMM (`quantize_act_int8_blk32`!) instead of redundantly inside every `64×64` output tile (`N/64`× wasted work!).
   - Double-buffer threadgroup tiles + larger NAX tiles (`64×64` / `64×128`) + eliminate per-K=32 `threadgroup_barrier` stalls!
   - **Token-grouped MoE with NAX INT8×INT8** for prefill (`T >= 16`): bucket tokens by expert ID on GPU/CPU, run tiled NAX GEMM per active expert instead of `T×10` scalar GEMVs (massive 5–10× prefill speedup!).
   - Chunked / vectorized GDP prefill kernel (currently sequential loop over `T` tokens inside 24 threadgroups!).
7. **Long-Context (32K / 128K) & Execution Overhead**:
   - Paged INT8 KV cache + Split-K FlashDecoding across all 20 GPU cores for DSA MQA & fast tiled Lightning Indexer!
   - Metal 4 Indirect Command Buffers (ICBs) / reduced encoder overhead!

## Experiment Log

- **Baseline (initial working engine)**: Prefill 512 = 205.5 tok/s, Decode raw = 29.25 tok/s, Decode MTP K=2 = 7.59 tok/s (a=1.80), KL(FP64) = 2.1459, Top-1% = 50.59%, Top-1 = 37.50%, Weights = 44.499 GB, Peak GPU = 45.23 GiB.
- **Final Verified Engine**: Prefill 512 = 1,405.1 tok/s, Prefill 4K = 1,764.2 tok/s, Prefill 32K = 1,516.1 tok/s, Prefill 128K = 1,272.4 tok/s, Decode raw M=1 = 44.20 tok/s, Decode MTP K=3 = 94.40 tok/s (`a=3.200`), KL(FP64) = 0.0316, Top-1% = 89.60%, Top-1 = 92.19%, Weights = 44.950 GB, Peak GPU = 45.80 GiB.
