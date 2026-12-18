# Machonk Metal 4 Kernel Binding Reference (`shaders/BINDINGS.md`)

This file is the authoritative host-side binding contract for every kernel
compiled into `build/machonk.metallib` from `shaders/*.metal`. Parameter structs
and enums are the unmodified canonical definitions in
`include/machonk/format.h` and `include/machonk/kernel_abi.h`.

## 1. Global conventions

- Every kernel documented below uses **`[[buffer(0)]]` = parameter struct**
  (`constant Struct&`) bound by copying the struct bytes (`setBytes:length:
  sizeof(Struct)`) or by binding a buffer containing the struct, **except**
  the `vision.metal` kernels, which use scalar constants
  (`constant uint&` / `constant float&`, each bound with 4-byte `setBytes`) in
  the buffer indices listed in their tables, followed by device buffers.
- All buffer arguments listed in a kernel signature **must be bound to a
  valid, non-nil `MTLBuffer`** even when the kernel does not read/write them
  for the current parameter values (e.g. `do_write == 0`, `do_read2 == 0`,
  `save_snapshots == 0`, or a dummy `cu_seqlens`/`topk_indices`). A small
  zero-filled scratch buffer works for unused bindings.
- `threads` below is `threadsPerThreadgroup`; `grid` is the number of
  threadgroups (`dispatchThreadgroups:threadsPerThreadgroup:`).
- All `fp16` buffers are IEEE binary16 (`half`), all `fp32` buffers are
  `float`; int8/int32/uint8 are as named.
- `MchkTensorDesc` / weight buffers are bound at the base pointer of the
  relevant payload; tensor slices stored in tile-swizzled layouts can be
  selected with `setBuffer:offset:atIndex:` (all tile payloads are 128 B
  aligned).

### Extra `GemmParams.flags` bits

Bits 0..2 are the canonical `MCHK_FLAG_*` bits. The linear kernels additionally
define:

| Bit | Macro | Meaning |
|-----|-------|---------|
| 8 | `MCHK_GEMM_FLAG_FP32_OUT` | Output C is `float [M,N]` instead of `half [M,N]` |
| 9 | `MCHK_GEMM_FLAG_A_FP32` | Input activation A is `float [M,K]` instead of `half [M,K]` (only used by `lm_head_int8_blk32_f32`; all other linear kernels take fp16 A) |

For MXFP3/MXFP4 weight scale bytes: default is UE8M0 biased exponent
(`scale = 2^(e-127)`, `e==0 => 0`). If `p.flags & MCHK_FLAG_FP8_SCALE`, the
byte is decoded as FP8 E4M3FN instead. `MCHK_FLAG_PER_ROW_SCALE` is used by
`embed_lookup_int8_row`. `MCHK_FLAG_TRANSPOSED` is not supported by these
kernels (weights must be stored `[N,K]` tile-swizzled as documented in
`format.h`).

### Weight format layouts (recap of `format.h`)

Let `Ntiles = N/32`, `Ktiles = K/32`, `tile = n_tile*Ktiles + k_tile`.

- **`MCHK_F16` / `MCHK_F32`**: plain row-major weight `[N,K]`.
- **`MCHK_INT8_BLK32`**:
  - `W_data[tile]`: 1024 B = `[32 rows n][32 cols k] int8_t` row-major
    (`W_data[tile*1024 + row*32 + k]`).
  - `W_scales[tile*32 + row]`: `half`, dequant `w = float(q)*float(scale)`.
- **`MCHK_MXFP4`**:
  - `W_data[tile]`: 512 B = 32 rows × 16 bytes; for row `r`, byte `b`
    (offset `r*16+b`) holds `k=2b` in low nibble, `k=2b+1` in high nibble.
  - `W_scales[tile*32 + r]`: UE8M0 byte.
  - Dequant: `w = float(MCHK_E2M1_X2_I8[nib]) * 0.5f * ue8m0(scale)`.
- **`MCHK_MXFP3`** (Bit-Sliced):
  - `W_data[tile]`: `MchkMxfp3Tile`, 384 B. Row `r`:
    `lo` words at byte `r*8` and `r*8+4` (2-bit planes for `k=0..15`,
    `k=16..31`), `hi` word at byte `256+r*4` (sign/high bit for `k=0..31`).
  - `W_scales[tile*32 + r]`: UE8M0 (or FP8 E4M3 with `MCHK_FLAG_FP8_SCALE`).
  - `code = (((hi>>k)&1)<<2) | ((lo_word >> ((k%16)*2)) & 3)`.
  - Dequant: `w = float(lut[code]) * lut_scale * scale`.
  - `lut[8]` and `lut_scale` come from `GemmParams.lut / lut_scale` for linear
    kernels or `MoeExpertParams.w1_lut / w1_lut_scale` and
    `w2_lut / w2_lut_scale` for MoE expert kernels.
- **`MCHK_INT8_ROW`**: plain row-major `[N,K] int8_t`; scales are
  `half [N, K/32]` (or `half [N]` with `MCHK_FLAG_PER_ROW_SCALE`).

### Tile format size expectations

The tile-swizzled formats are addressed as `[N/32, K/32, ...]`; the model
dimensions (`K`, `N`) are multiples of 32. Kernels bounds-check partial `N`
tiles where possible. For predictably correct results, keep `K % 32 == 0`
for INT8_BLK32/MXFP4/MXFP3 weight payloads and `N % 32 == 0` when packing
those layouts.

---

## 2. `common.metal`

### `wide_residual_init`
- **Params**: `WideResidualParams p` (`T, D, num_streams` used).
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant WideResidualParams&` | — | params |
  | 1 | `device const half*` | `[T, D]` | `embed` |
  | 2 | `device half*` | `[T, num_streams, D]` | output `streams` |
- **Grid**: `ceil(T*num_streams*D / 256)` × 1 × 1; **threads**: 256.
- **Semantics**: `streams[t,s,:] = embed[t,:]` for every `s`.

### `wide_residual_step`
- **Params**: `WideResidualParams p` (`T, D, num_streams, do_write, do_read2,
  eps, max_forget`).
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant WideResidualParams&` | — | params |
  | 1 | `device const half*` | `[T, S, D]` | `streams_in` |
  | 2 | `device half*` | `[T, S, D]` | `streams_out` (may alias `streams_in`; used if `do_write`) |
  | 3 | `device const half*` | `[T, D]` | `update` |
  | 4 | `device const half*` | `[T, D]` | `extra_update` (always added to `update` when `do_write != 0`) |
  | 5 | `device const float*` | `[S]` | `write_logit` fp32 |
  | 6 | `device const float*` | `[S]` | `retention_logit` fp32 |
  | 7 | `device const float*` | `[S]` | `read_logit1` fp32 |
  | 8 | `device const float*` | `[D]` | `norm_w1` fp32 |
  | 9 | `device half*` | `[T, D]` | `out1` fp16 |
  | 10 | `device const float*` | `[S]` | `read_logit2` fp32 (used if `do_read2`) |
  | 11 | `device const float*` | `[D]` | `norm_w2` fp32 (used if `do_read2`) |
  | 12 | `device half*` | `[T, D]` | `out2` fp16 (written if `do_read2`) |
- **Grid**: `(T, 1, 1)`; **threads**: 256.
- **Requires**: `D <= 3072`, `num_streams <= 3` (model: 3072 / 3).
- **Semantics**
  - `write[s] = 2 * sigmoid(write_logit[s])`
  - `ret[s] = 1 - max_forget * sigmoid(-retention_logit[s])`
  - If `do_write`: for each token/dim `u = update + extra_update`,
    `streams_out[t,s,d] = streams_in[t,s,d]*ret[s] + u*write[s]`; reads use
    the new stream values. If `!do_write`, reads use `streams_in` directly
    and `streams_out` is not written.
  - `mix1 = sum_s sigmoid(read_logit1[s]) * streams[t,s,:]`;
    `out1 = RMSNorm(mix1, norm_w1, eps)` as fp16 (two-pass RMSNorm over `D`).
  - If `do_read2`: `mix2 = sum_s sigmoid(read_logit2[s]) * streams[t,s,:]`;
    `out2 = RMSNorm(mix2, norm_w2, eps)` as fp16.
  - When `do_read2 == 0`, `out2` is not written; buffers 10..12 may be dummy
    (or aliases of 7..9).
- **Typical wide-residual pipeline**
  - Capture pre-write reads at block start: call with `do_write=0`,
    `do_read2=1`; bind `read_logit1 = attn_conn.read_logit`,
    `norm_w1 = attn_norm.weight`, `read_logit2 = moe.shortcut_read_logit`,
    `norm_w2 = moe.shortcut_norm.weight` to get `x_mixer` in `out1` and
    `x_shortcut` in `out2` (for non-MoE blocks use `do_read2=0`).
  - After mixer/FFN compute: call with `do_write=1` and the connection's
    `write_logit`/`retention_logit`, `update` + `extra_update` (bind a
    zero-filled buffer of `T*D` halves for `extra_update` when not summing two
    updates; for MoE write `update = shared_out`, `extra_update = routed_out`).
    `read1`/`out1` may simultaneously produce the next RMSNormed input
    (`x_ffn` or next block's `x_mixer`); `read2`/`out2` similarly produce a
    second post-write readout if ever needed.
  - Final readout after block 39: call with `do_write=0`, `do_read2=0`,
    `read_logit1 = wide_residual_readout.read_logit`,
    `norm_w1 = norm.weight`, `out1 = final_h`, and the wide-residual eps.

### `rms_norm_f16` / `rms_norm_f32`
- **Params**: `RmsNormParams p` (`T, D, eps, group_size`). `group_size == 0`
  or `>= D` performs one RMSNorm over all `D` elements; a positive
  `group_size < D` dividing `D` performs grouped RMSNorm in chunks of that size.
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant RmsNormParams&` | — | params |
  | 1 | `device const half*` (f16) / `device const float*` (f32) | `[T, D]` | input |
  | 2 | `device const float*` | `[D]` | weight fp32 |
  | 3 | `device half*` (f16) / `device float*` (f32) | `[T, D]` | output |
- **Grid**: `(T, 1, 1)`; **threads**: 256.
- **Semantics**: `y = x * rsqrt(mean(x^2) + eps) * weight` per group.

### `layer_norm_f16`
- **Params**: `RmsNormParams p` (`T, D, eps`; `group_size` ignored).
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant RmsNormParams&` | — | params |
  | 1 | `device const half*` | `[T, D]` | input |
  | 2 | `device const float*` | `[D]` | weight fp32 |
  | 3 | `device const float*` | `[D]` | bias fp32 |
  | 4 | `device half*` | `[T, D]` | output |
- **Grid**: `(T, 1, 1)`; **threads**: 256.
- **Semantics**: LayerNorm with biased variance: `y = (x-mean) *
  rsqrt(var + eps) * weight + bias`.

### `clamped_relu2_f16`
- **Params**: `ClampedRelu2Params p` (`numel, clamp_scale, inv_clamp_scale`).
- **Bindings**: `(0)` params; `(1)` `device const half* x [numel]`;
  `(2)` `device half* out [numel]` (may alias `x`).
- **Grid**: `ceil(numel/256)` × 1 × 1; **threads**: 256.
- **Semantics**: `y = max(0, clamp_scale * tanh(x/clamp_scale))^2` computed in
  fp32 with saturating tanh; output fp16.

### `add_f16`
- **Params**: `ClampedRelu2Params p` (`p.numel` used; other fields ignored).
- **Bindings**: `(0)` params; `(1)` `device const half* a [numel]`;
  `(2)` `device const half* b [numel]`; `(3)` `device half* c [numel]`
  (`c` may alias `a` or `b`).
- **Grid**: `ceil(numel/256)` × 1 × 1; **threads**: 256.
- **Semantics**: `c = fp16(float(a) + float(b))`.

### `embed_lookup_int8_row`
- **Params**: `GemmParams p` (`M = num_tokens`, `N = vocab_size`,
  `K = dim`, `flags`: `MCHK_FLAG_PER_ROW_SCALE` selects per-row scales).
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant GemmParams&` | — | params |
  | 1 | `device const int32_t*` | `[T]` | `token_ids` |
  | 2 | `device const int8_t*` | `[N, K]` | row-major `MCHK_INT8_ROW` weights |
  | 3 | `device const half*` | `[N, K/32]` or `[N]` | scales fp16 |
  | 4 | `device half*` | `[T, K]` | output fp16 embeddings |
- **Grid**: `ceil(T*K/256)` × 1 × 1; **threads**: 256.
- **Semantics**: `out[t,k] = weight[id,k] * scale`; invalid token ids
  (`id < 0 || id >= N`) write `0`.

### `quantize_act_int8_blk32`
- **Params**: `GemmParams p` (`M`, `K` used).
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant GemmParams&` | — | params |
  | 1 | `device const half*` | `[M, K]` | input fp16 |
  | 2 | `device int8_t*` | `[M, K]` | output int8 |
  | 3 | `device half*` | `[M, K/32]` | output block scales fp16 |
- **Grid**: `ceil(M*ceil(K/32) / 4)` × 1 × 1; **threads**: 128 (4 warps,
  one 32-element block per warp).
- **Semantics**: per 32-element block, `scale = max(abs(x))/127`,
  `q = rint(x / (max_abs/127))` clamped to `[-127,127]` (all zero if
  `max_abs == 0`); scale stored as fp16 (`scale = 0` if all zero).

---

## 3. `gemv_gemm.metal`

All linear kernels take `constant GemmParams& p [[buffer(0)]]` with `M, N,
K, dtype, flags, lut_scale, lut[8]`. `A` is always fp16 `[M,K]` row-major
except `lm_head_int8_blk32_f32` which supports fp32 `A` via
`MCHK_GEMM_FLAG_A_FP32`.

### `linear_f16_gemv` (M = 1..3)
- **Bindings**: `(0)` `GemmParams`; `(1)` `device const half* A [M,K]`;
  `(2)` `device const half* W [N,K]` row-major; `(3)` `device void* out`
  (`half [M,N]`, or `float [M,N]` if `flags & MCHK_GEMM_FLAG_FP32_OUT`).
- **Grid**: `(N, 1, 1)` threadgroups (one per output row); **threads**: 256.
- **Semantics**: fp32 dot products, fp16 weights/inputs, fp32/fp16 output.

### `linear_f16_gemm` / `linear_f16_gemm_f32`
- **Bindings**: `(0)` `GemmParams`; `(1)` `device const half* A [M,K]`;
  `(2)` `device const half* W [N,K]` row-major; `(3)` `device void* out`
  (`linear_f16_gemm`, fp32 if flags bit 8) or `device float* out`
  (`linear_f16_gemm_f32`, always fp32).
- **Grid**: `(ceil(N/64), ceil(M/16), 1)`; **threads**: 128.
- **Semantics**: tiled 16×64 SIMT GEMM with fp32 accumulation. Suitable for
  any `M`; intended for `M >= 4`.

### `linear_int8_blk32_gemv` (M = 1..3)
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `GemmParams` | — | params |
  | 1 | `device const half*` | `[M, K]` | A |
  | 2 | `device const int8_t*` | INT8_BLK32 `[N/32,K/32,32,32]` | `W_data` |
  | 3 | `device const half*` | `[N/32,K/32,32]` | `W_scales` |
  | 4 | `device void*` | `[M, N]` | out (fp16 or fp32) |
- **Grid**: `(ceil(N/32), 1, 1)`; **threads**: 256 (8 warps split K over a
  32-row tile; 32 lanes = 32 output rows).
- **Semantics**: dequantizes weights on the fly, fp32 dot with fp16 A, output
  fp16 (or fp32 if flag bit 8).

### `linear_mxfp4_gemv` (M = 1..3)
- **Bindings**: `(0)` `GemmParams`; `(1)` `half A [M,K]`;
  `(2)` `uint8_t W_data` MXFP4 `[N/32,K/32,32,16]`;
  `(3)` `uint8_t W_scales` `[N/32,K/32,32]`; `(4)` `void* out [M,N]`.
- **Grid**: `(ceil(N/32), 1, 1)`; **threads**: 256.
- **Semantics**: dequant `MCHK_E2M1_X2_I8[nib] * 0.5 * ue8m0(scale)` (or
  FP8 scale if flag bit 0), fp32 accumulation, output fp16/fp32 bit 8.

### `linear_mxfp3_gemv` (M = 1..3)
- **Bindings**: same as MXFP4 GEMV but `W_data` is the 384-byte
  `MchkMxfp3Tile` layout; `GemmParams.lut[8]` / `lut_scale` describe the
  layer codebook.
- **Grid**: `(ceil(N/32), 1, 1)`; **threads**: 256.
- **Semantics**: decode `code = (hi1<<2)|lo2`, weight =
  `float(lut[code]) * lut_scale * scale`, fp32 accumulation, output bit 8
  selects fp32.

### `linear_int8_blk32_gemm_nax` / `linear_mxfp4_gemm_nax` / `linear_mxfp3_gemm_nax`
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `GemmParams` | — | params |
  | 1 | `device const half*` | `[M, K]` | A |
  | 2 | format payload | INT8_BLK32 / MXFP4 / MXFP3 | `W_data` |
  | 3 | scales | INT8: `half [N/32,K/32,32]`; MXFP: `uint8_t [N/32,K/32,32]` | `W_scales` |
  | 4 | `device void*` | `[M, N]` | out fp16 (or fp32 if flag bit 8) |
- **Grid**: `(ceil(N/64), ceil(M/64), 1)`; **threads**: **128** (exactly 4
  SIMD-groups; required by `matmul2d<..., execution_simdgroups<4>>`).
- **Semantics**: per K=32 block, dynamically quantizes A rows to int8
  (`scale = amax/127`, symmetric clamp [-127,127]) into threadgroup
  `int8[64][32]`, dequantizes/scales the W tile into threadgroup
  `int8[64][32]`, executes Metal 4 NAX `matmul2d` `int8 × int8 -> int32`
  (64×64×32, B transposed), converts each int32 to fp32 and accumulates
  `float(acc) * sA[m] * sB[n]`. Scale factors:
  - INT8_BLK32: `sA * W_scales_half`
  - MXFP4: `sA * (0.5 * ue8m0(W_scale))`
  - MXFP3: `sA * (lut_scale * ue8m0(W_scale))`
  `M` may be any value (tiles are bounds-checked; intended `M >= 4`).

### `lm_head_int8_blk32_f32`
- **Params**: `GemmParams p` (`M = num_tokens`, `N = vocab_size`,
  `K = hidden_dim`; `flags` bit 9 = `MCHK_GEMM_FLAG_A_FP32` if A is fp32,
  otherwise A is fp16).
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `GemmParams` | — | params |
  | 1 | `device const void*` | `[M, K]` | hidden states (`half` or `float` per flag bit 9) |
  | 2 | `device const int8_t*` | INT8_BLK32 `[N/32,K/32,32,32]` | `output.weight` data |
  | 3 | `device const half*` | `[N/32,K/32,32]` | `output.weight` scales |
  | 4 | `device float*` | `[M, N]` | fp32 logits |
- **Grid**: `(ceil(N/128), Y, 1)`; **threads**: 128 always.
  - If `M <= 4`: **`Y = 1`** (lane-per-row GEMV path; 4 warps × 32 rows,
    reads weights once for all M rows).
  - If `M > 4`: **`Y = ceil(M/16)`** (16×128 SIMT fp32 GEMM tile).
- **Semantics**: exact fp32 dequantized weights (`float(int8) * float(scale)`)
  × fp32/fp16 activation, fp32 accumulation, fp32 logits. Does **not**
  int8-quantize the activation.

---

## 4. `gdp.metal`

### `gdp_causal_conv1d_silu`
- **Params**: `GdpConvParams p` (`T, conv_dim, kernel_size=4, is_prefill,
  state_slot`). `p.pad0` is an **optional source row stride in half elements
  for `x`** (`0 => conv_dim`). Use `pad0 = 18432` when `x` is a slice of a
  fused `[T, 18432]` `wqkv_gate` raw output; `y` is always compact.
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant GdpConvParams&` | — | params |
  | 1 | `device const half*` | `[T, x_stride]` | `x` (raw conv input, first `conv_dim` columns) |
  | 2 | `device const half*` | `[conv_dim, 4]` | fused conv weights fp16 (`w[d, j]`) |
  | 3 | `device half*` | `[num_slots, conv_dim, 3]` | rolling `conv_state` fp16 |
  | 4 | `device half*` | `[T, conv_dim]` | output `y` fp16 (compact) |
- **Grid**: `(ceil(conv_dim/256), 1, 1)`; **threads**: 256.
- **Semantics**: causal depthwise conv `y[t,d] = SiLU(w0*c0 + w1*c1 +
  w2*c2 + w3*x[t,d])` where `[c0,c1,c2]` is chronological prior history
  (oldest→newest). `is_prefill != 0` resets history to zero (fresh sequence);
  `is_prefill == 0` loads history from `state[state_slot]`. After the token
  loop, the slot is overwritten with the last 3 inputs (`state[slot, d, 0..2]`
  oldest→newest). Other slots are untouched. `kernel_size` is fixed at 4.

### `gdp_recurrent_update`
- **Params**: `GdpRecurrentParams p` (`T, num_heads, qk_dim, v_dim,
  num_householder, save_snapshots, q_scale, l2_eps`).
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant GdpRecurrentParams&` | — | params |
  | 1 | `device const half*` | `[T, conv_dim]` | fused `qkv` after conv+SiLU (see layout below) |
  | 2 | `device const float*` | `[T, H*(1+R)]` | fused `decay_beta` fp32 logits |
  | 3 | `device const float*` | `[H]` | `A_log` fp32 |
  | 4 | `device const float*` | `[H]` | `dt_bias` fp32 |
  | 5 | `device float*` | `[H, V, QK]` | recurrent `state` fp32, in/out (in-place) |
  | 6 | `device half*` | `[T, H, V]` | output `y` fp16 (contiguous `[T, H*V]`) |
  | 7 | `device float*` | `[T, H, V, QK]` (if `save_snapshots`) | post-token snapshots fp32; dummy if `save_snapshots == 0` |
- **Grid**: `(num_heads, 1, 1)` (one threadgroup per head); **threads**: 128.
- **Requires**: `v_dim <= 64`, `qk_dim <= 128` (fixed model values are
  64/128). If `v_dim`/`qk_dim` are smaller, unused rows/cols stay zero.
- **Input fused `qkv` layout** (row `t`, stride `conv_dim =
  H*QK + H*R*QK + H*R*V`):
  - `q[t,h,q]` at `t*conv_dim + h*QK + q` (`[T, H, qk_dim]`)
  - `k[t,h,r,q]` at `t*conv_dim + H*QK + (h*R+r)*QK + q`
  - `v[t,h,r,v]` at `t*conv_dim + H*QK*(1+R) + (h*R+r)*V + v`
- **Fused `decay_beta` layout**: produced by `w_decay_beta` (`[H+H*R, D]`
  F16) using a linear kernel with **fp32 output**:
  - `decay_logit[t,h]` at `t*H*(1+R) + h`
  - `beta_logit[t,h,r]` at `t*H*(1+R) + H + h*R + r`
- **Semantics per token `t` and head `h`**
  1. `g = -exp(A_log[h]) * softplus(decay_logit[t,h] + dt_bias[h])`;
     `S *= exp(g)`.
  2. For `r = 0..R-1`: L2-normalize `k[t,h,r]` with
     `1/sqrt(sum(k^2) + l2_eps)`; `v_hat = S @ k_norm`;
     `beta = sigmoid(beta_logit[t,h,r])`;
     `S += outer(beta * (v[t,h,r] - v_hat), k_norm)`.
  3. L2-normalize `q[t,h]` with `l2_eps` and multiply by `p.q_scale`
     (`qk_dim^-0.5`); `y[t,h] = S @ q_norm`, stored fp16 in `y`.
  4. If `save_snapshots != 0`, copy the post-token `S` (shape
     `[H,V,QK]`) into `snapshots[t]` at offset
     `((t*H + h)*V + v)*QK + q` (fp32).

### `gdp_gated_rms_norm`
- **Params**: `RmsNormParams p` (`T, D, eps, group_size`). `group_size` is
  the head/group size (model: 64; requires `1 <= group_size <= 64`; `0` or
  `>64` is clamped to `min(D,64)`).
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant RmsNormParams&` | — | params |
  | 1 | `device const half*` | `[T, D]` | `y` (compact from `gdp_recurrent_update`) |
  | 2 | `device const half*` | `[T, gate_row_stride]` | `gate` fp16 |
  | 3 | `device const float*` | `[D]` | `o_norm.weight` fp32 |
  | 4 | `device half*` | `[T, D]` | output fp16 |
  | 5 | `constant uint& gate_row_stride` | scalar | `0 => D`; set to fused raw stride (e.g. 18432) if slicing gate from a fused `wqkv_gate` output |
- **Grid**: `(T * (D / group_size), 1, 1)`; **threads**: 64.
- **Semantics**: `norm_before_gate = false`: `z = y * silu(gate)`;
  per group of `group_size` elements: `z_norm = z * rsqrt(mean(z^2)+eps)`;
  `out = z_norm * weight`.

---

## 5. `dsa.metal`

### `dsa_kv_write_f16`
- **Params**: `DsaAttnParams p` (`T, seq_offset, head_dim, page_size`).
  `p.pad0` is an optional token row stride in half elements for `k_in`/`v_in`
  (`0 => head_dim`). Use `pad0 = 4608` if pointing into a fused `[T,4608]`
  `wqkv` raw output (e.g. `k_in = raw + 4096`, `v_in = raw + 4352` for the
  model's 4096+256+256 split); both `k_in` and `v_in` use the same stride.
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant DsaAttnParams&` | — | params |
  | 1 | `device const half*` | `[T, k_in_stride]` | K input (row stride `pad0`) |
  | 2 | `device const half*` | `[T, v_in_stride]` | V input (row stride `pad0`) |
  | 3 | `device half*` | paged KV cache (`[num_pages, page_size, head_dim]`) | K cache |
  | 4 | `device half*` | same | V cache |
- **Grid**: `ceil(T*head_dim/256)` × 1 × 1; **threads**: 256.
- **Semantics/cache address**: token `t` writes position
  `pos = seq_offset + t`; `page = pos / page_size`, `off = pos % page_size`;
  element `d` at `(page * page_size + off) * head_dim + d` (equivalently
  linear `pos * head_dim + d` for a flattened paged buffer whose pages are
  laid out in increasing position order). `kv_heads = 1`.

### `dsa_indexer_k_norm_write`
- **Params**: `DsaIndexerParams p` (`T, seq_offset, head_dim, norm_eps = 1e-6`).
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant DsaIndexerParams&` | — | params |
  | 1 | `device const half*` | `[T, head_dim]` | raw `k_idx = x @ wk.T` fp16 |
  | 2 | `device const float*` | `[head_dim]` | `k_norm.weight` fp32 |
  | 3 | `device const float*` | `[head_dim]` | `k_norm.bias` fp32 |
  | 4 | `device half*` | `[max_seq, head_dim]` | flat indexer K cache fp16 |
- **Grid**: `(T, 1, 1)`; **threads**: 128; **requires** `head_dim <= 128`.
- **Semantics**: LayerNorm over `head_dim` with `eps = p.norm_eps`
  (`y = ((x-mean)*rsqrt(var+eps))*weight + bias`), written fp16 at position
  `seq_offset + t`.

### `dsa_indexer_topk`
- **Params**: `DsaIndexerParams p` (`T, seq_offset, n_heads, head_dim, topk,
  w_scale, norm_eps`).
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant DsaIndexerParams&` | — | params |
  | 1 | `device const half*` | `[T, n_heads, head_dim]` | `q_idx` fp16 (compact from `indexer.wq_b`) |
  | 2 | `device const half*` | `[max_seq, head_dim]` | normalized `k_idx` cache fp16 |
  | 3 | `device const float*` | `[T, n_heads]` | raw `weights_proj` output fp32 (produce with fp32-output linear kernel!) |
  | 4 | `device int32_t*` | `[T, topk]` | output top-K indices (int32, `-1` padded) |
- **Grid**: `(T, 1, 1)`; **threads**: 256.
- **Requires**: `n_heads*head_dim <= 512`, `n_heads <= 4`, `topk <= 2048`
  (sparse path; model 4×128, topk 2048).
- **Semantics**: effective head weight `w_eff = w_proj[t,h] * p.w_scale`
  (`p.w_scale = 128^-0.5 * 4^-0.5` if raw weights are passed; pass
  `w_scale = 1.0` if the host pre-scales). For each query `t`,
  `pos = seq_offset + t`, `count = pos + 1`:
  `score(t,j) = sum_{h=0}^{n_heads-1} w_eff * max(0, dot(q_idx[t,h],
  k_idx[j]))` for `0 <= j <= pos`.
  - If `count <= topk`: writes `topk_indices[t, 0..count-1] = 0,1,...,count-1`
    and `-1` for the remaining slots (all causal keys selected; no score
    computation needed).
  - If `count > topk`: computes exact top-`topk` scores and writes indices
    sorted **descending by score** (ties broken by smaller index first),
    `-1` padding never needed in this path since `count > topk`; the kernel
    pads its internal sort to the next power of two internally.
  - Output index order is attention-sum invariant; the sorted order matches
    PyTorch `topk` conventions.

### `dsa_sparse_mqa_fwd`
- **Params**: `DsaAttnParams p` (`T, seq_offset, num_heads, head_dim, topk,
  page_size, use_sparse, scale`). `p.pad0` is an optional token row stride in
  half elements for `q` (`0 => num_heads * head_dim`). Use `pad0 = 4608` for a
  fused `[T,4608]` `wqkv` raw output; `q[t,h,d]` is read at
  `t*pad0 + h*head_dim + d`.
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant DsaAttnParams&` | — | params |
  | 1 | `device const half*` | `[T, q_stride]` | Q (`num_heads*head_dim` contiguous per row) |
  | 2 | `device const half*` | paged `[num_pages, page_size, head_dim]` | K cache fp16 |
  | 3 | `device const half*` | same | V cache fp16 |
  | 4 | `device const int32_t*` | `[T, topk]` | top-K indices from `dsa_indexer_topk` (used when `use_sparse != 0`; dummy when 0) |
  | 5 | `device half*` | `[T, num_heads*head_dim]` | output attention (compact fp16) |
- **Grid**: `(num_heads, T, 1)`; **threads**: 128; **requires**
  `head_dim <= 256`, `num_kv_heads = 1`.
- **Semantics**: causal NoPE MQA. Query position `pos = seq_offset + t`.
  - `use_sparse == 0`: attends all causal positions `j = 0..pos`.
  - `use_sparse != 0`: loops `r = 0..topk-1`, `j = topk_indices[t,r]`, skips
    `j < 0` and any `j > pos`.
  - Score `dot(q[t,h], k[j]) * p.scale`, online softmax in fp32, weighted
    sum of `v[j]`, output fp16 at `t*num_heads*head_dim + h*head_dim + d`.
  - Cache position mapping is identical to `dsa_kv_write_f16`.

---

## 6. `moe.metal`

### `moe_router_topk`
- **Params**: `MoeRouterParams p` (`T, num_experts, top_k, routed_scale`).
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant MoeRouterParams&` | — | params |
  | 1 | `device const float*` | `[T, num_experts]` | router logits fp32 (compute `gate.weight` F16 linear with **fp32 output**!) |
  | 2 | `device const float*` | `[num_experts]` | `router_biases` fp32 |
  | 3 | `device int32_t*` | `[T, top_k]` | output expert ids int32 |
  | 4 | `device float*` | `[T, top_k]` | output normalized weights fp32 |
- **Grid**: `(T, 1, 1)`; **threads**: 256; **requires**
  `num_experts <= 512`, `top_k <= 64` (model 512/10).
- **Semantics**: `scores = sigmoid(logits)` (fp32); `keys = scores + biases`
  (score-space load-balancing bias); select exact top-`top_k` by `keys`
  (descending, ties lower expert id); `w = scores[id] / sum(scores[id]) *
  routed_scale` (if sum is 0, weights 0).

### `moe_experts_w1_act`
- **Params**: `MoeExpertParams p` (`T, latent_dim, inter_dim, top_k,
  clamp_scale, w1_lut_scale, w2_lut_scale, w1_lut[8], w2_lut[8]`).
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant MoeExpertParams&` | — | params |
  | 1 | `device const half*` | `[T, latent_dim]` | `latent` fp16 |
  | 2 | `device const int32_t*` | `[T, top_k]` | `topk_ids` |
  | 3 | `device const MchkExpertEntry*` | `[num_experts]` | expert table (raw `MchkExpertEntry` bytes) |
  | 4 | `device const uint8_t*` | blob | `experts_w1_blob` base pointer; `table[e].w1_data_offset` / `w1_scale_offset` are added directly to this pointer |
  | 5 | `device half*` | `[T, top_k, inter_dim]` | output `inter` fp16 |
- **Grid**: `(ceil(inter_dim/128), T*top_k, 1)`; **threads**: 128.
  - `tgid.x` covers 4 consecutive 32-row N tiles (4 warps × 32 lanes).
  - `tgid.y` = `t * top_k + slot`.
- **Semantics**: looks up `eid = topk_ids[t, slot]`; if `eid < 0` writes zeros.
  Reads `table[eid].w1_dtype`:
  - `MCHK_MXFP4`: dequant via `MCHK_E2M1_X2_I8[nib] * 0.5 * ue8m0(scale)`.
  - `MCHK_MXFP3`: decode bit-sliced tile codes, weight =
    `float(p.w1_lut[code]) * p.w1_lut_scale * ue8m0(scale)`.
  Computes `y = dot(latent[t], expert_w1[n,:])` in fp32 over `K =
  latent_dim`, applies `clamped_relu2(y, p.clamp_scale)` (stable tanh), writes
  `inter[(t*top_k + slot)*inter_dim + n]` fp16. Weight matrix coordinates:
  `N = inter_dim` (`n_tile = n/32`), `K = latent_dim` (`Ktiles =
  ceil(K/32)`), `.w1_*` offsets.

### `moe_experts_w2_reduce`
- **Params**: `MoeExpertParams p`.
- **Bindings**
  | Index | Type | Shape | Meaning |
  |------|------|-------|---------|
  | 0 | `constant MoeExpertParams&` | — | params |
  | 1 | `device const half*` | `[T, top_k, inter_dim]` | `inter` fp16 |
  | 2 | `device const int32_t*` | `[T, top_k]` | `topk_ids` |
  | 3 | `device const float*` | `[T, top_k]` | `topk_weights` fp32 |
  | 4 | `device const MchkExpertEntry*` | `[num_experts]` | expert table |
  | 5 | `device const uint8_t*` | blob | `experts_w2_blob` base pointer (offsets added directly) |
  | 6 | `device half*` | `[T, latent_dim]` | output `routed_latent` fp16 |
- **Grid**: `(ceil(latent_dim/32), T, 1)`; **threads**: 256 (8 warps split
  over `K = inter_dim`; 32 lanes = 32 output rows of one N tile).
- **Requires**: `inter_dim <= 4096` (model 4096).
- **Semantics**: for each token `t`, output row `n` (N = latent_dim,
  K = inter_dim, `.w2_data/w2_scale` offsets):
  `routed_latent[t,n] = sum_{slot=0}^{top_k-1} topk_weights[t,slot] *
  dot(w2_e(w2_dtype)[n,:], inter[t,slot,:])`, accumulating across all slots in
  fp32 and writing fp16. Handles `MCHK_MXFP4` and `MCHK_MXFP3` dynamically per
  slot via `table[eid].w2_dtype`; MXFP3 uses `p.w2_lut` / `p.w2_lut_scale`.
  Slots with `eid < 0` are skipped (zero contribution).

---

## 7. `vision.metal`

Vision kernels take scalar constants bound as 4-byte `setBytes` arguments at
the listed indices (0..N-1), followed by device buffers at the remaining
indices. `M`/`N`/`T` etc. are `uint32_t` (`constant uint&`); eps/scale/theta
are `float` (`constant float&`).

### `vit_patch_embed`
- **Bindings**
  | Index | Type | Meaning |
  |------|------|---------|
  | 0 | `uint` scalar | `N` number of patch tokens |
  | 1 | `uint` scalar | `D` hidden size (2048; requires `D <= 2048`) |
  | 2 | `uint` scalar | `P` patch elements (`C*patch*patch = 3*14*14 = 588`) |
  | 3 | `float` scalar | `eps` (`1e-5`) |
  | 4 | `device const half*` | `patches [N, P]` fp16 (flattened channel-major `[C, p, p]` patches matching PyTorch conv2d/unfold order) |
  | 5 | `device const half*` | `patch_conv_w [D, P]` fp16 (`vit.patch_conv` reshaped from `[D,3,14,14]`) |
  | 6 | `device const float*` | `ln_pre_w [D]` fp32 |
  | 7 | `device half*` | `out [N, D]` fp16 |
- **Grid**: `(N, 1, 1)`; **threads**: 256.
- **Semantics**: `y = patches @ patch_conv_w^T` (fp32 accumulation), then
  `RMSNorm(y, ln_pre_w, eps)` (eps inside sqrt of mean square), output fp16.

### `vit_2d_rope`
- **Bindings**
  | Index | Type | Meaning |
  |------|------|---------|
  | 0 | `uint` scalar | `T` tokens |
  | 1 | `uint` scalar | `num_heads` |
  | 2 | `uint` scalar | `head_dim` (even, divisible by 4; model 128) |
  | 3 | `float` scalar | `rope_theta` (10000.0) |
  | 4 | `uint` scalar | `q_stride` in half elements (`0 => num_heads*head_dim`) |
  | 5 | `uint` scalar | `k_stride` in half elements (`0 => num_heads*head_dim`) |
  | 6 | `device const half*` | `q_in [T, q_stride]` fp16 (first `num_heads*head_dim` per row used) |
  | 7 | `device const half*` | `k_in [T, k_stride]` fp16 |
  | 8 | `device const int32_t*` | `pos_h [T]` patch row coordinates |
  | 9 | `device const int32_t*` | `pos_w [T]` patch column coordinates |
  | 10 | `device half*` | `q_out [T, q_stride]` fp16 (may alias `q_in`) |
  | 11 | `device half*` | `k_out [T, k_stride]` fp16 (may alias `k_in`) |
- **Grid**: `ceil(T*num_heads*(head_dim/2) / 256)` × 1 × 1; **threads**: 256.
- **Semantics**: Pixtral 2D RoPE: pairs `p in 0..head_dim/2-1`; for
  `p < head_dim/4`, `angle = pos_h * theta^(-(4p)/head_dim)`; for
  `p >= head_dim/4`, let `p2 = p - head_dim/4`,
  `angle = pos_w * theta^(-(4*p2+2)/head_dim)`. Complex rotate
  `(re, im) -> (re*cos - im*sin, re*sin + im*cos)` stored at components
  `2p, 2p+1` for all heads/tokens.

### `vit_attn_fwd`
- **Bindings**
  | Index | Type | Meaning |
  |------|------|---------|
  | 0 | `uint` scalar | `T` tokens |
  | 1 | `uint` scalar | `num_heads` |
  | 2 | `uint` scalar | `head_dim` (requires `head_dim <= 256`) |
  | 3 | `float` scalar | `scale` (`rsqrt(head_dim)`, model `128^-0.5`) |
  | 4 | `uint` scalar | `num_seqs` (`0` => single sequence `[0,T)`; otherwise packed sequences given by `cu_seqlens`) |
  | 5 | `uint` scalar | `q_stride` (half elements; `0 => num_heads*head_dim`) |
  | 6 | `uint` scalar | `k_stride` (half elements; `0 => num_heads*head_dim`) |
  | 7 | `uint` scalar | `v_stride` (half elements; `0 => num_heads*head_dim`) |
  | 8 | `device const half*` | `q [T, q_stride]` fp16 |
  | 9 | `device const half*` | `k [T, k_stride]` fp16 |
  | 10 | `device const half*` | `v [T, v_stride]` fp16 |
  | 11 | `device const int32_t*` | `cu_seqlens [num_seqs+1]` int32 (dummy if `num_seqs==0`) |
  | 12 | `device half*` | `out [T, num_heads*head_dim]` compact fp16 |
- **Grid**: `(num_heads, T, 1)`; **threads**: 128.
- **Semantics**: bidirectional attention restricted to each sequence
  (`lo=cu_seqlens[s], hi=cu_seqlens[s+1]`; if `num_seqs==0`, `lo=0, hi=T`),
  fp32 online softmax; head `h` uses `[t*stride + h*head_dim + d]` for
  q/k/v and writes compact `out[(t*num_heads + h)*head_dim + d]`.

### `vit_swiglu`
- **Bindings**
  | Index | Type | Meaning |
  |------|------|---------|
  | 0 | `uint` scalar | `T` tokens |
  | 1 | `uint` scalar | `J` intermediate size (6144) |
  | 2 | `uint` scalar | `gate_stride` (half elements; `0 => J`) |
  | 3 | `uint` scalar | `up_stride` (half elements; `0 => J`) |
  | 4 | `uint` scalar | `out_stride` (half elements; `0 => J`) |
  | 5 | `device const half*` | `gate_in [T, gate_stride]` fp16 (e.g. w1 output columns) |
  | 6 | `device const half*` | `up_in [T, up_stride]` fp16 (e.g. w3 output columns) |
  | 7 | `device half*` | `out [T, out_stride]` fp16 |
- **Grid**: `ceil(T*J/256)` × 1 × 1; **threads**: 256.
- **Semantics**: `out[t,j] = silu(gate[t,j]) * up[t,j]` (fp32 math, fp16
  store). For a fused `[T, 2J]` gate_up projection output, bind
  `gate_in = fused`, `up_in = fused + J`,
  `gate_stride = up_stride = 2J`, `out_stride = J` (or `0`).

### `vit_patch_merge_gelu`
- **Bindings**
  | Index | Type | Meaning |
  |------|------|---------|
  | 0 | `uint` scalar | `M = N_patches / 4` merged tokens |
  | 1 | `uint` scalar | `D` vision hidden size (2048; requires `D <= 2048`) |
  | 2 | `uint` scalar | `E` adapter output dim (3072) |
  | 3 | `device const half*` | `features [N_patches, D]` fp16 (pre-projected with `pre_mm_projector_norm` RMSNorm first!) |
  | 4 | `device const int32_t*` | `merge_indices [M, 4]` int32 (patch indices in top-left, top-right, bottom-left, bottom-right order per 2×2 block; matches `_make_merge_indices`) |
  | 5 | `device const half*` | `merging_w [D, 4*D]` fp16 (`patch_merger.merging_layer.weight`, row-major) |
  | 6 | `device const half*` | `w_in_w [E, D]` fp16 (`vision_language_adapter.w_in`, row-major) |
  | 7 | `device half*` | `out [M, E]` fp16 |
- **Grid**: `(M, 1, 1)`; **threads**: 256.
- **Semantics**:
  1. Channel-major 2×2 gather:
     `merged[d*4 + p] = features[merge_indices[m,p], d]` (`d=0..D-1`,
     `p=0..3`).
  2. `h[d] = dot(merging_w[d, :], merged)` (`4D` length, fp32 acc).
  3. `g[e] = dot(w_in_w[e, :], h)` (`D` length, fp32 acc);
     `out[m,e] = fp16(gelu_tanh(g[e]))` where
     `gelu_tanh(x) = 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))`.
- **Recommended end-to-end vision sequence**
  1. `vit_patch_embed(patches[N,588], vit.patch_conv [2048,588],
     vit.ln_pre.weight, eps=1e-5)` → `x [N,2048]`.
  2. For each of 30 ViT layers:
     - `xn = rms_norm_f16(x, attention_norm.weight, eps=1e-5)`
     - projections via the linear kernels matching the quantized weight
       format (SPEC: vision transformer linears are `MCHK_MXFP4`; use
       `linear_mxfp4_gemm_nax`/`linear_mxfp4_gemv` or `linear_f16_*` if a
       small test stores F16) to produce `q`, `k`, `v` `[N,16,128]`.
       Note vision weights are separate `wq/wk/wv/wo` in the checkpoint; if
       stored fused, slice output buffers/strides accordingly.
     - `vit_2d_rope` on q/k with per-token `pos_h/pos_w`
     - `vit_attn_fwd(q,k,v, scale=128^-0.5, cu_seqlens or num_seqs=0)` →
       `attn [N,2048]`
     - `o = linear(attn, wo)`; `x = add_f16(x, o)`
     - `xn2 = rms_norm_f16(x, ffn_norm.weight, eps=1e-5)`
     - `g = linear(xn2, w1)`, `u = linear(xn2, w3)` (`[N,6144]`)
     - `a = vit_swiglu(g, u)` (`[N,6144]`)
     - `f = linear(a, w2)` (`[N,2048]`); `x = add_f16(x, f)`
  3. `features = rms_norm_f16(x, vit.pre_proj_norm.weight, eps=1e-5)`
  4. `merged = vit_patch_merge_gelu(features, merge_indices,
     vit.patch_merger.merging_layer.weight [2048,8192],
     vit.adapter.w_in [3072,2048])` → `[M,3072]` (includes GELU tanh)
  5. `image_embeds = linear_f16_gemm(merged, vit.adapter.w_out [3072,3072])`
     → `[M,3072]` fp16.

---

## 8. Quick grid/threads summary

| Kernel | Grid | Threads |
|--------|------|---------|
| `wide_residual_init` | `ceil(T*S*D/256)` | 256 |
| `wide_residual_step` | `(T,1,1)` | 256 |
| `rms_norm_f16` / `rms_norm_f32` | `(T,1,1)` | 256 |
| `layer_norm_f16` | `(T,1,1)` | 256 |
| `clamped_relu2_f16` / `add_f16` | `ceil(numel/256)` | 256 |
| `embed_lookup_int8_row` | `ceil(T*K/256)` | 256 |
| `quantize_act_int8_blk32` | `ceil(M*ceil(K/32)/4)` | 128 |
| `linear_f16_gemv` | `(N,1,1)` | 256 |
| `linear_f16_gemm` / `linear_f16_gemm_f32` | `(ceil(N/64), ceil(M/16), 1)` | 128 |
| `linear_{int8,mxfp4,mxfp3}_gemv` | `(ceil(N/32),1,1)` | 256 |
| `linear_{int8,mxfp4,mxfp3}_gemm_nax` | `(ceil(N/64), ceil(M/64), 1)` | 128 |
| `lm_head_int8_blk32_f32` | `(ceil(N/128), (M<=4?1:ceil(M/16)), 1)` | 128 |
| `gdp_causal_conv1d_silu` | `(ceil(conv_dim/256),1,1)` | 256 |
| `gdp_recurrent_update` | `(num_heads,1,1)` | 128 |
| `gdp_gated_rms_norm` | `(T*(D/group_size),1,1)` | 64 |
| `dsa_kv_write_f16` | `ceil(T*head_dim/256)` | 256 |
| `dsa_indexer_k_norm_write` | `(T,1,1)` | 128 |
| `dsa_indexer_topk` | `(T,1,1)` | 256 |
| `dsa_sparse_mqa_fwd` | `(num_heads, T, 1)` | 128 |
| `moe_router_topk` | `(T,1,1)` | 256 |
| `moe_experts_w1_act` | `(ceil(inter_dim/128), T*top_k, 1)` | 128 |
| `moe_experts_w2_reduce` | `(ceil(latent_dim/32), T, 1)` | 256 |
| `vit_patch_embed` | `(N,1,1)` | 256 |
| `vit_2d_rope` | `ceil(T*H*(head_dim/2)/256)` | 256 |
| `vit_attn_fwd` | `(num_heads, T, 1)` | 128 |
| `vit_swiglu` | `ceil(T*J/256)` | 256 |
| `vit_patch_merge_gelu` | `(M,1,1)` | 256 |
