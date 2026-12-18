// ============================================================================
// Machonk common.metal -- wide residual, norms, activations, embedding lookup,
// activation quantization.
//
// BINDING CONVENTION: buffer(0) is the kernel's parameter struct from
// include/machonk/kernel_abi.h (bound with setBytes or a device buffer), then
// data buffers follow in ascending index order. See shaders/BINDINGS.md for
// the complete, authoritative table for every kernel.
//
// ---------------------------------------------------------------------------
// wide_residual_init   (WideResidualParams p)
//   [[buffer(0)]] constant WideResidualParams& p
//   [[buffer(1)]] device const half* embed      // [T, D]
//   [[buffer(2)]] device half* streams          // [T, num_streams, D]
//   grid = ceil(T*num_streams*D / 256), threads = 256
//
// wide_residual_step   (WideResidualParams p)
//   [[buffer(0)]]  constant WideResidualParams& p
//   [[buffer(1)]]  device const half*  streams_in   // [T, num_streams, D]
//   [[buffer(2)]]  device half*        streams_out  // [T, num_streams, D] (may alias streams_in)
//   [[buffer(3)]]  device const half*  update       // [T, D]  (used if do_write)
//   [[buffer(4)]]  device const half*  extra_update // [T, D]  (used if do_write; added to update)
//   [[buffer(5)]]  device const float* write_logit      // [num_streams]
//   [[buffer(6)]]  device const float* retention_logit  // [num_streams]
//   [[buffer(7)]]  device const float* read_logit1       // [num_streams]
//   [[buffer(8)]]  device const float* norm_w1           // [D] fp32
//   [[buffer(9)]]  device half*        out1              // [T, D] fp16
//   [[buffer(10)]] device const float* read_logit2       // [num_streams] (if do_read2)
//   [[buffer(11)]] device const float* norm_w2           // [D] fp32      (if do_read2)
//   [[buffer(12)]] device half*        out2              // [T, D] fp16   (if do_read2)
//   grid = (T, 1, 1), threads = 256
//   Requires D <= 3072 and num_streams <= 3 (model values are 3072 / 3).
//
// rms_norm_f16 / rms_norm_f32   (RmsNormParams p)
//   [[buffer(0)]] constant RmsNormParams& p
//   [[buffer(1)]] device const half|float* x    // [T, D]
//   [[buffer(2)]] device const float* weight    // [D] fp32
//   [[buffer(3)]] device half|float* out        // [T, D]
//   grid = (T, 1, 1), threads = 256
//
// layer_norm_f16   (RmsNormParams p: T, D, eps; group_size ignored)
//   [[buffer(0)]] constant RmsNormParams& p
//   [[buffer(1)]] device const half*  x       // [T, D]
//   [[buffer(2)]] device const float* weight  // [D] fp32
//   [[buffer(3)]] device const float* bias    // [D] fp32
//   [[buffer(4)]] device half*        out     // [T, D]
//   grid = (T, 1, 1), threads = 256
//
// clamped_relu2_f16   (ClampedRelu2Params p)
//   [[buffer(0)]] constant ClampedRelu2Params& p
//   [[buffer(1)]] device const half* x   // [numel]
//   [[buffer(2)]] device half* out       // [numel] (may alias x)
//   grid = ceil(numel / 256), threads = 256
//
// add_f16   (ClampedRelu2Params p; only p.numel is used)
//   [[buffer(0)]] constant ClampedRelu2Params& p
//   [[buffer(1)]] device const half* a
//   [[buffer(2)]] device const half* b
//   [[buffer(3)]] device half* c         // may alias a or b
//   grid = ceil(numel / 256), threads = 256
//
// embed_lookup_int8_row   (GemmParams p: M=T, N=vocab_size, K=D, flags)
//   [[buffer(0)]] constant GemmParams& p
//   [[buffer(1)]] device const int32_t* token_ids // [T]
//   [[buffer(2)]] device const int8_t*  weight    // [N, K] row-major
//   [[buffer(3)]] device const half*    scales    // [N, K/32] (or [N] if MCHK_FLAG_PER_ROW_SCALE)
//   [[buffer(4)]] device half*          out       // [T, K] fp16
//   grid = ceil(T*K / 256), threads = 256
//
// quantize_act_int8_blk32   (GemmParams p: M, K)
//   [[buffer(0)]] constant GemmParams& p
//   [[buffer(1)]] device const half* x      // [M, K] fp16
//   [[buffer(2)]] device int8_t*     q      // [M, K] int8
//   [[buffer(3)]] device half*       scales // [M, K/32] fp16 (scale = amax/127)
//   grid = ceil(M*ceil(K/32) / 4), threads = 128 (4 warps, 1 block-32 per warp)
// ============================================================================

#include "machonk_common.h"

// ---------------------------------------------------------------------------
// Wide residual
// ---------------------------------------------------------------------------

kernel void wide_residual_init(constant WideResidualParams& p [[buffer(0)]],
                               device const half* embed [[buffer(1)]],
                               device half* streams [[buffer(2)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    uint S = min(p.num_streams, 3u);
    uint64_t total = uint64_t(p.T) * uint64_t(S) * uint64_t(p.D);
    uint64_t idx = uint64_t(tgid) * 256ull + uint64_t(tid);
    if (idx >= total) return;
    uint64_t sd = uint64_t(S) * uint64_t(p.D);
    uint64_t t = idx / sd;
    uint64_t rem = idx % sd;
    uint64_t s = rem / uint64_t(p.D);
    uint64_t d = rem % uint64_t(p.D);
    streams[(t * uint64_t(S) + s) * uint64_t(p.D) + d] = embed[t * uint64_t(p.D) + d];
}

kernel void wide_residual_step(constant WideResidualParams& p [[buffer(0)]],
                               device const half* streams_in [[buffer(1)]],
                               device half* streams_out [[buffer(2)]],
                               device const half* update [[buffer(3)]],
                               device const half* extra_update [[buffer(4)]],
                               device const float* write_logit [[buffer(5)]],
                               device const float* retention_logit [[buffer(6)]],
                               device const float* read_logit1 [[buffer(7)]],
                               device const float* norm_w1 [[buffer(8)]],
                               device half* out1 [[buffer(9)]],
                               device const float* read_logit2 [[buffer(10)]],
                               device const float* norm_w2 [[buffer(11)]],
                               device half* out2 [[buffer(12)]],
                               uint t [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint kMaxD = 3072u;
    threadgroup float sm_mix1[kMaxD];
    threadgroup float sm_mix2[kMaxD];
    threadgroup float sm_factors[16];
    threadgroup float sm_red[8];

    if (t >= p.T) return;
    uint D = p.D;
    uint S = min(p.num_streams, 3u);
    if (D > kMaxD) return; // unsupported; documented D <= 3072

    // factors: [0..2]=write, [3..5]=retention, [6..8]=read1, [9..11]=read2
    if (tid == 0u) {
        for (uint s = 0u; s < S; ++s) {
            float w = (p.do_write != 0u) ? (2.0f * mchk_sigmoid(write_logit[s])) : 0.0f;
            float r = 1.0f - p.max_forget * mchk_sigmoid(-retention_logit[s]);
            sm_factors[s] = w;
            sm_factors[3u + s] = r;
            sm_factors[6u + s] = mchk_sigmoid(read_logit1[s]);
            sm_factors[9u + s] = (p.do_read2 != 0u) ? mchk_sigmoid(read_logit2[s]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool do_write = (p.do_write != 0u);
    bool do_read2 = (p.do_read2 != 0u);

    float sq1 = 0.0f;
    float sq2 = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        float upd = 0.0f;
        if (do_write) {
            uint64_t off = uint64_t(t) * uint64_t(D) + uint64_t(d);
            upd = float(update[off]) + float(extra_update[off]);
        }
        float mix1 = 0.0f;
        float mix2 = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            uint64_t off = (uint64_t(t) * uint64_t(S) + uint64_t(s)) * uint64_t(D) + uint64_t(d);
            float x = float(streams_in[off]);
            if (do_write) {
                x = fma(upd, sm_factors[s], x * sm_factors[3u + s]);
                streams_out[off] = half(x);
            }
            mix1 = fma(sm_factors[6u + s], x, mix1);
            if (do_read2) mix2 = fma(sm_factors[9u + s], x, mix2);
        }
        sm_mix1[d] = mix1;
        sq1 = fma(mix1, mix1, sq1);
        if (do_read2) {
            sm_mix2[d] = mix2;
            sq2 = fma(mix2, mix2, sq2);
        }
    }

    float total1 = mchk_block_reduce_sum(sq1, tid, 256u, sm_red);
    float inv1 = rsqrt(total1 / float(D) + p.eps);
    float inv2 = 0.0f;
    if (do_read2) {
        float total2 = mchk_block_reduce_sum(sq2, tid, 256u, sm_red);
        inv2 = rsqrt(total2 / float(D) + p.eps);
    }

    for (uint d = tid; d < D; d += 256u) {
        uint64_t off = uint64_t(t) * uint64_t(D) + uint64_t(d);
        out1[off] = half(sm_mix1[d] * inv1 * norm_w1[d]);
        if (do_read2) {
            out2[off] = half(sm_mix2[d] * inv2 * norm_w2[d]);
        }
    }
}

// ---------------------------------------------------------------------------
// RMSNorm / LayerNorm
// ---------------------------------------------------------------------------

static inline void rms_norm_f16_impl(constant RmsNormParams& p,
                                     device const half* x,
                                     device const float* weight,
                                     device half* out,
                                     uint row, uint tid,
                                     threadgroup float* sm_red) {
    if (row >= p.T) return;
    uint D = p.D;
    uint G = (p.group_size != 0u && p.group_size < D && (D % p.group_size) == 0u)
                 ? p.group_size
                 : D;
    uint ngroups = D / G;
    for (uint g = 0u; g < ngroups; ++g) {
        uint base = g * G;
        float sq = 0.0f;
        for (uint j = tid; j < G; j += 256u) {
            float v = float(x[uint64_t(row) * D + base + j]);
            sq = fma(v, v, sq);
        }
        float total = mchk_block_reduce_sum(sq, tid, 256u, sm_red);
        float inv = rsqrt(total / float(G) + p.eps);
        for (uint j = tid; j < G; j += 256u) {
            uint64_t off = uint64_t(row) * D + base + j;
            out[off] = half(float(x[off]) * inv * weight[base + j]);
        }
    }
}

kernel void rms_norm_f16(constant RmsNormParams& p [[buffer(0)]],
                         device const half* x [[buffer(1)]],
                         device const float* weight [[buffer(2)]],
                         device half* out [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm_red[8];
    rms_norm_f16_impl(p, x, weight, out, row, tid, sm_red);
}

kernel void rms_norm_f32(constant RmsNormParams& p [[buffer(0)]],
                         device const float* x [[buffer(1)]],
                         device const float* weight [[buffer(2)]],
                         device float* out [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    if (row >= p.T) return;
    uint D = p.D;
    uint G = (p.group_size != 0u && p.group_size < D && (D % p.group_size) == 0u)
                 ? p.group_size
                 : D;
    uint ngroups = D / G;
    threadgroup float sm_red[8];
    for (uint g = 0u; g < ngroups; ++g) {
        uint base = g * G;
        float sq = 0.0f;
        for (uint j = tid; j < G; j += 256u) {
            float v = x[uint64_t(row) * D + base + j];
            sq = fma(v, v, sq);
        }
        float total = mchk_block_reduce_sum(sq, tid, 256u, sm_red);
        float inv = rsqrt(total / float(G) + p.eps);
        for (uint j = tid; j < G; j += 256u) {
            uint64_t off = uint64_t(row) * D + base + j;
            out[off] = x[off] * inv * weight[base + j];
        }
    }
}

kernel void layer_norm_f16(constant RmsNormParams& p [[buffer(0)]],
                           device const half* x [[buffer(1)]],
                           device const float* weight [[buffer(2)]],
                           device const float* bias [[buffer(3)]],
                           device half* out [[buffer(4)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    if (row >= p.T) return;
    uint D = p.D;
    threadgroup float sm_red[8];
    uint64_t row_off = uint64_t(row) * uint64_t(D);

    float sum = 0.0f;
    for (uint d = tid; d < D; d += 256u) sum += float(x[row_off + d]);
    float mean = mchk_block_reduce_sum(sum, tid, 256u, sm_red) / float(D);

    float vsum = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        float diff = float(x[row_off + d]) - mean;
        vsum = fma(diff, diff, vsum);
    }
    float var = mchk_block_reduce_sum(vsum, tid, 256u, sm_red) / float(D);
    float inv = rsqrt(var + p.eps);
    for (uint d = tid; d < D; d += 256u) {
        float y = (float(x[row_off + d]) - mean) * inv * weight[d] + bias[d];
        out[row_off + d] = half(y);
    }
}

// ---------------------------------------------------------------------------
// Activations and elementwise add
// ---------------------------------------------------------------------------

kernel void clamped_relu2_f16(constant ClampedRelu2Params& p [[buffer(0)]],
                              device const half* x [[buffer(1)]],
                              device half* out [[buffer(2)]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    uint64_t idx = uint64_t(tgid) * 256ull + uint64_t(tid);
    if (idx >= uint64_t(p.numel)) return;
    float v = float(x[idx]);
    out[idx] = half(mchk_clamped_relu2(v, p.clamp_scale));
}

kernel void add_f16(constant ClampedRelu2Params& p [[buffer(0)]],
                    device const half* a [[buffer(1)]],
                    device const half* b [[buffer(2)]],
                    device half* c [[buffer(3)]],
                    uint tgid [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    uint64_t idx = uint64_t(tgid) * 256ull + uint64_t(tid);
    if (idx >= uint64_t(p.numel)) return;
    c[idx] = half(float(a[idx]) + float(b[idx]));
}

// ---------------------------------------------------------------------------
// INT8 row-major embedding lookup
// ---------------------------------------------------------------------------

kernel void embed_lookup_int8_row(constant GemmParams& p [[buffer(0)]],
                                  device const int32_t* token_ids [[buffer(1)]],
                                  device const int8_t* weight [[buffer(2)]],
                                  device const half* scales [[buffer(3)]],
                                  device half* out [[buffer(4)]],
                                  uint tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    uint64_t total = uint64_t(p.M) * uint64_t(p.K);
    uint64_t idx = uint64_t(tgid) * 256ull + uint64_t(tid);
    if (idx >= total) return;
    uint64_t t = idx / uint64_t(p.K);
    uint64_t k = idx % uint64_t(p.K);
    int32_t id = token_ids[t];
    if (id < 0 || uint32_t(id) >= p.N) {
        out[idx] = half(0.0f);
        return;
    }
    float w = float(weight[uint64_t(uint32_t(id)) * uint64_t(p.K) + k]);
    float s;
    if (p.flags & MCHK_FLAG_PER_ROW_SCALE) {
        s = float(scales[uint32_t(id)]);
    } else {
        uint64_t kb = k >> 5u;
        s = float(scales[uint64_t(uint32_t(id)) * uint64_t(p.K / 32u) + kb]);
    }
    out[idx] = half(w * s);
}

// ---------------------------------------------------------------------------
// Dynamic activation quantization: fp16 [M,K] -> int8 [M,K] + half scales [M,K/32]
// ---------------------------------------------------------------------------

kernel void quantize_act_int8_blk32(constant GemmParams& p [[buffer(0)]],
                                    device const half* x [[buffer(1)]],
                                    device int8_t* q [[buffer(2)]],
                                    device half* scales [[buffer(3)]],
                                    uint tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint Kblocks = (p.K + 31u) / 32u;
    uint64_t total_blocks = uint64_t(p.M) * uint64_t(Kblocks);
    uint64_t block_id = uint64_t(tgid) * 4ull + uint64_t(warp);
    if (block_id >= total_blocks) return;
    uint64_t row = block_id / uint64_t(Kblocks);
    uint64_t kb = block_id % uint64_t(Kblocks);
    uint64_t k = kb * 32ull + uint64_t(lane);
    uint64_t idx = row * uint64_t(p.K) + k;
    float v = (k < uint64_t(p.K)) ? float(x[idx]) : 0.0f;
    float amax = simd_max(abs(v));
    float scale = amax / 127.0f;
    if (k < uint64_t(p.K)) {
        float qv = 0.0f;
        if (amax > 0.0f) {
            qv = rint(v * (127.0f / amax));
            qv = clamp(qv, -127.0f, 127.0f);
        }
        q[idx] = int8_t(int(qv));
    }
    if (lane == 0u) {
        scales[row * uint64_t(Kblocks) + kb] = half(scale);
    }
}

kernel void quantize_act_int8_blk32_f32(constant GemmParams& p [[buffer(0)]],
                                        device const half* x [[buffer(1)]],
                                        device int8_t* q [[buffer(2)]],
                                        device float* scales [[buffer(3)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint Kblocks = (p.K + 31u) / 32u;
    uint64_t total_blocks = uint64_t(p.M) * uint64_t(Kblocks);
    uint64_t block_id = uint64_t(tgid) * 4ull + uint64_t(warp);
    if (block_id >= total_blocks) return;
    uint64_t row = block_id / uint64_t(Kblocks);
    uint64_t kb = block_id % uint64_t(Kblocks);
    uint64_t k = kb * 32ull + uint64_t(lane);
    uint64_t idx = row * uint64_t(p.K) + k;
    float v = (k < uint64_t(p.K)) ? float(x[idx]) : 0.0f;
    float amax = simd_max(abs(v));
    float scale = amax / 127.0f;
    if (k < uint64_t(p.K)) {
        float qv = 0.0f;
        if (amax > 0.0f) {
            qv = rint(v * (127.0f / amax));
            qv = clamp(qv, -127.0f, 127.0f);
        }
        q[idx] = int8_t(int(qv));
    }
    if (lane == 0u) {
        scales[row * uint64_t(Kblocks) + kb] = scale;
    }
}
