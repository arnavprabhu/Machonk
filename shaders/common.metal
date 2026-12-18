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
    constexpr uint kMaxPerThr = 12u; // supports D <= 3072 in registers (0 KB smem!)
    threadgroup float sm_factors[16];
    threadgroup float sm_red[8];
    threadgroup float sm_red2[8];

    if (t >= p.T) return;
    uint D = p.D;
    uint S = min(p.num_streams, 3u);
    if (D > kMaxPerThr * 256u) return;

    if (tid < S) {
        float w = (p.do_write != 0u) ? (2.0f * mchk_sigmoid(write_logit[tid])) : 0.0f;
        float r = 1.0f - p.max_forget * mchk_sigmoid(-retention_logit[tid]);
        sm_factors[tid] = w;
        sm_factors[3u + tid] = r;
        sm_factors[6u + tid] = mchk_sigmoid(read_logit1[tid]);
        sm_factors[9u + tid] = (p.do_read2 != 0u) ? mchk_sigmoid(read_logit2[tid]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool do_write = (p.do_write != 0u);
    bool do_read2 = (p.do_read2 != 0u);
    float w0 = sm_factors[0], w1 = sm_factors[1], w2 = sm_factors[2];
    float r0 = sm_factors[3], r1 = sm_factors[4], r2 = sm_factors[5];
    float a0 = sm_factors[6], a1 = sm_factors[7], a2 = sm_factors[8];
    float b0 = sm_factors[9], b1 = sm_factors[10], b2 = sm_factors[11];

    uint64_t tD = uint64_t(t) * uint64_t(D);
    uint64_t tSD = uint64_t(t) * uint64_t(S) * uint64_t(D);

    if (S == 3u && (D & 3u) == 0u && D <= 3072u) {
        uint D4 = D >> 2u;
        float4 m1[3];
        float4 m2[3];
        float sq1 = 0.0f;
        float sq2 = 0.0f;
        device const half4* s0_in = reinterpret_cast<device const half4*>(streams_in + tSD + 0ull * D);
        device const half4* s1_in = reinterpret_cast<device const half4*>(streams_in + tSD + 1ull * D);
        device const half4* s2_in = reinterpret_cast<device const half4*>(streams_in + tSD + 2ull * D);
        device half4* s0_out = reinterpret_cast<device half4*>(streams_out + tSD + 0ull * D);
        device half4* s1_out = reinterpret_cast<device half4*>(streams_out + tSD + 1ull * D);
        device half4* s2_out = reinterpret_cast<device half4*>(streams_out + tSD + 2ull * D);
        device const half4* u1_in = reinterpret_cast<device const half4*>(update + tD);
        device const half4* u2_in = reinterpret_cast<device const half4*>(extra_update + tD);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 3u; ++i) {
            uint idx = tid + i * 256u;
            if (idx < D4) {
                float4 x0 = float4(s0_in[idx]);
                float4 x1 = float4(s1_in[idx]);
                float4 x2 = float4(s2_in[idx]);
                if (do_write) {
                    float4 upd = float4(u1_in[idx]) + float4(u2_in[idx]);
                    x0 = fma(upd, w0, x0 * r0);
                    x1 = fma(upd, w1, x1 * r1);
                    x2 = fma(upd, w2, x2 * r2);
                    s0_out[idx] = half4(x0);
                    s1_out[idx] = half4(x1);
                    s2_out[idx] = half4(x2);
                }
                float4 mix1 = fma(a2, x2, fma(a1, x1, a0 * x0));
                m1[i] = mix1;
                sq1 += dot(mix1, mix1);
                if (do_read2) {
                    float4 mix2 = fma(b2, x2, fma(b1, x1, b0 * x0));
                    m2[i] = mix2;
                    sq2 += dot(mix2, mix2);
                }
            }
        }
        // Combined SINGLE-BARRIER reduction for both sq1 and sq2!
        uint warp = tid >> 5u;
        uint lane = tid & 31u;
        float ws1 = simd_sum(sq1);
        float ws2 = do_read2 ? simd_sum(sq2) : 0.0f;
        if (lane == 0u) {
            sm_red[warp] = ws1;
            sm_red2[warp] = ws2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total1 = 0.0f, total2 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 8u; ++w) {
            total1 += sm_red[w];
            if (do_read2) total2 += sm_red2[w];
        }
        float inv1 = rsqrt(total1 / float(D) + p.eps);
        float inv2 = do_read2 ? rsqrt(total2 / float(D) + p.eps) : 0.0f;

        device const float4* nw1 = reinterpret_cast<device const float4*>(norm_w1);
        device const float4* nw2 = reinterpret_cast<device const float4*>(norm_w2);
        device half4* o1 = reinterpret_cast<device half4*>(out1 + tD);
        device half4* o2 = reinterpret_cast<device half4*>(out2 + tD);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 3u; ++i) {
            uint idx = tid + i * 256u;
            if (idx < D4) {
                o1[idx] = half4(m1[i] * inv1 * nw1[idx]);
                if (do_read2) {
                    o2[idx] = half4(m2[i] * inv2 * nw2[idx]);
                }
            }
        }
        return;
    }

    float m1[kMaxPerThr];
    float m2[kMaxPerThr];
    float sq1 = 0.0f;
    float sq2 = 0.0f;

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < kMaxPerThr; ++i) {
        uint d = tid + i * 256u;
        if (d < D) {
            float upd = do_write ? (float(update[tD + d]) + float(extra_update[tD + d])) : 0.0f;
            float mix1 = 0.0f;
            float mix2 = 0.0f;
            if (S == 3u) {
                float x0 = float(streams_in[tSD + 0ull * D + d]);
                float x1 = float(streams_in[tSD + 1ull * D + d]);
                float x2 = float(streams_in[tSD + 2ull * D + d]);
                if (do_write) {
                    x0 = fma(upd, w0, x0 * r0);
                    x1 = fma(upd, w1, x1 * r1);
                    x2 = fma(upd, w2, x2 * r2);
                    streams_out[tSD + 0ull * D + d] = half(x0);
                    streams_out[tSD + 1ull * D + d] = half(x1);
                    streams_out[tSD + 2ull * D + d] = half(x2);
                }
                mix1 = fma(a2, x2, fma(a1, x1, a0 * x0));
                if (do_read2) mix2 = fma(b2, x2, fma(b1, x1, b0 * x0));
            } else {
                for (uint s = 0u; s < S; ++s) {
                    uint64_t off = tSD + uint64_t(s) * D + d;
                    float x = float(streams_in[off]);
                    if (do_write) {
                        x = fma(upd, sm_factors[s], x * sm_factors[3u + s]);
                        streams_out[off] = half(x);
                    }
                    mix1 = fma(sm_factors[6u + s], x, mix1);
                    if (do_read2) mix2 = fma(sm_factors[9u + s], x, mix2);
                }
            }
            m1[i] = mix1;
            sq1 = fma(mix1, mix1, sq1);
            if (do_read2) {
                m2[i] = mix2;
                sq2 = fma(mix2, mix2, sq2);
            }
        }
    }

    float total1 = mchk_block_reduce_sum(sq1, tid, 256u, sm_red);
    float inv1 = rsqrt(total1 / float(D) + p.eps);
    float inv2 = 0.0f;
    if (do_read2) {
        float total2 = mchk_block_reduce_sum(sq2, tid, 256u, sm_red);
        inv2 = rsqrt(total2 / float(D) + p.eps);
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < kMaxPerThr; ++i) {
        uint d = tid + i * 256u;
        if (d < D) {
            out1[tD + d] = half(m1[i] * inv1 * norm_w1[d]);
            if (do_read2) {
                out2[tD + d] = half(m2[i] * inv2 * norm_w2[d]);
            }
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

kernel void embed_lookup_f16(constant GemmParams& p [[buffer(0)]],
                             device const int32_t* token_ids [[buffer(1)]],
                             device const half* weight [[buffer(2)]],
                             device half* out [[buffer(3)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    uint64_t total = uint64_t(p.M) * uint64_t(p.K);
    uint64_t idx = uint64_t(tgid) * 256ull + uint64_t(tid);
    if (idx >= total) return;
    uint64_t t = idx / uint64_t(p.K);
    uint64_t k = idx % uint64_t(p.K);
    int32_t id = token_ids[t];
    if (id < 0 || uint32_t(id) >= p.N) {
        out[idx] = half(0.0h);
        return;
    }
    out[idx] = weight[uint64_t(uint32_t(id)) * uint64_t(p.K) + k];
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

// ---------------------------------------------------------------------------
// 2-Stage Parallel On-GPU Argmax over [M, N] FP32 logits (deterministic low-id tie-break)
// Stage 1: Grid (num_blocks=256, M, 1), threads = 256 -> writes part_val[M,256], part_idx[M,256]
// Stage 2: Grid (1, M, 1), threads = 256 -> writes out_ids[M] int32_t
// Uses GemmParams: M = rows, N = vocab_len (<= row_stride K; if K==0, stride=N)
// ---------------------------------------------------------------------------
kernel void argmax_f32_stage1(constant GemmParams& p [[buffer(0)]],
                              device const float* logits [[buffer(1)]],
                              device float* part_val [[buffer(2)]],
                              device int32_t* part_idx [[buffer(3)]],
                              uint2 tgid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    uint m = tgid.y;
    uint blk = tgid.x;
    uint N = p.N;
    uint stride = (p.K != 0u) ? p.K : N;
    if (m >= p.M) return;

    device const float* row = logits + uint64_t(m) * uint64_t(stride);
    uint num_blks = 256u;
    uint step = num_blks * 256u;
    float bv = -INFINITY;
    int32_t bi = 0;
    for (uint i = blk * 256u + tid; i < N; i += step) {
        float v = row[i];
        if (v > bv || (v == bv && int32_t(i) < bi)) {
            bv = v;
            bi = int32_t(i);
        }
    }

    #pragma clang loop unroll(full)
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(bv, off);
        int32_t oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sm_v[8];
    threadgroup int32_t sm_i[8];
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    if (lane == 0u) { sm_v[warp] = bv; sm_i[warp] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mv = sm_v[0];
        int32_t mi = sm_i[0];
        for (uint w = 1u; w < 8u; ++w) {
            if (sm_v[w] > mv || (sm_v[w] == mv && sm_i[w] < mi)) {
                mv = sm_v[w]; mi = sm_i[w];
            }
        }
        part_val[uint64_t(m) * 256ull + blk] = mv;
        part_idx[uint64_t(m) * 256ull + blk] = mi;
    }
}

kernel void argmax_f32_stage2(constant GemmParams& p [[buffer(0)]],
                              device const float* part_val [[buffer(1)]],
                              device const int32_t* part_idx [[buffer(2)]],
                              device int32_t* out_ids [[buffer(3)]],
                              uint m [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    if (m >= p.M) return;
    float bv = part_val[uint64_t(m) * 256ull + tid];
    int32_t bi = part_idx[uint64_t(m) * 256ull + tid];
    #pragma clang loop unroll(full)
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(bv, off);
        int32_t oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sm_v[8];
    threadgroup int32_t sm_i[8];
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    if (lane == 0u) { sm_v[warp] = bv; sm_i[warp] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mv = sm_v[0];
        int32_t mi = sm_i[0];
        for (uint w = 1u; w < 8u; ++w) {
            if (sm_v[w] > mv || (sm_v[w] == mv && sm_i[w] < mi)) {
                mv = sm_v[w]; mi = sm_i[w];
            }
        }
        out_ids[m] = mi;
    }
}

// ---------------------------------------------------------------------------
// Fused MTP RMSNorm(embed) + RMSNorm(prev_hidden) + Concat -> [T, 2*D] fp16
// Eliminates 2x RMSNorm + 2x Blit copies (and Compute->Blit->Compute encoder switch)!
// Grid: (2 * T, 1, 1), threads = 256
// ---------------------------------------------------------------------------
kernel void mtp_rms_concat_f16(constant RmsNormParams& p [[buffer(0)]],
                               device const half* embed [[buffer(1)]],
                               device const half* prev_hidden [[buffer(2)]],
                               device const float* norm_e [[buffer(3)]],
                               device const float* norm_h [[buffer(4)]],
                               device half* concat_out [[buffer(5)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    uint t = tgid >> 1u;
    uint side = tgid & 1u;
    if (t >= p.T) return;
    uint D = p.D;
    device const half* x = (side == 0u ? embed : prev_hidden) + uint64_t(t) * uint64_t(D);
    device const float* w = (side == 0u) ? norm_e : norm_h;
    device half* dst = concat_out + (uint64_t(t) * 2ull + uint64_t(side)) * uint64_t(D);

    threadgroup float sm_red[8];
    float sq = 0.0f;
    if ((D & 3u) == 0u) {
        uint D4 = D >> 2u;
        device const half4* xp = reinterpret_cast<device const half4*>(x);
        for (uint j = tid; j < D4; j += 256u) {
            float4 v = float4(xp[j]);
            sq += dot(v, v);
        }
        float total = mchk_block_reduce_sum(sq, tid, 256u, sm_red);
        float inv = rsqrt(total / float(D) + p.eps);
        device const float4* wp = reinterpret_cast<device const float4*>(w);
        device half4* dp = reinterpret_cast<device half4*>(dst);
        for (uint j = tid; j < D4; j += 256u) {
            dp[j] = half4(float4(xp[j]) * inv * wp[j]);
        }
    } else {
        for (uint j = tid; j < D; j += 256u) {
            float v = float(x[j]);
            sq = fma(v, v, sq);
        }
        float total = mchk_block_reduce_sum(sq, tid, 256u, sm_red);
        float inv = rsqrt(total / float(D) + p.eps);
        for (uint j = tid; j < D; j += 256u) {
            dst[j] = half(float(x[j]) * inv * w[j]);
        }
    }
}

// ---------------------------------------------------------------------------
// Tile-packed dynamic activation quantization:
//   fp16 [M, K] -> int8 [ceil(M/32), ceil(K/32), 32, 32] + float scales [ceil(M/32), ceil(K/32), 32]
// Eliminates 4096-byte cache-set aliasing and 4x cache-line waste in NAX GEMM!
// Grid: (ceil(K/32), ceil(M/32), 1), threads = 128 (4 warps x 8 rows = 32x32 tile)
// ---------------------------------------------------------------------------
kernel void quantize_act_int8_blk32_tiled(constant GemmParams& p [[buffer(0)]],
                                          device const half* x [[buffer(1)]],
                                          device int8_t* q_tiled [[buffer(2)]],
                                          device float* sc_tiled [[buffer(3)]],
                                          uint2 tgid [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    uint M = p.M, K = p.K;
    uint Ktiles = (K + 31u) / 32u;
    uint kt = tgid.x;
    uint m_tile = tgid.y;
    if (kt >= Ktiles) return;

    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint m0 = m_tile * 32u;
    uint k0 = kt * 32u;
    uint64_t a_tile = uint64_t(m_tile) * uint64_t(Ktiles) + uint64_t(kt);
    uint64_t q_base = a_tile * 1024ull;
    uint64_t s_base = a_tile * 32ull;

    #pragma clang loop unroll(full)
    for (uint r = warp; r < 32u; r += 4u) {
        uint gm = m0 + r;
        uint gk = k0 + lane;
        float v = (gm < M && gk < K) ? float(x[uint64_t(gm) * uint64_t(K) + uint64_t(gk)]) : 0.0f;
        float amax = simd_max(abs(v));
        float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        q_tiled[q_base + uint64_t(r) * 32ull + uint64_t(lane)] =
            int8_t(clamp(int(rint(v * inv)), -127, 127));
        if (lane == 0u) sc_tiled[s_base + uint64_t(r)] = sc;
    }
}
