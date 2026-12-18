// ============================================================================
// Machonk gemv_gemm.metal -- linear layers for every MchkDType weight format.
//
// All linear kernels: [[buffer(0)]] = GemmParams p, then
//   linear_f16_gemv / linear_f16_gemm / linear_f16_gemm_f32:
//     (1) A  fp16 [M,K] (row-major)
//     (2) W  fp16 [N,K] (row-major)
//     (3) out fp16 [M,N] (or fp32 when p.flags & MCHK_GEMM_FLAG_FP32_OUT)
//   linear_int8_blk32_* / linear_mxfp4_* / linear_mxfp3_*:
//     (1) A         fp16 [M,K]
//     (2) W_data    tile-swizzled payload (see format.h)
//     (3) W_scales  INT8_BLK32: half [N/32,K/32,32];
//                   MXFP4/MXFP3: uint8_t [N/32,K/32,32]
//     (4) out       fp16 [M,N] (or fp32 with MCHK_GEMM_FLAG_FP32_OUT)
//   lm_head_int8_blk32_f32:
//     (1) A         fp16 or fp32 [M,K] (fp32 if flags & MCHK_GEMM_FLAG_A_FP32)
//     (2) W_data    INT8_BLK32 int8 [N/32,K/32,32,32]
//     (3) W_scales  half [N/32,K/32,32]
//     (4) logits    fp32 [M,N]
//
// Grid / threads per kernel are documented in shaders/BINDINGS.md.
// ============================================================================

#include "machonk_common.h"

// ---------------------------------------------------------------------------
// Helper: store output scalar honoring FP32_OUT
// ---------------------------------------------------------------------------
static inline void store_out(device void* out, uint64_t idx, float v, uint32_t flags) {
    if (flags & MCHK_GEMM_FLAG_FP32_OUT) {
        reinterpret_cast<device float*>(out)[idx] = v;
    } else {
        reinterpret_cast<device half*>(out)[idx] = half(v);
    }
}

// ---------------------------------------------------------------------------
// F16 GEMM (M > 1; tiled 16x64, 128 threads, fp32 accumulation)
// ---------------------------------------------------------------------------
static inline void linear_f16_gemm_impl(constant GemmParams& p,
                                        device const half* A,
                                        device const half* W,
                                        device void* out,
                                        bool force_f32,
                                        uint tgx, uint tgy, uint tid,
                                        threadgroup float* smA,
                                        threadgroup float* smW) {
    uint M = p.M, N = p.N, K = p.K;
    uint m0 = tgy * 16u;
    uint n0 = tgx * 64u;

    // 128 threads -> 8 m-groups (2 rows each) x 16 n-groups (4 cols each)
    uint tm = tid >> 4u;        // 0..7
    uint tn = tid & 15u;        // 0..15
    uint ml_base = tm * 2u;
    uint nl_base = tn * 4u;

    float acc[2][4];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j) acc[i][j] = 0.0f;

    uint Ktiles = (K + 31u) / 32u;
    for (uint kt = 0u; kt < Ktiles; ++kt) {
        uint k0 = kt * 32u;
        // Load A tile [16, 32] as fp32
        for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
            uint lm = idx >> 5u;
            uint lk = idx & 31u;
            uint gm = m0 + lm;
            uint gk = k0 + lk;
            float v = 0.0f;
            if (gm < M && gk < K) v = float(A[uint64_t(gm) * K + gk]);
            smA[idx] = v;
        }
        // Load W tile [64, 32] as fp32
        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            uint ln = idx >> 5u;
            uint lk = idx & 31u;
            uint gn = n0 + ln;
            uint gk = k0 + lk;
            float v = 0.0f;
            if (gn < N && gk < K) v = float(W[uint64_t(gn) * K + gk]);
            smW[idx] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; ++kk) {
            float a0 = smA[(ml_base + 0u) * 32u + kk];
            float a1 = smA[(ml_base + 1u) * 32u + kk];
            float w0 = smW[(nl_base + 0u) * 32u + kk];
            float w1 = smW[(nl_base + 1u) * 32u + kk];
            float w2 = smW[(nl_base + 2u) * 32u + kk];
            float w3 = smW[(nl_base + 3u) * 32u + kk];
            acc[0][0] = fma(a0, w0, acc[0][0]);
            acc[0][1] = fma(a0, w1, acc[0][1]);
            acc[0][2] = fma(a0, w2, acc[0][2]);
            acc[0][3] = fma(a0, w3, acc[0][3]);
            acc[1][0] = fma(a1, w0, acc[1][0]);
            acc[1][1] = fma(a1, w1, acc[1][1]);
            acc[1][2] = fma(a1, w2, acc[1][2]);
            acc[1][3] = fma(a1, w3, acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint32_t flags = p.flags | (force_f32 ? MCHK_GEMM_FLAG_FP32_OUT : 0u);
    for (uint i = 0u; i < 2u; ++i) {
        uint gm = m0 + ml_base + i;
        if (gm >= M) continue;
        for (uint j = 0u; j < 4u; ++j) {
            uint gn = n0 + nl_base + j;
            if (gn >= N) continue;
            store_out(out, uint64_t(gm) * N + gn, acc[i][j], flags);
        }
    }
}

kernel void linear_f16_gemm(constant GemmParams& p [[buffer(0)]],
                            device const half* A [[buffer(1)]],
                            device const half* W [[buffer(2)]],
                            device void* out [[buffer(3)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float smA[16 * 32];
    threadgroup float smW[64 * 32];
    linear_f16_gemm_impl(p, A, W, out, false, tgid.x, tgid.y, tid, smA, smW);
}

// Convenience alias: identical to linear_f16_gemm with fp32 output forced.
kernel void linear_f16_gemm_f32(constant GemmParams& p [[buffer(0)]],
                                device const half* A [[buffer(1)]],
                                device const half* W [[buffer(2)]],
                                device float* out [[buffer(3)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float smA[16 * 32];
    threadgroup float smW[64 * 32];
    linear_f16_gemm_impl(p, A, W, (device void*)out, true, tgid.x, tgid.y, tid, smA, smW);
}

// ---------------------------------------------------------------------------
// F16 GEMV (M = 1..3): one threadgroup of 256 threads per output row
// ---------------------------------------------------------------------------
kernel void linear_f16_gemv(constant GemmParams& p [[buffer(0)]],
                            device const half* A [[buffer(1)]],
                            device const half* W [[buffer(2)]],
                            device void* out [[buffer(3)]],
                            uint n [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint M = p.M, N = p.N, K = p.K;
    if (n >= N) return;
    threadgroup float sm_red[8 * 3];

    uint64_t wrow = uint64_t(n) * uint64_t(K);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;

    if ((K & 3u) == 0u) {
        for (uint k = tid * 4u; k < K; k += 1024u) {
            half4 wv = *reinterpret_cast<device const half4*>(W + wrow + k);
            half4 a0 = *reinterpret_cast<device const half4*>(A + k);
            float w0 = float(wv.x), w1 = float(wv.y), w2 = float(wv.z), w3 = float(wv.w);
            acc0 = fma(w0, float(a0.x), acc0);
            acc0 = fma(w1, float(a0.y), acc0);
            acc0 = fma(w2, float(a0.z), acc0);
            acc0 = fma(w3, float(a0.w), acc0);
            if (M > 1u) {
                half4 a1 = *reinterpret_cast<device const half4*>(A + uint64_t(K) + k);
                acc1 = fma(w0, float(a1.x), acc1);
                acc1 = fma(w1, float(a1.y), acc1);
                acc1 = fma(w2, float(a1.z), acc1);
                acc1 = fma(w3, float(a1.w), acc1);
            }
            if (M > 2u) {
                half4 a2 = *reinterpret_cast<device const half4*>(A + uint64_t(2u * K) + k);
                acc2 = fma(w0, float(a2.x), acc2);
                acc2 = fma(w1, float(a2.y), acc2);
                acc2 = fma(w2, float(a2.z), acc2);
                acc2 = fma(w3, float(a2.w), acc2);
            }
        }
    } else {
        for (uint k = tid; k < K; k += 256u) {
            float w = float(W[wrow + k]);
            acc0 = fma(w, float(A[k]), acc0);
            if (M > 1u) acc1 = fma(w, float(A[uint64_t(K) + k]), acc1);
            if (M > 2u) acc2 = fma(w, float(A[uint64_t(2u * K) + k]), acc2);
        }
    }

    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    float s2 = simd_sum(acc2);
    if (lane == 0u) {
        sm_red[warp * 3u + 0u] = s0;
        sm_red[warp * 3u + 1u] = s1;
        sm_red[warp * 3u + 2u] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
        for (uint w = 0u; w < 8u; ++w) {
            t0 += sm_red[w * 3u + 0u];
            t1 += sm_red[w * 3u + 1u];
            t2 += sm_red[w * 3u + 2u];
        }
        store_out(out, uint64_t(0u) * N + n, t0, p.flags);
        if (M > 1u) store_out(out, uint64_t(1u) * N + n, t1, p.flags);
        if (M > 2u) store_out(out, uint64_t(2u) * N + n, t2, p.flags);
    }
}

// ---------------------------------------------------------------------------
// INT8_BLK32 GEMV (M = 1..3)
// Layout: data [N/32, K/32, 32, 32] int8; scales [N/32, K/32, 32] half
// Grid: ceil(N/32) threadgroups, 256 threads (8 warps split K, 32 lanes = 32 rows)
// ---------------------------------------------------------------------------
kernel void linear_int8_blk32_gemv(constant GemmParams& p [[buffer(0)]],
                                   device const half* A [[buffer(1)]],
                                   device const int8_t* W_data [[buffer(2)]],
                                   device const half* W_scales [[buffer(3)]],
                                   device void* out [[buffer(4)]],
                                   uint n_tile [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint M = p.M, N = p.N, K = p.K;
    uint Ktiles = (K + 31u) / 32u;
    threadgroup float sm_part[3 * 8 * 32];

    uint lane = tid & 31u;
    uint warp = tid >> 5u; // 0..7
    uint n = n_tile * 32u + lane;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;

    if (n < N) {
        for (uint kt = warp; kt < Ktiles; kt += 8u) {
            uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
            uint64_t byte_off = tile_idx * 1024ull + uint64_t(lane) * 32ull;
            device const uint8_t* ptr = reinterpret_cast<device const uint8_t*>(W_data) + byte_off;
            uint4 v0 = *reinterpret_cast<device const uint4*>(ptr);
            uint4 v1 = *reinterpret_cast<device const uint4*>(ptr + 16);
            uint words[8];
            words[0] = v0.x; words[1] = v0.y; words[2] = v0.z; words[3] = v0.w;
            words[4] = v1.x; words[5] = v1.y; words[6] = v1.z; words[7] = v1.w;
            float w[32];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                uint wd = words[j];
                #pragma clang loop unroll(full)
                for (uint b = 0u; b < 4u; ++b) {
                    int qi = int(int8_t((wd >> (b * 8u)) & 0xFFu));
                    w[j * 4u + b] = float(qi);
                }
            }

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
            uint k0 = kt * 32u;
            if (k0 + 32u <= K) {
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 8u; ++q) {
                    half4 a0 = *reinterpret_cast<device const half4*>(A + k0 + q * 4u);
                    uint kk = q * 4u;
                    d0 = fma(w[kk + 0u], float(a0.x), d0);
                    d0 = fma(w[kk + 1u], float(a0.y), d0);
                    d0 = fma(w[kk + 2u], float(a0.z), d0);
                    d0 = fma(w[kk + 3u], float(a0.w), d0);
                    if (M > 1u) {
                        half4 a1 = *reinterpret_cast<device const half4*>(A + uint64_t(K) + k0 + q * 4u);
                        d1 = fma(w[kk + 0u], float(a1.x), d1);
                        d1 = fma(w[kk + 1u], float(a1.y), d1);
                        d1 = fma(w[kk + 2u], float(a1.z), d1);
                        d1 = fma(w[kk + 3u], float(a1.w), d1);
                    }
                    if (M > 2u) {
                        half4 a2 = *reinterpret_cast<device const half4*>(A + uint64_t(2u * K) + k0 + q * 4u);
                        d2 = fma(w[kk + 0u], float(a2.x), d2);
                        d2 = fma(w[kk + 1u], float(a2.y), d2);
                        d2 = fma(w[kk + 2u], float(a2.z), d2);
                        d2 = fma(w[kk + 3u], float(a2.w), d2);
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < 32u; ++kk) {
                    uint gk = k0 + kk;
                    if (gk < K) {
                        float a0 = float(A[gk]);
                        d0 = fma(w[kk], a0, d0);
                        if (M > 1u) d1 = fma(w[kk], float(A[uint64_t(K) + gk]), d1);
                        if (M > 2u) d2 = fma(w[kk], float(A[uint64_t(2u * K) + gk]), d2);
                    }
                }
            }
            float sc = float(W_scales[tile_idx * 32ull + uint64_t(lane)]);
            acc0 = fma(d0, sc, acc0);
            if (M > 1u) acc1 = fma(d1, sc, acc1);
            if (M > 2u) acc2 = fma(d2, sc, acc2);
        }
    }

    sm_part[(0u * 8u + warp) * 32u + lane] = acc0;
    sm_part[(1u * 8u + warp) * 32u + lane] = acc1;
    sm_part[(2u * 8u + warp) * 32u + lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u && n < N) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
        for (uint w = 0u; w < 8u; ++w) {
            t0 += sm_part[(0u * 8u + w) * 32u + lane];
            t1 += sm_part[(1u * 8u + w) * 32u + lane];
            t2 += sm_part[(2u * 8u + w) * 32u + lane];
        }
        store_out(out, uint64_t(0u) * N + n, t0, p.flags);
        if (M > 1u) store_out(out, uint64_t(1u) * N + n, t1, p.flags);
        if (M > 2u) store_out(out, uint64_t(2u) * N + n, t2, p.flags);
    }
}

// ---------------------------------------------------------------------------
// MXFP4 GEMV (M = 1..3)
// Grid: ceil(N/32) threadgroups, 256 threads (8 warps split K)
// ---------------------------------------------------------------------------
kernel void linear_mxfp4_gemv(constant GemmParams& p [[buffer(0)]],
                              device const half* A [[buffer(1)]],
                              device const uint8_t* W_data [[buffer(2)]],
                              device const uint8_t* W_scales [[buffer(3)]],
                              device void* out [[buffer(4)]],
                              uint n_tile [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    uint M = p.M, N = p.N, K = p.K;
    uint Ktiles = (K + 31u) / 32u;
    threadgroup float sm_part[3 * 8 * 32];

    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint n = n_tile * 32u + lane;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;

    if (n < N) {
        for (uint kt = warp; kt < Ktiles; kt += 8u) {
            uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
            device const uint8_t* ptr = W_data + tile_idx * 512ull + uint64_t(lane) * 16ull;
            uint4 wv = *reinterpret_cast<device const uint4*>(ptr);
            uint words[4];
            words[0] = wv.x; words[1] = wv.y; words[2] = wv.z; words[3] = wv.w;
            float w[32];
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < 16u; ++b) {
                uint byte = (words[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                uint nib_lo = byte & 15u;
                uint nib_hi = byte >> 4u;
                w[2u * b + 0u] = float(MCHK_E2M1_X2_I8[nib_lo]);
                w[2u * b + 1u] = float(MCHK_E2M1_X2_I8[nib_hi]);
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
            uint k0 = kt * 32u;
            if (k0 + 32u <= K) {
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 8u; ++q) {
                    half4 a0 = *reinterpret_cast<device const half4*>(A + k0 + q * 4u);
                    uint kk = q * 4u;
                    d0 = fma(w[kk + 0u], float(a0.x), d0);
                    d0 = fma(w[kk + 1u], float(a0.y), d0);
                    d0 = fma(w[kk + 2u], float(a0.z), d0);
                    d0 = fma(w[kk + 3u], float(a0.w), d0);
                    if (M > 1u) {
                        half4 a1 = *reinterpret_cast<device const half4*>(A + uint64_t(K) + k0 + q * 4u);
                        d1 = fma(w[kk + 0u], float(a1.x), d1);
                        d1 = fma(w[kk + 1u], float(a1.y), d1);
                        d1 = fma(w[kk + 2u], float(a1.z), d1);
                        d1 = fma(w[kk + 3u], float(a1.w), d1);
                    }
                    if (M > 2u) {
                        half4 a2 = *reinterpret_cast<device const half4*>(A + uint64_t(2u * K) + k0 + q * 4u);
                        d2 = fma(w[kk + 0u], float(a2.x), d2);
                        d2 = fma(w[kk + 1u], float(a2.y), d2);
                        d2 = fma(w[kk + 2u], float(a2.z), d2);
                        d2 = fma(w[kk + 3u], float(a2.w), d2);
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < 32u; ++kk) {
                    uint gk = k0 + kk;
                    if (gk < K) {
                        float a0 = float(A[gk]);
                        d0 = fma(w[kk], a0, d0);
                        if (M > 1u) d1 = fma(w[kk], float(A[uint64_t(K) + gk]), d1);
                        if (M > 2u) d2 = fma(w[kk], float(A[uint64_t(2u * K) + gk]), d2);
                    }
                }
            }
            float sc = 0.5f * mchk_weight_scale(W_scales[tile_idx * 32ull + uint64_t(lane)], p.flags);
            acc0 = fma(d0, sc, acc0);
            if (M > 1u) acc1 = fma(d1, sc, acc1);
            if (M > 2u) acc2 = fma(d2, sc, acc2);
        }
    }

    sm_part[(0u * 8u + warp) * 32u + lane] = acc0;
    sm_part[(1u * 8u + warp) * 32u + lane] = acc1;
    sm_part[(2u * 8u + warp) * 32u + lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u && n < N) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
        for (uint w = 0u; w < 8u; ++w) {
            t0 += sm_part[(0u * 8u + w) * 32u + lane];
            t1 += sm_part[(1u * 8u + w) * 32u + lane];
            t2 += sm_part[(2u * 8u + w) * 32u + lane];
        }
        store_out(out, uint64_t(0u) * N + n, t0, p.flags);
        if (M > 1u) store_out(out, uint64_t(1u) * N + n, t1, p.flags);
        if (M > 2u) store_out(out, uint64_t(2u) * N + n, t2, p.flags);
    }
}

// ---------------------------------------------------------------------------
// MXFP3 (bit-sliced) GEMV (M = 1..3)
// Layout tile: lo uint32[64] (256 B), hi uint32[32] (128 B) = 384 B / tile.
// ---------------------------------------------------------------------------
kernel void linear_mxfp3_gemv(constant GemmParams& p [[buffer(0)]],
                              device const half* A [[buffer(1)]],
                              device const uint8_t* W_data [[buffer(2)]],
                              device const uint8_t* W_scales [[buffer(3)]],
                              device void* out [[buffer(4)]],
                              uint n_tile [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    uint M = p.M, N = p.N, K = p.K;
    uint Ktiles = (K + 31u) / 32u;
    threadgroup float sm_part[3 * 8 * 32];

    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint n = n_tile * 32u + lane;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;

    if (n < N) {
        for (uint kt = warp; kt < Ktiles; kt += 8u) {
            uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
            device const uint8_t* tile = W_data + tile_idx * 384ull;
            uint2 lo = *reinterpret_cast<device const uint2*>(tile + uint64_t(lane) * 8ull);
            uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
            float w[32];
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; ++kk) {
                uint lo2;
                if (kk < 16u) lo2 = (lo.x >> (kk * 2u)) & 3u;
                else lo2 = (lo.y >> ((kk - 16u) * 2u)) & 3u;
                uint hi1 = (hi >> kk) & 1u;
                uint code = (hi1 << 2u) | lo2;
                w[kk] = float(p.lut[code]);
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
            uint k0 = kt * 32u;
            if (k0 + 32u <= K) {
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 8u; ++q) {
                    half4 a0 = *reinterpret_cast<device const half4*>(A + k0 + q * 4u);
                    uint kk = q * 4u;
                    d0 = fma(w[kk + 0u], float(a0.x), d0);
                    d0 = fma(w[kk + 1u], float(a0.y), d0);
                    d0 = fma(w[kk + 2u], float(a0.z), d0);
                    d0 = fma(w[kk + 3u], float(a0.w), d0);
                    if (M > 1u) {
                        half4 a1 = *reinterpret_cast<device const half4*>(A + uint64_t(K) + k0 + q * 4u);
                        d1 = fma(w[kk + 0u], float(a1.x), d1);
                        d1 = fma(w[kk + 1u], float(a1.y), d1);
                        d1 = fma(w[kk + 2u], float(a1.z), d1);
                        d1 = fma(w[kk + 3u], float(a1.w), d1);
                    }
                    if (M > 2u) {
                        half4 a2 = *reinterpret_cast<device const half4*>(A + uint64_t(2u * K) + k0 + q * 4u);
                        d2 = fma(w[kk + 0u], float(a2.x), d2);
                        d2 = fma(w[kk + 1u], float(a2.y), d2);
                        d2 = fma(w[kk + 2u], float(a2.z), d2);
                        d2 = fma(w[kk + 3u], float(a2.w), d2);
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < 32u; ++kk) {
                    uint gk = k0 + kk;
                    if (gk < K) {
                        float a0 = float(A[gk]);
                        d0 = fma(w[kk], a0, d0);
                        if (M > 1u) d1 = fma(w[kk], float(A[uint64_t(K) + gk]), d1);
                        if (M > 2u) d2 = fma(w[kk], float(A[uint64_t(2u * K) + gk]), d2);
                    }
                }
            }
            float sc = p.lut_scale *
                       mchk_weight_scale(W_scales[tile_idx * 32ull + uint64_t(lane)], p.flags);
            acc0 = fma(d0, sc, acc0);
            if (M > 1u) acc1 = fma(d1, sc, acc1);
            if (M > 2u) acc2 = fma(d2, sc, acc2);
        }
    }

    sm_part[(0u * 8u + warp) * 32u + lane] = acc0;
    sm_part[(1u * 8u + warp) * 32u + lane] = acc1;
    sm_part[(2u * 8u + warp) * 32u + lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u && n < N) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
        for (uint w = 0u; w < 8u; ++w) {
            t0 += sm_part[(0u * 8u + w) * 32u + lane];
            t1 += sm_part[(1u * 8u + w) * 32u + lane];
            t2 += sm_part[(2u * 8u + w) * 32u + lane];
        }
        store_out(out, uint64_t(0u) * N + n, t0, p.flags);
        if (M > 1u) store_out(out, uint64_t(1u) * N + n, t1, p.flags);
        if (M > 2u) store_out(out, uint64_t(2u) * N + n, t2, p.flags);
    }
}

// ---------------------------------------------------------------------------
// NAX int8 x int8 -> int32 GEMMs (M > 1, also valid for any M)
//
// Tile: BM=64, BN=64, BK=32, 4 SIMD-groups = 128 threads. Each K=32 block:
//   - quantize/dequantize A into threadgroup int8 [64][32] + per-row scale
//   - dequantize W into threadgroup int8 [64][32] + per-row scale
//   - NAX matmul2d int8 x int8 -> int32 (multiply), scale-accumulate into fp32
// Grid: (ceil(N/64), ceil(M/64), 1), threads = 128.
// ---------------------------------------------------------------------------

// ---- INT8_BLK32 ----
kernel void linear_int8_blk32_gemm_nax(constant GemmParams& p [[buffer(0)]],
                                       device const half* A [[buffer(1)]],
                                       device const int8_t* W_data [[buffer(2)]],
                                       device const half* W_scales [[buffer(3)]],
                                       device void* out [[buffer(4)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t smA[64 * 32];
    threadgroup int8_t smB[64 * 32];
    threadgroup float sA[64];
    threadgroup float sB[64];

    constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup int8_t, extents<int32_t, 32, 64>, tensor_inline>
        tA(smA, extents<int32_t, 32, 64>());
    tensor<threadgroup int8_t, extents<int32_t, 32, 64>, tensor_inline>
        tB(smB, extents<int32_t, 32, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();

    uint M = p.M, N = p.N, K = p.K;
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    uint Ktiles = (K + 31u) / 32u;

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) acc[i] = 0.0f;

    for (uint kt = 0u; kt < Ktiles; ++kt) {
        // Quantize A tile rows (threads 0..63 each own one row of 32)
        if (tid < 64u) {
            uint lm = tid;
            uint gm = m0 + lm;
            float vals[32];
            float amax = 0.0f;
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; ++kk) {
                uint gk = kt * 32u + kk;
                float v = (gm < M && gk < K) ? float(A[uint64_t(gm) * K + gk]) : 0.0f;
                vals[kk] = v;
                amax = max(amax, abs(v));
            }
            float scale = amax / 127.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            sA[lm] = scale;
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; ++kk) {
                float qv = rint(vals[kk] * inv);
                qv = clamp(qv, -127.0f, 127.0f);
                smA[lm * 32u + kk] = int8_t(int(qv));
            }
        }
        // Load B tile: 2 threads per output row, 16 K values each
        {
            uint ln = tid >> 1u;         // 0..63
            uint kh = tid & 1u;          // 0/1
            uint gn = n0 + ln;
            uint khalf_base = kh * 16u;
            if (gn < N) {
                uint n_tile = (n0 >> 5u) + (ln >> 5u);
                uint row = ln & 31u;
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                device const uint8_t* src = reinterpret_cast<device const uint8_t*>(W_data) +
                                            tile_idx * 1024ull + uint64_t(row) * 32ull + khalf_base;
                uint4 wv = *reinterpret_cast<device const uint4*>(src);
                uint words[4];
                words[0] = wv.x; words[1] = wv.y; words[2] = wv.z; words[3] = wv.w;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    uint wd = words[j >> 2u];
                    int8_t qb = int8_t((wd >> ((j & 3u) * 8u)) & 0xFFu);
                    smB[ln * 32u + khalf_base + j] = qb;
                }
                if (kh == 0u) {
                    sB[ln] = float(W_scales[tile_idx * 32ull + uint64_t(row)]);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) smB[ln * 32u + khalf_base + j] = int8_t(0);
                if (kh == 0u) sB[ln] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < 32u; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint nl = uint(idx[0]);
                uint ml = uint(idx[1]);
                acc[i] = fma(float(cT[i]), sA[ml] * sB[nl], acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < 32u; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint nl = uint(idx[0]);
            uint ml = uint(idx[1]);
            uint gm = m0 + ml;
            uint gn = n0 + nl;
            if (gm < M && gn < N) {
                store_out(out, uint64_t(gm) * N + gn, acc[i], p.flags);
            }
        }
    }
}

// ---- MXFP4 ----
kernel void linear_mxfp4_gemm_nax(constant GemmParams& p [[buffer(0)]],
                                  device const half* A [[buffer(1)]],
                                  device const uint8_t* W_data [[buffer(2)]],
                                  device const uint8_t* W_scales [[buffer(3)]],
                                  device void* out [[buffer(4)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t smA[64 * 32];
    threadgroup int8_t smB[64 * 32];
    threadgroup float sA[64];
    threadgroup float sB[64];

    constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup int8_t, extents<int32_t, 32, 64>, tensor_inline>
        tA(smA, extents<int32_t, 32, 64>());
    tensor<threadgroup int8_t, extents<int32_t, 32, 64>, tensor_inline>
        tB(smB, extents<int32_t, 32, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();

    uint M = p.M, N = p.N, K = p.K;
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    uint Ktiles = (K + 31u) / 32u;

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) acc[i] = 0.0f;

    for (uint kt = 0u; kt < Ktiles; ++kt) {
        if (tid < 64u) {
            uint lm = tid;
            uint gm = m0 + lm;
            float vals[32];
            float amax = 0.0f;
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; ++kk) {
                uint gk = kt * 32u + kk;
                float v = (gm < M && gk < K) ? float(A[uint64_t(gm) * K + gk]) : 0.0f;
                vals[kk] = v;
                amax = max(amax, abs(v));
            }
            float scale = amax / 127.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            sA[lm] = scale;
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; ++kk) {
                float qv = rint(vals[kk] * inv);
                qv = clamp(qv, -127.0f, 127.0f);
                smA[lm * 32u + kk] = int8_t(int(qv));
            }
        }
        {
            uint ln = tid >> 1u;
            uint kh = tid & 1u;
            uint gn = n0 + ln;
            uint khalf_base = kh * 16u;
            if (gn < N) {
                uint n_tile = (n0 >> 5u) + (ln >> 5u);
                uint row = ln & 31u;
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                device const uint8_t* src = W_data + tile_idx * 512ull +
                                            uint64_t(row) * 16ull + uint64_t(kh) * 8ull;
                uint2 wv = *reinterpret_cast<device const uint2*>(src);
                uint bytes[8];
                bytes[0] = wv.x & 0xFFu; bytes[1] = (wv.x >> 8) & 0xFFu;
                bytes[2] = (wv.x >> 16) & 0xFFu; bytes[3] = (wv.x >> 24) & 0xFFu;
                bytes[4] = wv.y & 0xFFu; bytes[5] = (wv.y >> 8) & 0xFFu;
                bytes[6] = (wv.y >> 16) & 0xFFu; bytes[7] = (wv.y >> 24) & 0xFFu;
                #pragma clang loop unroll(full)
                for (uint b = 0u; b < 8u; ++b) {
                    uint byte = bytes[b];
                    smB[ln * 32u + khalf_base + 2u * b + 0u] = MCHK_E2M1_X2_I8[byte & 15u];
                    smB[ln * 32u + khalf_base + 2u * b + 1u] = MCHK_E2M1_X2_I8[byte >> 4u];
                }
                if (kh == 0u) {
                    sB[ln] = 0.5f * mchk_weight_scale(W_scales[tile_idx * 32ull + uint64_t(row)], p.flags);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) smB[ln * 32u + khalf_base + j] = int8_t(0);
                if (kh == 0u) sB[ln] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < 32u; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint nl = uint(idx[0]);
                uint ml = uint(idx[1]);
                acc[i] = fma(float(cT[i]), sA[ml] * sB[nl], acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < 32u; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint nl = uint(idx[0]);
            uint ml = uint(idx[1]);
            uint gm = m0 + ml;
            uint gn = n0 + nl;
            if (gm < M && gn < N) {
                store_out(out, uint64_t(gm) * N + gn, acc[i], p.flags);
            }
        }
    }
}

// ---- MXFP3 (bit-sliced) ----
kernel void linear_mxfp3_gemm_nax(constant GemmParams& p [[buffer(0)]],
                                  device const half* A [[buffer(1)]],
                                  device const uint8_t* W_data [[buffer(2)]],
                                  device const uint8_t* W_scales [[buffer(3)]],
                                  device void* out [[buffer(4)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t smA[64 * 32];
    threadgroup int8_t smB[64 * 32];
    threadgroup float sA[64];
    threadgroup float sB[64];

    constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup int8_t, extents<int32_t, 32, 64>, tensor_inline>
        tA(smA, extents<int32_t, 32, 64>());
    tensor<threadgroup int8_t, extents<int32_t, 32, 64>, tensor_inline>
        tB(smB, extents<int32_t, 32, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();

    uint M = p.M, N = p.N, K = p.K;
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    uint Ktiles = (K + 31u) / 32u;

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) acc[i] = 0.0f;

    for (uint kt = 0u; kt < Ktiles; ++kt) {
        if (tid < 64u) {
            uint lm = tid;
            uint gm = m0 + lm;
            float vals[32];
            float amax = 0.0f;
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; ++kk) {
                uint gk = kt * 32u + kk;
                float v = (gm < M && gk < K) ? float(A[uint64_t(gm) * K + gk]) : 0.0f;
                vals[kk] = v;
                amax = max(amax, abs(v));
            }
            float scale = amax / 127.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            sA[lm] = scale;
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; ++kk) {
                float qv = rint(vals[kk] * inv);
                qv = clamp(qv, -127.0f, 127.0f);
                smA[lm * 32u + kk] = int8_t(int(qv));
            }
        }
        {
            uint ln = tid >> 1u;
            uint kh = tid & 1u;
            uint gn = n0 + ln;
            uint khalf_base = kh * 16u;
            if (gn < N) {
                uint n_tile = (n0 >> 5u) + (ln >> 5u);
                uint row = ln & 31u;
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                device const uint8_t* tile = W_data + tile_idx * 384ull;
                uint lo = *reinterpret_cast<device const uint*>(tile + uint64_t(row) * 8ull + uint64_t(kh) * 4ull);
                uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(row) * 4ull);
                uint hi_bits = hi >> (kh * 16u);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    uint lo2 = (lo >> (j * 2u)) & 3u;
                    uint hi1 = (hi_bits >> j) & 1u;
                    uint code = (hi1 << 2u) | lo2;
                    smB[ln * 32u + khalf_base + j] = p.lut[code];
                }
                if (kh == 0u) {
                    sB[ln] = p.lut_scale *
                             mchk_weight_scale(W_scales[tile_idx * 32ull + uint64_t(row)], p.flags);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) smB[ln * 32u + khalf_base + j] = int8_t(0);
                if (kh == 0u) sB[ln] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < 32u; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint nl = uint(idx[0]);
                uint ml = uint(idx[1]);
                acc[i] = fma(float(cT[i]), sA[ml] * sB[nl], acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < 32u; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint nl = uint(idx[0]);
            uint ml = uint(idx[1]);
            uint gm = m0 + ml;
            uint gn = n0 + nl;
            if (gm < M && gn < N) {
                store_out(out, uint64_t(gm) * N + gn, acc[i], p.flags);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exact FP32 LM head from MCHK_INT8_BLK32 output.weight.
// Grid x = ceil(N/128); Y = 1 when M <= 4, else ceil(M/16).
// Threads = 128 always. M <= 4 uses a lane-per-row GEMV path (weights read
// once per token chunk); M > 4 uses a 16x128 SIMT fp32 GEMM tile.
// ---------------------------------------------------------------------------
kernel void lm_head_int8_blk32_f32(constant GemmParams& p [[buffer(0)]],
                                   device const void* A [[buffer(1)]],
                                   device const int8_t* W_data [[buffer(2)]],
                                   device const half* W_scales [[buffer(3)]],
                                   device float* logits [[buffer(4)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float smA[16 * 32];
    threadgroup float smW[128 * 32];

    uint M = p.M, N = p.N, K = p.K;
    uint Ktiles = (K + 31u) / 32u;
    bool a_f32 = (p.flags & MCHK_GEMM_FLAG_A_FP32) != 0u;
    device const half* Ah = reinterpret_cast<device const half*>(A);
    device const float* Af = reinterpret_cast<device const float*>(A);

    if (M <= 4u) {
        uint warp = tid >> 5u;       // 0..3
        uint lane = tid & 31u;       // row within n_tile
        uint n_tile = tgid.x * 4u + warp;
        uint n = n_tile * 32u + lane;
        bool valid = (n < N);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (uint kt = 0u; kt < Ktiles; ++kt) {
            // Stage A rows [M,32] into smA (use first 4*32 floats)
            for (uint idx = tid; idx < M * 32u; idx += 128u) {
                uint m = idx >> 5u;
                uint kk = idx & 31u;
                uint gk = kt * 32u + kk;
                float v = 0.0f;
                if (gk < K) {
                    uint64_t off = uint64_t(m) * K + gk;
                    v = a_f32 ? Af[off] : float(Ah[off]);
                }
                smA[idx] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                device const uint8_t* ptr = reinterpret_cast<device const uint8_t*>(W_data) +
                                            tile_idx * 1024ull + uint64_t(lane) * 32ull;
                uint4 wv0 = *reinterpret_cast<device const uint4*>(ptr);
                uint4 wv1 = *reinterpret_cast<device const uint4*>(ptr + 16);
                uint words[8];
                words[0] = wv0.x; words[1] = wv0.y; words[2] = wv0.z; words[3] = wv0.w;
                words[4] = wv1.x; words[5] = wv1.y; words[6] = wv1.z; words[7] = wv1.w;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    uint wd = words[j];
                    #pragma clang loop unroll(full)
                    for (uint b = 0u; b < 4u; ++b) {
                        int qi = int(int8_t((wd >> (b * 8u)) & 0xFFu));
                        float fq = float(qi);
                        uint kk = j * 4u + b;
                        d0 = fma(fq, smA[0u * 32u + kk], d0);
                        if (M > 1u) d1 = fma(fq, smA[1u * 32u + kk], d1);
                        if (M > 2u) d2 = fma(fq, smA[2u * 32u + kk], d2);
                        if (M > 3u) d3 = fma(fq, smA[3u * 32u + kk], d3);
                    }
                }
                float sc = float(W_scales[tile_idx * 32ull + uint64_t(lane)]);
                acc0 = fma(d0, sc, acc0);
                if (M > 1u) acc1 = fma(d1, sc, acc1);
                if (M > 2u) acc2 = fma(d2, sc, acc2);
                if (M > 3u) acc3 = fma(d3, sc, acc3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (valid) {
            logits[uint64_t(0u) * N + n] = acc0;
            if (M > 1u) logits[uint64_t(1u) * N + n] = acc1;
            if (M > 2u) logits[uint64_t(2u) * N + n] = acc2;
            if (M > 3u) logits[uint64_t(3u) * N + n] = acc3;
        }
        return;
    }

    // M > 4 path: BM=16, BN=128, 128 threads = 4 m-groups x 32 n-groups
    uint m0 = tgid.y * 16u;
    uint n0 = tgid.x * 128u;
    uint tid_m = tid >> 5u;   // 0..3
    uint tid_n = tid & 31u;   // 0..31
    float acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) acc[i][j] = 0.0f;

    for (uint kt = 0u; kt < Ktiles; ++kt) {
        // Load A tile [16,32]
        for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
            uint lm = idx >> 5u;
            uint lk = idx & 31u;
            uint gm = m0 + lm;
            uint gk = kt * 32u + lk;
            float v = 0.0f;
            if (gm < M && gk < K) {
                uint64_t off = uint64_t(gm) * K + gk;
                v = a_f32 ? Af[off] : float(Ah[off]);
            }
            smA[idx] = v;
        }
        // Dequantize W tile [128,32] into smW as fp32
        for (uint idx = tid; idx < 128u * 32u; idx += 128u) {
            uint ln = idx >> 5u;
            uint lk = idx & 31u;
            uint gn = n0 + ln;
            uint gk = kt * 32u + lk;
            float v = 0.0f;
            if (gn < N && gk < K) {
                uint n_tile = gn >> 5u;
                uint row = gn & 31u;
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                int qv = int(W_data[tile_idx * 1024ull + uint64_t(row) * 32ull + uint64_t(lk)]);
                float sc = float(W_scales[tile_idx * 32ull + uint64_t(row)]);
                v = float(qv) * sc;
            }
            smW[idx] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; ++kk) {
            float a[4];
            float w[4];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i)
                a[i] = smA[(tid_m * 4u + i) * 32u + kk];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j)
                w[j] = smW[(tid_n * 4u + j) * 32u + kk];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j)
                    acc[i][j] = fma(a[i], w[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint gm = m0 + tid_m * 4u + i;
        if (gm >= M) continue;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint gn = n0 + tid_n * 4u + j;
            if (gn >= N) continue;
            logits[uint64_t(gm) * N + gn] = acc[i][j];
        }
    }
}
