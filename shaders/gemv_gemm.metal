// ============================================================================
// Machonk gemv_gemm.metal -- High-speed Metal 4 linear kernels for all MchkDType.
//
// Dispatch tiers:
//   - M == 1:    dedicated register-lean SIMT GEMV (zero M>1 branches, 1 acc/row)
//   - M == 2..8: multi-row SIMT GEMV (*_smallm, reads weights ONCE for M tokens)
//   - M > 8:     Metal 4 NAX matmul2d (FP16xFP16 for F16; INT8xINT8 for INT8/MXFP4/MXFP3)
// ============================================================================

#include "machonk_common.h"

static inline void store_out(device void* out, uint64_t idx, float v, uint32_t flags) {
    if (flags & MCHK_GEMM_FLAG_FP32_OUT) {
        reinterpret_cast<device float*>(out)[idx] = v;
    } else {
        reinterpret_cast<device half*>(out)[idx] = half(v);
    }
}

// ============================================================================
// 1. F16 Linear: NAX FP16xFP16 GEMM (M > 8) + Warp-per-Row GEMV (M = 1..8)
// ============================================================================

// NAX FP16xFP16 -> FP32 GEMM (64x64 output tile, 4 SIMD-groups = 128 threads)
// Grid: (ceil(N/64), ceil(M/64), 1), threads = 128
static inline void linear_f16_gemm_nax_impl(constant GemmParams& p,
                                            device const half* A,
                                            device const half* W,
                                            device void* out,
                                            bool force_f32,
                                            uint2 tgid,
                                            uint tid,
                                            threadgroup half* smA,
                                            threadgroup half* smB) {
    constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>
        tA(smA, extents<int32_t, 32, 64>());
    tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>
        tB(smB, extents<int32_t, 32, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint M = p.M, N = p.N, K = p.K;
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    uint Ktiles = (K + 31u) / 32u;

    // 128 threads cooperatively load 64x32 half4s (= 512 half4s -> 4 half4s/thread)
    for (uint kt = 0u; kt < Ktiles; ++kt) {
        uint k0 = kt * 32u;
        bool full_k = (k0 + 32u <= K);
        #pragma clang loop unroll(full)
        for (uint step = 0u; step < 4u; ++step) {
            uint vec_idx = tid + step * 128u; // 0..511
            uint row = vec_idx >> 3u;         // 0..63
            uint col = (vec_idx & 7u) * 4u;   // 0,4,8..28
            uint gm = m0 + row;
            uint gn = n0 + row;
            half4 av = half4(0.0h);
            half4 bv = half4(0.0h);
            if (full_k) {
                if (gm < M) av = *reinterpret_cast<device const half4*>(A + uint64_t(gm) * K + k0 + col);
                if (gn < N) bv = *reinterpret_cast<device const half4*>(W + uint64_t(gn) * K + k0 + col);
            } else {
                for (uint c = 0u; c < 4u; ++c) {
                    if (k0 + col + c < K) {
                        if (gm < M) av[c] = A[uint64_t(gm) * K + k0 + col + c];
                        if (gn < N) bv[c] = W[uint64_t(gn) * K + k0 + col + c];
                    }
                }
            }
            *reinterpret_cast<threadgroup half4*>(smA + row * 32u + col) = av;
            *reinterpret_cast<threadgroup half4*>(smB + row * 32u + col) = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint32_t flags = p.flags | (force_f32 ? MCHK_GEMM_FLAG_FP32_OUT : 0u);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gn = n0 + uint(idx[0]);
            uint gm = m0 + uint(idx[1]);
            if (gm < M && gn < N) {
                store_out(out, uint64_t(gm) * N + gn, cT[i], flags);
            }
        }
    }
}

kernel void linear_f16_gemm(constant GemmParams& p [[buffer(0)]],
                            device const half* A [[buffer(1)]],
                            device const half* W [[buffer(2)]],
                            device void* out [[buffer(3)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half smA[64 * 32];
    threadgroup half smB[64 * 32];
    linear_f16_gemm_nax_impl(p, A, W, out, false, tgid, tid, smA, smB);
}

kernel void linear_f16_gemm_f32(constant GemmParams& p [[buffer(0)]],
                                device const half* A [[buffer(1)]],
                                device const half* W [[buffer(2)]],
                                device float* out [[buffer(3)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half smA[64 * 32];
    threadgroup half smB[64 * 32];
    linear_f16_gemm_nax_impl(p, A, W, (device void*)out, true, tgid, tid, smA, smB);
}

// Fast Warp-per-Row F16 GEMV (M = 1): 4 warps = 4 output rows per TG, 128 threads, ZERO barriers!
// Grid: (ceil(N/4), 1, 1), threads = 128
kernel void linear_f16_gemv(constant GemmParams& p [[buffer(0)]],
                            device const half* A [[buffer(1)]],
                            device const half* W [[buffer(2)]],
                            device void* out [[buffer(3)]],
                            uint tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint N = p.N, K = p.K;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint n = tgid * 4u + warp;
    if (n >= N) return;

    uint64_t wrow = uint64_t(n) * uint64_t(K);
    float acc = 0.0f;
    if ((K & 7u) == 0u) {
        for (uint k = lane * 8u; k < K; k += 256u) {
            half4 w0 = *reinterpret_cast<device const half4*>(W + wrow + k);
            half4 w1 = *reinterpret_cast<device const half4*>(W + wrow + k + 4u);
            half4 a0 = *reinterpret_cast<device const half4*>(A + k);
            half4 a1 = *reinterpret_cast<device const half4*>(A + k + 4u);
            acc = fma(float(w0.x), float(a0.x), acc);
            acc = fma(float(w0.y), float(a0.y), acc);
            acc = fma(float(w0.z), float(a0.z), acc);
            acc = fma(float(w0.w), float(a0.w), acc);
            acc = fma(float(w1.x), float(a1.x), acc);
            acc = fma(float(w1.y), float(a1.y), acc);
            acc = fma(float(w1.z), float(a1.z), acc);
            acc = fma(float(w1.w), float(a1.w), acc);
        }
    } else {
        for (uint k = lane; k < K; k += 32u) {
            acc = fma(float(W[wrow + k]), float(A[k]), acc);
        }
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        store_out(out, uint64_t(n), total, p.flags);
    }
}

// Fast Warp-per-Row F16 Small-M GEMV (M = 2..8): 4 warps = 4 output rows per TG, 128 threads!
// Specialized register-only paths for M = 2, 3, 4 (zero acc[8] stack spill!)
// Grid: (ceil(N/4), 1, 1), threads = 128
kernel void linear_f16_gemv_smallm(constant GemmParams& p [[buffer(0)]],
                                   device const half* A [[buffer(1)]],
                                   device const half* W [[buffer(2)]],
                                   device void* out [[buffer(3)]],
                                   uint tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint M = p.M, N = p.N, K = p.K;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint n = tgid * 4u + warp;
    if (n >= N) return;

    uint64_t wrow = uint64_t(n) * uint64_t(K);
    if ((K & 7u) == 0u && M == 4u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        device const half* A0 = A + 0ull * K;
        device const half* A1 = A + 1ull * K;
        device const half* A2 = A + 2ull * K;
        device const half* A3 = A + 3ull * K;
        for (uint k = lane * 8u; k < K; k += 256u) {
            float4 w0 = float4(*reinterpret_cast<device const half4*>(W + wrow + k));
            float4 w1 = float4(*reinterpret_cast<device const half4*>(W + wrow + k + 4u));
            acc0 += dot(w0, float4(*reinterpret_cast<device const half4*>(A0 + k)))
                  + dot(w1, float4(*reinterpret_cast<device const half4*>(A0 + k + 4u)));
            acc1 += dot(w0, float4(*reinterpret_cast<device const half4*>(A1 + k)))
                  + dot(w1, float4(*reinterpret_cast<device const half4*>(A1 + k + 4u)));
            acc2 += dot(w0, float4(*reinterpret_cast<device const half4*>(A2 + k)))
                  + dot(w1, float4(*reinterpret_cast<device const half4*>(A2 + k + 4u)));
            acc3 += dot(w0, float4(*reinterpret_cast<device const half4*>(A3 + k)))
                  + dot(w1, float4(*reinterpret_cast<device const half4*>(A3 + k + 4u)));
        }
        float t0 = simd_sum(acc0);
        float t1 = simd_sum(acc1);
        float t2 = simd_sum(acc2);
        float t3 = simd_sum(acc3);
        if (lane == 0u) {
            store_out(out, 0ull * N + n, t0, p.flags);
            store_out(out, 1ull * N + n, t1, p.flags);
            store_out(out, 2ull * N + n, t2, p.flags);
            store_out(out, 3ull * N + n, t3, p.flags);
        }
        return;
    }
    if ((K & 7u) == 0u && M == 3u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        device const half* A0 = A + 0ull * K;
        device const half* A1 = A + 1ull * K;
        device const half* A2 = A + 2ull * K;
        for (uint k = lane * 8u; k < K; k += 256u) {
            float4 w0 = float4(*reinterpret_cast<device const half4*>(W + wrow + k));
            float4 w1 = float4(*reinterpret_cast<device const half4*>(W + wrow + k + 4u));
            acc0 += dot(w0, float4(*reinterpret_cast<device const half4*>(A0 + k)))
                  + dot(w1, float4(*reinterpret_cast<device const half4*>(A0 + k + 4u)));
            acc1 += dot(w0, float4(*reinterpret_cast<device const half4*>(A1 + k)))
                  + dot(w1, float4(*reinterpret_cast<device const half4*>(A1 + k + 4u)));
            acc2 += dot(w0, float4(*reinterpret_cast<device const half4*>(A2 + k)))
                  + dot(w1, float4(*reinterpret_cast<device const half4*>(A2 + k + 4u)));
        }
        float t0 = simd_sum(acc0);
        float t1 = simd_sum(acc1);
        float t2 = simd_sum(acc2);
        if (lane == 0u) {
            store_out(out, 0ull * N + n, t0, p.flags);
            store_out(out, 1ull * N + n, t1, p.flags);
            store_out(out, 2ull * N + n, t2, p.flags);
        }
        return;
    }
    if ((K & 7u) == 0u && M == 2u) {
        float acc0 = 0.0f, acc1 = 0.0f;
        device const half* A0 = A + 0ull * K;
        device const half* A1 = A + 1ull * K;
        for (uint k = lane * 8u; k < K; k += 256u) {
            float4 w0 = float4(*reinterpret_cast<device const half4*>(W + wrow + k));
            float4 w1 = float4(*reinterpret_cast<device const half4*>(W + wrow + k + 4u));
            acc0 += dot(w0, float4(*reinterpret_cast<device const half4*>(A0 + k)))
                  + dot(w1, float4(*reinterpret_cast<device const half4*>(A0 + k + 4u)));
            acc1 += dot(w0, float4(*reinterpret_cast<device const half4*>(A1 + k)))
                  + dot(w1, float4(*reinterpret_cast<device const half4*>(A1 + k + 4u)));
        }
        float t0 = simd_sum(acc0);
        float t1 = simd_sum(acc1);
        if (lane == 0u) {
            store_out(out, 0ull * N + n, t0, p.flags);
            store_out(out, 1ull * N + n, t1, p.flags);
        }
        return;
    }

    float acc[8];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;

    if ((K & 3u) == 0u) {
        for (uint k = lane * 4u; k < K; k += 128u) {
            float4 wv = float4(*reinterpret_cast<device const half4*>(W + wrow + k));
            for (uint m = 0u; m < M; ++m) {
                half4 av = *reinterpret_cast<device const half4*>(A + uint64_t(m) * K + k);
                acc[m] += dot(wv, float4(av));
            }
        }
    } else {
        for (uint k = lane; k < K; k += 32u) {
            float w = float(W[wrow + k]);
            for (uint m = 0u; m < M; ++m) {
                acc[m] = fma(w, float(A[uint64_t(m) * K + k]), acc[m]);
            }
        }
    }
    for (uint m = 0u; m < M; ++m) {
        float total = simd_sum(acc[m]);
        if (lane == 0u) {
            store_out(out, uint64_t(m) * N + n, total, p.flags);
        }
    }
}

// ============================================================================
// 2. INT8_BLK32 GEMV (M = 1 dedicated & M = 2..8 small-M)
// Layout: data [N/32, K/32, 32, 32] int8; scales [N/32, K/32, 32] half
// Grid: (ceil(N/32), 1, 1), threads = 256 (8 warps split K, 32 lanes = 32 rows)
// Register-lean: unpacks 4 int8 weights at a time directly into FMA (zero w[32] spill!)
// ============================================================================
kernel void linear_int8_blk32_gemv(constant GemmParams& p [[buffer(0)]],
                                   device const half* A [[buffer(1)]],
                                   device const int8_t* W_data [[buffer(2)]],
                                   device const half* W_scales [[buffer(3)]],
                                   device void* out [[buffer(4)]],
                                   uint n_tile [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint N = p.N, K = p.K;
    uint Ktiles = (K + 31u) / 32u;
    threadgroup float sm_part[8 * 32];

    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint n = n_tile * 32u + lane;
    float acc = 0.0f;

    if (n < N) {
        for (uint kt = warp; kt < Ktiles; kt += 8u) {
            uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
            device const uint4* wp = reinterpret_cast<device const uint4*>(
                reinterpret_cast<device const uint8_t*>(W_data) + tile_idx * 1024ull + uint64_t(lane) * 32ull);
            uint4 v0 = wp[0];
            uint4 v1 = wp[1];
            uint k0 = kt * 32u;
            float d = 0.0f;
            if (k0 + 32u <= K) {
                device const half4* ap = reinterpret_cast<device const half4*>(A + k0);
                uint ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    half4 a = ap[j];
                    char4 q = as_type<char4>(ws[j]);
                    d += dot(float4(q), float4(a));
                }
            } else {
                uint ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                for (uint j = 0u; j < 8u; ++j) {
                    char4 q = as_type<char4>(ws[j]);
                    uint base = k0 + j * 4u;
                    if (base + 0u < K) d = fma(float(q.x), float(A[base + 0u]), d);
                    if (base + 1u < K) d = fma(float(q.y), float(A[base + 1u]), d);
                    if (base + 2u < K) d = fma(float(q.z), float(A[base + 2u]), d);
                    if (base + 3u < K) d = fma(float(q.w), float(A[base + 3u]), d);
                }
            }
            float sc = float(W_scales[tile_idx * 32ull + uint64_t(lane)]);
            acc = fma(d, sc, acc);
        }
    }
    sm_part[warp * 32u + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u && n < N) {
        float t = sm_part[0*32+lane] + sm_part[1*32+lane] + sm_part[2*32+lane] + sm_part[3*32+lane]
                + sm_part[4*32+lane] + sm_part[5*32+lane] + sm_part[6*32+lane] + sm_part[7*32+lane];
        store_out(out, uint64_t(n), t, p.flags);
    }
}

kernel void linear_int8_blk32_gemv_smallm(constant GemmParams& p [[buffer(0)]],
                                          device const half* A [[buffer(1)]],
                                          device const int8_t* W_data [[buffer(2)]],
                                          device const half* W_scales [[buffer(3)]],
                                          device void* out [[buffer(4)]],
                                          uint n_tile [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    uint M = p.M, N = p.N, K = p.K;
    uint Ktiles = (K + 31u) / 32u;
    threadgroup float sm_part[4][8 * 32];

    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint n = n_tile * 32u + lane;
    bool aligned_k = ((K & 31u) == 0u);

    if (aligned_k && M == 4u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (n < N) {
            for (uint kt = warp; kt < Ktiles; kt += 8u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                device const uint4* wp = reinterpret_cast<device const uint4*>(
                    reinterpret_cast<device const uint8_t*>(W_data) + tile_idx * 1024ull + uint64_t(lane) * 32ull);
                uint4 v0 = wp[0];
                uint4 v1 = wp[1];
                uint ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                float sc = float(W_scales[tile_idx * 32ull + uint64_t(lane)]);
                uint k0 = kt * 32u;
                device const half4* ap0 = reinterpret_cast<device const half4*>(A + 0ull * K + k0);
                device const half4* ap1 = reinterpret_cast<device const half4*>(A + 1ull * K + k0);
                device const half4* ap2 = reinterpret_cast<device const half4*>(A + 2ull * K + k0);
                device const half4* ap3 = reinterpret_cast<device const half4*>(A + 3ull * K + k0);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    float4 qf = float4(as_type<char4>(ws[j]));
                    d0 += dot(qf, float4(ap0[j]));
                    d1 += dot(qf, float4(ap1[j]));
                    d2 += dot(qf, float4(ap2[j]));
                    d3 += dot(qf, float4(ap3[j]));
                }
                acc0 = fma(d0, sc, acc0);
                acc1 = fma(d1, sc, acc1);
                acc2 = fma(d2, sc, acc2);
                acc3 = fma(d3, sc, acc3);
            }
        }
        sm_part[0][warp * 32u + lane] = acc0;
        sm_part[1][warp * 32u + lane] = acc1;
        sm_part[2][warp * 32u + lane] = acc2;
        sm_part[3][warp * 32u + lane] = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp < 4u && n < N) {
            uint m = warp;
            float t = sm_part[m][0*32+lane] + sm_part[m][1*32+lane] + sm_part[m][2*32+lane] + sm_part[m][3*32+lane]
                    + sm_part[m][4*32+lane] + sm_part[m][5*32+lane] + sm_part[m][6*32+lane] + sm_part[m][7*32+lane];
            store_out(out, uint64_t(m) * N + n, t, p.flags);
        }
        return;
    }

    if (aligned_k && M == 3u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        if (n < N) {
            for (uint kt = warp; kt < Ktiles; kt += 8u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                device const uint4* wp = reinterpret_cast<device const uint4*>(
                    reinterpret_cast<device const uint8_t*>(W_data) + tile_idx * 1024ull + uint64_t(lane) * 32ull);
                uint4 v0 = wp[0];
                uint4 v1 = wp[1];
                uint ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                float sc = float(W_scales[tile_idx * 32ull + uint64_t(lane)]);
                uint k0 = kt * 32u;
                device const half4* ap0 = reinterpret_cast<device const half4*>(A + 0ull * K + k0);
                device const half4* ap1 = reinterpret_cast<device const half4*>(A + 1ull * K + k0);
                device const half4* ap2 = reinterpret_cast<device const half4*>(A + 2ull * K + k0);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    float4 qf = float4(as_type<char4>(ws[j]));
                    d0 += dot(qf, float4(ap0[j]));
                    d1 += dot(qf, float4(ap1[j]));
                    d2 += dot(qf, float4(ap2[j]));
                }
                acc0 = fma(d0, sc, acc0);
                acc1 = fma(d1, sc, acc1);
                acc2 = fma(d2, sc, acc2);
            }
        }
        sm_part[0][warp * 32u + lane] = acc0;
        sm_part[1][warp * 32u + lane] = acc1;
        sm_part[2][warp * 32u + lane] = acc2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp < 3u && n < N) {
            uint m = warp;
            float t = sm_part[m][0*32+lane] + sm_part[m][1*32+lane] + sm_part[m][2*32+lane] + sm_part[m][3*32+lane]
                    + sm_part[m][4*32+lane] + sm_part[m][5*32+lane] + sm_part[m][6*32+lane] + sm_part[m][7*32+lane];
            store_out(out, uint64_t(m) * N + n, t, p.flags);
        }
        return;
    }

    if (aligned_k && M == 2u) {
        float acc0 = 0.0f, acc1 = 0.0f;
        if (n < N) {
            for (uint kt = warp; kt < Ktiles; kt += 8u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                device const uint4* wp = reinterpret_cast<device const uint4*>(
                    reinterpret_cast<device const uint8_t*>(W_data) + tile_idx * 1024ull + uint64_t(lane) * 32ull);
                uint4 v0 = wp[0];
                uint4 v1 = wp[1];
                uint ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                float sc = float(W_scales[tile_idx * 32ull + uint64_t(lane)]);
                uint k0 = kt * 32u;
                device const half4* ap0 = reinterpret_cast<device const half4*>(A + 0ull * K + k0);
                device const half4* ap1 = reinterpret_cast<device const half4*>(A + 1ull * K + k0);
                float d0 = 0.0f, d1 = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    float4 qf = float4(as_type<char4>(ws[j]));
                    d0 += dot(qf, float4(ap0[j]));
                    d1 += dot(qf, float4(ap1[j]));
                }
                acc0 = fma(d0, sc, acc0);
                acc1 = fma(d1, sc, acc1);
            }
        }
        sm_part[0][warp * 32u + lane] = acc0;
        sm_part[1][warp * 32u + lane] = acc1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp < 2u && n < N) {
            uint m = warp;
            float t = sm_part[m][0*32+lane] + sm_part[m][1*32+lane] + sm_part[m][2*32+lane] + sm_part[m][3*32+lane]
                    + sm_part[m][4*32+lane] + sm_part[m][5*32+lane] + sm_part[m][6*32+lane] + sm_part[m][7*32+lane];
            store_out(out, uint64_t(m) * N + n, t, p.flags);
        }
        return;
    }

    float acc[8];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;

    if (n < N) {
        for (uint kt = warp; kt < Ktiles; kt += 8u) {
            uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
            device const uint4* wp = reinterpret_cast<device const uint4*>(
                reinterpret_cast<device const uint8_t*>(W_data) + tile_idx * 1024ull + uint64_t(lane) * 32ull);
            uint4 v0 = wp[0];
            uint4 v1 = wp[1];
            uint ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            float sc = float(W_scales[tile_idx * 32ull + uint64_t(lane)]);
            uint k0 = kt * 32u;
            if (k0 + 32u <= K) {
                for (uint m = 0u; m < M; ++m) {
                    device const half4* ap = reinterpret_cast<device const half4*>(A + uint64_t(m) * K + k0);
                    float d = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 8u; ++j) {
                        half4 a = ap[j];
                        char4 q = as_type<char4>(ws[j]);
                        d += dot(float4(q), float4(a));
                    }
                    acc[m] = fma(d, sc, acc[m]);
                }
            } else {
                for (uint m = 0u; m < M; ++m) {
                    float d = 0.0f;
                    for (uint j = 0u; j < 8u; ++j) {
                        char4 q = as_type<char4>(ws[j]);
                        uint base = k0 + j * 4u;
                        if (base + 0u < K) d = fma(float(q.x), float(A[uint64_t(m)*K + base + 0u]), d);
                        if (base + 1u < K) d = fma(float(q.y), float(A[uint64_t(m)*K + base + 1u]), d);
                        if (base + 2u < K) d = fma(float(q.z), float(A[uint64_t(m)*K + base + 2u]), d);
                        if (base + 3u < K) d = fma(float(q.w), float(A[uint64_t(m)*K + base + 3u]), d);
                    }
                    acc[m] = fma(d, sc, acc[m]);
                }
            }
        }
    }
    for (uint m = 0u; m < M; ++m) {
        sm_part[0][warp * 32u + lane] = acc[m];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u && n < N) {
            float t = sm_part[0][0*32+lane] + sm_part[0][1*32+lane] + sm_part[0][2*32+lane] + sm_part[0][3*32+lane]
                    + sm_part[0][4*32+lane] + sm_part[0][5*32+lane] + sm_part[0][6*32+lane] + sm_part[0][7*32+lane];
            store_out(out, uint64_t(m) * N + n, t, p.flags);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 3. MXFP4 GEMV (M = 1 dedicated & M = 2..8 small-M)
// Zero float w[32] register spill: decodes 8 nibbles (1 uint) per inner step!
// ============================================================================
kernel void linear_mxfp4_gemv(constant GemmParams& p [[buffer(0)]],
                              device const half* A [[buffer(1)]],
                              device const uint8_t* W_data [[buffer(2)]],
                              device const uint8_t* W_scales [[buffer(3)]],
                              device void* out [[buffer(4)]],
                              uint n_tile [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    uint N = p.N, K = p.K;
    uint Ktiles = (K + 31u) / 32u;
    threadgroup float sm_part[8 * 32];

    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint n = n_tile * 32u + lane;
    float acc = 0.0f;

    if (n < N) {
        for (uint kt = warp; kt < Ktiles; kt += 8u) {
            uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
            uint4 wv = *reinterpret_cast<device const uint4*>(
                W_data + tile_idx * 512ull + uint64_t(lane) * 16ull);
            uint words[4] = {wv.x, wv.y, wv.z, wv.w};
            uint k0 = kt * 32u;
            float d = 0.0f;
            if (k0 + 32u <= K) {
                device const half4* ap = reinterpret_cast<device const half4*>(A + k0);
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 4u; ++wi) {
                    uint wd = words[wi];
                    half4 a0 = ap[2u * wi + 0u];
                    half4 a1 = ap[2u * wi + 1u];
                    d = fma(float(MCHK_E2M1_X2_I8[(wd >>  0u) & 15u]), float(a0.x), d);
                    d = fma(float(MCHK_E2M1_X2_I8[(wd >>  4u) & 15u]), float(a0.y), d);
                    d = fma(float(MCHK_E2M1_X2_I8[(wd >>  8u) & 15u]), float(a0.z), d);
                    d = fma(float(MCHK_E2M1_X2_I8[(wd >> 12u) & 15u]), float(a0.w), d);
                    d = fma(float(MCHK_E2M1_X2_I8[(wd >> 16u) & 15u]), float(a1.x), d);
                    d = fma(float(MCHK_E2M1_X2_I8[(wd >> 20u) & 15u]), float(a1.y), d);
                    d = fma(float(MCHK_E2M1_X2_I8[(wd >> 24u) & 15u]), float(a1.z), d);
                    d = fma(float(MCHK_E2M1_X2_I8[(wd >> 28u) & 15u]), float(a1.w), d);
                }
            } else {
                for (uint b = 0u; b < 16u; ++b) {
                    uint byte = (words[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                    uint g0 = k0 + 2u * b;
                    if (g0 < K) d = fma(float(MCHK_E2M1_X2_I8[byte & 15u]), float(A[g0]), d);
                    if (g0 + 1u < K) d = fma(float(MCHK_E2M1_X2_I8[byte >> 4u]), float(A[g0 + 1u]), d);
                }
            }
            float sc = 0.5f * mchk_weight_scale(W_scales[tile_idx * 32ull + uint64_t(lane)], p.flags);
            acc = fma(d, sc, acc);
        }
    }
    sm_part[warp * 32u + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u && n < N) {
        float t = sm_part[0*32+lane] + sm_part[1*32+lane] + sm_part[2*32+lane] + sm_part[3*32+lane]
                + sm_part[4*32+lane] + sm_part[5*32+lane] + sm_part[6*32+lane] + sm_part[7*32+lane];
        store_out(out, uint64_t(n), t, p.flags);
    }
}

kernel void linear_mxfp4_gemv_smallm(constant GemmParams& p [[buffer(0)]],
                                     device const half* A [[buffer(1)]],
                                     device const uint8_t* W_data [[buffer(2)]],
                                     device const uint8_t* W_scales [[buffer(3)]],
                                     device void* out [[buffer(4)]],
                                     uint n_tile [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    uint M = p.M, N = p.N, K = p.K;
    uint Ktiles = (K + 31u) / 32u;
    threadgroup float sm_part[8 * 32];

    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint n = n_tile * 32u + lane;
    float acc[8];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;

    if (n < N) {
        for (uint kt = warp; kt < Ktiles; kt += 8u) {
            uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
            uint4 wv = *reinterpret_cast<device const uint4*>(
                W_data + tile_idx * 512ull + uint64_t(lane) * 16ull);
            uint words[4] = {wv.x, wv.y, wv.z, wv.w};
            float sc = 0.5f * mchk_weight_scale(W_scales[tile_idx * 32ull + uint64_t(lane)], p.flags);
            uint k0 = kt * 32u;
            if (k0 + 32u <= K) {
                for (uint m = 0u; m < M; ++m) {
                    device const half4* ap = reinterpret_cast<device const half4*>(A + uint64_t(m) * K + k0);
                    float d = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint wi = 0u; wi < 4u; ++wi) {
                        uint wd = words[wi];
                        half4 a0 = ap[2u * wi + 0u];
                        half4 a1 = ap[2u * wi + 1u];
                        d = fma(float(MCHK_E2M1_X2_I8[(wd >>  0u) & 15u]), float(a0.x), d);
                        d = fma(float(MCHK_E2M1_X2_I8[(wd >>  4u) & 15u]), float(a0.y), d);
                        d = fma(float(MCHK_E2M1_X2_I8[(wd >>  8u) & 15u]), float(a0.z), d);
                        d = fma(float(MCHK_E2M1_X2_I8[(wd >> 12u) & 15u]), float(a0.w), d);
                        d = fma(float(MCHK_E2M1_X2_I8[(wd >> 16u) & 15u]), float(a1.x), d);
                        d = fma(float(MCHK_E2M1_X2_I8[(wd >> 20u) & 15u]), float(a1.y), d);
                        d = fma(float(MCHK_E2M1_X2_I8[(wd >> 24u) & 15u]), float(a1.z), d);
                        d = fma(float(MCHK_E2M1_X2_I8[(wd >> 28u) & 15u]), float(a1.w), d);
                    }
                    acc[m] = fma(d, sc, acc[m]);
                }
            } else {
                for (uint m = 0u; m < M; ++m) {
                    float d = 0.0f;
                    for (uint b = 0u; b < 16u; ++b) {
                        uint byte = (words[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                        uint g0 = k0 + 2u * b;
                        if (g0 < K) d = fma(float(MCHK_E2M1_X2_I8[byte & 15u]), float(A[uint64_t(m)*K + g0]), d);
                        if (g0 + 1u < K) d = fma(float(MCHK_E2M1_X2_I8[byte >> 4u]), float(A[uint64_t(m)*K + g0 + 1u]), d);
                    }
                    acc[m] = fma(d, sc, acc[m]);
                }
            }
        }
    }
    for (uint m = 0u; m < M; ++m) {
        sm_part[warp * 32u + lane] = acc[m];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u && n < N) {
            float t = sm_part[0*32+lane] + sm_part[1*32+lane] + sm_part[2*32+lane] + sm_part[3*32+lane]
                    + sm_part[4*32+lane] + sm_part[5*32+lane] + sm_part[6*32+lane] + sm_part[7*32+lane];
            store_out(out, uint64_t(m) * N + n, t, p.flags);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 4. MXFP3 Bit-Sliced GEMV (M = 1 dedicated & M = 2..8 small-M)
// ============================================================================
kernel void linear_mxfp3_gemv(constant GemmParams& p [[buffer(0)]],
                              device const half* A [[buffer(1)]],
                              device const uint8_t* W_data [[buffer(2)]],
                              device const uint8_t* W_scales [[buffer(3)]],
                              device void* out [[buffer(4)]],
                              uint n_tile [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    uint N = p.N, K = p.K;
    uint Ktiles = (K + 31u) / 32u;
    threadgroup float sm_part[8 * 32];

    float lut_f[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) lut_f[i] = float(p.lut[i]);

    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint n = n_tile * 32u + lane;
    float acc = 0.0f;

    if (n < N) {
        for (uint kt = warp; kt < Ktiles; kt += 8u) {
            uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
            device const uint8_t* tile = W_data + tile_idx * 384ull;
            uint2 lo = *reinterpret_cast<device const uint2*>(tile + uint64_t(lane) * 8ull);
            uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
            uint k0 = kt * 32u;
            float d = 0.0f;
            if (k0 + 32u <= K) {
                device const half4* ap = reinterpret_cast<device const half4*>(A + k0);
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 4u; ++q) {
                    half4 a = ap[q];
                    uint kk = q * 4u;
                    d = fma(lut_f[(((hi >> (kk+0u)) & 1u) << 2u) | ((lo.x >> ((kk+0u)*2u)) & 3u)], float(a.x), d);
                    d = fma(lut_f[(((hi >> (kk+1u)) & 1u) << 2u) | ((lo.x >> ((kk+1u)*2u)) & 3u)], float(a.y), d);
                    d = fma(lut_f[(((hi >> (kk+2u)) & 1u) << 2u) | ((lo.x >> ((kk+2u)*2u)) & 3u)], float(a.z), d);
                    d = fma(lut_f[(((hi >> (kk+3u)) & 1u) << 2u) | ((lo.x >> ((kk+3u)*2u)) & 3u)], float(a.w), d);
                }
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 4u; ++q) {
                    half4 a = ap[4u + q];
                    uint kk = q * 4u;
                    uint hk = 16u + kk;
                    d = fma(lut_f[(((hi >> (hk+0u)) & 1u) << 2u) | ((lo.y >> ((kk+0u)*2u)) & 3u)], float(a.x), d);
                    d = fma(lut_f[(((hi >> (hk+1u)) & 1u) << 2u) | ((lo.y >> ((kk+1u)*2u)) & 3u)], float(a.y), d);
                    d = fma(lut_f[(((hi >> (hk+2u)) & 1u) << 2u) | ((lo.y >> ((kk+2u)*2u)) & 3u)], float(a.z), d);
                    d = fma(lut_f[(((hi >> (hk+3u)) & 1u) << 2u) | ((lo.y >> ((kk+3u)*2u)) & 3u)], float(a.w), d);
                }
            } else {
                for (uint kk = 0u; kk < 32u && k0 + kk < K; ++kk) {
                    uint lo2 = (kk < 16u) ? ((lo.x >> (kk * 2u)) & 3u) : ((lo.y >> ((kk - 16u) * 2u)) & 3u);
                    uint code = (((hi >> kk) & 1u) << 2u) | lo2;
                    d = fma(lut_f[code], float(A[k0 + kk]), d);
                }
            }
            float sc = p.lut_scale *
                       mchk_weight_scale(W_scales[tile_idx * 32ull + uint64_t(lane)], p.flags);
            acc = fma(d, sc, acc);
        }
    }
    sm_part[warp * 32u + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u && n < N) {
        float t = sm_part[0*32+lane] + sm_part[1*32+lane] + sm_part[2*32+lane] + sm_part[3*32+lane]
                + sm_part[4*32+lane] + sm_part[5*32+lane] + sm_part[6*32+lane] + sm_part[7*32+lane];
        store_out(out, uint64_t(n), t, p.flags);
    }
}

kernel void linear_mxfp3_gemv_smallm(constant GemmParams& p [[buffer(0)]],
                                     device const half* A [[buffer(1)]],
                                     device const uint8_t* W_data [[buffer(2)]],
                                     device const uint8_t* W_scales [[buffer(3)]],
                                     device void* out [[buffer(4)]],
                                     uint n_tile [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    uint M = p.M, N = p.N, K = p.K;
    uint Ktiles = (K + 31u) / 32u;
    threadgroup float sm_part[8 * 32];

    float lut_f[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) lut_f[i] = float(p.lut[i]);

    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint n = n_tile * 32u + lane;
    float acc[8];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;

    if (n < N) {
        for (uint kt = warp; kt < Ktiles; kt += 8u) {
            uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
            device const uint8_t* tile = W_data + tile_idx * 384ull;
            uint2 lo = *reinterpret_cast<device const uint2*>(tile + uint64_t(lane) * 8ull);
            uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
            float sc = p.lut_scale *
                       mchk_weight_scale(W_scales[tile_idx * 32ull + uint64_t(lane)], p.flags);
            uint k0 = kt * 32u;
            if (k0 + 32u <= K) {
                for (uint m = 0u; m < M; ++m) {
                    device const half4* ap = reinterpret_cast<device const half4*>(A + uint64_t(m) * K + k0);
                    float d = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint q = 0u; q < 4u; ++q) {
                        half4 a = ap[q];
                        uint kk = q * 4u;
                        d = fma(lut_f[(((hi >> (kk+0u)) & 1u) << 2u) | ((lo.x >> ((kk+0u)*2u)) & 3u)], float(a.x), d);
                        d = fma(lut_f[(((hi >> (kk+1u)) & 1u) << 2u) | ((lo.x >> ((kk+1u)*2u)) & 3u)], float(a.y), d);
                        d = fma(lut_f[(((hi >> (kk+2u)) & 1u) << 2u) | ((lo.x >> ((kk+2u)*2u)) & 3u)], float(a.z), d);
                        d = fma(lut_f[(((hi >> (kk+3u)) & 1u) << 2u) | ((lo.x >> ((kk+3u)*2u)) & 3u)], float(a.w), d);
                    }
                    #pragma clang loop unroll(full)
                    for (uint q = 0u; q < 4u; ++q) {
                        half4 a = ap[4u + q];
                        uint kk = q * 4u;
                        uint hk = 16u + kk;
                        d = fma(lut_f[(((hi >> (hk+0u)) & 1u) << 2u) | ((lo.y >> ((kk+0u)*2u)) & 3u)], float(a.x), d);
                        d = fma(lut_f[(((hi >> (hk+1u)) & 1u) << 2u) | ((lo.y >> ((kk+1u)*2u)) & 3u)], float(a.y), d);
                        d = fma(lut_f[(((hi >> (hk+2u)) & 1u) << 2u) | ((lo.y >> ((kk+2u)*2u)) & 3u)], float(a.z), d);
                        d = fma(lut_f[(((hi >> (hk+3u)) & 1u) << 2u) | ((lo.y >> ((kk+3u)*2u)) & 3u)], float(a.w), d);
                    }
                    acc[m] = fma(d, sc, acc[m]);
                }
            } else {
                for (uint m = 0u; m < M; ++m) {
                    float d = 0.0f;
                    for (uint kk = 0u; kk < 32u && k0 + kk < K; ++kk) {
                        uint lo2 = (kk < 16u) ? ((lo.x >> (kk * 2u)) & 3u) : ((lo.y >> ((kk - 16u) * 2u)) & 3u);
                        uint code = (((hi >> kk) & 1u) << 2u) | lo2;
                        d = fma(lut_f[code], float(A[uint64_t(m)*K + k0 + kk]), d);
                    }
                    acc[m] = fma(d, sc, acc[m]);
                }
            }
        }
    }
    for (uint m = 0u; m < M; ++m) {
        sm_part[warp * 32u + lane] = acc[m];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u && n < N) {
            float t = sm_part[0*32+lane] + sm_part[1*32+lane] + sm_part[2*32+lane] + sm_part[3*32+lane]
                    + sm_part[4*32+lane] + sm_part[5*32+lane] + sm_part[6*32+lane] + sm_part[7*32+lane];
            store_out(out, uint64_t(m) * N + n, t, p.flags);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 5. NAX int8 x int8 -> int32 GEMMs (M > 8)
// Tile: BM=64, BN=64, BK=32, 4 SIMD-groups = 128 threads.
// Grid: (ceil(N/64), ceil(M/64), 1), threads = 128.
// ============================================================================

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
                float qv = clamp(rint(vals[kk] * inv), -127.0f, 127.0f);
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
                device const uint4* src = reinterpret_cast<device const uint4*>(
                    reinterpret_cast<device const uint8_t*>(W_data) +
                    tile_idx * 1024ull + uint64_t(row) * 32ull + khalf_base);
                *reinterpret_cast<threadgroup uint4*>(smB + ln * 32u + khalf_base) = *src;
                if (kh == 0u) {
                    sB[ln] = float(W_scales[tile_idx * 32ull + uint64_t(row)]);
                }
            } else {
                *reinterpret_cast<threadgroup uint4*>(smB + ln * 32u + khalf_base) = uint4(0u);
                if (kh == 0u) sB[ln] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < 32u; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                acc[i] = fma(float(cT[i]), sA[uint(idx[1])] * sB[uint(idx[0])], acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < 32u; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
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
                float qv = clamp(rint(vals[kk] * inv), -127.0f, 127.0f);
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
                uint2 wv = *reinterpret_cast<device const uint2*>(
                    W_data + tile_idx * 512ull + uint64_t(row) * 16ull + uint64_t(kh) * 8ull);
                char4 q0 = char4(MCHK_E2M1_X2_I8[(wv.x >>  0u) & 15u], MCHK_E2M1_X2_I8[(wv.x >>  4u) & 15u],
                                 MCHK_E2M1_X2_I8[(wv.x >>  8u) & 15u], MCHK_E2M1_X2_I8[(wv.x >> 12u) & 15u]);
                char4 q1 = char4(MCHK_E2M1_X2_I8[(wv.x >> 16u) & 15u], MCHK_E2M1_X2_I8[(wv.x >> 20u) & 15u],
                                 MCHK_E2M1_X2_I8[(wv.x >> 24u) & 15u], MCHK_E2M1_X2_I8[(wv.x >> 28u) & 15u]);
                char4 q2 = char4(MCHK_E2M1_X2_I8[(wv.y >>  0u) & 15u], MCHK_E2M1_X2_I8[(wv.y >>  4u) & 15u],
                                 MCHK_E2M1_X2_I8[(wv.y >>  8u) & 15u], MCHK_E2M1_X2_I8[(wv.y >> 12u) & 15u]);
                char4 q3 = char4(MCHK_E2M1_X2_I8[(wv.y >> 16u) & 15u], MCHK_E2M1_X2_I8[(wv.y >> 20u) & 15u],
                                 MCHK_E2M1_X2_I8[(wv.y >> 24u) & 15u], MCHK_E2M1_X2_I8[(wv.y >> 28u) & 15u]);
                *reinterpret_cast<threadgroup uint4*>(smB + ln * 32u + khalf_base) =
                    uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
                if (kh == 0u) {
                    sB[ln] = 0.5f * mchk_weight_scale(W_scales[tile_idx * 32ull + uint64_t(row)], p.flags);
                }
            } else {
                *reinterpret_cast<threadgroup uint4*>(smB + ln * 32u + khalf_base) = uint4(0u);
                if (kh == 0u) sB[ln] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < 32u; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                acc[i] = fma(float(cT[i]), sA[uint(idx[1])] * sB[uint(idx[0])], acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < 32u; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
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
                float qv = clamp(rint(vals[kk] * inv), -127.0f, 127.0f);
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
                    smB[ln * 32u + khalf_base + j] = p.lut[(hi1 << 2u) | lo2];
                }
                if (kh == 0u) {
                    sB[ln] = p.lut_scale *
                             mchk_weight_scale(W_scales[tile_idx * 32ull + uint64_t(row)], p.flags);
                }
            } else {
                *reinterpret_cast<threadgroup uint4*>(smB + ln * 32u + khalf_base) = uint4(0u);
                if (kh == 0u) sB[ln] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < 32u; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                acc[i] = fma(float(cT[i]), sA[uint(idx[1])] * sB[uint(idx[0])], acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < 32u; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < M && gn < N) {
                store_out(out, uint64_t(gm) * N + gn, acc[i], p.flags);
            }
        }
    }
}

// ============================================================================
// 5b. Pre-quantized Double-Buffered NAX 32x128x32 INT8xINT8 GEMMs (M > 8)
//   - A is pre-quantized ONCE via quantize_act_int8_blk32_f32
//   - 1 warp = 1 exact 32-row .mchk tile (1 thread = 1 full 32-weight row!)
//   - Double-buffered smA/smB -> ONLY 1 threadgroup_barrier per K-tile!
//   Grid: (ceil(N/128), ceil(M/32), 1), threads = 128
// ============================================================================

kernel void linear_int8_blk32_gemm_nax_preq(constant GemmParams& p [[buffer(0)]],
                                            device const int8_t* A_i8 [[buffer(1)]],
                                            device const float* A_sc [[buffer(2)]],
                                            device const int8_t* W_data [[buffer(3)]],
                                            device const half* W_scales [[buffer(4)]],
                                            device void* out [[buffer(5)]],
                                            uint2 tgid [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t smA[2][32 * 32];
    threadgroup int8_t smB[2][128 * 32];
    threadgroup float sA[2][32];
    threadgroup float sB[2][128];

    constexpr auto desc = matmul2d_descriptor(32, 128, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup int8_t, extents<int32_t, 32, 32>, tensor_inline>
        tA0(smA[0], extents<int32_t, 32, 32>());
    tensor<threadgroup int8_t, extents<int32_t, 32, 32>, tensor_inline>
        tA1(smA[1], extents<int32_t, 32, 32>());
    tensor<threadgroup int8_t, extents<int32_t, 32, 128>, tensor_inline>
        tB0(smB[0], extents<int32_t, 32, 128>());
    tensor<threadgroup int8_t, extents<int32_t, 32, 128>, tensor_inline>
        tB1(smB[1], extents<int32_t, 32, 128>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), int32_t>();

    uint M = p.M, N = p.N, K = p.K;
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 128u;
    uint Ktiles = (K + 31u) / 32u;

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) acc[i] = 0.0f;

    uint lm = tid >> 2u;
    uint kc = (tid & 3u) * 8u;
    uint gm_load = m0 + lm;
    uint gn_load = n0 + tid;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint n_tile = (n0 >> 5u) + warp;

    for (uint kt = 0u; kt < Ktiles; ++kt) {
        uint buf = kt & 1u;
        uint k0 = kt * 32u;
        if (gm_load < M && k0 + kc + 8u <= K) {
            *reinterpret_cast<threadgroup uint2*>(smA[buf] + lm * 32u + kc) =
                *reinterpret_cast<device const uint2*>(A_i8 + uint64_t(gm_load) * K + k0 + kc);
            if ((tid & 3u) == 0u) sA[buf][lm] = A_sc[uint64_t(gm_load) * Ktiles + kt];
        } else if (gm_load < M) {
            for (uint c = 0u; c < 8u; ++c) {
                smA[buf][lm * 32u + kc + c] = (k0 + kc + c < K) ? A_i8[uint64_t(gm_load) * K + k0 + kc + c] : int8_t(0);
            }
            if ((tid & 3u) == 0u) sA[buf][lm] = A_sc[uint64_t(gm_load) * Ktiles + kt];
        } else {
            *reinterpret_cast<threadgroup uint2*>(smA[buf] + lm * 32u + kc) = uint2(0u);
            if ((tid & 3u) == 0u) sA[buf][lm] = 0.0f;
        }

        if (gn_load < N) {
            uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
            device const uint4* src = reinterpret_cast<device const uint4*>(
                reinterpret_cast<device const uint8_t*>(W_data) + tile_idx * 1024ull + uint64_t(lane) * 32ull);
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(smB[buf] + tid * 32u);
            dst[0] = src[0];
            dst[1] = src[1];
            sB[buf][tid] = float(W_scales[tile_idx * 32ull + uint64_t(lane)]);
        } else {
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(smB[buf] + tid * 32u);
            dst[0] = uint4(0u);
            dst[1] = uint4(0u);
            sB[buf][tid] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (buf == 0u) op.run(tA0, tB0, cT);
        else           op.run(tA1, tB1, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                acc[i] = fma(float(cT[i]), sA[buf][uint(idx[1])] * sB[buf][uint(idx[0])], acc[i]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < M && gn < N) {
                store_out(out, uint64_t(gm) * N + gn, acc[i], p.flags);
            }
        }
    }
}

kernel void linear_mxfp4_gemm_nax_preq(constant GemmParams& p [[buffer(0)]],
                                       device const int8_t* A_i8 [[buffer(1)]],
                                       device const float* A_sc [[buffer(2)]],
                                       device const uint8_t* W_data [[buffer(3)]],
                                       device const uint8_t* W_scales [[buffer(4)]],
                                       device void* out [[buffer(5)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t smA[2][32 * 32];
    threadgroup int8_t smB[2][128 * 32];
    threadgroup float sA[2][32];
    threadgroup float sB[2][128];

    constexpr auto desc = matmul2d_descriptor(32, 128, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup int8_t, extents<int32_t, 32, 32>, tensor_inline>
        tA0(smA[0], extents<int32_t, 32, 32>());
    tensor<threadgroup int8_t, extents<int32_t, 32, 32>, tensor_inline>
        tA1(smA[1], extents<int32_t, 32, 32>());
    tensor<threadgroup int8_t, extents<int32_t, 32, 128>, tensor_inline>
        tB0(smB[0], extents<int32_t, 32, 128>());
    tensor<threadgroup int8_t, extents<int32_t, 32, 128>, tensor_inline>
        tB1(smB[1], extents<int32_t, 32, 128>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), int32_t>();

    uint M = p.M, N = p.N, K = p.K;
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 128u;
    uint Ktiles = (K + 31u) / 32u;

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) acc[i] = 0.0f;

    uint lm = tid >> 2u;
    uint kc = (tid & 3u) * 8u;
    uint gm_load = m0 + lm;
    uint gn_load = n0 + tid;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint n_tile = (n0 >> 5u) + warp;

    for (uint kt = 0u; kt < Ktiles; ++kt) {
        uint buf = kt & 1u;
        uint k0 = kt * 32u;
        if (gm_load < M && k0 + kc + 8u <= K) {
            *reinterpret_cast<threadgroup uint2*>(smA[buf] + lm * 32u + kc) =
                *reinterpret_cast<device const uint2*>(A_i8 + uint64_t(gm_load) * K + k0 + kc);
            if ((tid & 3u) == 0u) sA[buf][lm] = A_sc[uint64_t(gm_load) * Ktiles + kt];
        } else if (gm_load < M) {
            for (uint c = 0u; c < 8u; ++c) {
                smA[buf][lm * 32u + kc + c] = (k0 + kc + c < K) ? A_i8[uint64_t(gm_load) * K + k0 + kc + c] : int8_t(0);
            }
            if ((tid & 3u) == 0u) sA[buf][lm] = A_sc[uint64_t(gm_load) * Ktiles + kt];
        } else {
            *reinterpret_cast<threadgroup uint2*>(smA[buf] + lm * 32u + kc) = uint2(0u);
            if ((tid & 3u) == 0u) sA[buf][lm] = 0.0f;
        }

        threadgroup char4* dst4 = reinterpret_cast<threadgroup char4*>(smB[buf] + tid * 32u);
        if (gn_load < N) {
            uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
            uint4 wv = *reinterpret_cast<device const uint4*>(
                W_data + tile_idx * 512ull + uint64_t(lane) * 16ull);
            uint words[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 4u; ++wi) {
                uint wd = words[wi];
                dst4[wi * 2u + 0u] = char4(MCHK_E2M1_X2_I8[(wd >>  0u) & 15u],
                                           MCHK_E2M1_X2_I8[(wd >>  4u) & 15u],
                                           MCHK_E2M1_X2_I8[(wd >>  8u) & 15u],
                                           MCHK_E2M1_X2_I8[(wd >> 12u) & 15u]);
                dst4[wi * 2u + 1u] = char4(MCHK_E2M1_X2_I8[(wd >> 16u) & 15u],
                                           MCHK_E2M1_X2_I8[(wd >> 20u) & 15u],
                                           MCHK_E2M1_X2_I8[(wd >> 24u) & 15u],
                                           MCHK_E2M1_X2_I8[(wd >> 28u) & 15u]);
            }
            sB[buf][tid] = 0.5f * mchk_weight_scale(W_scales[tile_idx * 32ull + uint64_t(lane)], p.flags);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) dst4[j] = char4(0);
            sB[buf][tid] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (buf == 0u) op.run(tA0, tB0, cT);
        else           op.run(tA1, tB1, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                acc[i] = fma(float(cT[i]), sA[buf][uint(idx[1])] * sB[buf][uint(idx[0])], acc[i]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < M && gn < N) {
                store_out(out, uint64_t(gm) * N + gn, acc[i], p.flags);
            }
        }
    }
}

kernel void linear_mxfp3_gemm_nax_preq(constant GemmParams& p [[buffer(0)]],
                                       device const int8_t* A_i8 [[buffer(1)]],
                                       device const float* A_sc [[buffer(2)]],
                                       device const uint8_t* W_data [[buffer(3)]],
                                       device const uint8_t* W_scales [[buffer(4)]],
                                       device void* out [[buffer(5)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t smA[2][32 * 32];
    threadgroup int8_t smB[2][128 * 32];
    threadgroup float sA[2][32];
    threadgroup float sB[2][128];

    int8_t lut_local[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) lut_local[i] = p.lut[i];

    constexpr auto desc = matmul2d_descriptor(32, 128, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup int8_t, extents<int32_t, 32, 32>, tensor_inline>
        tA0(smA[0], extents<int32_t, 32, 32>());
    tensor<threadgroup int8_t, extents<int32_t, 32, 32>, tensor_inline>
        tA1(smA[1], extents<int32_t, 32, 32>());
    tensor<threadgroup int8_t, extents<int32_t, 32, 128>, tensor_inline>
        tB0(smB[0], extents<int32_t, 32, 128>());
    tensor<threadgroup int8_t, extents<int32_t, 32, 128>, tensor_inline>
        tB1(smB[1], extents<int32_t, 32, 128>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), int32_t>();

    uint M = p.M, N = p.N, K = p.K;
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 128u;
    uint Ktiles = (K + 31u) / 32u;

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) acc[i] = 0.0f;

    uint lm = tid >> 2u;
    uint kc = (tid & 3u) * 8u;
    uint gm_load = m0 + lm;
    uint gn_load = n0 + tid;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint n_tile = (n0 >> 5u) + warp;

    for (uint kt = 0u; kt < Ktiles; ++kt) {
        uint buf = kt & 1u;
        uint k0 = kt * 32u;
        if (gm_load < M && k0 + kc + 8u <= K) {
            *reinterpret_cast<threadgroup uint2*>(smA[buf] + lm * 32u + kc) =
                *reinterpret_cast<device const uint2*>(A_i8 + uint64_t(gm_load) * K + k0 + kc);
            if ((tid & 3u) == 0u) sA[buf][lm] = A_sc[uint64_t(gm_load) * Ktiles + kt];
        } else if (gm_load < M) {
            for (uint c = 0u; c < 8u; ++c) {
                smA[buf][lm * 32u + kc + c] = (k0 + kc + c < K) ? A_i8[uint64_t(gm_load) * K + k0 + kc + c] : int8_t(0);
            }
            if ((tid & 3u) == 0u) sA[buf][lm] = A_sc[uint64_t(gm_load) * Ktiles + kt];
        } else {
            *reinterpret_cast<threadgroup uint2*>(smA[buf] + lm * 32u + kc) = uint2(0u);
            if ((tid & 3u) == 0u) sA[buf][lm] = 0.0f;
        }

        threadgroup char4* dst4 = reinterpret_cast<threadgroup char4*>(smB[buf] + tid * 32u);
        if (gn_load < N) {
            uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
            device const uint8_t* tile = W_data + tile_idx * 384ull;
            uint2 lo = *reinterpret_cast<device const uint2*>(tile + uint64_t(lane) * 8ull);
            uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 4u; ++q) {
                uint kk = q * 4u;
                dst4[q] = char4(
                    lut_local[(((hi >> (kk + 0u)) & 1u) << 2u) | ((lo.x >> ((kk + 0u) * 2u)) & 3u)],
                    lut_local[(((hi >> (kk + 1u)) & 1u) << 2u) | ((lo.x >> ((kk + 1u) * 2u)) & 3u)],
                    lut_local[(((hi >> (kk + 2u)) & 1u) << 2u) | ((lo.x >> ((kk + 2u) * 2u)) & 3u)],
                    lut_local[(((hi >> (kk + 3u)) & 1u) << 2u) | ((lo.x >> ((kk + 3u) * 2u)) & 3u)]
                );
            }
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 4u; ++q) {
                uint kk = q * 4u;
                uint hk = 16u + kk;
                dst4[4u + q] = char4(
                    lut_local[(((hi >> (hk + 0u)) & 1u) << 2u) | ((lo.y >> ((kk + 0u) * 2u)) & 3u)],
                    lut_local[(((hi >> (hk + 1u)) & 1u) << 2u) | ((lo.y >> ((kk + 1u) * 2u)) & 3u)],
                    lut_local[(((hi >> (hk + 2u)) & 1u) << 2u) | ((lo.y >> ((kk + 2u) * 2u)) & 3u)],
                    lut_local[(((hi >> (hk + 3u)) & 1u) << 2u) | ((lo.y >> ((kk + 3u) * 2u)) & 3u)]
                );
            }
            sB[buf][tid] = p.lut_scale * mchk_weight_scale(W_scales[tile_idx * 32ull + uint64_t(lane)], p.flags);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) dst4[j] = char4(0);
            sB[buf][tid] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (buf == 0u) op.run(tA0, tB0, cT);
        else           op.run(tA1, tB1, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                acc[i] = fma(float(cT[i]), sA[buf][uint(idx[1])] * sB[buf][uint(idx[0])], acc[i]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < M && gn < N) {
                store_out(out, uint64_t(gm) * N + gn, acc[i], p.flags);
            }
        }
    }
}

// ============================================================================
// 6. Exact FP32 LM Head from MCHK_INT8_BLK32 output.weight
//    - lm_head_int8_blk32_f32: fast low-smem (1 KB!) GEMV/small-M for M = 1..8
//      Grid: (ceil(N/128), 1, 1), threads = 128
// ============================================================================
kernel void lm_head_int8_blk32_f32(constant GemmParams& p [[buffer(0)]],
                                   device const void* A [[buffer(1)]],
                                   device const int8_t* W_data [[buffer(2)]],
                                   device const half* W_scales [[buffer(3)]],
                                   device float* logits [[buffer(4)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float smA[8 * 32]; // Only 1 KB threadgroup memory -> max occupancy!

    uint M = p.M, N = p.N, K = p.K;
    uint Ktiles = (K + 31u) / 32u;
    bool a_f32 = (p.flags & MCHK_GEMM_FLAG_A_FP32) != 0u;
    device const half* Ah = reinterpret_cast<device const half*>(A);
    device const float* Af = reinterpret_cast<device const float*>(A);

    uint m_start = tgid.y * 8u;
    uint m_cnt = (m_start < M) ? min(8u, M - m_start) : 0u;
    if (m_cnt == 0u) return;

    uint warp = tid >> 5u;       // 0..3
    uint lane = tid & 31u;       // row within n_tile
    uint n_tile = tgid.x * 4u + warp;
    uint n = n_tile * 32u + lane;
    bool valid = (n < N);

    if (m_cnt == 1u) {
        float acc = 0.0f;
        for (uint kt = 0u; kt < Ktiles; ++kt) {
            if (tid < 32u) {
                uint gk = kt * 32u + tid;
                float v = 0.0f;
                if (gk < K) {
                    uint64_t off = uint64_t(m_start) * K + gk;
                    v = a_f32 ? Af[off] : float(Ah[off]);
                }
                smA[tid] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                device const uint4* wp = reinterpret_cast<device const uint4*>(
                    reinterpret_cast<device const uint8_t*>(W_data) + tile_idx * 1024ull + uint64_t(lane) * 32ull);
                uint4 v0 = wp[0];
                uint4 v1 = wp[1];
                uint ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                float d = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    char4 q = as_type<char4>(ws[j]);
                    uint kk = j * 4u;
                    d = fma(float(q.x), smA[kk + 0u], d);
                    d = fma(float(q.y), smA[kk + 1u], d);
                    d = fma(float(q.z), smA[kk + 2u], d);
                    d = fma(float(q.w), smA[kk + 3u], d);
                }
                float sc = float(W_scales[tile_idx * 32ull + uint64_t(lane)]);
                acc = fma(d, sc, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (valid) logits[uint64_t(m_start) * N + n] = acc;
        return;
    }

    float acc[8];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;

    for (uint kt = 0u; kt < Ktiles; ++kt) {
        for (uint idx = tid; idx < m_cnt * 32u; idx += 128u) {
            uint m = idx >> 5u;
            uint kk = idx & 31u;
            uint gk = kt * 32u + kk;
            float v = 0.0f;
            if (gk < K) {
                uint64_t off = uint64_t(m_start + m) * K + gk;
                v = a_f32 ? Af[off] : float(Ah[off]);
            }
            smA[idx] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
            device const uint4* wp = reinterpret_cast<device const uint4*>(
                reinterpret_cast<device const uint8_t*>(W_data) + tile_idx * 1024ull + uint64_t(lane) * 32ull);
            uint4 v0 = wp[0];
            uint4 v1 = wp[1];
            uint ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            float sc = float(W_scales[tile_idx * 32ull + uint64_t(lane)]);
            for (uint m = 0u; m < m_cnt; ++m) {
                float d = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    char4 q = as_type<char4>(ws[j]);
                    uint kk = m * 32u + j * 4u;
                    d = fma(float(q.x), smA[kk + 0u], d);
                    d = fma(float(q.y), smA[kk + 1u], d);
                    d = fma(float(q.z), smA[kk + 2u], d);
                    d = fma(float(q.w), smA[kk + 3u], d);
                }
                acc[m] = fma(d, sc, acc[m]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid) {
        for (uint m = 0u; m < m_cnt; ++m) {
            logits[uint64_t(m_start + m) * N + n] = acc[m];
        }
    }
}
