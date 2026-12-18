// ============================================================================
// Machonk moe.metal -- High-speed Latent Shortcut MoE router + heterogeneous
// MXFP4/MXFP3 routed-expert kernels.
// ============================================================================

#include "machonk_common.h"

// ---------------------------------------------------------------------------
// Parallel 256-thread SIMD Router: sigmoid(logits) + score-space bias -> top-K
// Grid: (T, 1, 1), threads = 256; supports num_experts <= 512, top_k <= 64.
// ---------------------------------------------------------------------------
kernel void moe_router_topk(constant MoeRouterParams& p [[buffer(0)]],
                            device const float* logits [[buffer(1)]],
                            device const float* biases [[buffer(2)]],
                            device int32_t* topk_ids [[buffer(3)]],
                            device float* topk_weights [[buffer(4)]],
                            uint t [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    if (t >= p.T) return;
    uint E = p.num_experts;
    uint K = p.top_k;
    uint lane = tid & 31u;
    uint warp = tid >> 5u;

    threadgroup float sm_wmax[8];
    threadgroup int32_t sm_wid[8];
    threadgroup float sm_scores[512];
    threadgroup int32_t sm_best_id;
    threadgroup int32_t sm_ids[64];

    // Each of 256 threads owns up to 2 expert entries (tid, tid + 256)
    uint e0 = tid;
    uint e1 = tid + 256u;
    float k0 = -INFINITY, k1 = -INFINITY;
    if (e0 < E) {
        float s = mchk_sigmoid(logits[uint64_t(t) * uint64_t(E) + e0]);
        float kv = s + biases[e0];
        if (isnan(kv)) kv = INFINITY;
        sm_scores[e0] = s;
        k0 = kv;
    }
    if (e1 < E) {
        float s = mchk_sigmoid(logits[uint64_t(t) * uint64_t(E) + e1]);
        float kv = s + biases[e1];
        if (isnan(kv)) kv = INFINITY;
        sm_scores[e1] = s;
        k1 = kv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < K; ++k) {
        // Local best between thread's 2 experts (tie-break: smaller index wins)
        float lv = k0;
        int32_t li = int32_t(e0);
        if (k1 > lv) { lv = k1; li = int32_t(e1); }

        // Warp-level max reduction with deterministic smaller-index tie-break
        #pragma clang loop unroll(full)
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(lv, off);
            int32_t oi = simd_shuffle_xor(li, off);
            if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
        }
        if (lane == 0u) {
            sm_wmax[warp] = lv;
            sm_wid[warp] = li;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float bv = sm_wmax[0];
            int32_t bi = sm_wid[0];
            #pragma clang loop unroll(full)
            for (uint w = 1u; w < 8u; ++w) {
                float wv = sm_wmax[w];
                int32_t wi = sm_wid[w];
                if (wv > bv || (wv == bv && wi < bi)) { bv = wv; bi = wi; }
            }
            sm_best_id = bi;
            sm_ids[k] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int32_t win = sm_best_id;
        if (int32_t(e0) == win) k0 = -INFINITY;
        if (int32_t(e1) == win) k1 = -INFINITY;
    }

    if (tid == 0u) {
        float sum_w = 0.0f;
        for (uint k = 0u; k < K; ++k) sum_w += sm_scores[sm_ids[k]];
        float inv_sum = (sum_w > 0.0f) ? (p.routed_scale / sum_w) : 0.0f;
        for (uint k = 0u; k < K; ++k) {
            int32_t id = sm_ids[k];
            topk_ids[uint64_t(t) * uint64_t(K) + k] = id;
            topk_weights[uint64_t(t) * uint64_t(K) + k] = sm_scores[id] * inv_sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Register-lean W1 + clamped_relu2 for one active (token, top_k_slot)
// Grid: (ceil(inter_dim/128), T*top_k, 1), threads = 128
// ---------------------------------------------------------------------------
kernel void moe_experts_w1_act(constant MoeExpertParams& p [[buffer(0)]],
                               device const half* latent [[buffer(1)]],
                               device const int32_t* topk_ids [[buffer(2)]],
                               device const MchkExpertEntry* table [[buffer(3)]],
                               device const uint8_t* w1_blob [[buffer(4)]],
                               device half* inter [[buffer(5)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint kMaxSmemLatent = 1024u;
    threadgroup half sm_lat[kMaxSmemLatent];
    threadgroup float2 sm_lut2[64];
    threadgroup float2 sm_e2m1_f2[256];

    uint K = p.latent_dim;
    uint N = p.inter_dim;
    uint top_k = p.top_k;
    uint tok_slot = tgid.y;
    uint t = tok_slot / top_k;
    uint slot = tok_slot % top_k;
    if (t >= p.T) return;

    int32_t eid = topk_ids[uint64_t(t) * top_k + slot];
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint n_tile = tgid.x * 4u + warp;
    uint n = n_tile * 32u + lane;
    if (eid < 0) {
        if (eid == -1 && n < N) inter[uint64_t(tok_slot) * N + n] = half(0.0f);
        return;
    }

    MchkExpertEntry entry = table[uint32_t(eid)];
    uint dtype = entry.w1_dtype;
    if (dtype == MCHK_MXFP4) {
        uint b0 = tid;
        uint b1 = tid + 128u;
        sm_e2m1_f2[b0] = float2(float(MCHK_E2M1_X2_I8[b0 & 15u]), float(MCHK_E2M1_X2_I8[b0 >> 4u]));
        sm_e2m1_f2[b1] = float2(float(MCHK_E2M1_X2_I8[b1 & 15u]), float(MCHK_E2M1_X2_I8[b1 >> 4u]));
    } else if (tid < 64u) {
        uint c0 = ((tid >> 4u) & 1u) << 2u | (tid & 3u);
        uint c1 = ((tid >> 5u) & 1u) << 2u | ((tid >> 2u) & 3u);
        sm_lut2[tid] = float2(float(p.w1_lut[c0]), float(p.w1_lut[c1]));
    }
    bool use_smem = (K <= kMaxSmemLatent);
    if (use_smem) {
        uint K4 = K >> 2u;
        device const half4* lp = reinterpret_cast<device const half4*>(latent + uint64_t(t) * K);
        for (uint i = tid; i < K4; i += 128u) {
            *reinterpret_cast<threadgroup half4*>(sm_lat + i * 4u) = lp[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n >= N) return;

    uint64_t data_off = entry.w1_data_offset;
    uint64_t scale_off = entry.w1_scale_offset;
    uint Ktiles = (K + 31u) / 32u;
    uint scale_flags = p.pad0;
    float acc = 0.0f;

    if (dtype == MCHK_MXFP4) {
        for (uint kt = 0u; kt < Ktiles; ++kt) {
            uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
            uint4 wv = *reinterpret_cast<device const uint4*>(
                w1_blob + data_off + tile_idx * 512ull + uint64_t(lane) * 16ull);
            uint words[4] = {wv.x, wv.y, wv.z, wv.w};
            uint k0 = kt * 32u;
            float d = 0.0f;
            if (use_smem && k0 + 32u <= K) {
                threadgroup const half4* ap = reinterpret_cast<threadgroup const half4*>(sm_lat + k0);
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 4u; ++wi) {
                    uint wd = words[wi];
                    half4 a0 = ap[2u * wi + 0u];
                    half4 a1 = ap[2u * wi + 1u];
                    float2 w01 = sm_e2m1_f2[(wd >>  0u) & 0xFFu];
                    float2 w23 = sm_e2m1_f2[(wd >>  8u) & 0xFFu];
                    float2 w45 = sm_e2m1_f2[(wd >> 16u) & 0xFFu];
                    float2 w67 = sm_e2m1_f2[(wd >> 24u) & 0xFFu];
                    d += dot(float4(w01, w23), float4(a0));
                    d += dot(float4(w45, w67), float4(a1));
                }
            } else {
                for (uint b = 0u; b < 16u; ++b) {
                    uint byte = (words[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                    uint g0 = k0 + 2u * b;
                    if (g0 < K) d = fma(float(MCHK_E2M1_X2_I8[byte & 15u]), float(latent[uint64_t(t)*K + g0]), d);
                    if (g0 + 1u < K) d = fma(float(MCHK_E2M1_X2_I8[byte >> 4u]), float(latent[uint64_t(t)*K + g0 + 1u]), d);
                }
            }
            float sc = 0.5f * mchk_ue8m0_to_float(w1_blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
            acc = fma(d, sc, acc);
        }
    } else {
        for (uint kt = 0u; kt < Ktiles; ++kt) {
            uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
            device const uint8_t* tile = w1_blob + data_off + tile_idx * 384ull;
            uint2 lo = *reinterpret_cast<device const uint2*>(tile + uint64_t(lane) * 8ull);
            uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
            uint k0 = kt * 32u;
            float d = 0.0f;
            if (use_smem && k0 + 32u <= K) {
                threadgroup const half4* ap = reinterpret_cast<threadgroup const half4*>(sm_lat + k0);
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 4u; ++q) {
                    half4 a = ap[q];
                    uint kk = q * 4u;
                    float2 w01 = sm_lut2[(((hi >> kk) & 3u) << 4u) | ((lo.x >> (kk * 2u)) & 0xFu)];
                    float2 w23 = sm_lut2[(((hi >> (kk + 2u)) & 3u) << 4u) | ((lo.x >> ((kk + 2u) * 2u)) & 0xFu)];
                    d += dot(float4(w01, w23), float4(a));
                }
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 4u; ++q) {
                    half4 a = ap[4u + q];
                    uint kk = q * 4u;
                    uint hk = 16u + kk;
                    float2 w01 = sm_lut2[(((hi >> hk) & 3u) << 4u) | ((lo.y >> (kk * 2u)) & 0xFu)];
                    float2 w23 = sm_lut2[(((hi >> (hk + 2u)) & 3u) << 4u) | ((lo.y >> ((kk + 2u) * 2u)) & 0xFu)];
                    d += dot(float4(w01, w23), float4(a));
                }
            } else {
                for (uint kk = 0u; kk < 32u && k0 + kk < K; ++kk) {
                    uint lo2 = (kk < 16u) ? ((lo.x >> (kk * 2u)) & 3u) : ((lo.y >> ((kk - 16u) * 2u)) & 3u);
                    uint code = (((hi >> kk) & 1u) << 2u) | lo2;
                    d = fma(float(p.w1_lut[code]), float(latent[uint64_t(t)*K + k0 + kk]), d);
                }
            }
            float sc = p.w1_lut_scale *
                       mchk_weight_scale(w1_blob[scale_off + tile_idx * 32ull + uint64_t(lane)], scale_flags);
            acc = fma(d, sc, acc);
        }
    }

    inter[uint64_t(tok_slot) * N + n] = half(mchk_clamped_relu2(acc, p.clamp_scale));
}

// ---------------------------------------------------------------------------
// Parallel Split-Slot W2: computes each (token, slot) in parallel across ALL GPU cores!
// Grid: (ceil(latent_dim/32), T*top_k, 1), threads = 256 (8 warps split K=4096 -> 16 tiles/warp)
// Writes weighted output into slot_out [T, top_k, latent_dim] fp32!
// ---------------------------------------------------------------------------
kernel void moe_experts_w2_slot(constant MoeExpertParams& p [[buffer(0)]],
                                device const half* inter [[buffer(1)]],
                                device const int32_t* topk_ids [[buffer(2)]],
                                device const float* topk_weights [[buffer(3)]],
                                device const MchkExpertEntry* table [[buffer(4)]],
                                device const uint8_t* w2_blob [[buffer(5)]],
                                device float* slot_out [[buffer(6)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm_part[8 * 32];
    threadgroup float2 sm_lut2[64];
    threadgroup float2 sm_e2m1_f2[256];

    uint K = p.inter_dim;
    uint N = p.latent_dim;
    uint top_k = p.top_k;
    uint n_tile = tgid.x;
    uint tok_slot = tgid.y;
    uint t = tok_slot / top_k;
    uint s = tok_slot % top_k;
    if (t >= p.T) return;

    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint n = n_tile * 32u + lane;
    bool valid_n = (n < N);
    uint Ktiles = (K + 31u) / 32u;
    uint scale_flags = p.pad0;

    int32_t eid = topk_ids[uint64_t(t) * top_k + s];
    float w_slot = topk_weights[uint64_t(t) * top_k + s];
    if (eid < 0) {
        if (eid == -1 && warp == 0u && valid_n) slot_out[uint64_t(tok_slot) * N + n] = 0.0f;
        return;
    }

    MchkExpertEntry entry = table[uint32_t(eid)];
    uint dtype = entry.w2_dtype;
    if (dtype == MCHK_MXFP4) {
        sm_e2m1_f2[tid] = float2(float(MCHK_E2M1_X2_I8[tid & 15u]), float(MCHK_E2M1_X2_I8[tid >> 4u]));
    } else if (tid < 64u) {
        uint c0 = ((tid >> 4u) & 1u) << 2u | (tid & 3u);
        uint c1 = ((tid >> 5u) & 1u) << 2u | ((tid >> 2u) & 3u);
        sm_lut2[tid] = float2(float(p.w2_lut[c0]), float(p.w2_lut[c1]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t ibase = uint64_t(tok_slot) * K;
    float slot_acc = 0.0f;
    if (valid_n) {
        uint64_t data_off = entry.w2_data_offset;
        uint64_t scale_off = entry.w2_scale_offset;

        if (dtype == MCHK_MXFP4) {
            for (uint kt = warp; kt < Ktiles; kt += 8u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                uint4 wv = *reinterpret_cast<device const uint4*>(
                    w2_blob + data_off + tile_idx * 512ull + uint64_t(lane) * 16ull);
                uint words[4] = {wv.x, wv.y, wv.z, wv.w};
                uint k0 = kt * 32u;
                float d = 0.0f;
                if (k0 + 32u <= K) {
                    device const half4* ap = reinterpret_cast<device const half4*>(inter + ibase + k0);
                    #pragma clang loop unroll(full)
                    for (uint wi = 0u; wi < 4u; ++wi) {
                        uint wd = words[wi];
                        half4 a0 = ap[2u * wi + 0u];
                        half4 a1 = ap[2u * wi + 1u];
                        float2 w01 = sm_e2m1_f2[(wd >>  0u) & 0xFFu];
                        float2 w23 = sm_e2m1_f2[(wd >>  8u) & 0xFFu];
                        float2 w45 = sm_e2m1_f2[(wd >> 16u) & 0xFFu];
                        float2 w67 = sm_e2m1_f2[(wd >> 24u) & 0xFFu];
                        d += dot(float4(w01, w23), float4(a0));
                        d += dot(float4(w45, w67), float4(a1));
                    }
                } else {
                    for (uint b = 0u; b < 16u; ++b) {
                        uint byte = (words[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                        uint g0 = k0 + 2u * b;
                        if (g0 < K) d = fma(float(MCHK_E2M1_X2_I8[byte & 15u]), float(inter[ibase + g0]), d);
                        if (g0 + 1u < K) d = fma(float(MCHK_E2M1_X2_I8[byte >> 4u]), float(inter[ibase + g0 + 1u]), d);
                    }
                }
                float sc = 0.5f * mchk_ue8m0_to_float(w2_blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
                slot_acc = fma(d, sc, slot_acc);
            }
        } else {
            for (uint kt = warp; kt < Ktiles; kt += 8u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                device const uint8_t* tile = w2_blob + data_off + tile_idx * 384ull;
                uint2 lo = *reinterpret_cast<device const uint2*>(tile + uint64_t(lane) * 8ull);
                uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
                uint k0 = kt * 32u;
                float d = 0.0f;
                if (k0 + 32u <= K) {
                    device const half4* ap = reinterpret_cast<device const half4*>(inter + ibase + k0);
                    #pragma clang loop unroll(full)
                    for (uint q = 0u; q < 4u; ++q) {
                        half4 a = ap[q];
                        uint kk = q * 4u;
                        float2 w01 = sm_lut2[(((hi >> kk) & 3u) << 4u) | ((lo.x >> (kk * 2u)) & 0xFu)];
                        float2 w23 = sm_lut2[(((hi >> (kk + 2u)) & 3u) << 4u) | ((lo.x >> ((kk + 2u) * 2u)) & 0xFu)];
                        d += dot(float4(w01, w23), float4(a));
                    }
                    #pragma clang loop unroll(full)
                    for (uint q = 0u; q < 4u; ++q) {
                        half4 a = ap[4u + q];
                        uint kk = q * 4u;
                        uint hk = 16u + kk;
                        float2 w01 = sm_lut2[(((hi >> hk) & 3u) << 4u) | ((lo.y >> (kk * 2u)) & 0xFu)];
                        float2 w23 = sm_lut2[(((hi >> (hk + 2u)) & 3u) << 4u) | ((lo.y >> ((kk + 2u) * 2u)) & 0xFu)];
                        d += dot(float4(w01, w23), float4(a));
                    }
                } else {
                    for (uint kk = 0u; kk < 32u && k0 + kk < K; ++kk) {
                        uint lo2 = (kk < 16u) ? ((lo.x >> (kk * 2u)) & 3u) : ((lo.y >> ((kk - 16u) * 2u)) & 3u);
                        uint code = (((hi >> kk) & 1u) << 2u) | lo2;
                        d = fma(float(p.w2_lut[code]), float(inter[ibase + k0 + kk]), d);
                    }
                }
                float sc = p.w2_lut_scale *
                           mchk_weight_scale(w2_blob[scale_off + tile_idx * 32ull + uint64_t(lane)], scale_flags);
                slot_acc = fma(d, sc, slot_acc);
            }
        }
    }

    sm_part[warp * 32u + lane] = slot_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u && valid_n) {
        float total = sm_part[0*32+lane] + sm_part[1*32+lane] + sm_part[2*32+lane] + sm_part[3*32+lane]
                    + sm_part[4*32+lane] + sm_part[5*32+lane] + sm_part[6*32+lane] + sm_part[7*32+lane];
        slot_out[uint64_t(tok_slot) * N + n] = total * w_slot;
    }
}

// Fast reduction over top_k slots -> routed_latent [T, latent_dim] fp16
// Grid: (ceil(T * latent_dim / 256), 1, 1), threads = 256
kernel void moe_experts_w2_sum(constant MoeExpertParams& p [[buffer(0)]],
                               device const float* slot_out [[buffer(1)]],
                               device half* routed_latent [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
    uint N = p.latent_dim;
    uint total_elems = p.T * N;
    if (gid >= total_elems) return;
    uint t = gid / N;
    uint n = gid % N;
    float acc = 0.0f;
    uint64_t base = uint64_t(t) * uint64_t(p.top_k) * uint64_t(N) + n;
    for (uint s = 0u; s < p.top_k; ++s) {
        acc += slot_out[base + uint64_t(s) * N];
    }
    routed_latent[gid] = half(acc);
}

// Kept for backwards compatibility (uses half smem + register-lean inner loop)
kernel void moe_experts_w2_reduce(constant MoeExpertParams& p [[buffer(0)]],
                                  device const half* inter [[buffer(1)]],
                                  device const int32_t* topk_ids [[buffer(2)]],
                                  device const float* topk_weights [[buffer(3)]],
                                  device const MchkExpertEntry* table [[buffer(4)]],
                                  device const uint8_t* w2_blob [[buffer(5)]],
                                  device half* routed_latent [[buffer(6)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint kMaxInter = 4096u;
    threadgroup half sm_inter[kMaxInter];
    threadgroup float sm_part[8 * 32];

    uint K = p.inter_dim;
    uint N = p.latent_dim;
    uint top_k = p.top_k;
    uint n_tile = tgid.x;
    uint t = tgid.y;
    if (t >= p.T) return;

    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint n = n_tile * 32u + lane;
    bool valid_n = (n < N);
    uint Ktiles = (K + 31u) / 32u;
    uint scale_flags = p.pad0;
    float acc = 0.0f;

    float lut_f[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) lut_f[i] = float(p.w2_lut[i]);

    for (uint s = 0u; s < top_k; ++s) {
        bool use_smem = (K <= kMaxInter);
        uint64_t ibase = (uint64_t(t) * top_k + s) * K;
        if (use_smem) {
            uint K4 = K >> 2u;
            device const half4* ip = reinterpret_cast<device const half4*>(inter + ibase);
            for (uint i = tid; i < K4; i += 256u) {
                *reinterpret_cast<threadgroup half4*>(sm_inter + i * 4u) = ip[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int32_t eid = topk_ids[uint64_t(t) * top_k + s];
        float w_slot = topk_weights[uint64_t(t) * top_k + s];
        if (valid_n && eid >= 0) {
            MchkExpertEntry entry = table[uint32_t(eid)];
            uint dtype = entry.w2_dtype;
            uint64_t data_off = entry.w2_data_offset;
            uint64_t scale_off = entry.w2_scale_offset;
            float slot_acc = 0.0f;

            for (uint kt = warp; kt < Ktiles; kt += 8u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                uint k0 = kt * 32u;
                float d = 0.0f;
                float sc;
                if (dtype == MCHK_MXFP4) {
                    uint4 wv = *reinterpret_cast<device const uint4*>(
                        w2_blob + data_off + tile_idx * 512ull + uint64_t(lane) * 16ull);
                    uint words[4] = {wv.x, wv.y, wv.z, wv.w};
                    if (use_smem && k0 + 32u <= K) {
                        threadgroup const half4* ap = reinterpret_cast<threadgroup const half4*>(sm_inter + k0);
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
                            if (g0 < K) d = fma(float(MCHK_E2M1_X2_I8[byte & 15u]), float(inter[ibase + g0]), d);
                            if (g0 + 1u < K) d = fma(float(MCHK_E2M1_X2_I8[byte >> 4u]), float(inter[ibase + g0 + 1u]), d);
                        }
                    }
                    sc = 0.5f * mchk_ue8m0_to_float(w2_blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
                } else {
                    device const uint8_t* tile = w2_blob + data_off + tile_idx * 384ull;
                    uint2 lo = *reinterpret_cast<device const uint2*>(tile + uint64_t(lane) * 8ull);
                    uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
                    if (use_smem && k0 + 32u <= K) {
                        threadgroup const half4* ap = reinterpret_cast<threadgroup const half4*>(sm_inter + k0);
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
                            d = fma(lut_f[code], float(inter[ibase + k0 + kk]), d);
                        }
                    }
                    sc = p.w2_lut_scale *
                         mchk_weight_scale(w2_blob[scale_off + tile_idx * 32ull + uint64_t(lane)], scale_flags);
                }
                slot_acc = fma(d, sc, slot_acc);
            }
            acc = fma(w_slot, slot_acc, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    sm_part[warp * 32u + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u && valid_n) {
        float total = sm_part[0*32+lane] + sm_part[1*32+lane] + sm_part[2*32+lane] + sm_part[3*32+lane]
                    + sm_part[4*32+lane] + sm_part[5*32+lane] + sm_part[6*32+lane] + sm_part[7*32+lane];
        routed_latent[uint64_t(t) * N + n] = half(total);
    }
}

// ============================================================================
// Token-Grouped MoE Kernels (T >= 2: Prefill & MTP Verify)
// Emits compact work-tiles + indirect dispatch arguments:
//   - T <= 8 (MTP verify): pure register-lean SIMT kernels over ONLY active experts
//   - T > 8  (Prefill):    pure double-buffered Metal 4 NAX 32x128x32 INT8xINT8
//                          (1 warp = 1 exact 32-row .mchk tile, 1 barrier/K-tile!)
// ============================================================================

// Single-TG counting sort + prefix sum + compact work-tile emitter (E <= 512).
// Uses MoeExpertParams: T, latent_dim, inter_dim, top_k, pad0 = num_experts.
// Grid: (1, 1, 1), threads = 256.
kernel void moe_group_sort(constant MoeExpertParams& p [[buffer(0)]],
                           device const int32_t* topk_ids [[buffer(1)]],
                           device const float* topk_weights [[buffer(2)]],
                           device uint4* tiles [[buffer(3)]],
                           device uint32_t* sorted_tok_idx [[buffer(4)]],
                           device uint32_t* sorted_slot_idx [[buffer(5)]],
                           device float* sorted_weights [[buffer(6)]],
                           device uint32_t* indirect_w1 [[buffer(7)]],
                           device uint32_t* indirect_w2 [[buffer(8)]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint kMaxE = 512u;
    threadgroup atomic_uint sm_cnt[kMaxE];
    threadgroup uint sm_off[kMaxE + 1u];
    threadgroup uint sm_wsum[8];

    uint E = p.pad0 & 0xFFFFu;
    uint use_f16_nax = (p.pad0 >> 16u) & 1u;
    uint K = p.top_k;
    uint total = p.T * K;
    uint lane = tid & 31u;
    uint warp = tid >> 5u;

    atomic_store_explicit(&sm_cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&sm_cnt[tid + 256u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        int32_t e = topk_ids[i];
        if (e >= 0 && uint(e) < E) {
            atomic_fetch_add_explicit(&sm_cnt[uint(e)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e0 = 2u * tid;
    uint e1 = e0 + 1u;
    uint c0 = (e0 < E) ? atomic_load_explicit(&sm_cnt[e0], memory_order_relaxed) : 0u;
    uint c1 = (e1 < E) ? atomic_load_explicit(&sm_cnt[e1], memory_order_relaxed) : 0u;
    uint pair = c0 + c1;
    uint p_excl = simd_prefix_exclusive_sum(pair);
    if (lane == 31u) sm_wsum[warp] = p_excl + pair;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        for (uint w = 0u; w < 8u; ++w) {
            uint v = sm_wsum[w];
            sm_wsum[w] = acc;
            acc += v;
        }
        sm_off[E] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = sm_wsum[warp] + p_excl;
    if (e0 < E) {
        sm_off[e0] = base;
        atomic_store_explicit(&sm_cnt[e0], base, memory_order_relaxed);
    }
    if (e1 < E) {
        sm_off[e1] = base + c0;
        atomic_store_explicit(&sm_cnt[e1], base + c0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Emit compact M-tiles (<= 8 for small-M SIMT, <= 32 for NAX prefill)
    uint tile_m = (p.T <= 8u) ? 8u : 32u;
    uint t0 = (e0 < E && c0 > 0u) ? ((c0 + tile_m - 1u) / tile_m) : 0u;
    uint t1 = (e1 < E && c1 > 0u) ? ((c1 + tile_m - 1u) / tile_m) : 0u;
    uint tpair = t0 + t1;
    uint tp_excl = simd_prefix_exclusive_sum(tpair);
    if (lane == 31u) sm_wsum[warp] = tp_excl + tpair;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        for (uint w = 0u; w < 8u; ++w) {
            uint v = sm_wsum[w];
            sm_wsum[w] = acc;
            acc += v;
        }
        uint gx_w1 = (p.T <= 8u || use_f16_nax != 0u) ? ((p.inter_dim + 63u) / 64u) : ((p.inter_dim + 127u) / 128u);
        uint gx_w2 = (p.T <= 8u) ? ((p.latent_dim + 31u) / 32u)
                                 : ((use_f16_nax != 0u) ? ((p.latent_dim + 63u) / 64u) : ((p.latent_dim + 127u) / 128u));
        indirect_w1[0] = gx_w1;
        indirect_w1[1] = acc;
        indirect_w1[2] = 1u;
        indirect_w2[0] = gx_w2;
        indirect_w2[1] = acc;
        indirect_w2[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tbase = sm_wsum[warp] + tp_excl;
    for (uint k = 0u; k < t0; ++k) {
        uint off = k * tile_m;
        uint mc = min(tile_m, c0 - off);
        tiles[tbase + k] = uint4(e0, base + off, mc, 0u);
    }
    for (uint k = 0u; k < t1; ++k) {
        uint off = k * tile_m;
        uint mc = min(tile_m, c1 - off);
        tiles[tbase + t0 + k] = uint4(e1, base + c0 + off, mc, 0u);
    }

    for (uint i = tid; i < total; i += 256u) {
        int32_t e = topk_ids[i];
        if (e >= 0 && uint(e) < E) {
            uint dst = atomic_fetch_add_explicit(&sm_cnt[uint(e)], 1u, memory_order_relaxed);
            sorted_tok_idx[dst] = i / K;
            sorted_slot_idx[dst] = i;
            sorted_weights[dst] = topk_weights[i];
        }
    }
}

// Helper: decode 128x32 MXFP4 or MXFP3 weight tile into smB[128*32] int8 + sB[128] float.
// 128 threads = 4 warps = 4 exact 32-row .mchk tiles! 1 thread = 1 full 32-weight row!
// Uses 128-byte 2-weight sm_lut2_i8[64] for 2x faster MXFP3 unpacking!
static inline void moe_decode_tile_128x32(device const uint8_t* blob,
                                          uint64_t data_off,
                                          uint64_t scale_off,
                                          uint dtype,
                                          uint scale_flags,
                                          uint n0, uint N, uint kt, uint Ktiles,
                                          uint tid,
                                          threadgroup const char2* sm_lut2_i8,
                                          threadgroup const char2* sm_e2m1_i8,
                                          float lut_scale,
                                          threadgroup int8_t* smB,
                                          threadgroup float* sB) {
    uint gn = n0 + tid;
    threadgroup char4* dst4 = reinterpret_cast<threadgroup char4*>(smB + tid * 32u);
    if (gn >= N) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) dst4[j] = char4(0);
        sB[tid] = 0.0f;
        return;
    }

    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint n_tile = (n0 >> 5u) + warp;
    uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);

    if (dtype == MCHK_MXFP4) {
        uint4 wv = *reinterpret_cast<device const uint4*>(
            blob + data_off + tile_idx * 512ull + uint64_t(lane) * 16ull);
        uint words[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 4u; ++wi) {
            uint wd = words[wi];
            dst4[wi * 2u + 0u] = char4(sm_e2m1_i8[(wd >>  0u) & 0xFFu],
                                       sm_e2m1_i8[(wd >>  8u) & 0xFFu]);
            dst4[wi * 2u + 1u] = char4(sm_e2m1_i8[(wd >> 16u) & 0xFFu],
                                       sm_e2m1_i8[(wd >> 24u) & 0xFFu]);
        }
        sB[tid] = 0.5f * mchk_ue8m0_to_float(blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
    } else {
        device const uint8_t* tile = blob + data_off + tile_idx * 384ull;
        uint2 lo = *reinterpret_cast<device const uint2*>(tile + uint64_t(lane) * 8ull);
        uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {
            uint kk = q * 4u;
            char2 w01 = sm_lut2_i8[(((hi >> kk) & 3u) << 4u) | ((lo.x >> (kk * 2u)) & 0xFu)];
            char2 w23 = sm_lut2_i8[(((hi >> (kk + 2u)) & 3u) << 4u) | ((lo.x >> ((kk + 2u) * 2u)) & 0xFu)];
            dst4[q] = char4(w01, w23);
        }
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {
            uint kk = q * 4u;
            uint hk = 16u + kk;
            char2 w01 = sm_lut2_i8[(((hi >> hk) & 3u) << 4u) | ((lo.y >> (kk * 2u)) & 0xFu)];
            char2 w23 = sm_lut2_i8[(((hi >> (hk + 2u)) & 3u) << 4u) | ((lo.y >> ((kk + 2u) * 2u)) & 0xFu)];
            dst4[4u + q] = char4(w01, w23);
        }
        sB[tid] = lut_scale * mchk_weight_scale(blob[scale_off + tile_idx * 32ull + uint64_t(lane)], scale_flags);
    }
}

// ---------------------------------------------------------------------------
// PURE SIMT Grouped W1 + clamped_relu2 (T <= 8 MTP Verify, indirect dispatch)
// 2 warps split K per 32-row n_tile -> 64 output rows/TG, ZERO K-loop barriers!
// Grid: (ceil(inter_dim/64), num_tiles, 1), threads = 128
// ---------------------------------------------------------------------------
kernel void moe_grouped_w1_simt(constant MoeExpertParams& p [[buffer(0)]],
                                device const half* latent_f16 [[buffer(1)]],
                                device const uint4* tiles [[buffer(2)]],
                                device const uint32_t* sorted_tok_idx [[buffer(3)]],
                                device const MchkExpertEntry* table [[buffer(4)]],
                                device const uint8_t* w1_blob [[buffer(5)]],
                                device half* inter_grouped [[buffer(6)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    uint4 tile_info = tiles[tgid.y];
    uint e = tile_info.x;
    uint start = tile_info.y;
    uint m_tot = tile_info.z;

    threadgroup uint sm_tok[8];
    threadgroup float sm_red[2 * 2 * 32];
    threadgroup float2 sm_lut2[64];
    threadgroup float2 sm_e2m1_f2[256];

    MchkExpertEntry entry = table[e];
    uint dtype = entry.w1_dtype;
    if (tid < m_tot) sm_tok[tid] = sorted_tok_idx[start + tid];
    if (dtype == MCHK_MXFP4) {
        uint b0 = tid;
        uint b1 = tid + 128u;
        sm_e2m1_f2[b0] = float2(float(MCHK_E2M1_X2_I8[b0 & 15u]), float(MCHK_E2M1_X2_I8[b0 >> 4u]));
        sm_e2m1_f2[b1] = float2(float(MCHK_E2M1_X2_I8[b1 & 15u]), float(MCHK_E2M1_X2_I8[b1 >> 4u]));
    } else if (tid < 64u) {
        uint c0 = ((tid >> 4u) & 1u) << 2u | (tid & 3u);
        uint c1 = ((tid >> 5u) & 1u) << 2u | ((tid >> 2u) & 3u);
        sm_lut2[tid] = float2(float(p.w1_lut[c0]), float(p.w1_lut[c1]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint K = p.latent_dim;
    uint N = p.inter_dim;
    uint Ktiles = (K + 31u) / 32u;
    uint scale_flags = p.pad0;

    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint half_tg = warp >> 1u;
    uint k_sub = warp & 1u;
    uint n_tile = tgid.x * 2u + half_tg;
    uint n = n_tile * 32u + lane;
    bool valid_n = (n < N);

    uint64_t data_off = entry.w1_data_offset;
    uint64_t scale_off = entry.w1_scale_offset;

    float acc[8];
    #pragma clang loop unroll(full)
    for (uint mi = 0u; mi < 8u; ++mi) acc[mi] = 0.0f;

    if (valid_n) {
        if (dtype == MCHK_MXFP4 && m_tot == 1u) {
            device const half* a_row0 = latent_f16 + uint64_t(sm_tok[0]) * K;
            float acc0 = 0.0f;
            for (uint kt = k_sub; kt < Ktiles; kt += 2u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                uint4 wv = *reinterpret_cast<device const uint4*>(
                    w1_blob + data_off + tile_idx * 512ull + uint64_t(lane) * 16ull);
                uint words[4] = {wv.x, wv.y, wv.z, wv.w};
                float sc = 0.5f * mchk_ue8m0_to_float(w1_blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
                device const half4* ap = reinterpret_cast<device const half4*>(a_row0 + kt * 32u);
                float d = 0.0f;
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 4u; ++wi) {
                    uint wd = words[wi];
                    half4 a0 = ap[2u * wi + 0u];
                    half4 a1 = ap[2u * wi + 1u];
                    float2 w01 = sm_e2m1_f2[(wd >>  0u) & 0xFFu];
                    float2 w23 = sm_e2m1_f2[(wd >>  8u) & 0xFFu];
                    float2 w45 = sm_e2m1_f2[(wd >> 16u) & 0xFFu];
                    float2 w67 = sm_e2m1_f2[(wd >> 24u) & 0xFFu];
                    d += dot(float4(w01, w23), float4(a0));
                    d += dot(float4(w45, w67), float4(a1));
                }
                acc0 = fma(d, sc, acc0);
            }
            acc[0] = acc0;
        } else if (dtype == MCHK_MXFP4 && m_tot == 2u) {
            device const half* a_row0 = latent_f16 + uint64_t(sm_tok[0]) * K;
            device const half* a_row1 = latent_f16 + uint64_t(sm_tok[1]) * K;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint kt = k_sub; kt < Ktiles; kt += 2u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                uint4 wv = *reinterpret_cast<device const uint4*>(
                    w1_blob + data_off + tile_idx * 512ull + uint64_t(lane) * 16ull);
                uint words[4] = {wv.x, wv.y, wv.z, wv.w};
                float sc = 0.5f * mchk_ue8m0_to_float(w1_blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
                uint k0 = kt * 32u;
                device const half4* ap0 = reinterpret_cast<device const half4*>(a_row0 + k0);
                device const half4* ap1 = reinterpret_cast<device const half4*>(a_row1 + k0);
                float d0 = 0.0f, d1 = 0.0f;
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 4u; ++wi) {
                    uint wd = words[wi];
                    float4 w0 = float4(sm_e2m1_f2[(wd >>  0u) & 0xFFu], sm_e2m1_f2[(wd >>  8u) & 0xFFu]);
                    float4 w1 = float4(sm_e2m1_f2[(wd >> 16u) & 0xFFu], sm_e2m1_f2[(wd >> 24u) & 0xFFu]);
                    d0 += dot(w0, float4(ap0[2u * wi + 0u])) + dot(w1, float4(ap0[2u * wi + 1u]));
                    d1 += dot(w0, float4(ap1[2u * wi + 0u])) + dot(w1, float4(ap1[2u * wi + 1u]));
                }
                acc0 = fma(d0, sc, acc0);
                acc1 = fma(d1, sc, acc1);
            }
            acc[0] = acc0;
            acc[1] = acc1;
        } else if (dtype == MCHK_MXFP4) {
            for (uint kt = k_sub; kt < Ktiles; kt += 2u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                uint4 wv = *reinterpret_cast<device const uint4*>(
                    w1_blob + data_off + tile_idx * 512ull + uint64_t(lane) * 16ull);
                uint words[4] = {wv.x, wv.y, wv.z, wv.w};
                float sc = 0.5f * mchk_ue8m0_to_float(w1_blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
                float4 wf[8];
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 4u; ++wi) {
                    uint wd = words[wi];
                    wf[2u * wi + 0u] = float4(sm_e2m1_f2[(wd >>  0u) & 0xFFu], sm_e2m1_f2[(wd >>  8u) & 0xFFu]);
                    wf[2u * wi + 1u] = float4(sm_e2m1_f2[(wd >> 16u) & 0xFFu], sm_e2m1_f2[(wd >> 24u) & 0xFFu]);
                }
                uint k0 = kt * 32u;
                for (uint mi = 0u; mi < m_tot; ++mi) {
                    device const half4* ap = reinterpret_cast<device const half4*>(latent_f16 + uint64_t(sm_tok[mi]) * K + k0);
                    float d = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 8u; ++j) {
                        d += dot(wf[j], float4(ap[j]));
                    }
                    acc[mi] = fma(d, sc, acc[mi]);
                }
            }
        } else if (m_tot == 1u) {
            device const half* a_row0 = latent_f16 + uint64_t(sm_tok[0]) * K;
            float acc0 = 0.0f;
            for (uint kt = k_sub; kt < Ktiles; kt += 2u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                device const uint8_t* tile = w1_blob + data_off + tile_idx * 384ull;
                uint2 lo = *reinterpret_cast<device const uint2*>(tile + uint64_t(lane) * 8ull);
                uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
                float sc = p.w1_lut_scale *
                           mchk_weight_scale(w1_blob[scale_off + tile_idx * 32ull + uint64_t(lane)], scale_flags);
                device const half4* ap = reinterpret_cast<device const half4*>(a_row0 + kt * 32u);
                float d = 0.0f;
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 4u; ++q) {
                    half4 a = ap[q];
                    uint kk = q * 4u;
                    float2 w01 = sm_lut2[(((hi >> kk) & 3u) << 4u) | ((lo.x >> (kk * 2u)) & 0xFu)];
                    float2 w23 = sm_lut2[(((hi >> (kk + 2u)) & 3u) << 4u) | ((lo.x >> ((kk + 2u) * 2u)) & 0xFu)];
                    d += dot(float4(w01, w23), float4(a));
                }
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 4u; ++q) {
                    half4 a = ap[4u + q];
                    uint kk = q * 4u;
                    uint hk = 16u + kk;
                    float2 w01 = sm_lut2[(((hi >> hk) & 3u) << 4u) | ((lo.y >> (kk * 2u)) & 0xFu)];
                    float2 w23 = sm_lut2[(((hi >> (hk + 2u)) & 3u) << 4u) | ((lo.y >> ((kk + 2u) * 2u)) & 0xFu)];
                    d += dot(float4(w01, w23), float4(a));
                }
                acc0 = fma(d, sc, acc0);
            }
            acc[0] = acc0;
        } else {
            for (uint kt = k_sub; kt < Ktiles; kt += 2u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                device const uint8_t* tile = w1_blob + data_off + tile_idx * 384ull;
                uint2 lo = *reinterpret_cast<device const uint2*>(tile + uint64_t(lane) * 8ull);
                uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
                float sc = p.w1_lut_scale *
                           mchk_weight_scale(w1_blob[scale_off + tile_idx * 32ull + uint64_t(lane)], scale_flags);
                uint k0 = kt * 32u;
                for (uint mi = 0u; mi < m_tot; ++mi) {
                    device const half4* ap = reinterpret_cast<device const half4*>(latent_f16 + uint64_t(sm_tok[mi]) * K + k0);
                    float d = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint q = 0u; q < 4u; ++q) {
                        half4 a = ap[q];
                        uint kk = q * 4u;
                        float2 w01 = sm_lut2[(((hi >> kk) & 3u) << 4u) | ((lo.x >> (kk * 2u)) & 0xFu)];
                        float2 w23 = sm_lut2[(((hi >> (kk + 2u)) & 3u) << 4u) | ((lo.x >> ((kk + 2u) * 2u)) & 0xFu)];
                        d += dot(float4(w01, w23), float4(a));
                    }
                    #pragma clang loop unroll(full)
                    for (uint q = 0u; q < 4u; ++q) {
                        half4 a = ap[4u + q];
                        uint kk = q * 4u;
                        uint hk = 16u + kk;
                        float2 w01 = sm_lut2[(((hi >> hk) & 3u) << 4u) | ((lo.y >> (kk * 2u)) & 0xFu)];
                        float2 w23 = sm_lut2[(((hi >> (hk + 2u)) & 3u) << 4u) | ((lo.y >> ((kk + 2u) * 2u)) & 0xFu)];
                        d += dot(float4(w01, w23), float4(a));
                    }
                    acc[mi] = fma(d, sc, acc[mi]);
                }
            }
        }
    }
    for (uint mi = 0u; mi < m_tot; ++mi) {
        sm_red[(half_tg * 2u + k_sub) * 32u + lane] = acc[mi];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_sub == 0u && valid_n) {
            float tot = sm_red[(half_tg * 2u + 0u) * 32u + lane]
                      + sm_red[(half_tg * 2u + 1u) * 32u + lane];
            inter_grouped[uint64_t(start + mi) * N + n] = half(mchk_clamped_relu2(tot, p.clamp_scale));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// PURE SIMT Grouped W2 + weighted scatter (T <= 8 MTP Verify, indirect dispatch)
// 8 warps (256 thr) split K=4096 per 32-row n_tile -> 24 TGs/expert, max BW!
// Grid: (ceil(latent_dim/32), num_tiles, 1), threads = 256
// ---------------------------------------------------------------------------
kernel void moe_grouped_w2_simt(constant MoeExpertParams& p [[buffer(0)]],
                                device const half* inter_grouped_f16 [[buffer(1)]],
                                device const uint4* tiles [[buffer(2)]],
                                device const uint32_t* sorted_slot_idx [[buffer(3)]],
                                device const float* sorted_weights [[buffer(4)]],
                                device const MchkExpertEntry* table [[buffer(5)]],
                                device const uint8_t* w2_blob [[buffer(6)]],
                                device float* slot_out [[buffer(7)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    uint4 tile_info = tiles[tgid.y];
    uint e = tile_info.x;
    uint start = tile_info.y;
    uint m_tot = tile_info.z;

    threadgroup uint sm_slot[8];
    threadgroup float sm_wt[8];
    threadgroup float sm_part[8 * 32];
    threadgroup float2 sm_lut2[64];
    threadgroup float2 sm_e2m1_f2[256];

    MchkExpertEntry entry = table[e];
    uint dtype = entry.w2_dtype;
    if (tid < m_tot) {
        sm_slot[tid] = sorted_slot_idx[start + tid];
        sm_wt[tid] = sorted_weights[start + tid];
    }
    if (dtype == MCHK_MXFP4) {
        sm_e2m1_f2[tid] = float2(float(MCHK_E2M1_X2_I8[tid & 15u]), float(MCHK_E2M1_X2_I8[tid >> 4u]));
    } else if (tid < 64u) {
        uint c0 = ((tid >> 4u) & 1u) << 2u | (tid & 3u);
        uint c1 = ((tid >> 5u) & 1u) << 2u | ((tid >> 2u) & 3u);
        sm_lut2[tid] = float2(float(p.w2_lut[c0]), float(p.w2_lut[c1]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint K = p.inter_dim;
    uint N = p.latent_dim;
    uint Ktiles = (K + 31u) / 32u;
    uint scale_flags = p.pad0;

    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint n_tile = tgid.x;
    uint n = n_tile * 32u + lane;
    bool valid_n = (n < N);

    uint64_t data_off = entry.w2_data_offset;
    uint64_t scale_off = entry.w2_scale_offset;

    float acc[8];
    #pragma clang loop unroll(full)
    for (uint mi = 0u; mi < 8u; ++mi) acc[mi] = 0.0f;

    if (valid_n) {
        if (dtype == MCHK_MXFP4 && m_tot == 1u) {
            device const half* a_row0 = inter_grouped_f16 + uint64_t(start) * K;
            float acc0 = 0.0f;
            for (uint kt = warp; kt < Ktiles; kt += 8u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                uint4 wv = *reinterpret_cast<device const uint4*>(
                    w2_blob + data_off + tile_idx * 512ull + uint64_t(lane) * 16ull);
                uint words[4] = {wv.x, wv.y, wv.z, wv.w};
                float sc = 0.5f * mchk_ue8m0_to_float(w2_blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
                device const half4* ap = reinterpret_cast<device const half4*>(a_row0 + kt * 32u);
                float d = 0.0f;
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 4u; ++wi) {
                    uint wd = words[wi];
                    half4 a0 = ap[2u * wi + 0u];
                    half4 a1 = ap[2u * wi + 1u];
                    float2 w01 = sm_e2m1_f2[(wd >>  0u) & 0xFFu];
                    float2 w23 = sm_e2m1_f2[(wd >>  8u) & 0xFFu];
                    float2 w45 = sm_e2m1_f2[(wd >> 16u) & 0xFFu];
                    float2 w67 = sm_e2m1_f2[(wd >> 24u) & 0xFFu];
                    d += dot(float4(w01, w23), float4(a0));
                    d += dot(float4(w45, w67), float4(a1));
                }
                acc0 = fma(d, sc, acc0);
            }
            acc[0] = acc0;
        } else if (dtype == MCHK_MXFP4 && m_tot == 2u) {
            device const half* a_row0 = inter_grouped_f16 + uint64_t(start + 0u) * K;
            device const half* a_row1 = inter_grouped_f16 + uint64_t(start + 1u) * K;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint kt = warp; kt < Ktiles; kt += 8u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                uint4 wv = *reinterpret_cast<device const uint4*>(
                    w2_blob + data_off + tile_idx * 512ull + uint64_t(lane) * 16ull);
                uint words[4] = {wv.x, wv.y, wv.z, wv.w};
                float sc = 0.5f * mchk_ue8m0_to_float(w2_blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
                uint k0 = kt * 32u;
                device const half4* ap0 = reinterpret_cast<device const half4*>(a_row0 + k0);
                device const half4* ap1 = reinterpret_cast<device const half4*>(a_row1 + k0);
                float d0 = 0.0f, d1 = 0.0f;
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 4u; ++wi) {
                    uint wd = words[wi];
                    float4 w0 = float4(sm_e2m1_f2[(wd >>  0u) & 0xFFu], sm_e2m1_f2[(wd >>  8u) & 0xFFu]);
                    float4 w1 = float4(sm_e2m1_f2[(wd >> 16u) & 0xFFu], sm_e2m1_f2[(wd >> 24u) & 0xFFu]);
                    d0 += dot(w0, float4(ap0[2u * wi + 0u])) + dot(w1, float4(ap0[2u * wi + 1u]));
                    d1 += dot(w0, float4(ap1[2u * wi + 0u])) + dot(w1, float4(ap1[2u * wi + 1u]));
                }
                acc0 = fma(d0, sc, acc0);
                acc1 = fma(d1, sc, acc1);
            }
            acc[0] = acc0;
            acc[1] = acc1;
        } else if (dtype == MCHK_MXFP4) {
            for (uint kt = warp; kt < Ktiles; kt += 8u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                uint4 wv = *reinterpret_cast<device const uint4*>(
                    w2_blob + data_off + tile_idx * 512ull + uint64_t(lane) * 16ull);
                uint words[4] = {wv.x, wv.y, wv.z, wv.w};
                float sc = 0.5f * mchk_ue8m0_to_float(w2_blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
                float4 wf[8];
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 4u; ++wi) {
                    uint wd = words[wi];
                    wf[2u * wi + 0u] = float4(sm_e2m1_f2[(wd >>  0u) & 0xFFu], sm_e2m1_f2[(wd >>  8u) & 0xFFu]);
                    wf[2u * wi + 1u] = float4(sm_e2m1_f2[(wd >> 16u) & 0xFFu], sm_e2m1_f2[(wd >> 24u) & 0xFFu]);
                }
                uint k0 = kt * 32u;
                for (uint mi = 0u; mi < m_tot; ++mi) {
                    device const half4* ap = reinterpret_cast<device const half4*>(
                        inter_grouped_f16 + uint64_t(start + mi) * K + k0);
                    float d = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 8u; ++j) {
                        d += dot(wf[j], float4(ap[j]));
                    }
                    acc[mi] = fma(d, sc, acc[mi]);
                }
            }
        } else if (m_tot == 1u) {
            device const half* a_row0 = inter_grouped_f16 + uint64_t(start) * K;
            float acc0 = 0.0f;
            for (uint kt = warp; kt < Ktiles; kt += 8u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                device const uint8_t* tile = w2_blob + data_off + tile_idx * 384ull;
                uint2 lo = *reinterpret_cast<device const uint2*>(tile + uint64_t(lane) * 8ull);
                uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
                float sc = p.w2_lut_scale *
                           mchk_weight_scale(w2_blob[scale_off + tile_idx * 32ull + uint64_t(lane)], scale_flags);
                device const half4* ap = reinterpret_cast<device const half4*>(a_row0 + kt * 32u);
                float d = 0.0f;
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 4u; ++q) {
                    half4 a = ap[q];
                    uint kk = q * 4u;
                    float2 w01 = sm_lut2[(((hi >> kk) & 3u) << 4u) | ((lo.x >> (kk * 2u)) & 0xFu)];
                    float2 w23 = sm_lut2[(((hi >> (kk + 2u)) & 3u) << 4u) | ((lo.x >> ((kk + 2u) * 2u)) & 0xFu)];
                    d += dot(float4(w01, w23), float4(a));
                }
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 4u; ++q) {
                    half4 a = ap[4u + q];
                    uint kk = q * 4u;
                    uint hk = 16u + kk;
                    float2 w01 = sm_lut2[(((hi >> hk) & 3u) << 4u) | ((lo.y >> (kk * 2u)) & 0xFu)];
                    float2 w23 = sm_lut2[(((hi >> (hk + 2u)) & 3u) << 4u) | ((lo.y >> ((kk + 2u) * 2u)) & 0xFu)];
                    d += dot(float4(w01, w23), float4(a));
                }
                acc0 = fma(d, sc, acc0);
            }
            acc[0] = acc0;
        } else {
            for (uint kt = warp; kt < Ktiles; kt += 8u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                device const uint8_t* tile = w2_blob + data_off + tile_idx * 384ull;
                uint2 lo = *reinterpret_cast<device const uint2*>(tile + uint64_t(lane) * 8ull);
                uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
                float sc = p.w2_lut_scale *
                           mchk_weight_scale(w2_blob[scale_off + tile_idx * 32ull + uint64_t(lane)], scale_flags);
                uint k0 = kt * 32u;
                for (uint mi = 0u; mi < m_tot; ++mi) {
                    device const half4* ap = reinterpret_cast<device const half4*>(
                        inter_grouped_f16 + uint64_t(start + mi) * K + k0);
                    float d = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint q = 0u; q < 4u; ++q) {
                        half4 a = ap[q];
                        uint kk = q * 4u;
                        float2 w01 = sm_lut2[(((hi >> kk) & 3u) << 4u) | ((lo.x >> (kk * 2u)) & 0xFu)];
                        float2 w23 = sm_lut2[(((hi >> (kk + 2u)) & 3u) << 4u) | ((lo.x >> ((kk + 2u) * 2u)) & 0xFu)];
                        d += dot(float4(w01, w23), float4(a));
                    }
                    #pragma clang loop unroll(full)
                    for (uint q = 0u; q < 4u; ++q) {
                        half4 a = ap[4u + q];
                        uint kk = q * 4u;
                        uint hk = 16u + kk;
                        float2 w01 = sm_lut2[(((hi >> hk) & 3u) << 4u) | ((lo.y >> (kk * 2u)) & 0xFu)];
                        float2 w23 = sm_lut2[(((hi >> (hk + 2u)) & 3u) << 4u) | ((lo.y >> ((kk + 2u) * 2u)) & 0xFu)];
                        d += dot(float4(w01, w23), float4(a));
                    }
                    acc[mi] = fma(d, sc, acc[mi]);
                }
            }
        }
    }
    for (uint mi = 0u; mi < m_tot; ++mi) {
        sm_part[warp * 32u + lane] = acc[mi];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u && valid_n) {
            float tot = sm_part[0*32+lane] + sm_part[1*32+lane] + sm_part[2*32+lane] + sm_part[3*32+lane]
                      + sm_part[4*32+lane] + sm_part[5*32+lane] + sm_part[6*32+lane] + sm_part[7*32+lane];
            slot_out[uint64_t(sm_slot[mi]) * N + n] = tot * sm_wt[mi];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// PURE DOUBLE-BUFFERED NAX 32x128x32 INT8xINT8 Grouped W1 (Prefill T > 8)
// FUSED epilogue: clamped_relu2 -> block-32 INT8 directly into tile-packed
// [start*N + kt_out*m_cnt*32 + r*32 + lane] layout!
// Zero FP16 intermediate roundtrip, zero separate quantize_act dispatch,
// zero 4096-byte L1 set conflicts in W2!
// Grid: (ceil(inter_dim/128), num_tiles, 1), threads = 128
// ---------------------------------------------------------------------------
kernel void moe_grouped_w1_act_nax(constant MoeExpertParams& p [[buffer(0)]],
                                   device const int8_t* latent_i8 [[buffer(1)]],
                                   device const float* latent_sc [[buffer(2)]],
                                   device const uint4* tiles [[buffer(3)]],
                                   device const uint32_t* sorted_tok_idx [[buffer(4)]],
                                   device const MchkExpertEntry* table [[buffer(5)]],
                                   device const uint8_t* w1_blob [[buffer(6)]],
                                   device int8_t* inter_i8 [[buffer(7)]],
                                   device float* inter_sc [[buffer(8)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint4 tile_info = tiles[tgid.y];
    uint e = tile_info.x;
    uint start = tile_info.y;
    uint m_cnt = tile_info.z;

    uint K = p.latent_dim;
    uint N = p.inter_dim;
    uint n0 = tgid.x * 128u;
    uint Ktiles = (K + 31u) / 32u;
    uint Ntiles32 = N >> 5u;
    uint scale_flags = p.pad0;

    MchkExpertEntry entry = table[e];
    uint dtype = entry.w1_dtype;
    uint64_t data_off = entry.w1_data_offset;
    uint64_t scale_off = entry.w1_scale_offset;

    threadgroup int8_t smA[2][32 * 32];
    threadgroup int8_t smB[2][128 * 32];
    threadgroup float sA[2][32];
    threadgroup float sB[2][128];
    threadgroup uint sm_tok[32];
    threadgroup char2 sm_lut2_i8[64];
    threadgroup char2 sm_e2m1_i8[256];

    if (tid < m_cnt) sm_tok[tid] = sorted_tok_idx[start + tid];
    if (dtype == MCHK_MXFP4) {
        uint b0 = tid;
        uint b1 = tid + 128u;
        sm_e2m1_i8[b0] = char2(MCHK_E2M1_X2_I8[b0 & 15u], MCHK_E2M1_X2_I8[b0 >> 4u]);
        sm_e2m1_i8[b1] = char2(MCHK_E2M1_X2_I8[b1 & 15u], MCHK_E2M1_X2_I8[b1 >> 4u]);
    } else if (tid < 64u) {
        uint c0 = ((tid >> 4u) & 1u) << 2u | (tid & 3u);
        uint c1 = ((tid >> 5u) & 1u) << 2u | ((tid >> 2u) & 3u);
        sm_lut2_i8[tid] = char2(p.w1_lut[c0], p.w1_lut[c1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) acc[i] = 0.0f;

    uint lm = tid >> 2u;         // 0..31
    uint kc = (tid & 3u) * 8u;   // 0, 8, 16, 24
    uint my_tok = (lm < m_cnt) ? sm_tok[lm] : 0u;

    for (uint kt = 0u; kt < Ktiles; ++kt) {
        uint buf = kt & 1u;
        if (lm < m_cnt) {
            uint2 av = *reinterpret_cast<device const uint2*>(
                latent_i8 + uint64_t(my_tok) * K + kt * 32u + kc);
            *reinterpret_cast<threadgroup uint2*>(smA[buf] + lm * 32u + kc) = av;
            if ((tid & 3u) == 0u) sA[buf][lm] = latent_sc[uint64_t(my_tok) * Ktiles + kt];
        } else {
            *reinterpret_cast<threadgroup uint2*>(smA[buf] + lm * 32u + kc) = uint2(0u);
            if ((tid & 3u) == 0u) sA[buf][lm] = 0.0f;
        }
        moe_decode_tile_128x32(w1_blob, data_off, scale_off, dtype, scale_flags,
                               n0, N, kt, Ktiles, tid, sm_lut2_i8, sm_e2m1_i8, p.w1_lut_scale,
                               smB[buf], sB[buf]);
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

    // Reuse smB[2][4096] (8 KB) as half sm_out[32][128] (8 KB) -> ZERO extra threadgroup memory!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half* sm_out = reinterpret_cast<threadgroup half*>(&smB[0][0]);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint row_m = uint(idx[1]);
            uint col_n = uint(idx[0]);
            if (row_m < m_cnt && (n0 + col_n) < N) {
                sm_out[row_m * 128u + col_n] = half(mchk_clamped_relu2(acc[i], p.clamp_scale));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 warps quantize the 4 contiguous 32-element K-blocks into tile-packed INT8!
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint kt_out = (n0 >> 5u) + warp;
    if (kt_out < Ntiles32) {
        uint64_t dst_q_base = uint64_t(start) * uint64_t(N)
                            + uint64_t(kt_out) * uint64_t(m_cnt) * 32ull;
        uint64_t dst_s_base = uint64_t(start) * uint64_t(Ntiles32)
                            + uint64_t(kt_out) * uint64_t(m_cnt);
        for (uint r = 0u; r < m_cnt; ++r) {
            float v = float(sm_out[r * 128u + warp * 32u + lane]);
            float amax = simd_max(fabs(v));
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int8_t q = int8_t(clamp(int(rint(v * inv)), -127, 127));
            inter_i8[dst_q_base + uint64_t(r) * 32ull + uint64_t(lane)] = q;
            if (lane == 0u) inter_sc[dst_s_base + uint64_t(r)] = sc;
        }
    }
}

// ---------------------------------------------------------------------------
// PURE DOUBLE-BUFFERED NAX 32x128x32 INT8xINT8 Grouped W2 (Prefill T > 8)
// Reads tile-packed [start*K + kt*m_cnt*32 + lm*32] -> 100% coalesced, 0 set conflicts!
// Grid: (ceil(latent_dim/128), num_tiles, 1), threads = 128
// ---------------------------------------------------------------------------
kernel void moe_grouped_w2_nax(constant MoeExpertParams& p [[buffer(0)]],
                               device const int8_t* inter_grouped_i8 [[buffer(1)]],
                               device const float* inter_grouped_sc [[buffer(2)]],
                               device const uint4* tiles [[buffer(3)]],
                               device const uint32_t* sorted_slot_idx [[buffer(4)]],
                               device const float* sorted_weights [[buffer(5)]],
                               device const MchkExpertEntry* table [[buffer(6)]],
                               device const uint8_t* w2_blob [[buffer(7)]],
                               device float* slot_out [[buffer(8)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    uint4 tile_info = tiles[tgid.y];
    uint e = tile_info.x;
    uint start = tile_info.y;
    uint m_cnt = tile_info.z;

    uint K = p.inter_dim;
    uint N = p.latent_dim;
    uint n0 = tgid.x * 128u;
    uint Ktiles = (K + 31u) / 32u;
    uint scale_flags = p.pad0;

    MchkExpertEntry entry = table[e];
    uint dtype = entry.w2_dtype;
    uint64_t data_off = entry.w2_data_offset;
    uint64_t scale_off = entry.w2_scale_offset;

    threadgroup int8_t smA[2][32 * 32];
    threadgroup int8_t smB[2][128 * 32];
    threadgroup float sA[2][32];
    threadgroup float sB[2][128];
    threadgroup uint sm_slot[32];
    threadgroup float sm_wt[32];
    threadgroup char2 sm_lut2_i8[64];
    threadgroup char2 sm_e2m1_i8[256];

    if (tid < m_cnt) {
        sm_slot[tid] = sorted_slot_idx[start + tid];
        sm_wt[tid] = sorted_weights[start + tid];
    }
    if (dtype == MCHK_MXFP4) {
        uint b0 = tid;
        uint b1 = tid + 128u;
        sm_e2m1_i8[b0] = char2(MCHK_E2M1_X2_I8[b0 & 15u], MCHK_E2M1_X2_I8[b0 >> 4u]);
        sm_e2m1_i8[b1] = char2(MCHK_E2M1_X2_I8[b1 & 15u], MCHK_E2M1_X2_I8[b1 >> 4u]);
    } else if (tid < 64u) {
        uint c0 = ((tid >> 4u) & 1u) << 2u | (tid & 3u);
        uint c1 = ((tid >> 5u) & 1u) << 2u | ((tid >> 2u) & 3u);
        sm_lut2_i8[tid] = char2(p.w2_lut[c0], p.w2_lut[c1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) acc[i] = 0.0f;

    uint lm = tid >> 2u;
    uint kc = (tid & 3u) * 8u;
    uint64_t tile_q_base = uint64_t(start) * uint64_t(K);
    uint64_t tile_s_base = uint64_t(start) * uint64_t(Ktiles);

    for (uint kt = 0u; kt < Ktiles; ++kt) {
        uint buf = kt & 1u;
        if (lm < m_cnt) {
            uint2 av = *reinterpret_cast<device const uint2*>(
                inter_grouped_i8 + tile_q_base + (uint64_t(kt) * uint64_t(m_cnt) + uint64_t(lm)) * 32ull + kc);
            *reinterpret_cast<threadgroup uint2*>(smA[buf] + lm * 32u + kc) = av;
            if ((tid & 3u) == 0u) {
                sA[buf][lm] = inter_grouped_sc[tile_s_base + uint64_t(kt) * uint64_t(m_cnt) + uint64_t(lm)];
            }
        } else {
            *reinterpret_cast<threadgroup uint2*>(smA[buf] + lm * 32u + kc) = uint2(0u);
            if ((tid & 3u) == 0u) sA[buf][lm] = 0.0f;
        }
        moe_decode_tile_128x32(w2_blob, data_off, scale_off, dtype, scale_flags,
                               n0, N, kt, Ktiles, tid, sm_lut2_i8, sm_e2m1_i8, p.w2_lut_scale,
                               smB[buf], sB[buf]);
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
            uint row_m = uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (row_m < m_cnt && gn < N) {
                slot_out[uint64_t(sm_slot[row_m]) * N + gn] = acc[i] * sm_wt[row_m];
            }
        }
    }
}

// ============================================================================
// HIGH-FIDELITY DOUBLE-BUFFERED NAX FP16xFP16 -> FP32 Grouped MoE (Prefill T > 8)
// Zero INT8 activation quantization (preserves exact ReLU^2 dynamic range!).
// Uses multiply_accumulate mode: zero inner-loop sA*sB rescaling, 1 barrier/K-tile!
// ============================================================================
static inline void moe_decode_tile_64x32_f16(device const uint8_t* blob,
                                             uint64_t data_off,
                                             uint64_t scale_off,
                                             uint dtype,
                                             uint scale_flags,
                                             uint n0, uint N, uint kt, uint Ktiles,
                                             uint tid,
                                             threadgroup const float2* sm_lut2,
                                             threadgroup const float2* sm_e2m1_f2,
                                             float lut_scale,
                                             threadgroup half* smB) {
    uint row = tid >> 1u;      // 0..63
    uint half_k = tid & 1u;    // 0 -> k=0..15, 1 -> k=16..31
    uint gn = n0 + row;
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(smB + row * 32u + half_k * 16u);
    if (gn >= N) {
        dst4[0] = half4(0.0h);
        dst4[1] = half4(0.0h);
        dst4[2] = half4(0.0h);
        dst4[3] = half4(0.0h);
        return;
    }

    uint n_tile = (n0 >> 5u) + (row >> 5u);
    uint lane = row & 31u;
    uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);

    if (dtype == MCHK_MXFP4) {
        uint2 wv = *reinterpret_cast<device const uint2*>(
            blob + data_off + tile_idx * 512ull + uint64_t(lane) * 16ull + uint64_t(half_k) * 8ull);
        float sc = 0.5f * mchk_ue8m0_to_float(blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
        dst4[0] = half4(float4(sm_e2m1_f2[(wv.x >>  0u) & 0xFFu], sm_e2m1_f2[(wv.x >>  8u) & 0xFFu]) * sc);
        dst4[1] = half4(float4(sm_e2m1_f2[(wv.x >> 16u) & 0xFFu], sm_e2m1_f2[(wv.x >> 24u) & 0xFFu]) * sc);
        dst4[2] = half4(float4(sm_e2m1_f2[(wv.y >>  0u) & 0xFFu], sm_e2m1_f2[(wv.y >>  8u) & 0xFFu]) * sc);
        dst4[3] = half4(float4(sm_e2m1_f2[(wv.y >> 16u) & 0xFFu], sm_e2m1_f2[(wv.y >> 24u) & 0xFFu]) * sc);
    } else {
        device const uint8_t* tile = blob + data_off + tile_idx * 384ull;
        uint lo_w = *reinterpret_cast<device const uint*>(
            tile + uint64_t(lane) * 8ull + uint64_t(half_k) * 4ull);
        uint hi_full = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
        uint hi_w = (half_k == 0u) ? hi_full : (hi_full >> 16u);
        float sc = lut_scale * mchk_weight_scale(blob[scale_off + tile_idx * 32ull + uint64_t(lane)], scale_flags);
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {
            uint kk = q * 4u;
            float2 w01 = sm_lut2[(((hi_w >> kk) & 3u) << 4u) | ((lo_w >> (kk * 2u)) & 0xFu)];
            float2 w23 = sm_lut2[(((hi_w >> (kk + 2u)) & 3u) << 4u) | ((lo_w >> ((kk + 2u) * 2u)) & 0xFu)];
            dst4[q] = half4(float4(w01, w23) * sc);
        }
    }
}

// Grid: (ceil(inter_dim/64), num_tiles, 1), threads = 128
kernel void moe_grouped_w1_act_nax_f16(constant MoeExpertParams& p [[buffer(0)]],
                                       device const half* latent_f16 [[buffer(1)]],
                                       device const uint4* tiles [[buffer(2)]],
                                       device const uint32_t* sorted_tok_idx [[buffer(3)]],
                                       device const MchkExpertEntry* table [[buffer(4)]],
                                       device const uint8_t* w1_blob [[buffer(5)]],
                                       device half* inter_f16 [[buffer(6)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    uint4 tile_info = tiles[tgid.y];
    uint e = tile_info.x;
    uint start = tile_info.y;
    uint m_cnt = tile_info.z;

    uint K = p.latent_dim;
    uint N = p.inter_dim;
    uint n0 = tgid.x * 64u;
    uint Ktiles = (K + 31u) / 32u;
    uint Ntiles32 = N >> 5u;
    uint scale_flags = p.pad0;

    MchkExpertEntry entry = table[e];
    uint dtype = entry.w1_dtype;
    uint64_t data_off = entry.w1_data_offset;
    uint64_t scale_off = entry.w1_scale_offset;

    threadgroup half smA[2][32 * 32];
    threadgroup half smB[2][64 * 32];
    threadgroup uint sm_tok[32];
    threadgroup float2 sm_lut2[64];
    threadgroup float2 sm_e2m1_f2[256];

    if (tid < m_cnt) sm_tok[tid] = sorted_tok_idx[start + tid];
    if (dtype == MCHK_MXFP4) {
        uint b0 = tid;
        uint b1 = tid + 128u;
        sm_e2m1_f2[b0] = float2(float(MCHK_E2M1_X2_I8[b0 & 15u]), float(MCHK_E2M1_X2_I8[b0 >> 4u]));
        sm_e2m1_f2[b1] = float2(float(MCHK_E2M1_X2_I8[b1 & 15u]), float(MCHK_E2M1_X2_I8[b1 >> 4u]));
    } else if (tid < 64u) {
        uint c0 = ((tid >> 4u) & 1u) << 2u | (tid & 3u);
        uint c1 = ((tid >> 5u) & 1u) << 2u | ((tid >> 2u) & 3u);
        sm_lut2[tid] = float2(float(p.w1_lut[c0]), float(p.w1_lut[c1]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline> tA0(smA[0], extents<int32_t, 32, 32>());
    tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline> tA1(smA[1], extents<int32_t, 32, 32>());
    tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline> tB0(smB[0], extents<int32_t, 32, 64>());
    tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline> tB1(smB[1], extents<int32_t, 32, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint lm = tid >> 2u;         // 0..31
    uint kc = (tid & 3u) * 8u;   // 0, 8, 16, 24
    uint my_tok = (lm < m_cnt) ? sm_tok[lm] : 0u;

    for (uint kt = 0u; kt < Ktiles; ++kt) {
        uint buf = kt & 1u;
        if (lm < m_cnt) {
            uint4 av = *reinterpret_cast<device const uint4*>(
                latent_f16 + uint64_t(my_tok) * K + kt * 32u + kc);
            *reinterpret_cast<threadgroup uint4*>(smA[buf] + lm * 32u + kc) = av;
        } else {
            *reinterpret_cast<threadgroup uint4*>(smA[buf] + lm * 32u + kc) = uint4(0u);
        }
        moe_decode_tile_64x32_f16(w1_blob, data_off, scale_off, dtype, scale_flags,
                                  n0, N, kt, Ktiles, tid, sm_lut2, sm_e2m1_f2, p.w1_lut_scale,
                                  smB[buf]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (buf == 0u) op.run(tA0, tB0, cT);
        else           op.run(tA1, tB1, cT);
    }

    // Reuse smB[0] (4 KB) as half sm_out[32][64] -> tile-packed [start*N + kt_out*m_cnt*32 + r*32 + lane]
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half* sm_out = &smB[0][0];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint row_m = uint(idx[1]);
            uint col_n = uint(idx[0]);
            if (row_m < m_cnt && (n0 + col_n) < N) {
                sm_out[row_m * 64u + col_n] = half(mchk_clamped_relu2(cT[i], p.clamp_scale));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint blk_local = warp >> 1u; // 0 or 1
    uint r_sub = warp & 1u;      // 0 or 1
    uint kt_out = (n0 >> 5u) + blk_local;
    if (kt_out < Ntiles32) {
        uint64_t dst_base = uint64_t(start) * uint64_t(N)
                          + uint64_t(kt_out) * uint64_t(m_cnt) * 32ull;
        for (uint r = r_sub; r < m_cnt; r += 2u) {
            inter_f16[dst_base + uint64_t(r) * 32ull + uint64_t(lane)] =
                sm_out[r * 64u + blk_local * 32u + lane];
        }
    }
}

// Grid: (ceil(latent_dim/64), num_tiles, 1), threads = 128
kernel void moe_grouped_w2_nax_f16(constant MoeExpertParams& p [[buffer(0)]],
                                   device const half* inter_grouped_f16 [[buffer(1)]],
                                   device const uint4* tiles [[buffer(2)]],
                                   device const uint32_t* sorted_slot_idx [[buffer(3)]],
                                   device const float* sorted_weights [[buffer(4)]],
                                   device const MchkExpertEntry* table [[buffer(5)]],
                                   device const uint8_t* w2_blob [[buffer(6)]],
                                   device float* slot_out [[buffer(7)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint4 tile_info = tiles[tgid.y];
    uint e = tile_info.x;
    uint start = tile_info.y;
    uint m_cnt = tile_info.z;

    uint K = p.inter_dim;
    uint N = p.latent_dim;
    uint n0 = tgid.x * 64u;
    uint Ktiles = (K + 31u) / 32u;
    uint scale_flags = p.pad0;

    MchkExpertEntry entry = table[e];
    uint dtype = entry.w2_dtype;
    uint64_t data_off = entry.w2_data_offset;
    uint64_t scale_off = entry.w2_scale_offset;

    threadgroup half smA[2][32 * 32];
    threadgroup half smB[2][64 * 32];
    threadgroup uint sm_slot[32];
    threadgroup float sm_wt[32];
    threadgroup float2 sm_lut2[64];
    threadgroup float2 sm_e2m1_f2[256];

    if (tid < m_cnt) {
        sm_slot[tid] = sorted_slot_idx[start + tid];
        sm_wt[tid] = sorted_weights[start + tid];
    }
    if (dtype == MCHK_MXFP4) {
        uint b0 = tid;
        uint b1 = tid + 128u;
        sm_e2m1_f2[b0] = float2(float(MCHK_E2M1_X2_I8[b0 & 15u]), float(MCHK_E2M1_X2_I8[b0 >> 4u]));
        sm_e2m1_f2[b1] = float2(float(MCHK_E2M1_X2_I8[b1 & 15u]), float(MCHK_E2M1_X2_I8[b1 >> 4u]));
    } else if (tid < 64u) {
        uint c0 = ((tid >> 4u) & 1u) << 2u | (tid & 3u);
        uint c1 = ((tid >> 5u) & 1u) << 2u | ((tid >> 2u) & 3u);
        sm_lut2[tid] = float2(float(p.w2_lut[c0]), float(p.w2_lut[c1]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline> tA0(smA[0], extents<int32_t, 32, 32>());
    tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline> tA1(smA[1], extents<int32_t, 32, 32>());
    tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline> tB0(smB[0], extents<int32_t, 32, 64>());
    tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline> tB1(smB[1], extents<int32_t, 32, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint lm = tid >> 2u;
    uint kc = (tid & 3u) * 8u;
    uint64_t tile_base = uint64_t(start) * uint64_t(K);

    for (uint kt = 0u; kt < Ktiles; ++kt) {
        uint buf = kt & 1u;
        if (lm < m_cnt) {
            uint4 av = *reinterpret_cast<device const uint4*>(
                inter_grouped_f16 + tile_base + (uint64_t(kt) * uint64_t(m_cnt) + uint64_t(lm)) * 32ull + kc);
            *reinterpret_cast<threadgroup uint4*>(smA[buf] + lm * 32u + kc) = av;
        } else {
            *reinterpret_cast<threadgroup uint4*>(smA[buf] + lm * 32u + kc) = uint4(0u);
        }
        moe_decode_tile_64x32_f16(w2_blob, data_off, scale_off, dtype, scale_flags,
                                  n0, N, kt, Ktiles, tid, sm_lut2, sm_e2m1_f2, p.w2_lut_scale,
                                  smB[buf]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (buf == 0u) op.run(tA0, tB0, cT);
        else           op.run(tA1, tB1, cT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint row_m = uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (row_m < m_cnt && gn < N) {
                slot_out[uint64_t(sm_slot[row_m]) * N + gn] = cT[i] * sm_wt[row_m];
            }
        }
    }
}
