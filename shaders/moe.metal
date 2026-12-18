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

    uint K = p.latent_dim;
    uint N = p.inter_dim;
    uint top_k = p.top_k;
    uint tok_slot = tgid.y;
    uint t = tok_slot / top_k;
    uint slot = tok_slot % top_k;
    if (t >= p.T) return;

    bool use_smem = (K <= kMaxSmemLatent);
    if (use_smem) {
        uint K4 = K >> 2u;
        device const half4* lp = reinterpret_cast<device const half4*>(latent + uint64_t(t) * K);
        for (uint i = tid; i < K4; i += 128u) {
            *reinterpret_cast<threadgroup half4*>(sm_lat + i * 4u) = lp[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint n_tile = tgid.x * 4u + warp;
    uint n = n_tile * 32u + lane;
    if (n >= N) return;

    int32_t eid = topk_ids[uint64_t(t) * top_k + slot];
    if (eid < 0) {
        inter[uint64_t(tok_slot) * N + n] = half(0.0f);
        return;
    }

    MchkExpertEntry entry = table[uint32_t(eid)];
    uint dtype = entry.w1_dtype;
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
                    if (g0 < K) d = fma(float(MCHK_E2M1_X2_I8[byte & 15u]), float(latent[uint64_t(t)*K + g0]), d);
                    if (g0 + 1u < K) d = fma(float(MCHK_E2M1_X2_I8[byte >> 4u]), float(latent[uint64_t(t)*K + g0 + 1u]), d);
                }
            }
            float sc = 0.5f * mchk_ue8m0_to_float(w1_blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
            acc = fma(d, sc, acc);
        }
    } else {
        float lut_f[8];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) lut_f[i] = float(p.w1_lut[i]);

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
                    d = fma(lut_f[code], float(latent[uint64_t(t)*K + k0 + kk]), d);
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
    constexpr uint kMaxInter = 4096u;
    threadgroup half sm_inter[kMaxInter]; // 8 KB (half of previous 16 KB -> 2x occupancy!)
    threadgroup float sm_part[8 * 32];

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
        if (warp == 0u && valid_n) slot_out[uint64_t(tok_slot) * N + n] = 0.0f;
        return;
    }

    bool use_smem = (K <= kMaxInter);
    uint64_t ibase = uint64_t(tok_slot) * K;
    if (use_smem) {
        uint K4 = K >> 2u;
        device const half4* ip = reinterpret_cast<device const half4*>(inter + ibase);
        for (uint i = tid; i < K4; i += 256u) {
            *reinterpret_cast<threadgroup half4*>(sm_inter + i * 4u) = ip[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float slot_acc = 0.0f;
    if (valid_n) {
        MchkExpertEntry entry = table[uint32_t(eid)];
        uint dtype = entry.w2_dtype;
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
                float sc = 0.5f * mchk_ue8m0_to_float(w2_blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
                slot_acc = fma(d, sc, slot_acc);
            }
        } else {
            float lut_f[8];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) lut_f[i] = float(p.w2_lut[i]);

            for (uint kt = warp; kt < Ktiles; kt += 8u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                device const uint8_t* tile = w2_blob + data_off + tile_idx * 384ull;
                uint2 lo = *reinterpret_cast<device const uint2*>(tile + uint64_t(lane) * 8ull);
                uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
                uint k0 = kt * 32u;
                float d = 0.0f;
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
