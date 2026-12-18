// ============================================================================
// Machonk moe.metal -- Latent Shortcut MoE router + heterogeneous MXFP4/MXFP3
// routed-expert kernels.
//
// Binding tables:
//
// moe_router_topk   (MoeRouterParams p)
//   [[buffer(0)]] constant MoeRouterParams& p
//   [[buffer(1)]] device const float* logits   // [T, num_experts] fp32
//   [[buffer(2)]] device const float* biases   // [num_experts] fp32
//   [[buffer(3)]] device int32_t* topk_ids     // [T, top_k]
//   [[buffer(4)]] device float* topk_weights   // [T, top_k] fp32 (normalized * routed_scale)
//   grid = (T, 1, 1), threads = 256; num_experts <= 512, top_k <= 64.
//
// moe_experts_w1_act   (MoeExpertParams p)
//   [[buffer(0)]] constant MoeExpertParams& p
//   [[buffer(1)]] device const half* latent        // [T, latent_dim] fp16
//   [[buffer(2)]] device const int32_t* topk_ids   // [T, top_k]
//   [[buffer(3)]] device const MchkExpertEntry* table // [num_experts]
//   [[buffer(4)]] device const uint8_t* w1_blob    // expert offsets are relative to this pointer
//   [[buffer(5)]] device half* inter               // [T, top_k, inter_dim] fp16
//   grid = (ceil(inter_dim/128), T*top_k, 1), threads = 128
//
// moe_experts_w2_reduce   (MoeExpertParams p)
//   [[buffer(0)]] constant MoeExpertParams& p
//   [[buffer(1)]] device const half* inter         // [T, top_k, inter_dim] fp16
//   [[buffer(2)]] device const int32_t* topk_ids   // [T, top_k]
//   [[buffer(3)]] device const float* topk_weights // [T, top_k] fp32
//   [[buffer(4)]] device const MchkExpertEntry* table
//   [[buffer(5)]] device const uint8_t* w2_blob
//   [[buffer(6)]] device half* routed_latent       // [T, latent_dim] fp16
//   grid = (ceil(latent_dim/32), T, 1), threads = 256 (8 warps split K)
//   Requires inter_dim <= 4096.
// ============================================================================

#include "machonk_common.h"

// ---------------------------------------------------------------------------
// Router: sigmoid(logits) + score-space bias -> exact top-K -> renorm weights
// ---------------------------------------------------------------------------
kernel void moe_router_topk(constant MoeRouterParams& p [[buffer(0)]],
                            device const float* logits [[buffer(1)]],
                            device const float* biases [[buffer(2)]],
                            device int32_t* topk_ids [[buffer(3)]],
                            device float* topk_weights [[buffer(4)]],
                            uint t [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint kMaxExperts = 512u;
    constexpr uint kMaxTopk = 64u;
    threadgroup float sm_scores[kMaxExperts];
    threadgroup float sm_keys[kMaxExperts];
    threadgroup int32_t sm_ids[kMaxTopk];

    if (t >= p.T) return;
    uint E = p.num_experts;
    uint K = p.top_k;
    if (tid < E) {
        float s = mchk_sigmoid(logits[uint64_t(t) * uint64_t(E) + uint64_t(tid)]);
        float k = s + biases[tid];
        if (isnan(k)) k = INFINITY;
        sm_scores[tid] = s;
        sm_keys[tid] = k;
    }
    // handle E > 256 if ever needed
    for (uint e = tid + 256u; e < E; e += 256u) {
        float s = mchk_sigmoid(logits[uint64_t(t) * uint64_t(E) + uint64_t(e)]);
        float k = s + biases[e];
        if (isnan(k)) k = INFINITY;
        sm_scores[e] = s;
        sm_keys[e] = k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        for (uint k = 0u; k < K; ++k) {
            float best = -INFINITY;
            int32_t best_id = 0;
            for (uint e = 0u; e < E; ++e) {
                float key = sm_keys[e];
                if (key > best) {
                    best = key;
                    best_id = int32_t(e);
                }
            }
            sm_ids[k] = best_id;
            sm_keys[best_id] = -INFINITY;
        }
        float sum_w = 0.0f;
        for (uint k = 0u; k < K; ++k) {
            sum_w += sm_scores[sm_ids[k]];
        }
        float inv_sum = (sum_w > 0.0f) ? (p.routed_scale / sum_w) : 0.0f;
        for (uint k = 0u; k < K; ++k) {
            int32_t id = sm_ids[k];
            topk_ids[uint64_t(t) * uint64_t(K) + uint64_t(k)] = id;
            topk_weights[uint64_t(t) * uint64_t(K) + uint64_t(k)] =
                sm_scores[id] * inv_sum;
        }
    }
}

// ---------------------------------------------------------------------------
// W1 + clamped_relu2 for one active (token, top_k_slot) per threadgroup-row
// block. Handles MCHK_MXFP4 and MCHK_MXFP3 dynamically from the expert table.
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
    threadgroup float sm_lat[kMaxSmemLatent];

    uint K = p.latent_dim;
    uint N = p.inter_dim;
    uint top_k = p.top_k;
    uint tok_slot = tgid.y;
    uint t = tok_slot / top_k;
    uint slot = tok_slot % top_k;
    if (t >= p.T) return;

    bool use_smem = (K <= kMaxSmemLatent);
    if (use_smem) {
        for (uint i = tid; i < K; i += 128u) {
            sm_lat[i] = float(latent[uint64_t(t) * uint64_t(K) + uint64_t(i)]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint warp = tid >> 5u;   // 0..3
    uint lane = tid & 31u;   // row within 32-row tile
    uint n_tile = tgid.x * 4u + warp;
    uint n = n_tile * 32u + lane;
    if (n >= N) return;

    int32_t eid = topk_ids[uint64_t(t) * uint64_t(top_k) + uint64_t(slot)];
    if (eid < 0) {
        inter[(uint64_t(tok_slot) * uint64_t(N)) + uint64_t(n)] = half(0.0f);
        return;
    }

    MchkExpertEntry entry = table[uint32_t(eid)];
    uint dtype = entry.w1_dtype;
    uint64_t data_off = entry.w1_data_offset;
    uint64_t scale_off = entry.w1_scale_offset;
    uint Ktiles = (K + 31u) / 32u;
    float acc = 0.0f;

    for (uint kt = 0u; kt < Ktiles; ++kt) {
        uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
        float w[32];
        float sc;
        if (dtype == MCHK_MXFP4) {
            device const uint8_t* ptr = w1_blob + data_off + tile_idx * 512ull +
                                        uint64_t(lane) * 16ull;
            uint4 wv = *reinterpret_cast<device const uint4*>(ptr);
            uint words[4];
            words[0] = wv.x; words[1] = wv.y; words[2] = wv.z; words[3] = wv.w;
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < 16u; ++b) {
                uint byte = (words[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                w[2u * b + 0u] = float(MCHK_E2M1_X2_I8[byte & 15u]);
                w[2u * b + 1u] = float(MCHK_E2M1_X2_I8[byte >> 4u]);
            }
            sc = 0.5f * mchk_ue8m0_to_float(w1_blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
        } else {
            device const uint8_t* tile = w1_blob + data_off + tile_idx * 384ull;
            uint2 lo = *reinterpret_cast<device const uint2*>(tile + uint64_t(lane) * 8ull);
            uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; ++kk) {
                uint lo2;
                if (kk < 16u) lo2 = (lo.x >> (kk * 2u)) & 3u;
                else lo2 = (lo.y >> ((kk - 16u) * 2u)) & 3u;
                uint hi1 = (hi >> kk) & 1u;
                uint code = (hi1 << 2u) | lo2;
                w[kk] = float(p.w1_lut[code]);
            }
            sc = p.w1_lut_scale *
                 mchk_ue8m0_to_float(w1_blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
        }

        uint k0 = kt * 32u;
        float d = 0.0f;
        if (k0 + 32u <= K) {
            if (use_smem) {
                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < 32u; ++kk) {
                    d = fma(w[kk], sm_lat[k0 + kk], d);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < 32u; ++kk) {
                    d = fma(w[kk], float(latent[uint64_t(t) * uint64_t(K) + k0 + kk]), d);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; ++kk) {
                uint gk = k0 + kk;
                if (gk < K) {
                    float av = use_smem ? sm_lat[gk]
                                        : float(latent[uint64_t(t) * uint64_t(K) + gk]);
                    d = fma(w[kk], av, d);
                }
            }
        }
        acc = fma(d, sc, acc);
    }

    inter[uint64_t(tok_slot) * uint64_t(N) + uint64_t(n)] =
        half(mchk_clamped_relu2(acc, p.clamp_scale));
}

// ---------------------------------------------------------------------------
// W2 + weighted reduction over top_k slots -> routed_latent [T, latent_dim]
// Handles MCHK_MXFP4 and MCHK_MXFP3 dynamically per expert.
// ---------------------------------------------------------------------------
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
    threadgroup float sm_inter[kMaxInter];
    threadgroup float sm_part[8 * 32];

    uint K = p.inter_dim;
    uint N = p.latent_dim;
    uint top_k = p.top_k;
    uint n_tile = tgid.x;
    uint t = tgid.y;
    if (t >= p.T) return;

    uint warp = tid >> 5u;   // 0..7
    uint lane = tid & 31u;   // row within 32-row tile
    uint n = n_tile * 32u + lane;
    bool valid_n = (n < N);
    uint Ktiles = (K + 31u) / 32u;
    float acc = 0.0f;

    for (uint s = 0u; s < top_k; ++s) {
        bool use_smem = (K <= kMaxInter);
        if (use_smem) {
            uint64_t ibase = (uint64_t(t) * uint64_t(top_k) + uint64_t(s)) * uint64_t(K);
            for (uint idx = tid; idx < K; idx += 256u) {
                sm_inter[idx] = float(inter[ibase + uint64_t(idx)]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int32_t eid = topk_ids[uint64_t(t) * uint64_t(top_k) + uint64_t(s)];
        float w_slot = topk_weights[uint64_t(t) * uint64_t(top_k) + uint64_t(s)];
        if (valid_n && eid >= 0) {
            MchkExpertEntry entry = table[uint32_t(eid)];
            uint dtype = entry.w2_dtype;
            uint64_t data_off = entry.w2_data_offset;
            uint64_t scale_off = entry.w2_scale_offset;
            uint64_t ibase = (uint64_t(t) * uint64_t(top_k) + uint64_t(s)) * uint64_t(K);
            float slot_acc = 0.0f;

            for (uint kt = warp; kt < Ktiles; kt += 8u) {
                uint64_t tile_idx = mchk_tile_index(n_tile, kt, Ktiles);
                float w[32];
                float sc;
                if (dtype == MCHK_MXFP4) {
                    device const uint8_t* ptr = w2_blob + data_off + tile_idx * 512ull +
                                                uint64_t(lane) * 16ull;
                    uint4 wv = *reinterpret_cast<device const uint4*>(ptr);
                    uint words[4];
                    words[0] = wv.x; words[1] = wv.y; words[2] = wv.z; words[3] = wv.w;
                    #pragma clang loop unroll(full)
                    for (uint b = 0u; b < 16u; ++b) {
                        uint byte = (words[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                        w[2u * b + 0u] = float(MCHK_E2M1_X2_I8[byte & 15u]);
                        w[2u * b + 1u] = float(MCHK_E2M1_X2_I8[byte >> 4u]);
                    }
                    sc = 0.5f *
                         mchk_ue8m0_to_float(w2_blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
                } else {
                    device const uint8_t* tile = w2_blob + data_off + tile_idx * 384ull;
                    uint2 lo = *reinterpret_cast<device const uint2*>(tile + uint64_t(lane) * 8ull);
                    uint hi = *reinterpret_cast<device const uint*>(tile + 256ull + uint64_t(lane) * 4ull);
                    #pragma clang loop unroll(full)
                    for (uint kk = 0u; kk < 32u; ++kk) {
                        uint lo2;
                        if (kk < 16u) lo2 = (lo.x >> (kk * 2u)) & 3u;
                        else lo2 = (lo.y >> ((kk - 16u) * 2u)) & 3u;
                        uint hi1 = (hi >> kk) & 1u;
                        uint code = (hi1 << 2u) | lo2;
                        w[kk] = float(p.w2_lut[code]);
                    }
                    sc = p.w2_lut_scale *
                         mchk_ue8m0_to_float(w2_blob[scale_off + tile_idx * 32ull + uint64_t(lane)]);
                }

                uint k0 = kt * 32u;
                float d = 0.0f;
                if (k0 + 32u <= K) {
                    if (use_smem) {
                        #pragma clang loop unroll(full)
                        for (uint kk = 0u; kk < 32u; ++kk) {
                            d = fma(w[kk], sm_inter[k0 + kk], d);
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint kk = 0u; kk < 32u; ++kk) {
                            d = fma(w[kk], float(inter[ibase + k0 + kk]), d);
                        }
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint kk = 0u; kk < 32u; ++kk) {
                        uint gk = k0 + kk;
                        if (gk < K) {
                            float av = use_smem ? sm_inter[gk] : float(inter[ibase + gk]);
                            d = fma(w[kk], av, d);
                        }
                    }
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
        float total = 0.0f;
        for (uint w = 0u; w < 8u; ++w) total += sm_part[w * 32u + lane];
        routed_latent[uint64_t(t) * uint64_t(N) + uint64_t(n)] = half(total);
    }
}
