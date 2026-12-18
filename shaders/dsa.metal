// ============================================================================
// Machonk dsa.metal -- DSA Sparse MQA + Lightning Indexer kernels.
//
// Binding tables:
//
// dsa_kv_write_f16   (DsaAttnParams p)
//   [[buffer(0)]] constant DsaAttnParams& p
//       p.pad0 = source token row stride in half elements for k_in/v_in
//                (0 => head_dim).
//   [[buffer(1)]] device const half* k_in     // [T, head_dim] (row stride above)
//   [[buffer(2)]] device const half* v_in
//   [[buffer(3)]] device half* k_cache        // paged [num_pages, page_size, head_dim]
//   [[buffer(4)]] device half* v_cache
//   grid = ceil(T*head_dim / 256), threads = 256
//   Cache mapping: token position pos = seq_offset + t maps to
//   page = pos / page_size, off = pos % page_size, offset =
//   (page * page_size + off) * head_dim + d == pos * head_dim + d.
//
// dsa_indexer_k_norm_write   (DsaIndexerParams p)
//   [[buffer(0)]] constant DsaIndexerParams& p
//   [[buffer(1)]] device const half* k_idx       // [T, head_dim] (from indexer.wk)
//   [[buffer(2)]] device const float* weight     // [head_dim] fp32
//   [[buffer(3)]] device const float* bias       // [head_dim] fp32
//   [[buffer(4)]] device half* k_idx_cache       // [max_seq, head_dim] fp16 (flat)
//   grid = (T, 1, 1), threads = 128; head_dim <= 128; eps = p.norm_eps
//
// dsa_indexer_topk   (DsaIndexerParams p)
//   [[buffer(0)]] constant DsaIndexerParams& p
//   [[buffer(1)]] device const half* q_idx       // [T, n_heads, head_dim] fp16
//   [[buffer(2)]] device const half* k_idx_cache // [max_seq, head_dim] fp16
//   [[buffer(3)]] device const float* w_proj     // [T, n_heads] fp32 (raw weights_proj)
//   [[buffer(4)]] device int32_t* topk_indices   // [T, topk] int32, -1 padded
//   grid = (T, 1, 1), threads = 256
//   score(t,j) = sum_h (w_proj[t,h] * p.w_scale) * max(0, dot(q_idx[t,h], k_idx[j]))
//   0 <= j <= seq_offset+t; selects top min(count, topk) indices.
//   Requires n_heads*head_dim <= 512, topk <= 2048.
//
// dsa_sparse_mqa_fwd   (DsaAttnParams p)
//   [[buffer(0)]] constant DsaAttnParams& p
//       p.pad0 = q row stride in half elements (0 => num_heads*head_dim).
//   [[buffer(1)]] device const half* q       // token t, head h, dim d at
//                                            //   t*pad0 + h*head_dim + d
//   [[buffer(2)]] device const half* k_cache // paged [num_pages, page_size, head_dim]
//   [[buffer(3)]] device const half* v_cache
//   [[buffer(4)]] device const int32_t* topk_indices // [T, topk] (used if use_sparse)
//   [[buffer(5)]] device half* out           // [T, num_heads*head_dim] compact fp16
//   grid = (num_heads, T, 1), threads = 128; head_dim <= 256.
// ============================================================================

#include "machonk_common.h"

// ---------------------------------------------------------------------------
// Write K/V into paged fp16 KV cache
// ---------------------------------------------------------------------------
kernel void dsa_kv_write_f16(constant DsaAttnParams& p [[buffer(0)]],
                             device const half* k_in [[buffer(1)]],
                             device const half* v_in [[buffer(2)]],
                             device half* k_cache [[buffer(3)]],
                             device half* v_cache [[buffer(4)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    uint D = p.head_dim;
    uint64_t total = uint64_t(p.T) * uint64_t(D);
    uint64_t idx = uint64_t(tgid) * 256ull + uint64_t(tid);
    if (idx >= total) return;
    uint64_t t = idx / uint64_t(D);
    uint64_t d = idx % uint64_t(D);
    uint64_t stride = (p.pad0 != 0u) ? uint64_t(p.pad0) : uint64_t(D);
    uint64_t pos = uint64_t(p.seq_offset) + t;
    uint64_t ps = (p.page_size != 0u) ? uint64_t(p.page_size) : 64ull;
    uint64_t page = pos / ps;
    uint64_t off = pos % ps;
    uint64_t cache_idx = (page * ps + off) * uint64_t(D) + d;
    k_cache[cache_idx] = k_in[t * stride + d];
    v_cache[cache_idx] = v_in[t * stride + d];
}

// ---------------------------------------------------------------------------
// LayerNorm k_idx -> write flat indexer K cache
// ---------------------------------------------------------------------------
kernel void dsa_indexer_k_norm_write(constant DsaIndexerParams& p [[buffer(0)]],
                                     device const half* k_idx [[buffer(1)]],
                                     device const float* weight [[buffer(2)]],
                                     device const float* bias [[buffer(3)]],
                                     device half* k_idx_cache [[buffer(4)]],
                                     uint t [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    if (t >= p.T) return;
    uint D = p.head_dim;
    threadgroup float sm_red[4];
    bool active = (tid < D);
    uint64_t in_off = uint64_t(t) * uint64_t(D) + uint64_t(tid);
    float x = active ? float(k_idx[in_off]) : 0.0f;

    float sum = mchk_block_reduce_sum(x, tid, 128u, sm_red);
    float mean = sum / float(D);
    float diff = active ? (x - mean) : 0.0f;
    float vsum = mchk_block_reduce_sum(diff * diff, tid, 128u, sm_red);
    float var = vsum / float(D);
    if (active) {
        float inv = rsqrt(var + p.norm_eps);
        float y = diff * inv * weight[tid] + bias[tid];
        uint64_t pos = uint64_t(p.seq_offset) + uint64_t(t);
        k_idx_cache[pos * uint64_t(D) + uint64_t(tid)] = half(y);
    }
}

// ---------------------------------------------------------------------------
// Lightning indexer scores + exact top-K selection
// ---------------------------------------------------------------------------
static inline bool mchk_score_better(float sa, int32_t ia, float sb, int32_t ib) {
    return (sa > sb) || (sa == sb && ia < ib);
}

kernel void dsa_indexer_topk(constant DsaIndexerParams& p [[buffer(0)]],
                             device const half* q_idx [[buffer(1)]],
                             device const half* k_idx_cache [[buffer(2)]],
                             device const float* w_proj [[buffer(3)]],
                             device int32_t* topk_indices [[buffer(4)]],
                             uint t [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint kMaxQ = 512u;
    constexpr uint kMaxTopk = 2048u;
    threadgroup half sm_q[kMaxQ];
    threadgroup float sm_w[4];
    threadgroup float sm_hscore[kMaxTopk];
    threadgroup int32_t sm_hidx[kMaxTopk];
    threadgroup float sm_chunk[8];

    if (t >= p.T) return;
    uint n_heads = p.n_heads;
    uint D = p.head_dim;
    uint topk = p.topk;
    uint total_q = n_heads * D;

    // Stage q_idx row and scaled head weights
    for (uint i = tid; i < total_q; i += 256u) {
        sm_q[i] = q_idx[uint64_t(t) * uint64_t(total_q) + uint64_t(i)];
    }
    if (tid < n_heads && tid < 4u) {
        sm_w[tid] = w_proj[uint64_t(t) * uint64_t(n_heads) + uint64_t(tid)] * p.w_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint count = p.seq_offset + t + 1u;
    uint64_t out_row = uint64_t(t) * uint64_t(topk);

    if (count <= topk) {
        for (uint r = tid; r < topk; r += 256u) {
            topk_indices[out_row + uint64_t(r)] = (r < count) ? int32_t(r) : int32_t(-1);
        }
        return;
    }

    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    int32_t hs = 0;

    for (uint j_base = 0u; j_base < count; j_base += 8u) {
        uint j = j_base + warp;
        if (j < count) {
            float total = 0.0f;
            for (uint h = 0u; h < n_heads; ++h) {
                float part = 0.0f;
                for (uint d = lane; d < D; d += 32u) {
                    float qv = float(sm_q[h * D + d]);
                    float kv = float(k_idx_cache[uint64_t(j) * uint64_t(D) + uint64_t(d)]);
                    part = fma(qv, kv, part);
                }
                float dot = simd_sum(part);
                if (lane == 0u) {
                    total = fma(sm_w[h], max(0.0f, dot), total);
                }
            }
            if (lane == 0u) sm_chunk[warp] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            for (uint w = 0u; w < 8u; ++w) {
                uint jj = j_base + w;
                if (jj >= count) break;
                float sc = sm_chunk[w];
                int32_t id = int32_t(jj);
                if (hs < int32_t(topk)) {
                    int32_t i = hs;
                    ++hs;
                    while (i > 0) {
                        int32_t par = (i - 1) >> 1;
                        if (!mchk_score_better(sm_hscore[par], sm_hidx[par], sc, id)) break;
                        sm_hscore[i] = sm_hscore[par];
                        sm_hidx[i] = sm_hidx[par];
                        i = par;
                    }
                    sm_hscore[i] = sc;
                    sm_hidx[i] = id;
                } else {
                    if (mchk_score_better(sc, id, sm_hscore[0], sm_hidx[0])) {
                        int32_t i = 0;
                        int32_t n = int32_t(topk);
                        while (true) {
                            int32_t l = 2 * i + 1;
                            if (l >= n) break;
                            int32_t r = l + 1;
                            int32_t c = l;
                            if (r < n) {
                                // pick the worse child (lower score, tie larger id)
                                if (mchk_score_better(sm_hscore[r], sm_hidx[r],
                                                      sm_hscore[l], sm_hidx[l])) {
                                    c = l;
                                } else {
                                    c = r;
                                }
                            }
                            if (mchk_score_better(sc, id, sm_hscore[c], sm_hidx[c])) {
                                sm_hscore[i] = sm_hscore[c];
                                sm_hidx[i] = sm_hidx[c];
                                i = c;
                            } else {
                                break;
                            }
                        }
                        sm_hscore[i] = sc;
                        sm_hidx[i] = id;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Bitonic sort descending by score (tie: smaller index first)
    uint Np = 1u;
    while (Np < topk) Np <<= 1u;
    for (uint r = topk + tid; r < Np; r += 256u) {
        sm_hscore[r] = -INFINITY;
        sm_hidx[r] = int32_t(-1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= Np; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint i = tid; i < Np; i += 256u) {
                uint ixj = i ^ j;
                if (ixj > i) {
                    float sa = sm_hscore[i], sb = sm_hscore[ixj];
                    int32_t ia = sm_hidx[i], ib = sm_hidx[ixj];
                    bool ab = mchk_score_better(sa, ia, sb, ib);
                    bool desc_block = ((i & k) == 0u);
                    bool do_swap = desc_block ? (!ab) : ab;
                    if (do_swap) {
                        sm_hscore[i] = sb; sm_hidx[i] = ib;
                        sm_hscore[ixj] = sa; sm_hidx[ixj] = ia;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint r = tid; r < topk; r += 256u) {
        topk_indices[out_row + uint64_t(r)] = sm_hidx[r];
    }
}

// ---------------------------------------------------------------------------
// Warp-per-head ZERO-BARRIER sparse/full causal NoPE MQA attention (FP32 online softmax)
// Grid: (ceil(num_heads/4), T, 1), threads = 128 (4 warps = 4 heads/TG)
// Supports any head_dim <= 256 (fast half4 path for D == 256).
// ---------------------------------------------------------------------------
kernel void dsa_sparse_mqa_fwd(constant DsaAttnParams& p [[buffer(0)]],
                               device const half* q [[buffer(1)]],
                               device const half* k_cache [[buffer(2)]],
                               device const half* v_cache [[buffer(3)]],
                               device const int32_t* topk_indices [[buffer(4)]],
                               device half* out [[buffer(5)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint head = tgid.x * 4u + warp;
    uint t = tgid.y;
    if (head >= p.num_heads || t >= p.T) return;

    uint H = p.num_heads;
    uint D = p.head_dim;
    uint q_stride = (p.pad0 != 0u) ? p.pad0 : (H * D);
    uint64_t pos = uint64_t(p.seq_offset) + uint64_t(t);
    uint64_t qbase = uint64_t(t) * uint64_t(q_stride) + uint64_t(head) * uint64_t(D);
    uint nkeys = (p.use_sparse != 0u) ? p.topk : uint(pos + 1ull);
    float scale = p.scale;

    if (D == 256u) {
        // Fast path: 32 lanes x 8 elems (2 half4s) = 256, ZERO barriers!
        uint d_off = lane * 8u;
        device const half4* qp = reinterpret_cast<device const half4*>(q + qbase + d_off);
        float4 q0 = float4(qp[0]);
        float4 q1 = float4(qp[1]);
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float m = -INFINITY;
        float l = 0.0f;

        if (p.use_sparse == 0u) {
            for (uint j = 0u; j < nkeys; ++j) {
                uint64_t jbase = uint64_t(j) * 256ull + d_off;
                device const half4* kp = reinterpret_cast<device const half4*>(k_cache + jbase);
                device const half4* vp = reinterpret_cast<device const half4*>(v_cache + jbase);
                float part = dot(q0, float4(kp[0])) + dot(q1, float4(kp[1]));
                float score = simd_sum(part) * scale;
                float new_m = max(m, score);
                float alpha = exp(m - new_m);
                float prob = exp(score - new_m);
                l = fma(l, alpha, prob);
                acc0 = fma(float4(vp[0]), float4(prob), acc0 * alpha);
                acc1 = fma(float4(vp[1]), float4(prob), acc1 * alpha);
                m = new_m;
            }
        } else {
            uint64_t idx_row = uint64_t(t) * uint64_t(p.topk);
            for (uint kk = 0u; kk < nkeys; ++kk) {
                int64_t j = int64_t(topk_indices[idx_row + kk]);
                if (j < 0 || j > int64_t(pos)) continue;
                uint64_t jbase = uint64_t(j) * 256ull + d_off;
                device const half4* kp = reinterpret_cast<device const half4*>(k_cache + jbase);
                device const half4* vp = reinterpret_cast<device const half4*>(v_cache + jbase);
                float part = dot(q0, float4(kp[0])) + dot(q1, float4(kp[1]));
                float score = simd_sum(part) * scale;
                float new_m = max(m, score);
                float alpha = exp(m - new_m);
                float prob = exp(score - new_m);
                l = fma(l, alpha, prob);
                acc0 = fma(float4(vp[0]), float4(prob), acc0 * alpha);
                acc1 = fma(float4(vp[1]), float4(prob), acc1 * alpha);
                m = new_m;
            }
        }
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        uint64_t outbase = (uint64_t(t) * uint64_t(H) + uint64_t(head)) * 256ull + d_off;
        device half4* op = reinterpret_cast<device half4*>(out + outbase);
        op[0] = half4(acc0 * inv_l);
        op[1] = half4(acc1 * inv_l);
        return;
    }

    // Generic fallback for D != 256 (e.g., tiny model D = 32..128)
    float qv[8];
    float acc[8];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        qv[r] = (d < D) ? float(q[qbase + d]) : 0.0f;
        acc[r] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;
    for (uint kk = 0u; kk < nkeys; ++kk) {
        int64_t j = (p.use_sparse != 0u)
                        ? int64_t(topk_indices[uint64_t(t) * uint64_t(p.topk) + kk])
                        : int64_t(kk);
        if (j < 0 || j > int64_t(pos)) continue;
        uint64_t jbase = uint64_t(j) * uint64_t(D);
        float part = 0.0f;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < D) part = fma(qv[r], float(k_cache[jbase + d]), part);
        }
        float score = simd_sum(part) * scale;
        float new_m = max(m, score);
        float alpha = exp(m - new_m);
        float prob = exp(score - new_m);
        l = fma(l, alpha, prob);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < D) acc[r] = fma(prob, float(v_cache[jbase + d]), acc[r] * alpha);
        }
        m = new_m;
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint64_t outbase = (uint64_t(t) * uint64_t(H) + uint64_t(head)) * uint64_t(D);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        if (d < D) out[outbase + d] = half(acc[r] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// Split-K FlashDecoding for MQA (T <= 8, D == 256): 16 splits x 16 heads = 256 TGs!
// Stage 1: dsa_mqa_decode_splitk
//   p.pad1 = num_splits (e.g. 16)
//   Grid: (num_heads, num_splits, T), threads = 32 (1 warp/TG, ZERO barriers!)
// ---------------------------------------------------------------------------
kernel void dsa_mqa_decode_splitk(constant DsaAttnParams& p [[buffer(0)]],
                                  device const half* q [[buffer(1)]],
                                  device const half* k_cache [[buffer(2)]],
                                  device const half* v_cache [[buffer(3)]],
                                  device const int32_t* topk_indices [[buffer(4)]],
                                  device float* out_part [[buffer(5)]],
                                  device float* m_part [[buffer(6)]],
                                  device float* l_part [[buffer(7)]],
                                  uint3 tgid [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]]) {
    uint head = tgid.x;
    uint split = tgid.y;
    uint t = tgid.z;
    uint NS = p.pad1;
    uint H = p.num_heads;
    if (head >= H || split >= NS || t >= p.T) return;

    uint q_stride = (p.pad0 != 0u) ? p.pad0 : (H * 256u);
    uint64_t pos = uint64_t(p.seq_offset) + uint64_t(t);
    uint nkeys = (p.use_sparse != 0u) ? p.topk : uint(pos + 1ull);
    uint chunk = (nkeys + NS - 1u) / NS;
    uint k_start = split * chunk;
    uint k_end = min(nkeys, k_start + chunk);

    uint64_t meta_idx = (uint64_t(t) * H + head) * NS + split;
    uint d_off = lane * 8u;
    uint64_t out_off = meta_idx * 256ull + d_off;

    if (k_start >= k_end) {
        if (lane == 0u) {
            m_part[meta_idx] = -INFINITY;
            l_part[meta_idx] = 0.0f;
        }
        device float4* op = reinterpret_cast<device float4*>(out_part + out_off);
        op[0] = float4(0.0f);
        op[1] = float4(0.0f);
        return;
    }

    uint64_t qbase = uint64_t(t) * uint64_t(q_stride) + uint64_t(head) * 256ull + d_off;
    device const half4* qp = reinterpret_cast<device const half4*>(q + qbase);
    float4 q0 = float4(qp[0]);
    float4 q1 = float4(qp[1]);
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;
    float scale = p.scale;

    if (p.use_sparse == 0u) {
        for (uint j = k_start; j < k_end; ++j) {
            uint64_t jbase = uint64_t(j) * 256ull + d_off;
            device const half4* kp = reinterpret_cast<device const half4*>(k_cache + jbase);
            device const half4* vp = reinterpret_cast<device const half4*>(v_cache + jbase);
            float part = dot(q0, float4(kp[0])) + dot(q1, float4(kp[1]));
            float score = simd_sum(part) * scale;
            float new_m = max(m, score);
            float alpha = exp(m - new_m);
            float prob = exp(score - new_m);
            l = fma(l, alpha, prob);
            acc0 = fma(float4(vp[0]), float4(prob), acc0 * alpha);
            acc1 = fma(float4(vp[1]), float4(prob), acc1 * alpha);
            m = new_m;
        }
    } else {
        uint64_t idx_row = uint64_t(t) * uint64_t(p.topk);
        for (uint kk = k_start; kk < k_end; ++kk) {
            int64_t j = int64_t(topk_indices[idx_row + kk]);
            if (j < 0 || j > int64_t(pos)) continue;
            uint64_t jbase = uint64_t(j) * 256ull + d_off;
            device const half4* kp = reinterpret_cast<device const half4*>(k_cache + jbase);
            device const half4* vp = reinterpret_cast<device const half4*>(v_cache + jbase);
            float part = dot(q0, float4(kp[0])) + dot(q1, float4(kp[1]));
            float score = simd_sum(part) * scale;
            float new_m = max(m, score);
            float alpha = exp(m - new_m);
            float prob = exp(score - new_m);
            l = fma(l, alpha, prob);
            acc0 = fma(float4(vp[0]), float4(prob), acc0 * alpha);
            acc1 = fma(float4(vp[1]), float4(prob), acc1 * alpha);
            m = new_m;
        }
    }

    if (lane == 0u) {
        m_part[meta_idx] = m;
        l_part[meta_idx] = l;
    }
    device float4* op = reinterpret_cast<device float4*>(out_part + out_off);
    op[0] = acc0;
    op[1] = acc1;
}

// Stage 2: dsa_mqa_decode_combine
// Grid: (num_heads, T, 1), threads = 32 (1 warp/head, ZERO barriers!)
kernel void dsa_mqa_decode_combine(constant DsaAttnParams& p [[buffer(0)]],
                                   device const float* out_part [[buffer(1)]],
                                   device const float* m_part [[buffer(2)]],
                                   device const float* l_part [[buffer(3)]],
                                   device half* out [[buffer(4)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    uint head = tgid.x;
    uint t = tgid.y;
    uint H = p.num_heads;
    uint NS = p.pad1;
    if (head >= H || t >= p.T) return;

    uint64_t base_meta = (uint64_t(t) * H + head) * NS;
    float m_max = -INFINITY;
    for (uint s = 0u; s < NS; ++s) {
        m_max = max(m_max, m_part[base_meta + s]);
    }
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float l_tot = 0.0f;
    uint d_off = lane * 8u;
    for (uint s = 0u; s < NS; ++s) {
        float ls = l_part[base_meta + s];
        if (ls <= 0.0f) continue;
        float w = exp(m_part[base_meta + s] - m_max);
        l_tot += ls * w;
        device const float4* sp = reinterpret_cast<device const float4*>(
            out_part + (base_meta + s) * 256ull + d_off);
        acc0 = fma(sp[0], float4(w), acc0);
        acc1 = fma(sp[1], float4(w), acc1);
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    uint64_t outbase = (uint64_t(t) * H + head) * 256ull + d_off;
    device half4* op = reinterpret_cast<device half4*>(out + outbase);
    op[0] = half4(acc0 * inv_l);
    op[1] = half4(acc1 * inv_l);
}

// ============================================================================
// PARALLEL GPU LIGHTNING INDEXER (4K / 32K / 128K Long-Context Fast Path)
//   Stage 1a: dsa_indexer_scores_nax    (T >= 8, M5 NAX FP16 32x64x128 matmul2d!)
//   Stage 1b: dsa_indexer_scores_smallm (T < 8, 8 warps/TG full GPU saturation!)
//   Stage 2 : dsa_indexer_radix_topk    (2-pass 11-bit parallel radix select, 0 heap!)
// ============================================================================

static inline uint mchk_float_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f; // canonicalize -0.0f -> +0.0f
    uint u = as_type<uint>(f);
    uint mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// Stage 1a: M5 NAX FP16 32x64x128 Indexer Scores (n_heads <= 4, head_dim == 128)
// Reads K[64, 128] ONCE into threadgroup memory for all 4 heads & all 32 queries!
// Grid: (ceil(total_len/64), ceil(T/32), 1), threads = 128 (execution_simdgroups<4>)
kernel void dsa_indexer_scores_nax(constant DsaIndexerParams& p [[buffer(0)]],
                                   device const half* q_idx [[buffer(1)]],
                                   device const half* k_idx_cache [[buffer(2)]],
                                   device const float* w_proj [[buffer(3)]],
                                   device uint32_t* scores [[buffer(4)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint t0 = tgid.y * 32u;
    uint j0 = tgid.x * 64u;
    uint T = p.T;
    uint total_len = p.total_len;
    if (t0 >= T || j0 >= total_len) return;

    // Early causal skip: entire 32x64 block is strictly above the causal diagonal!
    uint max_causal_j = p.seq_offset + min(T - 1u, t0 + 31u);
    if (j0 > max_causal_j) return;

    threadgroup half smK[64 * 128];   // 16 KB (loaded ONCE for all 4 heads!)
    threadgroup half smQ[32 * 128];   // 8 KB
    threadgroup float smW[32 * 4];    // 0.5 KB

    uint n_heads = p.n_heads;
    // Load scaled w_proj[32, 4]
    if (tid < 128u) {
        uint lm = tid >> 2u;
        uint h = tid & 3u;
        uint gt = t0 + lm;
        smW[tid] = (gt < T && h < n_heads)
                       ? (w_proj[uint64_t(gt) * n_heads + h] * p.w_scale)
                       : 0.0f;
    }

    // Load K_idx[j0..j0+63, 0..127] as 16 half4 loads per thread (64 * 32 = 2048 half4s / 128 = 16)
    uint k_row0 = tid >> 5u;      // 0..3
    uint k_col4 = tid & 31u;      // 0..31 (x4 = 0..124)
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 16u; ++s) {
        uint r = s * 4u + k_row0;
        uint gj = j0 + r;
        half4 kv = (gj < total_len)
                       ? *reinterpret_cast<device const half4*>(k_idx_cache + uint64_t(gj) * 128ull + k_col4 * 4u)
                       : half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(smK + r * 128u + k_col4 * 4u) = kv;
    }

    constexpr auto desc = matmul2d_descriptor(32, 64, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>
        tQ(smQ, extents<int32_t, 128, 32>());
    tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>
        tK(smK, extents<int32_t, 128, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();

    float tot[16];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) tot[i] = 0.0f;

    uint64_t q_stride = uint64_t(n_heads) * 128ull;
    for (uint h = 0u; h < n_heads; ++h) {
        // Load Q_idx[t0..t0+31, h, 0..127] (32 * 32 = 1024 half4s / 128 = 8 per thread)
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) {
            uint r = s * 4u + k_row0;
            uint gt = t0 + r;
            half4 qv = (gt < T)
                           ? *reinterpret_cast<device const half4*>(
                                 q_idx + uint64_t(gt) * q_stride + uint64_t(h) * 128ull + k_col4 * 4u)
                           : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(smQ + r * 128u + k_col4 * 4u) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tQ, tK, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint lm = uint(idx[1]);
                tot[i] = fma(smW[lm * 4u + h], max(0.0f, cT[i]), tot[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint t = t0 + uint(idx[1]);
            uint j = j0 + uint(idx[0]);
            if (t < T && j <= p.seq_offset + t) {
                scores[uint64_t(t) * uint64_t(total_len) + uint64_t(j)] = mchk_float_to_ordered_u32(tot[i]);
            }
        }
    }
}

// Stage 1b: Parallel Small-M Indexer Scores (T < 8 decode at ctx > 2048!)
// Grid: (ceil(total_len/8), T, 1), threads = 256 (8 warps = 8 keys/TG, 0 barriers!)
kernel void dsa_indexer_scores_smallm(constant DsaIndexerParams& p [[buffer(0)]],
                                      device const half* q_idx [[buffer(1)]],
                                      device const half* k_idx_cache [[buffer(2)]],
                                      device const float* w_proj [[buffer(3)]],
                                      device uint32_t* scores [[buffer(4)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    uint t = tgid.y;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint j = tgid.x * 8u + warp;
    if (t >= p.T) return;
    uint count = p.seq_offset + t + 1u;
    if (j >= count) return;

    uint n_heads = p.n_heads;
    float4 kv = float4(*reinterpret_cast<device const half4*>(k_idx_cache + uint64_t(j) * 128ull + lane * 4u));
    uint64_t q_row = uint64_t(t) * uint64_t(n_heads) * 128ull;
    float total = 0.0f;
    for (uint h = 0u; h < n_heads; ++h) {
        float4 qv = float4(*reinterpret_cast<device const half4*>(q_idx + q_row + uint64_t(h) * 128ull + lane * 4u));
        float d = simd_sum(dot(qv, kv));
        if (lane == 0u) {
            float wh = w_proj[uint64_t(t) * n_heads + h] * p.w_scale;
            total = fma(wh, max(0.0f, d), total);
        }
    }
    if (lane == 0u) {
        scores[uint64_t(t) * uint64_t(p.total_len) + uint64_t(j)] = mchk_float_to_ordered_u32(total);
    }
}

// Helper: parallel descending prefix sum over 2048-bin histogram to find exact threshold bin!
static inline uint radix_find_threshold_bin(threadgroup atomic_uint* sm_hist,
                                            threadgroup uint* sm_wsum,
                                            threadgroup uint& sm_found,
                                            uint target,
                                            uint tid) {
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint my_sum = 0u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        my_sum += atomic_load_explicit(&sm_hist[2047u - (tid * 8u + k)], memory_order_relaxed);
    }
    uint w_excl = simd_prefix_exclusive_sum(my_sum);
    if (lane == 31u) sm_wsum[warp] = w_excl + my_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        uint v = (lane < 8u) ? sm_wsum[lane] : 0u;
        uint pe = simd_prefix_exclusive_sum(v);
        if (lane < 8u) sm_wsum[lane] = pe;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = sm_wsum[warp] + w_excl;
    if (base < target && base + my_sum >= target) {
        uint acc = base;
        for (uint k = 0u; k < 8u; ++k) {
            uint bin = 2047u - (tid * 8u + k);
            uint c = atomic_load_explicit(&sm_hist[bin], memory_order_relaxed);
            if (acc + c >= target) {
                sm_found = bin;
                break;
            }
            acc += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm_found;
}

// Stage 2: 100% Parallel 2-Pass 11-bit Radix Top-K Selection (22-bit IEEE-754 resolution!)
// ZERO serial thread-0 heap, ZERO 2048 bitonic sort!
// Grid: (T, 1, 1), threads = 256
kernel void dsa_indexer_radix_topk(constant DsaIndexerParams& p [[buffer(0)]],
                                   device const uint32_t* scores [[buffer(1)]],
                                   device int32_t* topk_indices [[buffer(2)]],
                                   uint t [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    if (t >= p.T) return;
    uint topk = p.topk;
    uint count = p.seq_offset + t + 1u;
    uint64_t out_row = uint64_t(t) * uint64_t(topk);

    if (count <= topk) {
        for (uint r = tid; r < topk; r += 256u) {
            topk_indices[out_row + uint64_t(r)] = (r < count) ? int32_t(r) : int32_t(-1);
        }
        return;
    }

    threadgroup atomic_uint sm_hist[2048];
    threadgroup atomic_uint sm_out_cnt;
    threadgroup uint sm_wsum[8];
    threadgroup uint sm_found;

    uint64_t row = uint64_t(t) * uint64_t(p.total_len);

    // Pass 1: top 11 bits (key >> 21)
    for (uint i = tid; i < 2048u; i += 256u) {
        atomic_store_explicit(&sm_hist[i], 0u, memory_order_relaxed);
    }
    if (tid == 0u) atomic_store_explicit(&sm_out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = tid; j < count; j += 256u) {
        uint h1 = scores[row + uint64_t(j)] >> 21u;
        atomic_fetch_add_explicit(&sm_hist[h1], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint b1 = radix_find_threshold_bin(sm_hist, sm_wsum, sm_found, topk, tid);

    // Pass 2: emit strictly > b1 and histogram next 11 bits for == b1
    for (uint i = tid; i < 2048u; i += 256u) {
        atomic_store_explicit(&sm_hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = tid; j < count; j += 256u) {
        uint k = scores[row + uint64_t(j)];
        uint h1 = k >> 21u;
        if (h1 > b1) {
            uint pos = atomic_fetch_add_explicit(&sm_out_cnt, 1u, memory_order_relaxed);
            if (pos < topk) topk_indices[out_row + uint64_t(pos)] = int32_t(j);
        } else if (h1 == b1) {
            uint h2 = (k >> 10u) & 2047u;
            atomic_fetch_add_explicit(&sm_hist[h2], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint emitted = atomic_load_explicit(&sm_out_cnt, memory_order_relaxed);
    if (emitted >= topk) return;
    uint rem = topk - emitted;

    uint b2 = radix_find_threshold_bin(sm_hist, sm_wsum, sm_found, rem, tid);

    // Pass 3a: emit h1 == b1 && h2 > b2
    for (uint j = tid; j < count; j += 256u) {
        uint k = scores[row + uint64_t(j)];
        if ((k >> 21u) == b1 && ((k >> 10u) & 2047u) > b2) {
            uint pos = atomic_fetch_add_explicit(&sm_out_cnt, 1u, memory_order_relaxed);
            if (pos < topk) topk_indices[out_row + uint64_t(pos)] = int32_t(j);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3b: tie-fill h1 == b1 && h2 == b2 up to topk
    if (atomic_load_explicit(&sm_out_cnt, memory_order_relaxed) < topk) {
        for (uint j = tid; j < count; j += 256u) {
            uint k = scores[row + uint64_t(j)];
            if ((k >> 21u) == b1 && ((k >> 10u) & 2047u) == b2) {
                uint pos = atomic_fetch_add_explicit(&sm_out_cnt, 1u, memory_order_relaxed);
                if (pos < topk) topk_indices[out_row + uint64_t(pos)] = int32_t(j);
            }
        }
    }
}

// ============================================================================
// PAGED INT8 KV CACHE (Per-Block-32 FP16 Scales, D == 256 MQA, 64 tok/page)
//   Halves KV memory (1.56 GB -> 0.87 GB @ 128K) & halves long-ctx KV reads!
// ============================================================================

// Quantize and write K/V [T, 256] into paged INT8 KV cache + [max_seq, 8] half scales.
// Grid: (T, 1, 1), threads = 256 (8 warps = 8 blocks of 32 dims, ZERO barriers!)
kernel void dsa_kv_write_i8(constant DsaAttnParams& p [[buffer(0)]],
                            device const half* k_in [[buffer(1)]],
                            device const half* v_in [[buffer(2)]],
                            device int8_t* k_cache [[buffer(3)]],
                            device int8_t* v_cache [[buffer(4)]],
                            device half* k_scales [[buffer(5)]],
                            device half* v_scales [[buffer(6)]],
                            uint t [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    if (t >= p.T) return;
    uint warp = tid >> 5u;   // block 0..7
    uint lane = tid & 31u;   // elem 0..31 within block
    uint d = tid;            // 0..255
    uint64_t stride = (p.pad0 != 0u) ? uint64_t(p.pad0) : 256ull;
    uint64_t pos = uint64_t(p.seq_offset) + uint64_t(t);
    uint64_t ps = (p.page_size != 0u) ? uint64_t(p.page_size) : 64ull;
    uint64_t page = pos / ps;
    uint64_t off = pos % ps;
    uint64_t cache_pos = page * ps + off;
    uint64_t cache_idx = cache_pos * 256ull + uint64_t(d);
    uint64_t sc_idx = cache_pos * 8ull + uint64_t(warp);

    float kv = float(k_in[uint64_t(t) * stride + uint64_t(d)]);
    float kamax = simd_max(abs(kv));
    float ksc = (kamax > 0.0f) ? (kamax / 127.0f) : 0.0f;
    float kinv = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
    k_cache[cache_idx] = int8_t(clamp(int(rint(kv * kinv)), -127, 127));
    if (lane == 0u) k_scales[sc_idx] = half(ksc);

    float vv = float(v_in[uint64_t(t) * stride + uint64_t(d)]);
    float vamax = simd_max(abs(vv));
    float vsc = (vamax > 0.0f) ? (vamax / 127.0f) : 0.0f;
    float vinv = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
    v_cache[cache_idx] = int8_t(clamp(int(rint(vv * vinv)), -127, 127));
    if (lane == 0u) v_scales[sc_idx] = half(vsc);
}

// Warp-per-head ZERO-BARRIER INT8-KV sparse/full causal NoPE MQA attention (D == 256)
// Grid: (ceil(num_heads/4), T, 1), threads = 128
kernel void dsa_sparse_mqa_fwd_i8(constant DsaAttnParams& p [[buffer(0)]],
                                  device const half* q [[buffer(1)]],
                                  device const int8_t* k_cache [[buffer(2)]],
                                  device const int8_t* v_cache [[buffer(3)]],
                                  device const half* k_scales [[buffer(4)]],
                                  device const half* v_scales [[buffer(5)]],
                                  device const int32_t* topk_indices [[buffer(6)]],
                                  device half* out [[buffer(7)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint head = tgid.x * 4u + warp;
    uint t = tgid.y;
    if (head >= p.num_heads || t >= p.T) return;

    uint H = p.num_heads;
    uint q_stride = (p.pad0 != 0u) ? p.pad0 : (H * 256u);
    uint64_t pos = uint64_t(p.seq_offset) + uint64_t(t);
    uint64_t qbase = uint64_t(t) * uint64_t(q_stride) + uint64_t(head) * 256ull;
    uint nkeys = (p.use_sparse != 0u) ? p.topk : uint(pos + 1ull);
    float scale = p.scale;

    uint d_off = lane * 8u;
    uint blk = lane >> 2u; // 0..7 (exact 32-elem block!)
    device const half4* qp = reinterpret_cast<device const half4*>(q + qbase + d_off);
    float4 q0 = float4(qp[0]);
    float4 q1 = float4(qp[1]);
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    if (p.use_sparse == 0u) {
        for (uint j = 0u; j < nkeys; ++j) {
            uint64_t jbase = uint64_t(j) * 256ull + d_off;
            uint2 kw = *reinterpret_cast<device const uint2*>(k_cache + jbase);
            uint2 vw = *reinterpret_cast<device const uint2*>(v_cache + jbase);
            float ksc = float(k_scales[uint64_t(j) * 8ull + blk]);
            float vsc = float(v_scales[uint64_t(j) * 8ull + blk]);
            float part = (dot(q0, float4(as_type<char4>(kw.x))) + dot(q1, float4(as_type<char4>(kw.y)))) * ksc;
            float score = simd_sum(part) * scale;
            float new_m = max(m, score);
            float alpha = exp(m - new_m);
            float prob = exp(score - new_m);
            l = fma(l, alpha, prob);
            float pv = prob * vsc;
            acc0 = fma(float4(as_type<char4>(vw.x)), float4(pv), acc0 * alpha);
            acc1 = fma(float4(as_type<char4>(vw.y)), float4(pv), acc1 * alpha);
            m = new_m;
        }
    } else {
        uint64_t idx_row = uint64_t(t) * uint64_t(p.topk);
        for (uint kk = 0u; kk < nkeys; ++kk) {
            int64_t j = int64_t(topk_indices[idx_row + kk]);
            if (j < 0 || j > int64_t(pos)) continue;
            uint64_t jbase = uint64_t(j) * 256ull + d_off;
            uint2 kw = *reinterpret_cast<device const uint2*>(k_cache + jbase);
            uint2 vw = *reinterpret_cast<device const uint2*>(v_cache + jbase);
            float ksc = float(k_scales[uint64_t(j) * 8ull + blk]);
            float vsc = float(v_scales[uint64_t(j) * 8ull + blk]);
            float part = (dot(q0, float4(as_type<char4>(kw.x))) + dot(q1, float4(as_type<char4>(kw.y)))) * ksc;
            float score = simd_sum(part) * scale;
            float new_m = max(m, score);
            float alpha = exp(m - new_m);
            float prob = exp(score - new_m);
            l = fma(l, alpha, prob);
            float pv = prob * vsc;
            acc0 = fma(float4(as_type<char4>(vw.x)), float4(pv), acc0 * alpha);
            acc1 = fma(float4(as_type<char4>(vw.y)), float4(pv), acc1 * alpha);
            m = new_m;
        }
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint64_t outbase = (uint64_t(t) * uint64_t(H) + uint64_t(head)) * 256ull + d_off;
    device half4* op = reinterpret_cast<device half4*>(out + outbase);
    op[0] = half4(acc0 * inv_l);
    op[1] = half4(acc1 * inv_l);
}

// Split-K FlashDecoding Stage 1 for Paged INT8 KV Cache (T <= 8, D == 256)
// Grid: (num_heads, num_splits, T), threads = 32 (1 warp/TG, ZERO barriers!)
kernel void dsa_mqa_decode_splitk_i8(constant DsaAttnParams& p [[buffer(0)]],
                                     device const half* q [[buffer(1)]],
                                     device const int8_t* k_cache [[buffer(2)]],
                                     device const int8_t* v_cache [[buffer(3)]],
                                     device const half* k_scales [[buffer(4)]],
                                     device const half* v_scales [[buffer(5)]],
                                     device const int32_t* topk_indices [[buffer(6)]],
                                     device float* out_part [[buffer(7)]],
                                     device float* m_part [[buffer(8)]],
                                     device float* l_part [[buffer(9)]],
                                     uint3 tgid [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_threadgroup]]) {
    uint head = tgid.x;
    uint split = tgid.y;
    uint t = tgid.z;
    uint NS = p.pad1;
    uint H = p.num_heads;
    if (head >= H || split >= NS || t >= p.T) return;

    uint q_stride = (p.pad0 != 0u) ? p.pad0 : (H * 256u);
    uint64_t pos = uint64_t(p.seq_offset) + uint64_t(t);
    uint nkeys = (p.use_sparse != 0u) ? p.topk : uint(pos + 1ull);
    uint chunk = (nkeys + NS - 1u) / NS;
    uint k_start = split * chunk;
    uint k_end = min(nkeys, k_start + chunk);

    uint64_t meta_idx = (uint64_t(t) * H + head) * NS + split;
    uint d_off = lane * 8u;
    uint blk = lane >> 2u;
    uint64_t out_off = meta_idx * 256ull + d_off;

    if (k_start >= k_end) {
        if (lane == 0u) {
            m_part[meta_idx] = -INFINITY;
            l_part[meta_idx] = 0.0f;
        }
        device float4* op = reinterpret_cast<device float4*>(out_part + out_off);
        op[0] = float4(0.0f);
        op[1] = float4(0.0f);
        return;
    }

    uint64_t qbase = uint64_t(t) * uint64_t(q_stride) + uint64_t(head) * 256ull + d_off;
    device const half4* qp = reinterpret_cast<device const half4*>(q + qbase);
    float4 q0 = float4(qp[0]);
    float4 q1 = float4(qp[1]);
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;
    float scale = p.scale;

    if (p.use_sparse == 0u) {
        for (uint j = k_start; j < k_end; ++j) {
            uint64_t jbase = uint64_t(j) * 256ull + d_off;
            uint2 kw = *reinterpret_cast<device const uint2*>(k_cache + jbase);
            uint2 vw = *reinterpret_cast<device const uint2*>(v_cache + jbase);
            float ksc = float(k_scales[uint64_t(j) * 8ull + blk]);
            float vsc = float(v_scales[uint64_t(j) * 8ull + blk]);
            float part = (dot(q0, float4(as_type<char4>(kw.x))) + dot(q1, float4(as_type<char4>(kw.y)))) * ksc;
            float score = simd_sum(part) * scale;
            float new_m = max(m, score);
            float alpha = exp(m - new_m);
            float prob = exp(score - new_m);
            l = fma(l, alpha, prob);
            float pv = prob * vsc;
            acc0 = fma(float4(as_type<char4>(vw.x)), float4(pv), acc0 * alpha);
            acc1 = fma(float4(as_type<char4>(vw.y)), float4(pv), acc1 * alpha);
            m = new_m;
        }
    } else {
        uint64_t idx_row = uint64_t(t) * uint64_t(p.topk);
        for (uint kk = k_start; kk < k_end; ++kk) {
            int64_t j = int64_t(topk_indices[idx_row + kk]);
            if (j < 0 || j > int64_t(pos)) continue;
            uint64_t jbase = uint64_t(j) * 256ull + d_off;
            uint2 kw = *reinterpret_cast<device const uint2*>(k_cache + jbase);
            uint2 vw = *reinterpret_cast<device const uint2*>(v_cache + jbase);
            float ksc = float(k_scales[uint64_t(j) * 8ull + blk]);
            float vsc = float(v_scales[uint64_t(j) * 8ull + blk]);
            float part = (dot(q0, float4(as_type<char4>(kw.x))) + dot(q1, float4(as_type<char4>(kw.y)))) * ksc;
            float score = simd_sum(part) * scale;
            float new_m = max(m, score);
            float alpha = exp(m - new_m);
            float prob = exp(score - new_m);
            l = fma(l, alpha, prob);
            float pv = prob * vsc;
            acc0 = fma(float4(as_type<char4>(vw.x)), float4(pv), acc0 * alpha);
            acc1 = fma(float4(as_type<char4>(vw.y)), float4(pv), acc1 * alpha);
            m = new_m;
        }
    }

    if (lane == 0u) {
        m_part[meta_idx] = m;
        l_part[meta_idx] = l;
    }
    device float4* op = reinterpret_cast<device float4*>(out_part + out_off);
    op[0] = acc0;
    op[1] = acc1;
}

// ============================================================================
// M5 NAX FLASH-MQA FOR PAGED INT8 KV CACHE (Prefill T > 8, H == 16, D == 256)
//   - 1 TG = 1 query token across ALL 16 MQA heads (16x amortized INT8 KV dequant!)
//   - QK: NAX matmul2d(16, 32, 256) FP16 -> FP32 scores
//   - Softmax: 1 warp per head, 32 keys/tile, exact FP32 online softmax
//   - PV: NAX matmul2d(16, 256, 32) FP16 -> FP32 acc (32 acc/thread, 27.3 KB smem)
// Grid: (T, 1, 1), threads = 128 (execution_simdgroups<4>)
// ============================================================================
kernel void dsa_sparse_mqa_nax_i8(constant DsaAttnParams& p [[buffer(0)]],
                                  device const half* q [[buffer(1)]],
                                  device const int8_t* k_cache [[buffer(2)]],
                                  device const int8_t* v_cache [[buffer(3)]],
                                  device const half* k_scales [[buffer(4)]],
                                  device const half* v_scales [[buffer(5)]],
                                  device const int32_t* topk_indices [[buffer(6)]],
                                  device half* out [[buffer(7)]],
                                  uint t [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    if (t >= p.T) return;

    threadgroup half smQ[16 * 256];    // 8 KB
    threadgroup half smKV[32 * 256];   // 16 KB (reused for K then V!)
    threadgroup half smP[16 * 32];     // 1 KB
    threadgroup float smS[16 * 32];    // 2 KB
    threadgroup int32_t sm_idx[32];    // 128 B
    threadgroup float sm_m[16];
    threadgroup float sm_l[16];
    threadgroup float sm_alpha[16];

    uint q_stride = (p.pad0 != 0u) ? p.pad0 : (16u * 256u);
    uint64_t pos = uint64_t(p.seq_offset) + uint64_t(t);
    uint nkeys = (p.use_sparse != 0u) ? p.topk : uint(pos + 1ull);
    float scale = p.scale;

    uint warp = tid >> 5u;   // 0..3
    uint lane = tid & 31u;   // 0..31
    uint d_off = lane * 8u;  // 0, 8, ..., 248
    uint blk = lane >> 2u;   // 0..7 (exact 32-elem INT8 scale block)

    // Load Q[t, 0..15, 0..255] into smQ[16 * 256] (4 warps x 4 heads = 16 heads)
    uint64_t q_row_base = uint64_t(t) * uint64_t(q_stride);
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        uint h = s * 4u + warp;
        device const half4* qp = reinterpret_cast<device const half4*>(q + q_row_base + uint64_t(h) * 256ull + d_off);
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(smQ + h * 256u + d_off);
        dst[0] = qp[0];
        dst[1] = qp[1];
    }
    if (tid < 16u) {
        sm_m[tid] = -INFINITY;
        sm_l[tid] = 0.0f;
        sm_alpha[tid] = 1.0f;
    }

    constexpr auto descQK = matmul2d_descriptor(16, 32, 256, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    tensor<threadgroup half, extents<int32_t, 256, 16>, tensor_inline>
        tQ(smQ, extents<int32_t, 256, 16>());
    tensor<threadgroup half, extents<int32_t, 256, 32>, tensor_inline>
        tK(smKV, extents<int32_t, 256, 32>());
    auto cQK = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();

    constexpr auto descPV = matmul2d_descriptor(16, 256, 32, false, false, false,
                                                matmul2d_descriptor::mode::multiply);
    matmul2d<descPV, execution_simdgroups<4>> opPV;
    tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>
        tP(smP, extents<int32_t, 32, 16>());
    tensor<threadgroup half, extents<int32_t, 256, 32>, tensor_inline>
        tV(smKV, extents<int32_t, 256, 32>());
    auto cPV = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cPV.get_capacity(); ++i) acc[i] = 0.0f;

    uint64_t idx_row = uint64_t(t) * uint64_t(p.topk);

    for (uint kk0 = 0u; kk0 < nkeys; kk0 += 32u) {
        if (tid < 32u) {
            uint kk = kk0 + tid;
            int32_t j = -1;
            if (kk < nkeys) {
                j = (p.use_sparse != 0u) ? topk_indices[idx_row + uint64_t(kk)] : int32_t(kk);
                if (j < 0 || uint64_t(j) > pos) j = -1;
            }
            sm_idx[tid] = j;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load & dequantize K[32, 256] INT8 -> smKV[32, 256] FP16 (amortized 16x across 16 heads!)
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) {
            uint r = s * 4u + warp;
            int32_t j = sm_idx[r];
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(smKV + r * 256u + d_off);
            if (j >= 0) {
                uint64_t jbase = uint64_t(uint32_t(j)) * 256ull + d_off;
                uint2 kw = *reinterpret_cast<device const uint2*>(k_cache + jbase);
                half ksc = k_scales[uint64_t(uint32_t(j)) * 8ull + blk];
                dst[0] = half4(as_type<char4>(kw.x)) * ksc;
                dst[1] = half4(as_type<char4>(kw.y)) * ksc;
            } else {
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Hardware NAX Q @ K^T [16, 256] x [32, 256]^T -> [16, 32]
        opQK.run(tQ, tK, cQK);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < cQK.get_capacity(); ++i) {
            if (cQK.is_valid_element(i)) {
                auto idx = cQK.get_multidimensional_index(i);
                uint h = uint(idx[1]);
                uint k_loc = uint(idx[0]);
                smS[h * 32u + k_loc] = (sm_idx[k_loc] >= 0) ? (cQK[i] * scale) : -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Exact FP32 online softmax over 32 keys per head (1 warp = 1 head, 4 heads/warp)
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            uint h = s * 4u + warp;
            float sc = smS[h * 32u + lane];
            float row_max = simd_max(sc);
            float old_m = sm_m[h];
            float new_m = max(old_m, row_max);
            float alpha = (old_m > -1e30f && new_m > -1e30f)
                              ? exp(old_m - new_m)
                              : ((old_m <= -1e30f && new_m > -1e30f) ? 0.0f : 1.0f);
            float prob = (sc > -1e30f && new_m > -1e30f) ? exp(sc - new_m) : 0.0f;
            float row_sum = simd_sum(prob);
            smP[h * 32u + lane] = half(prob);
            if (lane == 0u) {
                sm_m[h] = new_m;
                sm_l[h] = fma(sm_l[h], alpha, row_sum);
                sm_alpha[h] = alpha;
            }
        }

        // Load & dequantize V[32, 256] INT8 -> smKV[32, 256] FP16 (reuses smKV!)
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) {
            uint r = s * 4u + warp;
            int32_t j = sm_idx[r];
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(smKV + r * 256u + d_off);
            if (j >= 0) {
                uint64_t jbase = uint64_t(uint32_t(j)) * 256ull + d_off;
                uint2 vw = *reinterpret_cast<device const uint2*>(v_cache + jbase);
                half vsc = v_scales[uint64_t(uint32_t(j)) * 8ull + blk];
                dst[0] = half4(as_type<char4>(vw.x)) * vsc;
                dst[1] = half4(as_type<char4>(vw.y)) * vsc;
            } else {
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Hardware NAX P @ V [16, 32] x [32, 256] -> [16, 256]
        opPV.run(tP, tV, cPV);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < cPV.get_capacity(); ++i) {
            if (cPV.is_valid_element(i)) {
                auto idx = cPV.get_multidimensional_index(i);
                acc[i] = fma(acc[i], sm_alpha[uint(idx[1])], cPV[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize and write out[t, 0..15, 0..255]
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cPV.get_capacity(); ++i) {
        if (cPV.is_valid_element(i)) {
            auto idx = cPV.get_multidimensional_index(i);
            uint h = uint(idx[1]);
            uint d = uint(idx[0]);
            float inv_l = (sm_l[h] > 0.0f) ? (1.0f / sm_l[h]) : 0.0f;
            out[(uint64_t(t) * 16ull + uint64_t(h)) * 256ull + uint64_t(d)] = half(acc[i] * inv_l);
        }
    }
}
