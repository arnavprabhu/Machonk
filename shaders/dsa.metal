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
