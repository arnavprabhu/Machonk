// ============================================================================
// Machonk vision.metal -- Pixtral 30-layer ViT + patch merger + VL adapter
// helper kernels.
//
// Vision kernels use scalar constants bound with setBytes (indices 0..K-1)
// followed by device buffers. See shaders/BINDINGS.md for exact tables.
//
// Recommended end-to-end vision sequence (see BINDINGS.md):
//   1. vit_patch_embed(patches [N,588], patch_conv_w [2048,588],
//                      ln_pre_w [2048], eps=1e-5) -> x [N,2048]
//   2. For each of 30 layers (linear projections use linear_mxfp4_* or
//      linear_f16_* kernels as appropriate):
//        xn = rms_norm_f16(x, attention_norm.w, 1e-5)
//        qkv = linear(xn) -> q,k,v [N,2048] (= [N,16,128])
//        vit_2d_rope(q, k, pos_h, pos_w) -> q_r, k_r
//        attn = vit_attn_fwd(q_r, k_r, v, cu_seqlens) -> [N,2048]
//        o = linear(attn, wo); x = x + o
//        xn2 = rms_norm_f16(x, ffn_norm.w, 1e-5)
//        g = linear(xn2, w1), u = linear(xn2, w3)
//        a = vit_swiglu(g, u) -> [N,6144]
//        f = linear(a, w2); x = x + f
//   3. features = rms_norm_f16(x, pre_proj_norm.w, 1e-5)
//   4. merged = vit_patch_merge_gelu(features, merge_indices [M,4],
//                                    merging_w [2048,8192], w_in_w [3072,2048])
//                -> [M,3072] (includes GELU tanh of adapter w_in)
//   5. image_embeds = linear_f16_gemm(merged, adapter.w_out [3072,3072], ...)
//
// Binding summaries:
//
// vit_patch_embed:
//   (0) constant uint& N      (1) constant uint& D
//   (2) constant uint& P      (3) constant float& eps
//   (4) device const half* patches      // [N, P] fp16
//   (5) device const half* patch_conv_w // [D, P] fp16
//   (6) device const float* ln_pre_w    // [D] fp32
//   (7) device half* out                // [N, D] fp16
//   grid = (N,1,1), threads = 256; D <= 2048
//
// vit_2d_rope:
//   (0) uint& T (1) uint& num_heads (2) uint& head_dim (3) float& rope_theta
//   (4) uint& q_stride (5) uint& k_stride   // half elements; 0 => num_heads*head_dim
//   (6) half* q_in (7) half* k_in
//   (8) int32_t* pos_h (9) int32_t* pos_w    // [T] each
//   (10) half* q_out (11) half* k_out
//   grid = ceil(T*num_heads*(head_dim/2) / 256), threads = 256
//
// vit_attn_fwd:
//   (0) uint& T (1) uint& num_heads (2) uint& head_dim (3) float& scale
//   (4) uint& num_seqs (0 => one sequence [0,T))
//   (5) uint& q_stride (6) uint& k_stride (7) uint& v_stride // 0 => num_heads*head_dim
//   (8) half* q (9) half* k (10) half* v
//   (11) int32_t* cu_seqlens   // [num_seqs+1] if num_seqs>0 else dummy
//   (12) half* out             // [T, num_heads*head_dim] compact fp16
//   grid = (num_heads, T, 1), threads = 128; head_dim <= 256
//
// vit_swiglu:
//   (0) uint& T (1) uint& J
//   (2) uint& gate_stride (3) uint& up_stride (4) uint& out_stride // 0 => J
//   (5) half* gate_in (6) half* up_in (7) half* out
//   grid = ceil(T*J/256), threads = 256
//
// vit_patch_merge_gelu:
//   (0) uint& M (1) uint& D (2) uint& E
//   (3) half* features [N,D] (4) int32_t* merge_indices [M,4]
//   (5) half* merging_w [D,4D] (6) half* w_in_w [E,D]
//   (7) half* out [M,E]
//   grid = (M,1,1), threads = 256; D <= 2048
// ============================================================================

#include "machonk_common.h"

// ---------------------------------------------------------------------------
// Patch embedding: patches [N, C*p*p] -> linear patch_conv -> RMSNorm(ln_pre)
// ---------------------------------------------------------------------------
kernel void vit_patch_embed(constant uint& N [[buffer(0)]],
                            constant uint& D [[buffer(1)]],
                            constant uint& P [[buffer(2)]],
                            constant float& eps [[buffer(3)]],
                            device const half* patches [[buffer(4)]],
                            device const half* patch_conv_w [[buffer(5)]],
                            device const float* ln_pre_w [[buffer(6)]],
                            device half* out [[buffer(7)]],
                            uint n [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint kMaxD = 2048u;
    threadgroup float sm_out[kMaxD];
    threadgroup float sm_red[8];
    if (n >= N) return;
    uint Dv = min(D, kMaxD);
    uint64_t pbase = uint64_t(n) * uint64_t(P);
    float sq = 0.0f;
    for (uint d = tid; d < Dv; d += 256u) {
        device const half* wrow = patch_conv_w + uint64_t(d) * uint64_t(P);
        float acc = 0.0f;
        for (uint i = 0u; i < P; ++i) {
            acc = fma(float(patches[pbase + uint64_t(i)]), float(wrow[i]), acc);
        }
        sm_out[d] = acc;
        sq = fma(acc, acc, sq);
    }
    float total = mchk_block_reduce_sum(sq, tid, 256u, sm_red);
    float inv = rsqrt(total / float(Dv) + eps);
    for (uint d = tid; d < Dv; d += 256u) {
        out[uint64_t(n) * uint64_t(D) + uint64_t(d)] =
            half(sm_out[d] * inv * ln_pre_w[d]);
    }
}

// ---------------------------------------------------------------------------
// 2D RoPE for Pixtral ViT heads (half pairs for height, half pairs for width)
// ---------------------------------------------------------------------------
kernel void vit_2d_rope(constant uint& T [[buffer(0)]],
                        constant uint& num_heads [[buffer(1)]],
                        constant uint& head_dim [[buffer(2)]],
                        constant float& rope_theta [[buffer(3)]],
                        constant uint& q_stride_arg [[buffer(4)]],
                        constant uint& k_stride_arg [[buffer(5)]],
                        device const half* q_in [[buffer(6)]],
                        device const half* k_in [[buffer(7)]],
                        device const int32_t* pos_h [[buffer(8)]],
                        device const int32_t* pos_w [[buffer(9)]],
                        device half* q_out [[buffer(10)]],
                        device half* k_out [[buffer(11)]],
                        uint tgid [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    uint pairs = head_dim >> 1u;
    uint64_t total = uint64_t(T) * uint64_t(num_heads) * uint64_t(pairs);
    uint64_t idx = uint64_t(tgid) * 256ull + uint64_t(tid);
    if (idx >= total) return;
    uint p = uint(idx % uint64_t(pairs));
    uint64_t tmp = idx / uint64_t(pairs);
    uint h = uint(tmp % uint64_t(num_heads));
    uint t = uint(tmp / uint64_t(num_heads));
    uint q_stride = (q_stride_arg != 0u) ? q_stride_arg : (num_heads * head_dim);
    uint k_stride = (k_stride_arg != 0u) ? k_stride_arg : (num_heads * head_dim);

    uint quarter = head_dim >> 2u;
    float angle;
    if (p < quarter) {
        float e = float(4u * p) / float(head_dim);
        float freq = pow(rope_theta, -e);
        angle = float(pos_h[t]) * freq;
    } else {
        uint p2 = p - quarter;
        float e = float(4u * p2 + 2u) / float(head_dim);
        float freq = pow(rope_theta, -e);
        angle = float(pos_w[t]) * freq;
    }
    float cs = cos(angle);
    float sn = sin(angle);

    uint64_t qoff = uint64_t(t) * uint64_t(q_stride) +
                    uint64_t(h) * uint64_t(head_dim) + uint64_t(2u * p);
    float qre = float(q_in[qoff + 0ull]);
    float qim = float(q_in[qoff + 1ull]);
    q_out[qoff + 0ull] = half(qre * cs - qim * sn);
    q_out[qoff + 1ull] = half(qre * sn + qim * cs);

    uint64_t koff = uint64_t(t) * uint64_t(k_stride) +
                    uint64_t(h) * uint64_t(head_dim) + uint64_t(2u * p);
    float kre = float(k_in[koff + 0ull]);
    float kim = float(k_in[koff + 1ull]);
    k_out[koff + 0ull] = half(kre * cs - kim * sn);
    k_out[koff + 1ull] = half(kre * sn + kim * cs);
}

// ---------------------------------------------------------------------------
// Bidirectional ViT attention (one threadgroup per (head, query token))
// ---------------------------------------------------------------------------
kernel void vit_attn_fwd(constant uint& T [[buffer(0)]],
                         constant uint& num_heads [[buffer(1)]],
                         constant uint& head_dim [[buffer(2)]],
                         constant float& scale [[buffer(3)]],
                         constant uint& num_seqs [[buffer(4)]],
                         constant uint& q_stride_arg [[buffer(5)]],
                         constant uint& k_stride_arg [[buffer(6)]],
                         constant uint& v_stride_arg [[buffer(7)]],
                         device const half* q [[buffer(8)]],
                         device const half* k [[buffer(9)]],
                         device const half* v [[buffer(10)]],
                         device const int32_t* cu_seqlens [[buffer(11)]],
                         device half* out [[buffer(12)]],
                         uint2 tgid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm_red[2][4];
    uint head = tgid.x;
    uint t = tgid.y;
    if (head >= num_heads || t >= T) return;

    uint lo = 0u, hi = T;
    if (num_seqs != 0u) {
        lo = 0u; hi = 0u;
        for (uint s = 0u; s < num_seqs; ++s) {
            uint a = uint(cu_seqlens[s]);
            uint b = uint(cu_seqlens[s + 1u]);
            if (t >= a && t < b) {
                lo = a; hi = b;
                break;
            }
        }
    }

    uint q_stride = (q_stride_arg != 0u) ? q_stride_arg : (num_heads * head_dim);
    uint k_stride = (k_stride_arg != 0u) ? k_stride_arg : (num_heads * head_dim);
    uint v_stride = (v_stride_arg != 0u) ? v_stride_arg : (num_heads * head_dim);

    uint d0 = tid;
    uint d1 = tid + 128u;
    bool has0 = (d0 < head_dim);
    bool has1 = (d1 < head_dim);
    uint64_t qbase = uint64_t(t) * uint64_t(q_stride) +
                     uint64_t(head) * uint64_t(head_dim);
    float q0 = has0 ? float(q[qbase + uint64_t(d0)]) : 0.0f;
    float q1 = has1 ? float(q[qbase + uint64_t(d1)]) : 0.0f;

    float acc0 = 0.0f, acc1 = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint parity = 0u;

    for (uint j = lo; j < hi; ++j) {
        uint64_t kbase = uint64_t(j) * uint64_t(k_stride) +
                         uint64_t(head) * uint64_t(head_dim);
        uint64_t vbase = uint64_t(j) * uint64_t(v_stride) +
                         uint64_t(head) * uint64_t(head_dim);
        float part = 0.0f;
        if (has0) part = fma(q0, float(k[kbase + uint64_t(d0)]), part);
        if (has1) part = fma(q1, float(k[kbase + uint64_t(d1)]), part);
        float ws = simd_sum(part);
        if (lane == 0u) sm_red[parity][warp] = ws;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot = (sm_red[parity][0] + sm_red[parity][1]) +
                    (sm_red[parity][2] + sm_red[parity][3]);
        float score = dot * scale;

        float v0 = has0 ? float(v[vbase + uint64_t(d0)]) : 0.0f;
        float v1 = has1 ? float(v[vbase + uint64_t(d1)]) : 0.0f;
        float new_m = max(m, score);
        float alpha = exp(m - new_m);
        float prob = exp(score - new_m);
        l = l * alpha + prob;
        acc0 = fma(prob, v0, acc0 * alpha);
        acc1 = fma(prob, v1, acc1 * alpha);
        m = new_m;
        parity ^= 1u;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint64_t outbase = (uint64_t(t) * uint64_t(num_heads) + uint64_t(head)) *
                       uint64_t(head_dim);
    if (has0) out[outbase + uint64_t(d0)] = half(acc0 * inv_l);
    if (has1) out[outbase + uint64_t(d1)] = half(acc1 * inv_l);
}

// ---------------------------------------------------------------------------
// SwiGLU elementwise: out = silu(gate) * up
// ---------------------------------------------------------------------------
kernel void vit_swiglu(constant uint& T [[buffer(0)]],
                       constant uint& J [[buffer(1)]],
                       constant uint& gate_stride_arg [[buffer(2)]],
                       constant uint& up_stride_arg [[buffer(3)]],
                       constant uint& out_stride_arg [[buffer(4)]],
                       device const half* gate_in [[buffer(5)]],
                       device const half* up_in [[buffer(6)]],
                       device half* out [[buffer(7)]],
                       uint tgid [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    uint64_t total = uint64_t(T) * uint64_t(J);
    uint64_t idx = uint64_t(tgid) * 256ull + uint64_t(tid);
    if (idx >= total) return;
    uint64_t t = idx / uint64_t(J);
    uint64_t j = idx % uint64_t(J);
    uint gs = (gate_stride_arg != 0u) ? gate_stride_arg : J;
    uint us = (up_stride_arg != 0u) ? up_stride_arg : J;
    uint os = (out_stride_arg != 0u) ? out_stride_arg : J;
    float g = float(gate_in[t * uint64_t(gs) + j]);
    float u = float(up_in[t * uint64_t(us) + j]);
    out[t * uint64_t(os) + j] = half(mchk_silu(g) * u);
}

// ---------------------------------------------------------------------------
// Patch merger tail: 2x2 merge gather -> merging_layer [D,4D] -> w_in [E,D]
// -> GELU tanh. Input `features` is expected to already have pre_proj_norm
// applied (use rms_norm_f16 first).
// ---------------------------------------------------------------------------
kernel void vit_patch_merge_gelu(constant uint& M [[buffer(0)]],
                                 constant uint& D [[buffer(1)]],
                                 constant uint& E [[buffer(2)]],
                                 device const half* features [[buffer(3)]],
                                 device const int32_t* merge_indices [[buffer(4)]],
                                 device const half* merging_w [[buffer(5)]],
                                 device const half* w_in_w [[buffer(6)]],
                                 device half* out [[buffer(7)]],
                                 uint m [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint kMaxMerged = 8192u; // 4 * 2048
    constexpr uint kMaxD = 2048u;
    threadgroup half sm_merged[kMaxMerged];
    threadgroup float sm_h[kMaxD];
    if (m >= M) return;
    uint Dv = min(D, kMaxD);
    uint K4 = 4u * Dv;

    // Channel-major gather: merged[d*4 + p] = features[merge_indices[m,p], d]
    uint64_t merg_base = uint64_t(m) * 4ull;
    for (uint i = tid; i < K4; i += 256u) {
        uint d = i >> 2u;
        uint p = i & 3u;
        int32_t src = merge_indices[merg_base + uint64_t(p)];
        half v = half(0.0f);
        if (src >= 0) {
            v = features[uint64_t(uint32_t(src)) * uint64_t(Dv) + uint64_t(d)];
        }
        sm_merged[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // merging_layer: h[d] = dot(merging_w[d, 0..K4), merged)
    for (uint d = tid; d < Dv; d += 256u) {
        device const half* wrow = merging_w + uint64_t(d) * uint64_t(K4);
        float acc = 0.0f;
        for (uint i = 0u; i < K4; ++i) {
            acc = fma(float(sm_merged[i]), float(wrow[i]), acc);
        }
        sm_h[d] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // adapter w_in: g[e] = dot(w_in_w[e, 0..D), h); out = gelu_tanh(g)
    for (uint e = tid; e < E; e += 256u) {
        device const half* wrow = w_in_w + uint64_t(e) * uint64_t(Dv);
        float acc = 0.0f;
        for (uint d = 0u; d < Dv; ++d) {
            acc = fma(sm_h[d], float(wrow[d]), acc);
        }
        out[uint64_t(m) * uint64_t(E) + uint64_t(e)] = half(mchk_gelu_tanh(acc));
    }
}
