// ============================================================================
// Machonk gdp.metal -- Gated DeltaProduct linear-attention kernels.
//
// Binding tables:
//
// gdp_causal_conv1d_silu   (GdpConvParams p)
//   [[buffer(0)]] constant GdpConvParams& p
//       p.pad0 is an optional source row stride in half elements for `x`
//       (0 => p.conv_dim). Output `y` is always compact [T, conv_dim].
//   [[buffer(1)]] device const half* x             // [T, conv_dim] strided by x_stride
//   [[buffer(2)]] device const half* conv_weight   // [conv_dim, 4] fp16
//   [[buffer(3)]] device half* conv_state          // [num_slots, conv_dim, 3] fp16
//   [[buffer(4)]] device half* y                   // [T, conv_dim] fp16
//   grid = (ceil(conv_dim/256), 1, 1), threads = 256
//   State slot layout: slot = p.state_slot, state[slot*conv_dim*3 + d*3 + k],
//   k=0 oldest .. k=2 newest. is_prefill!=0 resets history to zero.
//
// gdp_recurrent_update   (GdpRecurrentParams p)
//   [[buffer(0)]] constant GdpRecurrentParams& p
//   [[buffer(1)]] device const half* qkv           // fused [T, conv_dim] after conv+SiLU
//              q: [T, H, qk_dim]
//              k: [T, H, R, qk_dim] starting at column H*qk_dim
//              v: [T, H, R, v_dim]  starting at column H*qk_dim*(1+R)
//   [[buffer(2)]] device const float* decay_beta  // [T, H*(1+R)] fp32:
//              decay logits at columns [0..H-1],
//              beta logits at columns [H + h*R + r]
//   [[buffer(3)]] device const float* A_log       // [H] fp32
//   [[buffer(4)]] device const float* dt_bias     // [H] fp32
//   [[buffer(5)]] device float* state             // [H, v_dim, qk_dim] fp32 (in/out)
//   [[buffer(6)]] device half* y                  // [T, H, v_dim] fp16
//   [[buffer(7)]] device float* snapshots         // [T, H, v_dim, qk_dim] fp32 if
//                                                 //   save_snapshots!=0 else dummy
//   grid = (num_heads, 1, 1), threads = 128
//   Requires v_dim <= 64, qk_dim <= 128.
//
// gdp_gated_rms_norm   (RmsNormParams p: T, D, eps, group_size)
//   [[buffer(0)]] constant RmsNormParams& p
//   [[buffer(1)]] device const half* y            // [T, D] fp16
//   [[buffer(2)]] device const half* gate         // [T, D] fp16 (row stride below)
//   [[buffer(3)]] device const float* weight      // [D] fp32
//   [[buffer(4)]] device half* out                // [T, D] fp16
//   [[buffer(5)]] constant uint& gate_row_stride  // 0 => D (allows fused gate slice)
//   grid = (T * (D / group_size), 1, 1), threads = 64
//   Requires 1 <= group_size <= 64 (0 or >64 is clamped to min(D,64) -> 64 for D>=64).
// ============================================================================

#include "machonk_common.h"

// ---------------------------------------------------------------------------
// Causal depthwise conv1d (K=4, left zero-pad, no bias) + SiLU, rolling state
// ---------------------------------------------------------------------------
kernel void gdp_causal_conv1d_silu(constant GdpConvParams& p [[buffer(0)]],
                                   device const half* x [[buffer(1)]],
                                   device const half* conv_weight [[buffer(2)]],
                                   device half* conv_state [[buffer(3)]],
                                   device half* y [[buffer(4)]],
                                   uint tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint conv_dim = p.conv_dim;
    uint d = tgid * 256u + tid;
    if (d >= conv_dim) return;
    uint x_stride = (p.pad0 != 0u) ? p.pad0 : conv_dim;
    uint64_t wbase = uint64_t(d) * 4ull;
    float w0 = float(conv_weight[wbase + 0ull]);
    float w1 = float(conv_weight[wbase + 1ull]);
    float w2 = float(conv_weight[wbase + 2ull]);
    float w3 = float(conv_weight[wbase + 3ull]);

    uint64_t slot_base = uint64_t(p.state_slot) * uint64_t(conv_dim) * 3ull;
    uint64_t sptr = slot_base + uint64_t(d) * 3ull;
    float c0, c1, c2;
    if (p.is_prefill != 0u) {
        c0 = 0.0f; c1 = 0.0f; c2 = 0.0f;
    } else {
        c0 = float(conv_state[sptr + 0ull]);
        c1 = float(conv_state[sptr + 1ull]);
        c2 = float(conv_state[sptr + 2ull]);
    }

    for (uint t = 0u; t < p.T; ++t) {
        float xv = float(x[uint64_t(t) * uint64_t(x_stride) + uint64_t(d)]);
        float acc = w0 * c0 + w1 * c1 + w2 * c2 + w3 * xv;
        y[uint64_t(t) * uint64_t(conv_dim) + uint64_t(d)] = half(mchk_silu(acc));
        c0 = c1;
        c1 = c2;
        c2 = xv;
    }

    conv_state[sptr + 0ull] = half(c0);
    conv_state[sptr + 1ull] = half(c1);
    conv_state[sptr + 2ull] = half(c2);
}

// Parallel FIR Conv1d + SiLU for prefill (T >= 16): 32-128x more TGs across T!
// Read-only on conv_state (race-free!); followed by gdp_conv_state_save.
// Grid: (ceil(conv_dim/256), ceil(T/16), 1), threads = 256
kernel void gdp_causal_conv1d_silu_prefill(constant GdpConvParams& p [[buffer(0)]],
                                           device const half* x [[buffer(1)]],
                                           device const half* conv_weight [[buffer(2)]],
                                           device const half* conv_state [[buffer(3)]],
                                           device half* y [[buffer(4)]],
                                           uint2 tgid [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    uint conv_dim = p.conv_dim;
    uint d = tgid.x * 256u + tid;
    uint t0 = tgid.y * 16u;
    if (d >= conv_dim || t0 >= p.T) return;
    uint x_stride = (p.pad0 != 0u) ? p.pad0 : conv_dim;
    uint64_t wbase = uint64_t(d) * 4ull;
    float w0 = float(conv_weight[wbase + 0ull]);
    float w1 = float(conv_weight[wbase + 1ull]);
    float w2 = float(conv_weight[wbase + 2ull]);
    float w3 = float(conv_weight[wbase + 3ull]);

    float c0, c1, c2;
    if (t0 == 0u) {
        if (p.is_prefill != 0u) {
            c0 = 0.0f; c1 = 0.0f; c2 = 0.0f;
        } else {
            uint64_t sptr = uint64_t(p.state_slot) * uint64_t(conv_dim) * 3ull + uint64_t(d) * 3ull;
            c0 = float(conv_state[sptr + 0ull]);
            c1 = float(conv_state[sptr + 1ull]);
            c2 = float(conv_state[sptr + 2ull]);
        }
    } else {
        c0 = float(x[uint64_t(t0 - 3u) * uint64_t(x_stride) + uint64_t(d)]);
        c1 = float(x[uint64_t(t0 - 2u) * uint64_t(x_stride) + uint64_t(d)]);
        c2 = float(x[uint64_t(t0 - 1u) * uint64_t(x_stride) + uint64_t(d)]);
    }

    uint t_end = min(p.T, t0 + 16u);
    for (uint t = t0; t < t_end; ++t) {
        float xv = float(x[uint64_t(t) * uint64_t(x_stride) + uint64_t(d)]);
        float acc = w0 * c0 + w1 * c1 + w2 * c2 + w3 * xv;
        y[uint64_t(t) * uint64_t(conv_dim) + uint64_t(d)] = half(mchk_silu(acc));
        c0 = c1;
        c1 = c2;
        c2 = xv;
    }
}

// Save last 3 input tokens into rolling conv_state (requires T >= 3)
// Grid: (ceil(conv_dim/256), 1, 1), threads = 256
kernel void gdp_conv_state_save(constant GdpConvParams& p [[buffer(0)]],
                                device const half* x [[buffer(1)]],
                                device half* conv_state [[buffer(2)]],
                                uint tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    uint conv_dim = p.conv_dim;
    uint d = tgid * 256u + tid;
    if (d >= conv_dim) return;
    uint x_stride = (p.pad0 != 0u) ? p.pad0 : conv_dim;
    uint64_t sptr = uint64_t(p.state_slot) * uint64_t(conv_dim) * 3ull + uint64_t(d) * 3ull;
    conv_state[sptr + 0ull] = x[uint64_t(p.T - 3u) * uint64_t(x_stride) + uint64_t(d)];
    conv_state[sptr + 1ull] = x[uint64_t(p.T - 2u) * uint64_t(x_stride) + uint64_t(d)];
    conv_state[sptr + 2ull] = x[uint64_t(p.T - 1u) * uint64_t(x_stride) + uint64_t(d)];
}

// ---------------------------------------------------------------------------
// GDP recurrent state update + q read (Split-V: 16 V-rows/TG -> 96 TGs on 24 heads!)
// Grid: (num_heads, ceil(v_dim/16), 1), threads = 128
// 8 threads per V-row (16 QK-cols/thread -> only 16 FP32 registers, ZERO spill!)
// ---------------------------------------------------------------------------
kernel void gdp_recurrent_update(constant GdpRecurrentParams& p [[buffer(0)]],
                                 device const half* qkv [[buffer(1)]],
                                 device const float* decay_beta [[buffer(2)]],
                                 device const float* A_log [[buffer(3)]],
                                 device const float* dt_bias [[buffer(4)]],
                                 device float* state [[buffer(5)]],
                                 device half* y_out [[buffer(6)]],
                                 device float* snapshots [[buffer(7)]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    uint head = tgid.x;
    uint H = p.num_heads;
    uint QK = p.qk_dim;
    uint V = p.v_dim;
    uint R = p.num_householder;

    // 128 threads: 16 V-rows x 8 threads/row (each owns 16 QK columns = 4 float4s)
    uint v = tgid.y * 16u + (tid >> 3u);
    uint qlane = tid & 7u;        // 0..7
    uint qbase = qlane * 16u;     // 0, 16, 32, ..., 112
    bool v_valid = (v < V);
    bool full_qk = (QK == 128u);

    threadgroup float sm_k[128];
    threadgroup float sm_q[128];
    threadgroup float sm_red[4];

    float4 S0 = float4(0.0f), S1 = float4(0.0f), S2 = float4(0.0f), S3 = float4(0.0f);
    uint64_t state_row = (uint64_t(head) * uint64_t(V) + uint64_t(v)) * uint64_t(QK);
    if (v_valid) {
        if (full_qk) {
            device const float4* sp = reinterpret_cast<device const float4*>(state + state_row + qbase);
            S0 = sp[0]; S1 = sp[1]; S2 = sp[2]; S3 = sp[3];
        } else {
            float tmp[16];
            for (uint i = 0u; i < 16u; ++i) {
                uint q = qbase + i;
                tmp[i] = (q < QK) ? state[state_row + q] : 0.0f;
            }
            S0 = float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            S1 = float4(tmp[4], tmp[5], tmp[6], tmp[7]);
            S2 = float4(tmp[8], tmp[9], tmp[10], tmp[11]);
            S3 = float4(tmp[12], tmp[13], tmp[14], tmp[15]);
        }
    }

    uint64_t row_stride = uint64_t(H) * uint64_t(QK) * uint64_t(1u + R) +
                          uint64_t(H) * uint64_t(R) * uint64_t(V);
    uint64_t db_stride = uint64_t(H) * uint64_t(1u + R);
    float a_exp = exp(A_log[head]);
    float dtb = dt_bias[head];
    uint warp = tid >> 5u;
    uint lane = tid & 31u;

    for (uint t = 0u; t < p.T; ++t) {
        uint64_t row_base = uint64_t(t) * row_stride;
        float decay_logit = decay_beta[uint64_t(t) * db_stride + uint64_t(head)];
        float dec = exp(-a_exp * mchk_softplus(decay_logit + dtb));
        S0 *= dec; S1 *= dec; S2 *= dec; S3 *= dec;

        uint64_t k_row_base = row_base + uint64_t(H) * uint64_t(QK);
        uint64_t v_row_base = row_base + uint64_t(H) * uint64_t(QK) * uint64_t(1u + R);

        // Householder updates
        for (uint r = 0u; r < R; ++r) {
            uint64_t kb = k_row_base + (uint64_t(head) * uint64_t(R) + uint64_t(r)) * uint64_t(QK);
            float kval = (tid < QK) ? float(qkv[kb + tid]) : 0.0f;
            sm_k[tid] = kval;
            float wsum = simd_sum(kval * kval);
            if (lane == 0u) sm_red[warp] = wsum;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float ksum = (sm_red[0] + sm_red[1]) + (sm_red[2] + sm_red[3]);
            float ik = rsqrt(ksum + p.l2_eps);

            threadgroup const float4* kp = reinterpret_cast<threadgroup const float4*>(sm_k + qbase);
            float4 k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
            float part = dot(S0, k0) + dot(S1, k1) + dot(S2, k2) + dot(S3, k3);
            part += simd_shuffle_xor(part, ushort(4));
            part += simd_shuffle_xor(part, ushort(2));
            part += simd_shuffle_xor(part, ushort(1));
            float vhat = part * ik;

            uint64_t vb = v_row_base + (uint64_t(head) * uint64_t(R) + uint64_t(r)) * uint64_t(V);
            float vin = v_valid ? float(qkv[vb + v]) : 0.0f;
            float beta_logit = decay_beta[uint64_t(t) * db_stride + uint64_t(H) +
                                          uint64_t(head) * uint64_t(R) + uint64_t(r)];
            float beta = mchk_sigmoid(beta_logit);
            float dfac = v_valid ? (beta * (vin - vhat) * ik) : 0.0f;

            S0 = fma(k0, float4(dfac), S0);
            S1 = fma(k1, float4(dfac), S1);
            S2 = fma(k2, float4(dfac), S2);
            S3 = fma(k3, float4(dfac), S3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Q read -> y[t, h, v]
        uint64_t qb = row_base + uint64_t(head) * uint64_t(QK);
        float qval = (tid < QK) ? float(qkv[qb + tid]) : 0.0f;
        sm_q[tid] = qval;
        float wsum = simd_sum(qval * qval);
        if (lane == 0u) sm_red[warp] = wsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float qsum = (sm_red[0] + sm_red[1]) + (sm_red[2] + sm_red[3]);
        float iq = rsqrt(qsum + p.l2_eps) * p.q_scale;

        threadgroup const float4* qp = reinterpret_cast<threadgroup const float4*>(sm_q + qbase);
        float ypart = dot(S0, qp[0]) + dot(S1, qp[1]) + dot(S2, qp[2]) + dot(S3, qp[3]);
        ypart += simd_shuffle_xor(ypart, ushort(4));
        ypart += simd_shuffle_xor(ypart, ushort(2));
        ypart += simd_shuffle_xor(ypart, ushort(1));

        if (v_valid && qlane == 0u) {
            y_out[(uint64_t(t) * uint64_t(H) + uint64_t(head)) * uint64_t(V) + uint64_t(v)] =
                half(ypart * iq);
        }

        if (p.save_snapshots != 0u && v_valid) {
            uint64_t snap_row = ((uint64_t(t) * uint64_t(H) + uint64_t(head)) * uint64_t(V) +
                                 uint64_t(v)) * uint64_t(QK);
            if (full_qk) {
                device float4* dp = reinterpret_cast<device float4*>(snapshots + snap_row + qbase);
                dp[0] = S0; dp[1] = S1; dp[2] = S2; dp[3] = S3;
            } else {
                float tmp[16] = {S0.x, S0.y, S0.z, S0.w, S1.x, S1.y, S1.z, S1.w,
                                 S2.x, S2.y, S2.z, S2.w, S3.x, S3.y, S3.z, S3.w};
                for (uint i = 0u; i < 16u; ++i) {
                    if (qbase + i < QK) snapshots[snap_row + qbase + i] = tmp[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (v_valid) {
        if (full_qk) {
            device float4* dp = reinterpret_cast<device float4*>(state + state_row + qbase);
            dp[0] = S0; dp[1] = S1; dp[2] = S2; dp[3] = S3;
        } else {
            float tmp[16] = {S0.x, S0.y, S0.z, S0.w, S1.x, S1.y, S1.z, S1.w,
                             S2.x, S2.y, S2.z, S2.w, S3.x, S3.y, S3.z, S3.w};
            for (uint i = 0u; i < 16u; ++i) {
                if (qbase + i < QK) state[state_row + qbase + i] = tmp[i];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Parallel precomputation of GDP per-(t, head) decay, betas, and Q/K L2 norms
// Eliminates all 6 threadgroup barriers & transcendentals from gdp_recurrent!
// Grid: (T * num_heads, 1, 1), threads = 128
// prep layout per (t, head): [dec, iq, beta_0..beta_{R-1}, ik_0..ik_{R-1}]
// ---------------------------------------------------------------------------
kernel void gdp_prep_norms(constant GdpRecurrentParams& p [[buffer(0)]],
                           device const half* qkv [[buffer(1)]],
                           device const float* decay_beta [[buffer(2)]],
                           device const float* A_log [[buffer(3)]],
                           device const float* dt_bias [[buffer(4)]],
                           device float* prep [[buffer(5)]],
                           uint tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    uint H = p.num_heads;
    uint t = tgid / H;
    uint head = tgid % H;
    if (t >= p.T) return;

    uint QK = p.qk_dim;
    uint V = p.v_dim;
    uint R = p.num_householder;
    uint64_t row_stride = uint64_t(H) * uint64_t(QK) * uint64_t(1u + R) +
                          uint64_t(H) * uint64_t(R) * uint64_t(V);
    uint64_t db_stride = uint64_t(H) * uint64_t(1u + R);
    uint64_t row_base = uint64_t(t) * row_stride;
    uint64_t k_row_base = row_base + uint64_t(H) * uint64_t(QK);
    uint64_t prep_base = uint64_t(tgid) * uint64_t(2u + 2u * R);

    threadgroup float sm_red[5][4];
    uint warp = tid >> 5u;
    uint lane = tid & 31u;

    // Q L2 norm
    uint64_t qb = row_base + uint64_t(head) * uint64_t(QK);
    float qv = (tid < QK) ? float(qkv[qb + tid]) : 0.0f;
    float wq = simd_sum(qv * qv);
    if (lane == 0u) sm_red[0][warp] = wq;

    // All R Householder K L2 norms (R <= 4) into disjoint sm_red rows -> 1 single barrier, 0 races!
    for (uint r = 0u; r < R; ++r) {
        uint64_t kb = k_row_base + (uint64_t(head) * uint64_t(R) + uint64_t(r)) * uint64_t(QK);
        float kv = (tid < QK) ? float(qkv[kb + tid]) : 0.0f;
        float wk = simd_sum(kv * kv);
        if (lane == 0u) sm_red[1u + r][warp] = wk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float qsum = (sm_red[0][0] + sm_red[0][1]) + (sm_red[0][2] + sm_red[0][3]);
        float decay_logit = decay_beta[uint64_t(t) * db_stride + uint64_t(head)];
        float dec = exp(-exp(A_log[head]) * mchk_softplus(decay_logit + dt_bias[head]));
        prep[prep_base + 0u] = dec;
        prep[prep_base + 1u] = rsqrt(qsum + p.l2_eps) * p.q_scale;
        for (uint r = 0u; r < R; ++r) {
            float ksum = (sm_red[1u + r][0] + sm_red[1u + r][1]) + (sm_red[1u + r][2] + sm_red[1u + r][3]);
            float beta_logit = decay_beta[uint64_t(t) * db_stride + uint64_t(H) +
                                          uint64_t(head) * uint64_t(R) + uint64_t(r)];
            prep[prep_base + 2u + r] = mchk_sigmoid(beta_logit);
            prep[prep_base + 2u + R + r] = rsqrt(ksum + p.l2_eps);
        }
    }
}

// ---------------------------------------------------------------------------
// ZERO-BARRIER, ZERO-SMEM GDP recurrent state update (Prefill T > 4)
// Grid: (num_heads, ceil(v_dim/16), 1), threads = 128
// ---------------------------------------------------------------------------
kernel void gdp_recurrent_update_fast(constant GdpRecurrentParams& p [[buffer(0)]],
                                      device const half* qkv [[buffer(1)]],
                                      device const float* prep [[buffer(2)]],
                                      device float* state [[buffer(3)]],
                                      device half* y_out [[buffer(4)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    uint head = tgid.x;
    uint H = p.num_heads;
    uint QK = p.qk_dim;
    uint V = p.v_dim;
    uint R = p.num_householder;

    uint v = tgid.y * 16u + (tid >> 3u);
    uint qlane = tid & 7u;
    uint qbase = qlane * 16u;
    bool v_valid = (v < V);
    if (!v_valid) return;
    bool full_qk = (QK == 128u);

    float4 S0 = float4(0.0f), S1 = float4(0.0f), S2 = float4(0.0f), S3 = float4(0.0f);
    uint64_t state_row = (uint64_t(head) * uint64_t(V) + uint64_t(v)) * uint64_t(QK);
    if (full_qk) {
        device const float4* sp = reinterpret_cast<device const float4*>(state + state_row + qbase);
        S0 = sp[0]; S1 = sp[1]; S2 = sp[2]; S3 = sp[3];
    } else {
        float tmp[16];
        for (uint i = 0u; i < 16u; ++i) {
            uint q = qbase + i;
            tmp[i] = (q < QK) ? state[state_row + q] : 0.0f;
        }
        S0 = float4(tmp[0], tmp[1], tmp[2], tmp[3]);
        S1 = float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        S2 = float4(tmp[8], tmp[9], tmp[10], tmp[11]);
        S3 = float4(tmp[12], tmp[13], tmp[14], tmp[15]);
    }

    uint64_t row_stride = uint64_t(H) * uint64_t(QK) * uint64_t(1u + R) +
                          uint64_t(H) * uint64_t(R) * uint64_t(V);
    uint64_t prep_stride = uint64_t(2u + 2u * R);
    uint64_t q_off_h = uint64_t(head) * uint64_t(QK);
    uint64_t k_off_h = uint64_t(H) * uint64_t(QK) + uint64_t(head) * uint64_t(R) * uint64_t(QK);
    uint64_t v_off_h = uint64_t(H) * uint64_t(QK) * uint64_t(1u + R) + uint64_t(head) * uint64_t(R) * uint64_t(V);

    if (full_qk) {
        for (uint t = 0u; t < p.T; ++t) {
            uint64_t row_base = uint64_t(t) * row_stride;
            uint64_t pb = (uint64_t(t) * uint64_t(H) + uint64_t(head)) * prep_stride;
            float dec = prep[pb + 0u];
            float iq = prep[pb + 1u];
            S0 *= dec; S1 *= dec; S2 *= dec; S3 *= dec;

            for (uint r = 0u; r < R; ++r) {
                float beta = prep[pb + 2u + r];
                float ik = prep[pb + 2u + R + r];
                device const half4* kp = reinterpret_cast<device const half4*>(
                    qkv + row_base + k_off_h + uint64_t(r) * uint64_t(QK) + qbase);
                float4 k0 = float4(kp[0]), k1 = float4(kp[1]), k2 = float4(kp[2]), k3 = float4(kp[3]);
                float part = dot(S0, k0) + dot(S1, k1) + dot(S2, k2) + dot(S3, k3);
                part += simd_shuffle_xor(part, ushort(4));
                part += simd_shuffle_xor(part, ushort(2));
                part += simd_shuffle_xor(part, ushort(1));
                float vin = float(qkv[row_base + v_off_h + uint64_t(r) * uint64_t(V) + uint64_t(v)]);
                float dfac = beta * (vin - part * ik) * ik;
                S0 = fma(k0, float4(dfac), S0);
                S1 = fma(k1, float4(dfac), S1);
                S2 = fma(k2, float4(dfac), S2);
                S3 = fma(k3, float4(dfac), S3);
            }

            device const half4* qp = reinterpret_cast<device const half4*>(qkv + row_base + q_off_h + qbase);
            float ypart = dot(S0, float4(qp[0])) + dot(S1, float4(qp[1]))
                        + dot(S2, float4(qp[2])) + dot(S3, float4(qp[3]));
            ypart += simd_shuffle_xor(ypart, ushort(4));
            ypart += simd_shuffle_xor(ypart, ushort(2));
            ypart += simd_shuffle_xor(ypart, ushort(1));
            if (qlane == 0u) {
                y_out[(uint64_t(t) * uint64_t(H) + uint64_t(head)) * uint64_t(V) + uint64_t(v)] =
                    half(ypart * iq);
            }
        }
        device float4* dp = reinterpret_cast<device float4*>(state + state_row + qbase);
        dp[0] = S0; dp[1] = S1; dp[2] = S2; dp[3] = S3;
    } else {
        for (uint t = 0u; t < p.T; ++t) {
            uint64_t row_base = uint64_t(t) * row_stride;
            uint64_t pb = (uint64_t(t) * uint64_t(H) + uint64_t(head)) * prep_stride;
            float dec = prep[pb + 0u];
            float iq = prep[pb + 1u];
            S0 *= dec; S1 *= dec; S2 *= dec; S3 *= dec;

            for (uint r = 0u; r < R; ++r) {
                float beta = prep[pb + 2u + r];
                float ik = prep[pb + 2u + R + r];
                uint64_t kb = row_base + k_off_h + uint64_t(r) * uint64_t(QK);
                float kt[16];
                for (uint i = 0u; i < 16u; ++i) kt[i] = (qbase + i < QK) ? float(qkv[kb + qbase + i]) : 0.0f;
                float4 k0(kt[0], kt[1], kt[2], kt[3]), k1(kt[4], kt[5], kt[6], kt[7]);
                float4 k2(kt[8], kt[9], kt[10], kt[11]), k3(kt[12], kt[13], kt[14], kt[15]);
                float part = dot(S0, k0) + dot(S1, k1) + dot(S2, k2) + dot(S3, k3);
                part += simd_shuffle_xor(part, ushort(4));
                part += simd_shuffle_xor(part, ushort(2));
                part += simd_shuffle_xor(part, ushort(1));
                float vin = float(qkv[row_base + v_off_h + uint64_t(r) * uint64_t(V) + uint64_t(v)]);
                float dfac = beta * (vin - part * ik) * ik;
                S0 = fma(k0, float4(dfac), S0);
                S1 = fma(k1, float4(dfac), S1);
                S2 = fma(k2, float4(dfac), S2);
                S3 = fma(k3, float4(dfac), S3);
            }

            uint64_t qb = row_base + q_off_h;
            float qt[16];
            for (uint i = 0u; i < 16u; ++i) qt[i] = (qbase + i < QK) ? float(qkv[qb + qbase + i]) : 0.0f;
            float ypart = dot(S0, float4(qt[0], qt[1], qt[2], qt[3]))
                        + dot(S1, float4(qt[4], qt[5], qt[6], qt[7]))
                        + dot(S2, float4(qt[8], qt[9], qt[10], qt[11]))
                        + dot(S3, float4(qt[12], qt[13], qt[14], qt[15]));
            ypart += simd_shuffle_xor(ypart, ushort(4));
            ypart += simd_shuffle_xor(ypart, ushort(2));
            ypart += simd_shuffle_xor(ypart, ushort(1));
            if (qlane == 0u) {
                y_out[(uint64_t(t) * uint64_t(H) + uint64_t(head)) * uint64_t(V) + uint64_t(v)] =
                    half(ypart * iq);
            }
        }
        float tmp[16] = {S0.x, S0.y, S0.z, S0.w, S1.x, S1.y, S1.z, S1.w,
                         S2.x, S2.y, S2.z, S2.w, S3.x, S3.y, S3.z, S3.w};
        for (uint i = 0u; i < 16u; ++i) {
            if (qbase + i < QK) state[state_row + qbase + i] = tmp[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Gated Group RMSNorm (norm_before_gate = false)
// z = y * silu(gate); per-group RMSNorm(z); out = z_norm * weight
// ---------------------------------------------------------------------------
kernel void gdp_gated_rms_norm(constant RmsNormParams& p [[buffer(0)]],
                               device const half* y_in [[buffer(1)]],
                               device const half* gate_in [[buffer(2)]],
                               device const float* weight [[buffer(3)]],
                               device half* out [[buffer(4)]],
                               constant uint& gate_row_stride [[buffer(5)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm_red[2];
    uint D = p.D;
    uint G = p.group_size;
    if (G == 0u || G > 64u) G = min(D, 64u);
    if (G == 0u) return;
    uint ngroups = D / G;
    uint row = tgid / ngroups;
    uint g = tgid % ngroups;
    if (row >= p.T) return;
    uint gstride = (gate_row_stride != 0u) ? gate_row_stride : D;

    bool active = (tid < G);
    uint d = g * G + tid;
    float z = 0.0f;
    if (active) {
        float yv = float(y_in[uint64_t(row) * uint64_t(D) + uint64_t(d)]);
        float gv = float(gate_in[uint64_t(row) * uint64_t(gstride) + uint64_t(d)]);
        z = yv * mchk_silu(gv);
    }
    float total = mchk_block_reduce_sum(z * z, tid, 64u, sm_red);
    if (active) {
        float inv = rsqrt(total / float(G) + p.eps);
        out[uint64_t(row) * uint64_t(D) + uint64_t(d)] =
            half(z * inv * weight[d]);
    }
}

// ============================================================================
// Continuous Batching Multi-Slot GDP Kernels (C = 1..4 concurrent agents)
// ============================================================================

// Batched 1-token-per-slot causal conv1d + SiLU across B active slots.
// Each slot s owns 2 conv slots (s*2 active, s*2+1 backup) -> state_slot = slot_ids[b] * 2.
// Grid: (ceil(conv_dim/256), B, 1), threads = 256
kernel void gdp_causal_conv1d_silu_batch(constant GdpConvParams& p [[buffer(0)]],
                                         device const half* x [[buffer(1)]],
                                         device const half* conv_weight [[buffer(2)]],
                                         device half* conv_state [[buffer(3)]],
                                         device half* y [[buffer(4)]],
                                         device const uint32_t* slot_ids [[buffer(5)]],
                                         uint2 tgid [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    uint conv_dim = p.conv_dim;
    uint d = tgid.x * 256u + tid;
    uint b = tgid.y;
    if (d >= conv_dim || b >= p.T) return;
    uint x_stride = (p.pad0 != 0u) ? p.pad0 : conv_dim;
    uint64_t wbase = uint64_t(d) * 4ull;
    float w0 = float(conv_weight[wbase + 0ull]);
    float w1 = float(conv_weight[wbase + 1ull]);
    float w2 = float(conv_weight[wbase + 2ull]);
    float w3 = float(conv_weight[wbase + 3ull]);

    uint state_slot = slot_ids[b] * 2u;
    uint64_t sptr = uint64_t(state_slot) * uint64_t(conv_dim) * 3ull + uint64_t(d) * 3ull;
    float c0 = float(conv_state[sptr + 0ull]);
    float c1 = float(conv_state[sptr + 1ull]);
    float c2 = float(conv_state[sptr + 2ull]);
    float xv = float(x[uint64_t(b) * uint64_t(x_stride) + uint64_t(d)]);
    float acc = w0 * c0 + w1 * c1 + w2 * c2 + w3 * xv;
    y[uint64_t(b) * uint64_t(conv_dim) + uint64_t(d)] = half(mchk_silu(acc));
    conv_state[sptr + 0ull] = half(c1);
    conv_state[sptr + 1ull] = half(c2);
    conv_state[sptr + 2ull] = half(xv);
}

// Zero-barrier batched 1-token-per-slot GDP recurrent update across B active slots.
// Grid: (num_heads, ceil(v_dim/16), B), threads = 128
kernel void gdp_recurrent_update_batch(constant GdpRecurrentParams& p [[buffer(0)]],
                                       device const half* qkv [[buffer(1)]],
                                       device const float* prep [[buffer(2)]],
                                       device float* state_all [[buffer(3)]],
                                       device half* y_out [[buffer(4)]],
                                       device const uint32_t* slot_ids [[buffer(5)]],
                                       uint3 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    uint head = tgid.x;
    uint b = tgid.z;
    uint H = p.num_heads;
    uint QK = p.qk_dim;
    uint V = p.v_dim;
    uint R = p.num_householder;
    if (b >= p.T || head >= H) return;

    uint v = tgid.y * 16u + (tid >> 3u);
    uint qlane = tid & 7u;
    uint qbase = qlane * 16u;
    if (v >= V) return;

    uint slot = slot_ids[b];
    uint64_t slot_stride = uint64_t(H) * uint64_t(V) * uint64_t(QK);
    uint64_t state_row = uint64_t(slot) * slot_stride + (uint64_t(head) * uint64_t(V) + uint64_t(v)) * uint64_t(QK);
    device float* state = state_all + state_row;

    uint64_t row_stride = uint64_t(H) * uint64_t(QK) * uint64_t(1u + R) +
                          uint64_t(H) * uint64_t(R) * uint64_t(V);
    uint64_t row_base = uint64_t(b) * row_stride;
    uint64_t prep_stride = uint64_t(2u + 2u * R);
    uint64_t pb = (uint64_t(b) * uint64_t(H) + uint64_t(head)) * prep_stride;
    uint64_t q_off_h = uint64_t(head) * uint64_t(QK);
    uint64_t k_off_h = uint64_t(H) * uint64_t(QK) + uint64_t(head) * uint64_t(R) * uint64_t(QK);
    uint64_t v_off_h = uint64_t(H) * uint64_t(QK) * uint64_t(1u + R) + uint64_t(head) * uint64_t(R) * uint64_t(V);

    float dec = prep[pb + 0u];
    float iq = prep[pb + 1u];

    if (QK == 128u) {
        device float4* sp = reinterpret_cast<device float4*>(state + qbase);
        float4 S0 = sp[0] * dec, S1 = sp[1] * dec, S2 = sp[2] * dec, S3 = sp[3] * dec;
        for (uint r = 0u; r < R; ++r) {
            float beta = prep[pb + 2u + r];
            float ik = prep[pb + 2u + R + r];
            device const half4* kp = reinterpret_cast<device const half4*>(
                qkv + row_base + k_off_h + uint64_t(r) * 128ull + qbase);
            float4 k0 = float4(kp[0]), k1 = float4(kp[1]), k2 = float4(kp[2]), k3 = float4(kp[3]);
            float part = dot(S0, k0) + dot(S1, k1) + dot(S2, k2) + dot(S3, k3);
            part += simd_shuffle_xor(part, ushort(4));
            part += simd_shuffle_xor(part, ushort(2));
            part += simd_shuffle_xor(part, ushort(1));
            float vin = float(qkv[row_base + v_off_h + uint64_t(r) * uint64_t(V) + uint64_t(v)]);
            float dfac = beta * (vin - part * ik) * ik;
            S0 = fma(k0, float4(dfac), S0);
            S1 = fma(k1, float4(dfac), S1);
            S2 = fma(k2, float4(dfac), S2);
            S3 = fma(k3, float4(dfac), S3);
        }
        device const half4* qp = reinterpret_cast<device const half4*>(qkv + row_base + q_off_h + qbase);
        float ypart = dot(S0, float4(qp[0])) + dot(S1, float4(qp[1]))
                    + dot(S2, float4(qp[2])) + dot(S3, float4(qp[3]));
        ypart += simd_shuffle_xor(ypart, ushort(4));
        ypart += simd_shuffle_xor(ypart, ushort(2));
        ypart += simd_shuffle_xor(ypart, ushort(1));
        if (qlane == 0u) {
            y_out[(uint64_t(b) * uint64_t(H) + uint64_t(head)) * uint64_t(V) + uint64_t(v)] = half(ypart * iq);
        }
        sp[0] = S0; sp[1] = S1; sp[2] = S2; sp[3] = S3;
    } else {
        float tmp[16];
        for (uint i = 0u; i < 16u; ++i) tmp[i] = (qbase + i < QK) ? (state[qbase + i] * dec) : 0.0f;
        float4 S0(tmp[0], tmp[1], tmp[2], tmp[3]), S1(tmp[4], tmp[5], tmp[6], tmp[7]);
        float4 S2(tmp[8], tmp[9], tmp[10], tmp[11]), S3(tmp[12], tmp[13], tmp[14], tmp[15]);
        for (uint r = 0u; r < R; ++r) {
            float beta = prep[pb + 2u + r];
            float ik = prep[pb + 2u + R + r];
            uint64_t kb = row_base + k_off_h + uint64_t(r) * uint64_t(QK);
            float kt[16];
            for (uint i = 0u; i < 16u; ++i) kt[i] = (qbase + i < QK) ? float(qkv[kb + qbase + i]) : 0.0f;
            float4 k0(kt[0], kt[1], kt[2], kt[3]), k1(kt[4], kt[5], kt[6], kt[7]);
            float4 k2(kt[8], kt[9], kt[10], kt[11]), k3(kt[12], kt[13], kt[14], kt[15]);
            float part = dot(S0, k0) + dot(S1, k1) + dot(S2, k2) + dot(S3, k3);
            part += simd_shuffle_xor(part, ushort(4));
            part += simd_shuffle_xor(part, ushort(2));
            part += simd_shuffle_xor(part, ushort(1));
            float vin = float(qkv[row_base + v_off_h + uint64_t(r) * uint64_t(V) + uint64_t(v)]);
            float dfac = beta * (vin - part * ik) * ik;
            S0 = fma(k0, float4(dfac), S0);
            S1 = fma(k1, float4(dfac), S1);
            S2 = fma(k2, float4(dfac), S2);
            S3 = fma(k3, float4(dfac), S3);
        }
        uint64_t qb = row_base + q_off_h;
        float qt[16];
        for (uint i = 0u; i < 16u; ++i) qt[i] = (qbase + i < QK) ? float(qkv[qb + qbase + i]) : 0.0f;
        float ypart = dot(S0, float4(qt[0], qt[1], qt[2], qt[3]))
                    + dot(S1, float4(qt[4], qt[5], qt[6], qt[7]))
                    + dot(S2, float4(qt[8], qt[9], qt[10], qt[11]))
                    + dot(S3, float4(qt[12], qt[13], qt[14], qt[15]));
        ypart += simd_shuffle_xor(ypart, ushort(4));
        ypart += simd_shuffle_xor(ypart, ushort(2));
        ypart += simd_shuffle_xor(ypart, ushort(1));
        if (qlane == 0u) {
            y_out[(uint64_t(b) * uint64_t(H) + uint64_t(head)) * uint64_t(V) + uint64_t(v)] = half(ypart * iq);
        }
        float out_t[16] = {S0.x, S0.y, S0.z, S0.w, S1.x, S1.y, S1.z, S1.w,
                           S2.x, S2.y, S2.z, S2.w, S3.x, S3.y, S3.z, S3.w};
        for (uint i = 0u; i < 16u; ++i) if (qbase + i < QK) state[qbase + i] = out_t[i];
    }
}
