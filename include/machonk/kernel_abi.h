#pragma once

#include <stdint.h>
#include "format.h"

// ============================================================================
// Shared Host <-> Metal 4 Kernel Parameter ABI
// Every struct here is standard-layout and identically aligned in C++20 and MSL 4.0.
// ============================================================================

struct GemmParams {
    uint32_t M;          // Number of tokens (rows of A / output)
    uint32_t N;          // Output features (rows of W)
    uint32_t K;          // Input features (cols of W)
    uint32_t dtype;      // MchkDType
    uint32_t flags;      // MCHK_FLAG_*
    float    lut_scale;  // MXFP3 LUT scale multiplier
    int8_t   lut[8];     // MXFP3 8-entry INT8 codebook
    uint32_t pad0;
    uint32_t pad1;
};

struct WideResidualParams {
    uint32_t T;           // Number of tokens
    uint32_t D;           // Hidden dim (3072)
    uint32_t num_streams; // 3
    uint32_t do_write;    // 1 = write update to streams first
    uint32_t do_read2;    // 1 = also compute second readout (shortcut MoE)
    float    eps;         // 1e-5
    float    max_forget;  // 0.1
    uint32_t pad;
};

struct RmsNormParams {
    uint32_t T;
    uint32_t D;
    float    eps;
    uint32_t group_size; // 0 or D for standard RMSNorm; 64 for grouped o_norm
};

struct ClampedRelu2Params {
    uint32_t numel;
    float    clamp_scale;     // 16.0
    float    inv_clamp_scale; // 1.0 / 16.0
    uint32_t pad;
};

struct GdpConvParams {
    uint32_t T;           // Tokens in this call
    uint32_t conv_dim;    // 16896 = 3072 + 9216 + 4608
    uint32_t kernel_size; // 4
    uint32_t is_prefill;  // 1 = prefill (resets/updates state), 0 = decode/verify
    uint32_t state_slot;  // Slot index in conv state buffer (for MTP rollback)
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct GdpRecurrentParams {
    uint32_t T;               // Tokens in this call
    uint32_t num_heads;       // 24
    uint32_t qk_dim;          // 128
    uint32_t v_dim;           // 64
    uint32_t num_householder; // 3
    uint32_t save_snapshots;  // 1 = save state after each token for MTP rollback
    float    q_scale;         // 128^-0.5
    float    l2_eps;          // 1e-6
};

struct DsaIndexerParams {
    uint32_t T;          // Query tokens
    uint32_t seq_offset; // Starting position in sequence (past_len)
    uint32_t total_len;  // seq_offset + T
    uint32_t n_heads;    // 4
    uint32_t head_dim;   // 128
    uint32_t topk;       // 2048
    float    w_scale;    // (128^-0.5) * (4^-0.5)
    float    norm_eps;   // 1e-6
};

struct DsaAttnParams {
    uint32_t T;           // Query tokens
    uint32_t seq_offset;  // Starting position in sequence (past_len)
    uint32_t total_len;   // seq_offset + T
    uint32_t num_heads;   // 16
    uint32_t head_dim;    // 256
    uint32_t topk;        // 2048
    uint32_t page_size;   // 64
    uint32_t use_sparse;  // 1 if total_len > topk
    float    scale;       // 256^-0.5 = 0.0625
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct DsaPagedParams {
    uint32_t T;           // Tokens in call (prefill chunk T, or batch size B)
    uint32_t slot_id;     // Slot id for single-slot prefill/decode
    uint32_t seq_offset;  // Starting logical pos for single-slot
    uint32_t total_len;   // Max total_len across batch (or seq_offset + T)
    uint32_t num_heads;   // 16 (or 4 for indexer)
    uint32_t head_dim;    // 256 (or 128 for indexer)
    uint32_t topk;        // 2048
    uint32_t pt_stride;   // Max logical pages per slot in page_table
    uint32_t use_sparse;  // 1 if sparse (single-slot); batch checks per-token pos+1 > topk
    uint32_t num_splits;  // Split-K splits (16)
    float    scale;       // 256^-0.5 or w_scale
    float    norm_eps;    // 1e-6
    uint32_t q_stride;    // row stride in half elems (4608 or 0)
    uint32_t is_batch;    // 1 = per-token slot_ids[b] & seq_pos[b], 0 = single slot
    uint32_t pad0;
    uint32_t pad1;
};

struct MoeRouterParams {
    uint32_t T;
    uint32_t num_experts; // 512
    uint32_t top_k;       // 10
    float    routed_scale;// 3.16
};

struct MoeExpertParams {
    uint32_t T;
    uint32_t latent_dim;       // 768
    uint32_t inter_dim;        // 4096
    uint32_t top_k;            // 10
    float    clamp_scale;      // 16.0
    float    w1_lut_scale;
    float    w2_lut_scale;
    uint32_t pad0;
    int8_t   w1_lut[8];
    int8_t   w2_lut[8];
};

// Canonical Metal Kernel Function Names:
// - common.metal:
//     wide_residual_init          (embed -> 3 streams)
//     wide_residual_step          (optional write + read1 + rmsnorm + optional read2 + rmsnorm)
//     rms_norm_f16                (standard RMSNorm -> fp16)
//     rms_norm_f32                (standard RMSNorm -> fp32)
//     layer_norm_f16              (LayerNorm with weight+bias -> fp16)
//     clamped_relu2_f16           (in-place or out-of-place clamped squared ReLU)
//     add_f16                     (c = a + b)
//     embed_lookup_int8_row       (token_ids -> fp16 embeddings from MCHK_INT8_ROW)
//     quantize_act_int8_blk32     (fp16 [M, K] -> int8 [M, K] + fp16 scales [M, K/32])
// - gemv_gemm.metal:
//     linear_f16_gemv             (M=1 or small-M F16 weight -> fp16/fp32 out)
//     linear_f16_gemm             (M>1 F16 weight -> fp16/fp32 out)
//     linear_int8_blk32_gemv      (M=1 MCHK_INT8_BLK32 -> fp16/fp32 out)
//     linear_int8_blk32_gemm_nax  (M>1 MCHK_INT8_BLK32 via NAX int8 matmul2d)
//     linear_mxfp4_gemv           (M=1 MCHK_MXFP4 -> fp16 out)
//     linear_mxfp4_gemm_nax       (M>1 MCHK_MXFP4 via threadgroup int8 dequant + NAX matmul2d)
//     linear_mxfp3_gemv           (M=1 MCHK_MXFP3 -> fp16 out)
//     linear_mxfp3_gemm_nax       (M>1 MCHK_MXFP3 via register LUT -> tg int8 + NAX matmul2d)
//     lm_head_int8_blk32_f32      (fp32 logits from MCHK_INT8_BLK32 output.weight)
// - gdp.metal:
//     gdp_causal_conv1d_silu      (prefill & decode causal depthwise conv1d K=4 + SiLU)
//     gdp_recurrent_update        (FP32 state [24,64,128], softplus decay, 3 Householder steps, Q read)
//     gdp_gated_rms_norm          (norm_before_gate=False: group RMSNorm(y * silu(gate)) * w)
// - dsa.metal:
//     dsa_kv_write_f16            (write K, V into paged KV cache)
//     dsa_indexer_k_norm_write    (LayerNorm k_idx and write to indexer K cache)
//     dsa_indexer_topk            (compute causal ReLU-weighted scores & select top-2048 indices)
//     dsa_sparse_mqa_fwd          (causal / sparse-topk MQA attention, 16 Q heads, 1 KV head, D=256)
// - moe.metal:
//     moe_router_topk             (FP32 logits + sigmoid + score bias -> top10 ids & renorm weights)
//     moe_experts_w1_act          (mixed MXFP4/MXFP3 w1 + clamped_relu2 for [T, top_k] active experts)
//     moe_experts_w2_reduce       (mixed MXFP4/MXFP3 w2 + weighted sum across top_k -> [T, 768])
// - vision.metal:
//     vit_patch_embed             (patch_conv 14x14 + ln_pre)
//     vit_2d_rope                 (2D rotary embedding for ViT)
//     vit_attn_fwd                (bidirectional ViT attention)
//     vit_swiglu                  (silu(w1) * w3)
//     vit_patch_merge_gelu        (2x2 merge + GELU tanh)
