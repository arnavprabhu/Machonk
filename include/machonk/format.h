#pragma once

#include <stdint.h>
#ifndef __METAL_VERSION__
#include <stddef.h>
#endif

// ============================================================================
// Machonk Binary Model Format (.mchk) v1
// Shared between Python offline quantizer/packer, C++/ObjC++ host runtime,
// and Metal 4 shaders.
//
// Hard Cap: Total serialized file size <= 45,000,000,000 bytes (45.0 GB / 41.9 GiB).
// All weight payloads are 128-byte cache-line aligned; slab boundaries are
// 16384-byte (Apple Silicon VM page) aligned for zero-copy MTLBuffer mapping
// well under M5 Pro's 38.88 GiB maxBufferLength limit.
// ============================================================================

#define MCHK_MAGIC       0x4B48434Du // 'MCHK' little-endian
#define MCHK_VERSION     1u
#define MCHK_CACHE_ALIGN 128u
#define MCHK_PAGE_ALIGN  16384u
#define MCHK_HARD_CAP_BYTES 45000000000ULL // 45.0 GB (41.91 GiB)

#define MCHK_NUM_BLOCKS       40u
#define MCHK_NUM_SUBLAYERS    72u
#define MCHK_NUM_MOE_LAYERS   28u
#define MCHK_NUM_EXPERTS      512u
#define MCHK_NUM_RESIDUALS    3u
#define MCHK_MAX_SLABS        16u
#define MCHK_NAME_LEN         96u

// Quantization / storage formats
typedef enum MchkDType : uint32_t {
    MCHK_F32 = 0,        // Contiguous float32 [N, K] or [N]
    MCHK_F16 = 1,        // Contiguous float16 [N, K] or [N]
    MCHK_BF16 = 2,       // Contiguous bfloat16 [N, K] or [N]

    // Symmetric block-32 INT8 in (n_tile=32, k_blk=32) tile-swizzled layout:
    //   data:   [N/32, K/32, 32, 32] int8_t   (1024 B/tile, 128B aligned)
    //   scales: [N/32, K/32, 32]     half     (64 B/tile; fp16 block scale)
    // Dequant: w = float(q) * float(scale)
    MCHK_INT8_BLK32 = 3,

    // Native MXFP4 (E2M1 + UE8M0, 32 weights / 17 bytes = 4.25 bpw) in
    // (n_tile=32, k_blk=32) tile-swizzled layout:
    //   data:   [N/32, K/32, 32, 16] uint8_t  (512 B/tile, 4x128B aligned)
    //           For each row r in [0..31], byte b in [0..15] holds:
    //             lo nibble (b & 0x0F) -> weight k = 2*b
    //             hi nibble (b >> 4)   -> weight k = 2*b + 1
    //           Nibble code is IEEE/OCP FP4 E2M1:
    //             0..7:  +0, +0.5, +1, +1.5, +2, +3, +4, +6
    //             8..15: -0, -0.5, -1, -1.5, -2, -3, -4, -6
    //           Scaled x2 as exact int8: {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}
    //   scales: [N/32, K/32, 32]     uint8_t  (32 B/tile; UE8M0 biased exp,
    //           float scale = ldexp(1.0f, (int)e8m0 - 127), or 0 if e8m0==0)
    // Dequant: w = e2m1_val(nibble) * ue8m0_to_float(scale)
    //        = float(e2m1_x2_i8(nibble)) * (0.5f * ue8m0_to_float(scale))
    MCHK_MXFP4 = 4,

    // Custom Bit-Sliced MXFP3 (32 weights / 13 bytes = 3.25 bpw) in
    // (n_tile=32, k_blk=32) tile-swizzled layout:
    //   data:   [N/32, K/32] of MchkMxfp3Tile (384 B/tile = 3x128B aligned):
    //             uint32_t lo[32 * 2];  // 256 B: 2-bit low plane per row (16x2b per u32)
    //             uint32_t hi[32];      // 128 B: 1-bit high/sign plane per row (32x1b per u32)
    //           For row r in [0..31], weight k in [0..31]:
    //             lo2 = (lo[r*2 + (k >> 4)] >> ((k & 15) * 2)) & 3u
    //             hi1 = (hi[r] >> k) & 1u
    //             code = (hi1 << 2) | lo2   // 3-bit index in [0..7]
    //   scales: [N/32, K/32, 32] uint8_t (32 B/tile; UE8M0 or FP8 E4M3 scale;
    //           see tensor flags: default UE8M0 biased exponent)
    //   lut:    8-entry int8_t codebook + float lut_scale in tensor metadata
    // Dequant: w = float(lut[code]) * lut_scale * ue8m0_to_float(scale)
    //          (For NAX INT8xINT8: lut[code] feeds directly into int8_t tile!)
    MCHK_MXFP3 = 5,

    // Row-major INT8 per-row (for embeddings / LM head fast lookup):
    //   data:   [N, K]    int8_t
    //   scales: [N, K/32] half   (or per-row fp16 if flags & MCHK_FLAG_PER_ROW_SCALE)
    MCHK_INT8_ROW = 6,
} MchkDType;

#define MCHK_FLAG_NONE          0u
#define MCHK_FLAG_FP8_SCALE     (1u << 0) // scales are FP8 E4M3 instead of UE8M0
#define MCHK_FLAG_PER_ROW_SCALE (1u << 1) // 1 fp16 scale per row instead of per-32
#define MCHK_FLAG_TRANSPOSED    (1u << 2) // stored as [K, N] instead of [N, K]
#define MCHK_FLAG_UE5M3_SCALE   (1u << 3) // scales are unsigned E5M3 (bias=23, 3 mant bits)

// Mixer and FFN types per decoder block
typedef enum MchkMixerType : uint8_t {
    MCHK_MIXER_GDP = 0, // Gated DeltaProduct linear attention (M)
    MCHK_MIXER_DSA = 1, // Sparse MQA + Lightning Indexer (*)
} MchkMixerType;

typedef enum MchkFfnType : uint8_t {
    MCHK_FFN_NONE  = 0,
    MCHK_FFN_DENSE = 1, // ClampedReLU2 dense MLP (-)
    MCHK_FFN_MOE   = 2, // Latent Shortcut MoE + shared expert (E)
} MchkFfnType;

// Model hyperparameters embedded in file header
typedef struct MchkConfig {
    uint32_t dim;                     // 3072
    uint32_t num_blocks;              // 40
    uint32_t num_sublayers;           // 72
    uint32_t vocab_size;              // 262144
    uint32_t dense_hidden_dim;        // 12288
    uint32_t max_position_embeddings; // 1048576
    float    norm_eps;                // 1e-5
    float    relu2_clamp_scale;       // 16.0

    // Wide residual
    uint32_t num_residual_streams;    // 3
    float    wide_residual_max_forget;// 0.1

    // GDP linear attention
    uint32_t gdp_num_qk_heads;        // 24
    uint32_t gdp_num_v_heads;         // 24
    uint32_t gdp_qk_head_dim;         // 128
    uint32_t gdp_v_head_dim;          // 64
    uint32_t gdp_conv_kernel;         // 4
    uint32_t gdp_num_householder;     // 3

    // DSA sparse MQA + Indexer
    uint32_t dsa_num_heads;           // 16
    uint32_t dsa_num_kv_heads;        // 1
    uint32_t dsa_head_dim;            // 256
    uint32_t dsa_topk;                // 2048
    uint32_t dsa_index_heads;         // 4
    uint32_t dsa_index_head_dim;      // 128
    float    dsa_index_norm_eps;      // 1e-6

    // Latent Shortcut MoE
    uint32_t moe_num_experts;         // 512
    uint32_t moe_top_k;               // 10
    uint32_t moe_expert_hidden_dim;   // 4096
    uint32_t moe_expert_latent_dim;   // 768
    uint32_t moe_num_shared_experts;  // 1
    float    moe_routed_scale;        // 3.16

    // MTP sequential drafter
    uint32_t mtp_n_layers;            // 1
    uint32_t mtp_depth;               // 3
    uint32_t mtp_is_moe;              // 1
    uint32_t mtp_shortcut_moe;        // 1

    // Vision encoder (Pixtral ViT)
    uint32_t vit_hidden_size;         // 2048
    uint32_t vit_intermediate_size;   // 6144
    uint32_t vit_num_layers;          // 30
    uint32_t vit_num_heads;           // 16
    uint32_t vit_patch_size;          // 14
    uint32_t vit_spatial_merge_size;  // 2
    uint32_t vit_image_size;          // 1540
    float    vit_rope_theta;          // 10000.0

    // Per-block layout (40 blocks)
    uint8_t  block_mixer_type[64];    // MchkMixerType
    uint8_t  block_ffn_type[64];      // MchkFfnType
    uint8_t  block_has_indexer[64];   // 1 if DSA block has its own indexer
    uint8_t  reserved_cfg[64];
} MchkConfig;

// Slab descriptor for multi-buffer zero-copy MTLBuffer mapping (each slab <= 16 GiB)
typedef struct MchkSlabDesc {
    uint64_t file_offset; // 16 KiB page aligned
    uint64_t byte_size;   // 16 KiB page aligned
    uint32_t slab_id;
    uint32_t reserved;
} MchkSlabDesc;

// Tensor descriptor (fixed 160 bytes)
typedef struct MchkTensorDesc {
    char     name[MCHK_NAME_LEN]; // Null-terminated canonical tensor name
    uint32_t dtype;               // MchkDType
    uint32_t flags;               // MCHK_FLAG_*
    uint32_t ndim;                // 1..4
    uint32_t shape[4];            // Logical shape, e.g. [N, K] or [E, N, K]
    uint32_t slab_id;             // Index into header.slabs[]
    uint32_t reserved0;
    uint64_t data_offset;         // Offset relative to slab start (128B aligned)
    uint64_t data_bytes;          // Exact byte length of data payload
    uint64_t scale_offset;        // Offset relative to slab start (128B aligned, 0 if none)
    uint64_t scale_bytes;         // Exact byte length of scale payload (0 if none)
    int8_t   lut[8];              // Per-tensor/layer 8-entry INT8 codebook (for MXFP3)
    float    lut_scale;           // Float multiplier for LUT codes (default 1.0/127.0 * max_abs)
    uint32_t reserved1;
} MchkTensorDesc;

// Top-level .mchk file header (at file offset 0)
typedef struct MchkFileHeader {
    uint32_t     magic;            // MCHK_MAGIC
    uint32_t     version;          // MCHK_VERSION
    uint64_t     total_file_bytes; // Must be <= MCHK_HARD_CAP_BYTES (45,000,000,000)
    uint64_t     tensor_table_offset;
    uint32_t     num_tensors;
    uint32_t     num_slabs;
    MchkSlabDesc slabs[MCHK_MAX_SLABS];
    MchkConfig   config;
} MchkFileHeader;

// Per-MoE-layer mixed-precision routing table tensor format:
// Stored as tensor "blocks.<B>.moe.expert_formats" (MCHK_F32? No, raw uint8/uint32 metadata,
// OR even cleaner: two packed expert pools per MoE layer + an expert map tensor!):
//   "blocks.<B>.moe.expert_meta" : MCHK_F32 (or uint32 bitcast) [512, 4] of MchkExpertMeta:
// For each expert e in [0..511]:
//   - w1_dtype: MCHK_MXFP4 or MCHK_MXFP3
//   - w2_dtype: MCHK_MXFP4 or MCHK_MXFP3
//   - w1_data_off, w1_scale_off (relative to layer's w1 slab base)
//   - w2_data_off, w2_scale_off (relative to layer's w2 slab base)
// This allows per-(layer, expert, w1/w2) heterogeneous MXFP4 vs Bit-Sliced MXFP3
// selection with ZERO padding and O(1) GPU indirect offset lookup!
typedef struct MchkExpertEntry {
    uint32_t w1_dtype;       // MCHK_MXFP4 or MCHK_MXFP3
    uint32_t w2_dtype;       // MCHK_MXFP4 or MCHK_MXFP3
    uint64_t w1_data_offset; // Offset within slab (bytes, 128B aligned)
    uint64_t w1_scale_offset;// Offset within slab (bytes, 128B aligned)
    uint64_t w2_data_offset; // Offset within slab (bytes, 128B aligned)
    uint64_t w2_scale_offset;// Offset within slab (bytes, 128B aligned)
} MchkExpertEntry;

// Bit-Sliced MXFP3 tile geometry (32 rows x 32 cols = 1024 weights)
// Total data = 384 bytes (3 cache lines); scales = 32 bytes separately.
typedef struct MchkMxfp3Tile {
    uint32_t lo[64]; // 256 B: row r in [0..31] uses lo[2*r] (k=0..15) and lo[2*r+1] (k=16..31)
    uint32_t hi[32]; // 128 B: row r in [0..31] uses hi[r] (bit k is MSB/sign bit of weight k)
} MchkMxfp3Tile;

// Standard IEEE/OCP FP4 E2M1 x2 integer table for exact INT8 NAX execution:
// actual_value = MCHK_E2M1_X2_I8[nibble] * 0.5f
#ifdef __METAL_VERSION__
constant int8_t MCHK_E2M1_X2_I8[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};
#else
static const int8_t MCHK_E2M1_X2_I8[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};
#endif
