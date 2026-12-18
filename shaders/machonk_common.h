#pragma once

// ============================================================================
// Shared Metal 4 / MSL 4.0 include + inline helpers for Machonk shaders.
//
// NOTE: include/machonk/format.h unconditionally does `#include <stdint.h>`,
// which pulls the Darwin system header and fails inside the Metal compiler.
// MSL already provides the fixed-width integer types, so we short-circuit the
// system header's include guard around the canonical shared headers.
// ============================================================================

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#ifndef _STDINT_H_
#define _STDINT_H_
#endif
#include "format.h"
#include "kernel_abi.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Extra GemmParams.flags bits used by our linear kernels (bits 0..2 are the
// canonical MCHK_FLAG_* bits from format.h).
#define MCHK_GEMM_FLAG_FP32_OUT (1u << 8) // write output as float instead of half
#define MCHK_GEMM_FLAG_A_FP32   (1u << 9) // input activation A is float instead of half

// ---------------------------------------------------------------------------
// Scalar math helpers
// ---------------------------------------------------------------------------

static inline float mchk_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float mchk_silu(float x) {
    return x * mchk_sigmoid(x);
}

static inline float mchk_softplus(float x) {
    // Stable softplus: max(x, 0) + log(1 + exp(-|x|))
    float ax = abs(x);
    return max(x, 0.0f) + log(1.0f + exp(-ax));
}

// Saturating tanh: MSL's fast tanh overflows to NaN at large |x| (~> 40).
static inline float mchk_tanh(float x) {
    if (x > 8.0f) return 1.0f;
    if (x < -8.0f) return -1.0f;
    return tanh(x);
}

// clamped squared ReLU: max(0, clamp_scale * tanh(x / clamp_scale))^2
static inline float mchk_clamped_relu2(float x, float clamp_scale) {
    float c = clamp_scale * mchk_tanh(x / clamp_scale);
    float r = max(c, 0.0f);
    return r * r;
}

// tanh-approximate GELU (nn.GELU(approximate="tanh"))
static inline float mchk_gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + mchk_tanh(inner));
}

// UE8M0 biased power-of-two scale byte -> float. e8m0 == 0 encodes 0.
static inline float mchk_ue8m0_to_float(uint8_t e) {
    if (e == 0u) return 0.0f;
    return as_type<float>((uint32_t)e << 23);
}

// FP8 E4M3FN (no inf; 0x7F/0xFF are NaN) -> float, used when MCHK_FLAG_FP8_SCALE
// is set on MXFP3/MXFP4 tensors.
static inline float mchk_fp8_e4m3_to_float(uint8_t v) {
    uint32_t sign = (uint32_t(v) >> 7) & 1u;
    uint32_t ex = (uint32_t(v) >> 3) & 15u;
    uint32_t man = uint32_t(v) & 7u;
    float val;
    if (ex == 0u) {
        val = float(man) * (1.0f / 512.0f);
    } else if (ex == 15u && man == 7u) {
        val = NAN;
    } else {
        val = (1.0f + float(man) * 0.125f) * exp2(float(int(ex) - 7));
    }
    return sign ? -val : val;
}

// Unsigned E5M3 scale byte (5-bit exponent bias=23, 3-bit mantissa) -> float.
// 0 encodes 0.0f. Range: 2^-22 (~2.4e-7) .. 480.0 with 8x finer steps than UE8M0.
static inline float mchk_ue5m3_to_float(uint8_t v) {
    if (v == 0u) return 0.0f;
    uint32_t ex = (uint32_t(v) >> 3u) + 104u;
    uint32_t man = (uint32_t(v) & 7u) << 20u;
    return as_type<float>((ex << 23u) | man);
}

// MXFP weight scale byte -> float honoring MCHK_FLAG_UE5M3_SCALE / MCHK_FLAG_FP8_SCALE.
static inline float mchk_weight_scale(uint8_t s, uint32_t flags) {
    if (flags & MCHK_FLAG_UE5M3_SCALE) return mchk_ue5m3_to_float(s);
    if (flags & MCHK_FLAG_FP8_SCALE) return mchk_fp8_e4m3_to_float(s);
    return mchk_ue8m0_to_float(s);
}

// Canonical helper names requested by the kernel contract.
static inline float ue8m0_to_float(uint8_t e) { return mchk_ue8m0_to_float(e); }
static inline float sigmoid_val(float x) { return mchk_sigmoid(x); }
static inline float silu_val(float x) { return mchk_silu(x); }
static inline float clamped_relu2_val(float x, float clamp_scale) {
    return mchk_clamped_relu2(x, clamp_scale);
}

// ---------------------------------------------------------------------------
// Uniform threadgroup reduction helpers
// All threads in the threadgroup MUST execute this call together.
// `red` must have room for at least ceil(nthreads/32) floats.
// ---------------------------------------------------------------------------

static inline float mchk_block_reduce_sum(float v, uint tid, uint nthreads,
                                          threadgroup float* red) {
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint nwarps = (nthreads + 31u) >> 5;
    float ws = simd_sum(v);
    if (lane == 0u) red[warp] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0u; i < nwarps; ++i) total += red[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// ---------------------------------------------------------------------------
// Tile layout address helpers (all formats are [N/32, K/32, ...] tile-swizzled)
// ---------------------------------------------------------------------------

// Byte offset of a (32 rows x 32 K) tile inside an MXFP4/INT8/MXFP3 payload.
static inline uint64_t mchk_tile_index(uint32_t n_tile, uint32_t k_tile,
                                       uint32_t k_tiles) {
    return uint64_t(n_tile) * uint64_t(k_tiles) + uint64_t(k_tile);
}
