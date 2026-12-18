#!/usr/bin/env python3
"""Streaming offline quantizer, calibrator, and packer for Machonk (.mchk v1).

Full model mode:
    .venv/bin/python tools/quantize_pack.py \
        --out models/nemochonk-95b.mchk \
        --checkpoint checkpoints/NemoChonk-Nano-95B-A7B-Preview \
        --calib eval/calib_stats.npz --target-gb 44.5

Tiny synthetic mode (used by tools/test_packer.py):
    .venv/bin/python tools/quantize_pack.py --synthetic-tiny eval/tiny.mchk

The packer produces a binary conforming byte-for-byte to
`include/machonk/format.h` and `docs/SPEC.md`, with a HARD assertion that
`total_file_bytes <= 45,000,000,000`.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mchk_format as mf
from mchk_format import (
    MchkConfig, MchkDType, MchkMixerType, MchkFfnType, MchkWriter,
    MchkSlabDesc, MchkExpertEntry, EXPERT_ENTRY_DTYPE,
    MCHK_HARD_CAP_BYTES, MCHK_MAX_SLAB_BYTES, MCHK_PAGE_ALIGN,
    MCHK_CACHE_ALIGN, MCHK_PREFIX_RESERVE, MCHK_MAX_SLABS,
    HYBRID_LAYER_PATTERN, full_config, tiny_config,
    sublayer_indices_by_block, parse_hybrid_layer_pattern, align_up,
    quantize_mxfp4_matrix, pack_mxfp4_data_scales, pack_mxfp4_native,
    encode_mxfp3_from_native, nibble_histogram_from_native, fit_mxfp3_lut,
    quantize_int8_blk32_matrix, quantize_int8_row_matrix,
    enforce_hard_cap_bytes, MCHK_FLAG_UE5M3_SCALE,
    quantize_mxfp4_ue5m3_matrix, fit_mxfp3_ue5m3_lut_from_raw,
    encode_mxfp3_ue5m3_batch, quantize_mxfp3_ue5m3_matrix,
)

DEFAULT_CKPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "checkpoints", "NemoChonk-Nano-95B-A7B-Preview",
)


# ---------------------------------------------------------------------------
# Size helpers (must match MchkWriter payload allocations exactly)
# ---------------------------------------------------------------------------
def raw_nbytes(dtype: int, shape: Sequence[int]) -> int:
    numel = int(np.prod(shape))
    if dtype == MchkDType.F32:
        return numel * 4
    if dtype == MchkDType.F16:
        return numel * 2
    if dtype == MchkDType.BF16:
        return numel * 2
    raise ValueError(dtype)


def matrix_tile_count(N: int, K: int) -> int:
    return (N // 32) * (K // 32)


def quant_payload_sizes(dtype: int, shape: Sequence[int], flags: int = 0):
    """Return (data_bytes, scale_bytes) for a canonical tensor."""
    if dtype in (MchkDType.F32, MchkDType.F16, MchkDType.BF16):
        return raw_nbytes(dtype, shape), 0
    if len(shape) != 2:
        raise ValueError(f"quantized format requires 2D, got {shape}")
    N, K = int(shape[0]), int(shape[1])
    if dtype == MchkDType.MXFP4:
        tiles = matrix_tile_count(N, K)
        return tiles * 512, tiles * 32
    if dtype == MchkDType.MXFP3:
        tiles = matrix_tile_count(N, K)
        return tiles * 384, tiles * 32
    if dtype == MchkDType.INT8_BLK32:
        nt, kt = N // 32, K // 32
        return N * K, nt * kt * 32 * 2
    if dtype == MchkDType.INT8_ROW:
        if flags & mf.MCHK_FLAG_PER_ROW_SCALE:
            return N * K, N * 2
        return N * K, N * (K // 32) * 2
    raise ValueError(dtype)


def expert_matrix_payload_sizes(dtype: int, N: int, K: int):
    """Return (data_bytes, scale_bytes, aligned_total) for one routed expert matrix."""
    tiles = matrix_tile_count(N, K)
    if dtype == MchkDType.MXFP4:
        data = tiles * 512
    elif dtype == MchkDType.MXFP3:
        data = tiles * 384
    else:
        raise ValueError(f"bad routed expert dtype {dtype}")
    scale = tiles * 32
    total = align_up(data, MCHK_CACHE_ALIGN) + align_up(scale, MCHK_CACHE_ALIGN)
    return data, scale, total


def tensor_aligned_contribution(dtype: int, shape: Sequence[int], flags: int = 0) -> int:
    d, s = quant_payload_sizes(dtype, shape, flags)
    c = align_up(d, MCHK_CACHE_ALIGN) if d else 0
    if s:
        c += align_up(s, MCHK_CACHE_ALIGN)
    return c


def moe_group_aligned_contribution(E: int, w1_shape, w2_shape,
                                   n_mx4_w1: int, n_mx4_w2: int) -> int:
    N1, K1 = w1_shape
    N2, K2 = w2_shape
    _, _, t4_1 = expert_matrix_payload_sizes(MchkDType.MXFP4, N1, K1)
    _, _, t3_1 = expert_matrix_payload_sizes(MchkDType.MXFP3, N1, K1)
    _, _, t4_2 = expert_matrix_payload_sizes(MchkDType.MXFP4, N2, K2)
    _, _, t3_2 = expert_matrix_payload_sizes(MchkDType.MXFP3, N2, K2)
    blob1 = n_mx4_w1 * t4_1 + (E - n_mx4_w1) * t3_1
    blob2 = n_mx4_w2 * t4_2 + (E - n_mx4_w2) * t3_2
    return (align_up(E * 40, MCHK_CACHE_ALIGN) +
            align_up(blob1, MCHK_CACHE_ALIGN) +
            align_up(blob2, MCHK_CACHE_ALIGN))


# ---------------------------------------------------------------------------
# MoE blob packing (fits per-layer w1/w2 LUTs, writes heterogeneous formats)
# ---------------------------------------------------------------------------
def write_moe_group_from_raw(writer: MchkWriter, prefix: str,
                             raw_w1: Sequence[Tuple[np.ndarray, np.ndarray]],
                             raw_w2: Sequence[Tuple[np.ndarray, np.ndarray]],
                             w1_shape: Tuple[int, int], w2_shape: Tuple[int, int],
                             mxfp4_w1: np.ndarray, mxfp4_w2: np.ndarray,
                             expert_weight_w1: Optional[np.ndarray] = None,
                             expert_weight_w2: Optional[np.ndarray] = None,
                             need_entries: bool = False,
                             use_ue5m3: bool = False) -> dict:
    """Pack a layer's 512 routed experts with native-MXFP4 or Bit-Sliced MXFP3.

    raw_w*: list of (weight_u8 [N,K/2], scale_u8 [N,K/32]) in native row-major
    MXFP4 layout (bit-exact from checkpoint, or synthetic quantized weights).
    """
    E = len(raw_w1)
    assert len(raw_w2) == E
    N1, K1 = int(w1_shape[0]), int(w1_shape[1])
    N2, K2 = int(w2_shape[0]), int(w2_shape[1])
    mxfp4_w1 = np.asarray(mxfp4_w1, dtype=bool)
    mxfp4_w2 = np.asarray(mxfp4_w2, dtype=bool)
    assert mxfp4_w1.shape == (E,) and mxfp4_w2.shape == (E,)

    # --- Fit per-layer LUTs on the layer's routed experts.
    ew1 = np.ones(E, dtype=np.float64) if expert_weight_w1 is None else np.asarray(expert_weight_w1, dtype=np.float64)
    ew2 = np.ones(E, dtype=np.float64) if expert_weight_w2 is None else np.asarray(expert_weight_w2, dtype=np.float64)
    if use_ue5m3:
        lut1, scale1, stats1 = fit_mxfp3_ue5m3_lut_from_raw(raw_w1, ew1)
        lut2, scale2, stats2 = fit_mxfp3_ue5m3_lut_from_raw(raw_w2, ew2)
        map1 = map2 = None
        blob_flags = MCHK_FLAG_UE5M3_SCALE
    else:
        hist1 = np.zeros(16, dtype=np.float64)
        hist2 = np.zeros(16, dtype=np.float64)
        for e in range(E):
            h = nibble_histogram_from_native(raw_w1[e][0])
            hist1 += ew1[e] * h
            h = nibble_histogram_from_native(raw_w2[e][0])
            hist2 += ew2[e] * h
        lut1, scale1, map1, stats1 = fit_mxfp3_lut(hist1)
        lut2, scale2, map2, stats2 = fit_mxfp3_lut(hist2)
        blob_flags = 0

    # --- Sizes per expert per matrix (data then 128B-aligned scale per expert)
    sizes1 = np.zeros(E, dtype=np.int64)
    sizes2 = np.zeros(E, dtype=np.int64)
    for e in range(E):
        dt1 = MchkDType.MXFP4 if mxfp4_w1[e] else MchkDType.MXFP3
        dt2 = MchkDType.MXFP4 if mxfp4_w2[e] else MchkDType.MXFP3
        _, _, t1 = expert_matrix_payload_sizes(dt1, N1, K1)
        _, _, t2 = expert_matrix_payload_sizes(dt2, N2, K2)
        sizes1[e] = t1
        sizes2[e] = t2

    group = writer.add_moe_group(
        prefix, E, (N1, K1), (N2, K2), sizes1.tolist(), sizes2.tolist(),
        lut1, scale1, lut2, scale2, flags_w1=blob_flags, flags_w2=blob_flags)

    entries = np.zeros(E, dtype=EXPERT_ENTRY_DTYPE)
    off1 = 0
    off2 = 0
    for e in range(E):
        dt1 = int(MchkDType.MXFP4 if mxfp4_w1[e] else MchkDType.MXFP3)
        dt2 = int(MchkDType.MXFP4 if mxfp4_w2[e] else MchkDType.MXFP3)
        d1, s1, t1 = expert_matrix_payload_sizes(dt1, N1, K1)
        d2, s2, t2 = expert_matrix_payload_sizes(dt2, N2, K2)
        entries[e]["w1_dtype"] = dt1
        entries[e]["w2_dtype"] = dt2
        entries[e]["w1_data_offset"] = group["w1_rel"] + off1
        entries[e]["w1_scale_offset"] = group["w1_rel"] + off1 + d1
        entries[e]["w2_data_offset"] = group["w2_rel"] + off2
        entries[e]["w2_scale_offset"] = group["w2_rel"] + off2 + d2
        off1 += t1
        off2 += t2
    assert off1 == group["w1_bytes"] and off2 == group["w2_bytes"]

    # --- Write packed payloads (batched MPS for UE5M3 MXFP3, streaming native for MXFP4)
    def _write_matrix_list(raw_list, mxfp4_mask, lut, lsc, map_arr, shape_nk, blob_abs, blob_rel, is_w1):
        N, K = shape_nk
        dt_key = "w1_dtype" if is_w1 else "w2_dtype"
        doff_key = "w1_data_offset" if is_w1 else "w2_data_offset"
        soff_key = "w1_scale_offset" if is_w1 else "w2_scale_offset"
        mx3_indices = []
        for e in range(E):
            if mxfp4_mask[e]:
                data_b, scale_b = pack_mxfp4_native(raw_list[e][0], raw_list[e][1])
                d_sz, s_sz, _ = expert_matrix_payload_sizes(int(entries[e][dt_key]), N, K)
                assert len(data_b) == d_sz and len(scale_b) == s_sz
                writer._write_at(blob_abs + int(entries[e][doff_key]) - blob_rel, data_b)
                writer._write_at(blob_abs + int(entries[e][soff_key]) - blob_rel, scale_b)
            elif not use_ue5m3:
                data_b, scale_b = encode_mxfp3_from_native(raw_list[e][0], raw_list[e][1], map_arr)
                d_sz, s_sz, _ = expert_matrix_payload_sizes(int(entries[e][dt_key]), N, K)
                assert len(data_b) == d_sz and len(scale_b) == s_sz
                writer._write_at(blob_abs + int(entries[e][doff_key]) - blob_rel, data_b)
                writer._write_at(blob_abs + int(entries[e][soff_key]) - blob_rel, scale_b)
            else:
                mx3_indices.append(e)
        if use_ue5m3 and mx3_indices:
            BATCH = 32
            for b0 in range(0, len(mx3_indices), BATCH):
                chunk_idx = mx3_indices[b0:b0 + BATCH]
                batch_raw = [raw_list[e] for e in chunk_idx]
                packed_list = encode_mxfp3_ue5m3_batch(batch_raw, lut, lsc)
                for e, (data_b, scale_b) in zip(chunk_idx, packed_list):
                    d_sz, s_sz, _ = expert_matrix_payload_sizes(int(entries[e][dt_key]), N, K)
                    assert len(data_b) == d_sz and len(scale_b) == s_sz
                    writer._write_at(blob_abs + int(entries[e][doff_key]) - blob_rel, data_b)
                    writer._write_at(blob_abs + int(entries[e][soff_key]) - blob_rel, scale_b)

    _write_matrix_list(raw_w1, mxfp4_w1, lut1, scale1, map1, (N1, K1),
                       group["w1_abs"], group["w1_rel"], True)
    _write_matrix_list(raw_w2, mxfp4_w2, lut2, scale2, map2, (N2, K2),
                       group["w2_abs"], group["w2_rel"], False)
    writer.finish_moe_group(entries.tobytes())

    info = {
        "prefix": prefix,
        "num_experts": E,
        "mxfp4_w1": int(mxfp4_w1.sum()),
        "mxfp3_w1": int(E - mxfp4_w1.sum()),
        "mxfp4_w2": int(mxfp4_w2.sum()),
        "mxfp3_w2": int(E - mxfp4_w2.sum()),
        "lut_w1": [int(x) for x in lut1],
        "lut_scale_w1": float(scale1),
        "lut_w2": [int(x) for x in lut2],
        "lut_scale_w2": float(scale2),
        "lut_fit_rel_mse_w1": float(stats1["rel_mse"]),
        "lut_fit_rel_mse_w2": float(stats2["rel_mse"]),
        "w1_blob_bytes": int(group["w1_bytes"]),
        "w2_blob_bytes": int(group["w2_bytes"]),
    }
    if need_entries:
        info["entries"] = entries
    return info


# ---------------------------------------------------------------------------
# Full checkpoint packer
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class PackJob:
    kind: str  # "arr" | "moe"
    name: str = ""
    dtype: int = 0
    flags: int = 0
    shape: Tuple[int, ...] = ()
    src_keys: Tuple[str, ...] = ()
    chunked: bool = False
    # moe fields
    prefix: str = ""
    sublayer: object = None  # int sublayer or "mtp_layers.0"
    w1_shape: Tuple[int, int] = (0, 0)
    w2_shape: Tuple[int, int] = (0, 0)
    moe_layer_idx: int = -1


def build_full_jobs(store, cfg: MchkConfig):
    """Build deterministic canonical tensor order + allocation-size plan."""
    mixers, ffns, sub = sublayer_indices_by_block()
    jobs: List[PackJob] = []
    moe_blocks = [b for b in range(cfg.num_blocks) if cfg.block_ffn_type[b] == MchkFfnType.MOE]

    def arr(name, dtype, shape, keys, flags=0, chunked=False):
        jobs.append(PackJob(kind="arr", name=name, dtype=int(dtype), flags=flags,
                            shape=tuple(int(s) for s in shape),
                            src_keys=tuple(keys), chunked=chunked))

    # Globals
    arr("tok_embeddings.weight", MchkDType.INT8_ROW,
        store.shape("tok_embeddings.weight"), ["tok_embeddings.weight"], chunked=True)
    arr("wide_residual_readout.read_logit", MchkDType.F32,
        store.shape("wide_residual_readout.read_logit"),
        ["wide_residual_readout.read_logit"])
    arr("norm.weight", MchkDType.F32, store.shape("norm.weight"), ["norm.weight"])
    arr("output.weight", MchkDType.INT8_BLK32, store.shape("output.weight"),
        ["output.weight"], chunked=True)

    # Decoder blocks
    for b in range(cfg.num_blocks):
        s_mix, s_dense = sub[b]
        L = f"layers.{s_mix}."
        p = f"blocks.{b}"
        arr(f"{p}.attn_norm.weight", MchkDType.F32, store.shape(L + "attention_norm.weight"),
            [L + "attention_norm.weight"])
        for canon, src in (("read_logit", "reader.read_logit"),
                           ("write_logit", "writer.write_logit"),
                           ("retention_logit", "writer.discount.retention_logit")):
            arr(f"{p}.attn_conn.{canon}", MchkDType.F32,
                store.shape(L + "attention_connection." + src),
                [L + "attention_connection." + src])

        if cfg.block_mixer_type[b] == MchkMixerType.GDP:
            qk = cfg.gdp_num_qk_heads * cfg.gdp_qk_head_dim
            kd = cfg.gdp_num_qk_heads * cfg.gdp_num_householder * cfg.gdp_qk_head_dim
            vd = cfg.gdp_num_v_heads * cfg.gdp_num_householder * cfg.gdp_v_head_dim
            od = cfg.gdp_num_v_heads * cfg.gdp_v_head_dim
            wq_shape = store.shape(L + "attention.wq.weight")
            arr(f"{p}.gdp.wqkv_gate", MchkDType.INT8_BLK32, (qk + kd + vd + od, wq_shape[1]),
                [L + f"attention.{x}.weight" for x in ("wq", "wk", "wv", "wo_gate")])
            arr(f"{p}.gdp.w_decay_beta", MchkDType.F16,
                (cfg.gdp_num_v_heads * (1 + cfg.gdp_num_householder), wq_shape[1]),
                [L + "attention.w_decay.weight", L + "attention.w_beta.weight"])
            conv_q = store.shape(L + "attention.q_conv1d.weight")
            arr(f"{p}.gdp.conv1d", MchkDType.F16, (qk + kd + vd, conv_q[1]),
                [L + f"attention.{x}.weight" for x in ("q_conv1d", "k_conv1d", "v_conv1d")])
            arr(f"{p}.gdp.A_log", MchkDType.F32, cfg_shape(store, L + "attention.decay.A_log"),
                [L + "attention.decay.A_log"])
            arr(f"{p}.gdp.dt_bias", MchkDType.F32, cfg_shape(store, L + "attention.decay.dt_bias"),
                [L + "attention.decay.dt_bias"])
            arr(f"{p}.gdp.o_norm.weight", MchkDType.F32,
                store.shape(L + "attention.o_norm.weight"),
                [L + "attention.o_norm.weight"])
            wo_shape = store.shape(L + "attention.wo.weight")
            arr(f"{p}.gdp.wo", MchkDType.INT8_BLK32, wo_shape, [L + "attention.wo.weight"])
        elif cfg.block_mixer_type[b] == MchkMixerType.DSA:
            Hd = cfg.dsa_num_heads * cfg.dsa_head_dim
            d = cfg.dsa_head_dim
            wq_shape = store.shape(L + "attention.wq.weight")
            arr(f"{p}.dsa.wqkv", MchkDType.INT8_BLK32, (Hd + 2 * d, wq_shape[1]),
                [L + f"attention.{x}.weight" for x in ("wq", "wk", "wv")])
            arr(f"{p}.dsa.wo", MchkDType.INT8_BLK32,
                store.shape(L + "attention.wo.weight"), [L + "attention.wo.weight"])
            arr(f"{p}.dsa.idx.q_input_norm.weight", MchkDType.F32,
                store.shape(L + "attention.indexer.q_input_norm.weight"),
                [L + "attention.indexer.q_input_norm.weight"])
            arr(f"{p}.dsa.idx.q_input_norm.bias", MchkDType.F32,
                store.shape(L + "attention.indexer.q_input_norm.bias"),
                [L + "attention.indexer.q_input_norm.bias"])
            arr(f"{p}.dsa.idx.wq_b", MchkDType.INT8_BLK32,
                store.shape(L + "attention.indexer.wq_b.weight"),
                [L + "attention.indexer.wq_b.weight"])
            arr(f"{p}.dsa.idx.wk", MchkDType.INT8_BLK32,
                store.shape(L + "attention.indexer.wk.weight"),
                [L + "attention.indexer.wk.weight"])
            arr(f"{p}.dsa.idx.weights_proj", MchkDType.F16,
                store.shape(L + "attention.indexer.weights_proj.weight"),
                [L + "attention.indexer.weights_proj.weight"])
            arr(f"{p}.dsa.idx.k_norm.weight", MchkDType.F32,
                store.shape(L + "attention.indexer.k_norm.weight"),
                [L + "attention.indexer.k_norm.weight"])
            arr(f"{p}.dsa.idx.k_norm.bias", MchkDType.F32,
                store.shape(L + "attention.indexer.k_norm.bias"),
                [L + "attention.indexer.k_norm.bias"])
        else:
            raise ValueError(f"bad mixer type at block {b}")

        if cfg.block_ffn_type[b] == MchkFfnType.DENSE:
            s = s_dense
            assert s is not None
            Ld = f"layers.{s}."
            arr(f"{p}.ffn_norm.weight", MchkDType.F32,
                store.shape(Ld + "ffn_norm.weight"), [Ld + "ffn_norm.weight"])
            for canon, src in (("read_logit", "reader.read_logit"),
                               ("write_logit", "writer.write_logit"),
                               ("retention_logit", "writer.discount.retention_logit")):
                arr(f"{p}.ffn_conn.{canon}", MchkDType.F32,
                    store.shape(Ld + "ffn_connection." + src),
                    [Ld + "ffn_connection." + src])
            arr(f"{p}.ffn.w1", MchkDType.INT8_BLK32,
                store.shape(Ld + "ffn.ffn.w1.weight"), [Ld + "ffn.ffn.w1.weight"])
            arr(f"{p}.ffn.w2", MchkDType.INT8_BLK32,
                store.shape(Ld + "ffn.ffn.w2.weight"), [Ld + "ffn.ffn.w2.weight"])
        elif cfg.block_ffn_type[b] == MchkFfnType.MOE:
            mp = f"{p}.moe"
            arr(f"{p}.ffn_norm.weight", MchkDType.F32,
                store.shape(L + "ffn_norm.weight"), [L + "ffn_norm.weight"])
            for canon, src in (("read_logit", "reader.read_logit"),
                               ("write_logit", "writer.write_logit"),
                               ("retention_logit", "writer.discount.retention_logit")):
                arr(f"{p}.ffn_conn.{canon}", MchkDType.F32,
                    store.shape(L + "ffn_connection." + src),
                    [L + "ffn_connection." + src])
            arr(f"{mp}.shortcut_read_logit", MchkDType.F32,
                store.shape(L + "shortcut_moe_reader.read_logit"),
                [L + "shortcut_moe_reader.read_logit"])
            arr(f"{mp}.shortcut_norm.weight", MchkDType.F32,
                store.shape(L + "shortcut_moe_pre_norm.weight"),
                [L + "shortcut_moe_pre_norm.weight"])
            arr(f"{mp}.gate.weight", MchkDType.F16,
                store.shape(L + "gate.weight"), [L + "gate.weight"])
            arr(f"{mp}.router_biases", MchkDType.F32,
                store.shape(L + "router_biases"), [L + "router_biases"])
            arr(f"{mp}.down_proj", MchkDType.F16,
                store.shape(L + "routed_expert_down_proj.weight"),
                [L + "routed_expert_down_proj.weight"])
            arr(f"{mp}.up_proj", MchkDType.F16,
                store.shape(L + "routed_expert_up_proj.weight"),
                [L + "routed_expert_up_proj.weight"])
            arr(f"{mp}.expert_norm.weight", MchkDType.F32,
                store.shape(L + "routed_expert_norm.weight"),
                [L + "routed_expert_norm.weight"])
            arr(f"{mp}.shared.w1", MchkDType.INT8_BLK32,
                store.shape(L + "shared_experts.w1.weight"),
                [L + "shared_experts.w1.weight"])
            arr(f"{mp}.shared.w2", MchkDType.INT8_BLK32,
                store.shape(L + "shared_experts.w2.weight"),
                [L + "shared_experts.w2.weight"])
            # routed expert group (table + blobs)
            ex0_w1 = store.shape(L + "experts.0.w1.weight")
            ex0_w2 = store.shape(L + "experts.0.w2.weight")
            w1_shape = (ex0_w1[0], ex0_w1[1] * 2)
            w2_shape = (ex0_w2[0], ex0_w2[1] * 2)
            jobs.append(PackJob(
                kind="moe", prefix=mp, sublayer=s_mix,
                w1_shape=w1_shape, w2_shape=w2_shape,
                moe_layer_idx=moe_blocks.index(b)))
        elif cfg.block_ffn_type[b] == MchkFfnType.NONE:
            pass
        else:
            raise ValueError(f"bad ffn type at block {b}")

    # MTP
    arr("mtp.norm_e.weight", MchkDType.F32, store.shape("mtp_norm_e.weight"),
        ["mtp_norm_e.weight"])
    arr("mtp.norm_h.weight", MchkDType.F32, store.shape("mtp_norm_h.weight"),
        ["mtp_norm_h.weight"])
    arr("mtp.norm.weight", MchkDType.F32, store.shape("mtp_norm.weight"),
        ["mtp_norm.weight"])
    arr("mtp.linear", MchkDType.INT8_BLK32, store.shape("mtp_linear.weight"),
        ["mtp_linear.weight"])
    arr("mtp.attn_norm.weight", MchkDType.F32,
        store.shape("mtp_layers.0.attention_norm.weight"),
        ["mtp_layers.0.attention_norm.weight"])
    arr("mtp.ffn_norm.weight", MchkDType.F32,
        store.shape("mtp_layers.0.ffn_norm.weight"),
        ["mtp_layers.0.ffn_norm.weight"])
    ML = "mtp_layers.0.attention."
    has_ml = "mtp_layers.0."
    Hd = cfg.dsa_num_heads * cfg.dsa_head_dim
    d = cfg.dsa_head_dim
    arr("mtp.dsa.wqkv", MchkDType.INT8_BLK32,
        (Hd + 2 * d, store.shape(ML + "wq.weight")[1]),
        [ML + f"{x}.weight" for x in ("wq", "wk", "wv")])
    arr("mtp.dsa.wo", MchkDType.INT8_BLK32, store.shape(ML + "wo.weight"),
        [ML + "wo.weight"])
    arr("mtp.dsa.idx.q_input_norm.weight", MchkDType.F32,
        store.shape(ML + "indexer.q_input_norm.weight"),
        [ML + "indexer.q_input_norm.weight"])
    arr("mtp.dsa.idx.q_input_norm.bias", MchkDType.F32,
        store.shape(ML + "indexer.q_input_norm.bias"),
        [ML + "indexer.q_input_norm.bias"])
    arr("mtp.dsa.idx.wq_b", MchkDType.INT8_BLK32,
        store.shape(ML + "indexer.wq_b.weight"), [ML + "indexer.wq_b.weight"])
    arr("mtp.dsa.idx.wk", MchkDType.INT8_BLK32,
        store.shape(ML + "indexer.wk.weight"), [ML + "indexer.wk.weight"])
    arr("mtp.dsa.idx.weights_proj", MchkDType.F16,
        store.shape(ML + "indexer.weights_proj.weight"),
        [ML + "indexer.weights_proj.weight"])
    arr("mtp.dsa.idx.k_norm.weight", MchkDType.F32,
        store.shape(ML + "indexer.k_norm.weight"), [ML + "indexer.k_norm.weight"])
    arr("mtp.dsa.idx.k_norm.bias", MchkDType.F32,
        store.shape(ML + "indexer.k_norm.bias"), [ML + "indexer.k_norm.bias"])
    arr("mtp.moe.shortcut_norm.weight", MchkDType.F32,
        store.shape(has_ml + "shortcut_moe_pre_norm.weight"),
        [has_ml + "shortcut_moe_pre_norm.weight"])
    arr("mtp.moe.gate.weight", MchkDType.F16, store.shape(has_ml + "gate.weight"),
        [has_ml + "gate.weight"])
    arr("mtp.moe.router_biases", MchkDType.F32,
        store.shape(has_ml + "router_biases"), [has_ml + "router_biases"])
    arr("mtp.moe.down_proj", MchkDType.F16,
        store.shape(has_ml + "routed_expert_down_proj.weight"),
        [has_ml + "routed_expert_down_proj.weight"])
    arr("mtp.moe.up_proj", MchkDType.F16,
        store.shape(has_ml + "routed_expert_up_proj.weight"),
        [has_ml + "routed_expert_up_proj.weight"])
    arr("mtp.moe.expert_norm.weight", MchkDType.F32,
        store.shape(has_ml + "routed_expert_norm.weight"),
        [has_ml + "routed_expert_norm.weight"])
    arr("mtp.moe.shared.w1", MchkDType.INT8_BLK32,
        store.shape(has_ml + "shared_experts.w1.weight"),
        [has_ml + "shared_experts.w1.weight"])
    arr("mtp.moe.shared.w2", MchkDType.INT8_BLK32,
        store.shape(has_ml + "shared_experts.w2.weight"),
        [has_ml + "shared_experts.w2.weight"])
    ex0_w1 = store.shape(has_ml + "experts.0.w1.weight")
    ex0_w2 = store.shape(has_ml + "experts.0.w2.weight")
    jobs.append(PackJob(
        kind="moe", prefix="mtp.moe", sublayer="mtp_layers.0",
        w1_shape=(ex0_w1[0], ex0_w1[1] * 2),
        w2_shape=(ex0_w2[0], ex0_w2[1] * 2),
        moe_layer_idx=len(moe_blocks)))

    # Vision encoder (canonical vit.* names)
    arr("vit.patch_conv", MchkDType.F16,
        store.shape("vision_encoder.patch_conv.weight"),
        ["vision_encoder.patch_conv.weight"])
    arr("vit.ln_pre.weight", MchkDType.F32,
        store.shape("vision_encoder.ln_pre.weight"),
        ["vision_encoder.ln_pre.weight"])
    for i in range(cfg.vit_num_layers):
        V = f"vision_encoder.transformer.layers.{i}."
        p = f"vit.layers.{i}"
        arr(f"{p}.attention_norm.weight", MchkDType.F32,
            store.shape(V + "attention_norm.weight"), [V + "attention_norm.weight"])
        for w in ("wq", "wk", "wv", "wo"):
            arr(f"{p}.attention.{w}.weight", MchkDType.MXFP3,
                store.shape(V + f"attention.{w}.weight"), [V + f"attention.{w}.weight"],
                flags=MCHK_FLAG_UE5M3_SCALE)
        arr(f"{p}.ffn_norm.weight", MchkDType.F32,
            store.shape(V + "ffn_norm.weight"), [V + "ffn_norm.weight"])
        for w in ("w1", "w2", "w3"):
            arr(f"{p}.feed_forward.{w}.weight", MchkDType.MXFP3,
                store.shape(V + f"feed_forward.{w}.weight"), [V + f"feed_forward.{w}.weight"],
                flags=MCHK_FLAG_UE5M3_SCALE)
    arr("vit.pre_proj_norm.weight", MchkDType.F32,
        store.shape("pre_mm_projector_norm.weight"), ["pre_mm_projector_norm.weight"])
    arr("vit.patch_merger", MchkDType.F16,
        store.shape("patch_merger.merging_layer.weight"),
        ["patch_merger.merging_layer.weight"])
    arr("vit.adapter.w_in", MchkDType.F16,
        store.shape("vision_language_adapter.w_in.weight"),
        ["vision_language_adapter.w_in.weight"])
    arr("vit.adapter.w_out", MchkDType.F16,
        store.shape("vision_language_adapter.w_out.weight"),
        ["vision_language_adapter.w_out.weight"])
    return jobs, moe_blocks


def cfg_shape(store, key):
    return store.shape(key)


def load_fused_float32(store, keys: Sequence[str]) -> torch.Tensor:
    if len(keys) == 1:
        return store.load_weight_float32(keys[0])
    parts = [store.load_weight_float32(k) for k in keys]
    return torch.cat(parts, dim=0)


def quantize_matrix_bytes(w: np.ndarray, dtype: int, flags: int = 0):
    if dtype == MchkDType.MXFP4:
        if flags & MCHK_FLAG_UE5M3_SCALE:
            nib, sc = quantize_mxfp4_ue5m3_matrix(w)
        else:
            nib, sc = quantize_mxfp4_matrix(w)
        return pack_mxfp4_data_scales(nib, sc)
    if dtype == MchkDType.INT8_BLK32:
        return quantize_int8_blk32_matrix(w)
    if dtype == MchkDType.INT8_ROW:
        return quantize_int8_row_matrix(w, per_row_scale=bool(flags & mf.MCHK_FLAG_PER_ROW_SCALE))
    raise ValueError(dtype)


def _chunked_int8_row_write(writer, job: PackJob, store) -> None:
    key = job.src_keys[0]
    N, K = job.shape
    flags = job.flags
    per_row = bool(flags & mf.MCHK_FLAG_PER_ROW_SCALE)
    data = np.empty((N, K), dtype=np.int8)
    if per_row:
        scales = np.empty((N,), dtype=np.float16)
        chunk = max(1, (1 << 26) // max(K, 1))
        for start in range(0, N, chunk):
            end = min(N, start + chunk)
            w = store.get_range(key, start, end).float().numpy()
            d, s = quantize_int8_row_matrix(w, per_row_scale=True)
            data[start:end] = np.frombuffer(d, dtype=np.int8).reshape(end - start, K)
            scales[start:end] = np.frombuffer(s, dtype="<f2").reshape(end - start)
    else:
        scales = np.empty((N, K // 32), dtype=np.float16)
        chunk = max(1, ((1 << 26) // max(K, 1)) // 32 * 32)
        for start in range(0, N, chunk):
            end = min(N, start + chunk)
            w = store.get_range(key, start, end).float().numpy()
            d, s = quantize_int8_row_matrix(w, per_row_scale=False)
            data[start:end] = np.frombuffer(d, dtype=np.int8).reshape(end - start, K)
            scales[start:end] = np.frombuffer(s, dtype="<f2").reshape(end - start, K // 32)
    writer.add_tensor(job.name, job.dtype, job.shape, data,
                      scales.astype("<f2"), flags=flags)


def _chunked_int8_blk32_write(writer, job: PackJob, store) -> None:
    key = job.src_keys[0]
    N, K = job.shape
    nt, kt = N // 32, K // 32
    data_bytes_total = N * K
    scale_bytes_total = nt * kt * 32 * 2
    data_buf = bytearray(data_bytes_total)
    scale_buf = bytearray(scale_bytes_total)
    d_cursor = 0
    s_cursor = 0
    chunk_rows = max(32, ((1 << 26) // max(K, 1)) // 32 * 32)
    for start in range(0, N, chunk_rows):
        end = min(N, start + chunk_rows)
        # keep chunk multiple of 32 (N is multiple of 32)
        w = store.get_range(key, start, end).float().numpy()
        d, s = quantize_int8_blk32_matrix(w)
        data_buf[d_cursor:d_cursor + len(d)] = d
        scale_buf[s_cursor:s_cursor + len(s)] = s
        d_cursor += len(d)
        s_cursor += len(s)
    assert d_cursor == data_bytes_total and s_cursor == scale_bytes_total
    writer.add_tensor(job.name, job.dtype, job.shape,
                      bytes(data_buf), bytes(scale_buf), flags=job.flags)


def write_full_tensor_job(writer: MchkWriter, job: PackJob, store) -> None:
    if job.chunked:
        if job.dtype == MchkDType.INT8_ROW:
            return _chunked_int8_row_write(writer, job, store)
        if job.dtype == MchkDType.INT8_BLK32:
            return _chunked_int8_blk32_write(writer, job, store)
        raise ValueError("unsupported chunked job")
    if job.dtype in (MchkDType.F32, MchkDType.F16):
        t = load_fused_float32(store, job.src_keys)
        arr = t.numpy()
        if job.dtype == MchkDType.F32:
            data = np.ascontiguousarray(arr, dtype="<f4")
            writer.add_tensor(job.name, job.dtype, job.shape, data)
        else:
            data = np.ascontiguousarray(arr, dtype="<f2")
            writer.add_tensor(job.name, job.dtype, job.shape, data)
        return
    # quantized matrix
    t = load_fused_float32(store, job.src_keys)
    assert tuple(t.shape) == tuple(job.shape), (job.name, t.shape, job.shape)
    w = t.numpy().astype(np.float32, copy=False)
    if job.dtype == MchkDType.MXFP3:
        data, scales, lut, lut_scale = quantize_mxfp3_ue5m3_matrix(w)
        writer.add_tensor(job.name, job.dtype, job.shape, data, scales,
                          flags=job.flags, lut=lut, lut_scale=lut_scale)
    else:
        data, scales = quantize_matrix_bytes(w, job.dtype, job.flags)
        writer.add_tensor(job.name, job.dtype, job.shape, data, scales, flags=job.flags)


def compute_pack_strategy(jobs: Sequence[PackJob], moe_blocks: Sequence[int],
                          cfg: MchkConfig, calib_path: Optional[str],
                          target_gb: float):
    """Rank all 29x512x2 routed expert matrices and choose MXFP4 count under budget."""
    E = cfg.moe_num_experts
    moe_prefixes = [f"blocks.{b}.moe" for b in moe_blocks] + ["mtp.moe"]
    L = len(moe_prefixes)
    assert L == 29
    stats = None
    if calib_path and os.path.exists(calib_path):
        stats = np.load(calib_path)
        print(f"[pack] loaded calibration stats from {calib_path}: "
              f"{len(stats.files)} arrays", flush=True)
    else:
        print("[pack] calibration stats not found; using layer-priority ranking only",
              flush=True)

    rankings = []  # (score, layer_idx, which(0=w1,1=w2), expert)
    for li, prefix in enumerate(moe_prefixes):
        rf = None
        imp = None
        if stats is not None:
            k_rf = f"{prefix}.routing_freq"
            k_imp = f"{prefix}.expert_importance"
            if k_rf in stats.files:
                rf = np.asarray(stats[k_rf], dtype=np.float64).reshape(-1)
            if k_imp in stats.files:
                imp = np.asarray(stats[k_imp], dtype=np.float64).reshape(-1)
        if rf is None or rf.shape[0] != E:
            rf = np.full(E, 1.0 / E)
        if imp is None or imp.shape[0] != E:
            imp = np.full(E, 1.0 / E)
        if rf.sum() > 0:
            rf = rf / rf.sum()
        else:
            rf = np.full(E, 1.0 / E)
        if imp.sum() > 0:
            imp = imp / imp.sum()
        else:
            imp = np.full(E, 1.0 / E)
        rf_scaled = rf * E  # mean 1
        imp_scaled = imp * E
        cal = 0.25 + 0.75 * (0.5 * rf_scaled + 0.5 * imp_scaled)
        if li < 28:
            pos = li / 27.0
            early_late = 1.0 + 0.55 * np.exp(-pos / 0.12) + 0.55 * np.exp(-(1.0 - pos) / 0.12)
        else:
            early_late = 1.60  # MTP drafter sensitivity (higher speculative acceptance!)
        for which in (0, 1):
            proj = 1.30 if which == 1 else 1.0  # w2 down-projection priority
            layer_proj = early_late * proj
            base = layer_proj * cal
            for e in range(E):
                rankings.append((float(base[e]), li, which, e))
    rankings.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
    lw_of_rank = np.array([r[1] * 2 + r[2] for r in rankings], dtype=np.int32)
    Nmat = len(rankings)
    assert Nmat == L * E * 2

    # Base aligned contribution of non-MoE jobs
    sum_non_moe = 0
    for job in jobs:
        if job.kind == "arr":
            sum_non_moe += tensor_aligned_contribution(job.dtype, job.shape, job.flags)
    mobj = [j for j in jobs if j.kind == "moe"]
    assert len(mobj) == L
    w1_shapes = [j.w1_shape for j in mobj]
    w2_shapes = [j.w2_shape for j in mobj]

    def upper_bound_for_k(K: int) -> Tuple[int, int]:
        lw_counts = np.bincount(lw_of_rank[:K], minlength=L * 2)
        aligned = MCHK_PREFIX_RESERVE + sum_non_moe
        for li in range(L):
            aligned += moe_group_aligned_contribution(
                E, w1_shapes[li], w2_shapes[li],
                int(lw_counts[2 * li]), int(lw_counts[2 * li + 1]))
        # slab page padding is < page_align per slab, at most MCHK_MAX_SLABS slabs
        ub = aligned + MCHK_MAX_SLABS * MCHK_PAGE_ALIGN + 1024
        return ub, aligned

    target_bytes = int(round(float(target_gb) * 1e9))
    effective_target = min(target_bytes, MCHK_HARD_CAP_BYTES)
    ub0, aligned0 = upper_bound_for_k(0)
    print(f"[pack] target={target_gb:.3f} GB ({target_bytes:,} bytes), "
          f"all-MXFP3 upper bound={ub0:,} bytes (aligned={aligned0:,})", flush=True)
    if ub0 > effective_target:
        raise ValueError("target budget too small even for all-MXFP3 routed experts")
    lo, hi = 0, Nmat
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if upper_bound_for_k(mid)[0] <= effective_target:
            lo = mid
        else:
            hi = mid - 1
    K = lo
    ubK, alignedK = upper_bound_for_k(K)
    print(f"[pack] selected {K}/{Nmat} routed matrices ({100.0*K/Nmat:.2f}%) as native "
          f"MXFP4; predicted upper bound={ubK:,} bytes", flush=True)

    # Build per-layer selection masks and per-layer importance weights for LUTs
    flags_w1 = np.zeros((L, E), dtype=bool)
    flags_w2 = np.zeros((L, E), dtype=bool)
    for rank_idx in range(K):
        score, li, which, e = rankings[rank_idx]
        if which == 0:
            flags_w1[li, e] = True
        else:
            flags_w2[li, e] = True
    exp_weights_w1 = np.ones((L, E), dtype=np.float64)
    exp_weights_w2 = np.ones((L, E), dtype=np.float64)
    if stats is not None:
        for li, prefix in enumerate(moe_prefixes):
            k_imp = f"{prefix}.expert_importance"
            if k_imp in stats.files:
                imp = np.asarray(stats[k_imp], dtype=np.float64).reshape(-1)
                if imp.shape[0] == E and imp.sum() > 0:
                    imp = imp / imp.sum()
                    w = np.clip(imp * E, 0.25, 8.0)
                    exp_weights_w1[li] = w
                    exp_weights_w2[li] = w
    return {
        "K": K, "Nmat": Nmat, "target_bytes": target_bytes,
        "effective_target": effective_target, "predicted_upper_bound": ubK,
        "predicted_aligned": alignedK,
        "flags_w1": flags_w1, "flags_w2": flags_w2,
        "exp_weights_w1": exp_weights_w1, "exp_weights_w2": exp_weights_w2,
        "moe_prefixes": moe_prefixes,
        "stats_loaded": stats is not None,
    }


def load_raw_experts(store, sublayer, E: int):
    """Read all E experts' native row-major MXFP4 weights/scales for a layer."""
    if sublayer == "mtp_layers.0":
        base_fn = lambda e: f"mtp_layers.0.experts.{e}"
    else:
        base_fn = lambda e: f"layers.{sublayer}.experts.{e}"
    raw_w1 = []
    raw_w2 = []
    for e in range(E):
        base = base_fn(e)
        w1_t = store.get_tensor(base + ".w1.weight")
        s1_t = store.get_tensor(base + ".w1.weight_scale")
        w2_t = store.get_tensor(base + ".w2.weight")
        s2_t = store.get_tensor(base + ".w2.weight_scale")
        raw_w1.append((
            w1_t.contiguous().numpy().astype(np.uint8, copy=False),
            s1_t.contiguous().numpy().astype(np.uint8, copy=False),
        ))
        raw_w2.append((
            w2_t.contiguous().numpy().astype(np.uint8, copy=False),
            s2_t.contiguous().numpy().astype(np.uint8, copy=False),
        ))
    return raw_w1, raw_w2


def pack_full(args) -> dict:
    from reference_runner import CheckpointStore, verify_qscale_dtypes
    cfg = full_config()
    # Verify hybrid pattern from params.json matches SPEC
    params_path = os.path.join(args.checkpoint, "params.json")
    if os.path.exists(params_path):
        with open(params_path) as f:
            params = json.load(f)
        pat = params.get("hybrid_layer_pattern")
        if pat and pat != HYBRID_LAYER_PATTERN:
            raise ValueError("checkpoint hybrid_layer_pattern differs from SPEC")
    store = CheckpointStore(args.checkpoint)
    rep = verify_qscale_dtypes(store, verbose=False)
    print(f"[pack] qscale verification: {rep['num_pairs']} pairs, counts={rep['counts']}", flush=True)
    assert all(action == "PASSTHROUGH_NO_MULTIPLY" or action == "DEQUANT_FP8_WITH_SCALE"
               for _, _, _, _, _, action in rep["rows"])

    jobs, moe_blocks = build_full_jobs(store, cfg)
    print(f"[pack] planned {len(jobs)} tensor jobs "
          f"({sum(1 for j in jobs if j.kind == 'arr')} direct, "
          f"{sum(1 for j in jobs if j.kind == 'moe')} MoE groups)", flush=True)
    strategy = compute_pack_strategy(jobs, moe_blocks, cfg, args.calib, args.target_gb)

    out_path = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    writer = MchkWriter(out_path, cfg, prefix_reserve=MCHK_PREFIX_RESERVE)
    t0 = time.time()
    moe_job_idx = 0
    moe_infos = []
    for ji, job in enumerate(jobs):
        if job.kind == "arr":
            write_full_tensor_job(writer, job, store)
            if job.chunked:
                store.reopen_shards()
        else:
            li = job.moe_layer_idx
            raw_w1, raw_w2 = load_raw_experts(store, job.sublayer, cfg.moe_num_experts)
            info = write_moe_group_from_raw(
                writer, job.prefix, raw_w1, raw_w2, job.w1_shape, job.w2_shape,
                strategy["flags_w1"][li], strategy["flags_w2"][li],
                expert_weight_w1=strategy["exp_weights_w1"][li],
                expert_weight_w2=strategy["exp_weights_w2"][li],
                use_ue5m3=True)
            del raw_w1, raw_w2
            moe_infos.append(info)
            moe_job_idx += 1
            store.reopen_shards()
        if (ji + 1) % 25 == 0:
            store.reopen_shards()
            print(f"[pack] {ji+1}/{len(jobs)} {job.name or job.prefix} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
        elif job.kind == "moe":
            print(f"[pack] {ji+1}/{len(jobs)} {job.name or job.prefix} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
    header = writer.finalize(enforce_hard_cap=True)
    total = header.total_file_bytes
    enforce_hard_cap_bytes(total)
    assert total <= strategy["effective_target"], (
        f"internal budget overshoot: total {total:,} > target {strategy['effective_target']:,}")
    assert total <= int(round(float(args.target_gb) * 1e9)), (
        f"total {total:,} exceeds --target-gb")
    elapsed = time.time() - t0
    report = {
        "mode": "full",
        "out": out_path,
        "total_file_bytes": int(total),
        "total_gb": total / 1e9,
        "hard_cap_bytes": MCHK_HARD_CAP_BYTES,
        "num_tensors": header.num_tensors,
        "num_slabs": header.num_slabs,
        "slabs": [{"file_offset": s.file_offset, "byte_size": s.byte_size}
                  for s in header.slabs[:header.num_slabs]],
        "routed_matrices_mxfp4": int(strategy["K"]),
        "routed_matrices_mxfp3": int(strategy["Nmat"] - strategy["K"]),
        "routed_matrices_total": int(strategy["Nmat"]),
        "calib_stats_loaded": bool(strategy["stats_loaded"]),
        "moe_layers": moe_infos,
        "elapsed_sec": elapsed,
    }
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w") as f:
            json.dump(report, f, indent=2)
    print(f"[pack] DONE {out_path}: {total:,} bytes ({total/1e9:.4f} GB) <= "
          f"45,000,000,000 hard cap; slabs={header.num_slabs}; "
          f"MXFP4={strategy['K']}/{strategy['Nmat']} matrices; "
          f"elapsed={elapsed:.1f}s", flush=True)
    return report


# ---------------------------------------------------------------------------
# Synthetic tiny model packer
# ---------------------------------------------------------------------------
def _tiny_write_float(writer: MchkWriter, name: str, dtype: int,
                      shape: Sequence[int], w: np.ndarray, flags: int = 0):
    w = np.asarray(w, dtype=np.float32)
    assert tuple(w.shape) == tuple(shape), (name, w.shape, shape)
    if dtype == MchkDType.F32:
        writer.add_tensor(name, dtype, shape, np.ascontiguousarray(w, dtype="<f4"))
    elif dtype == MchkDType.F16:
        writer.add_tensor(name, dtype, shape, np.ascontiguousarray(w, dtype="<f2"))
    else:
        data, scales = quantize_matrix_bytes(w, dtype, flags)
        writer.add_tensor(name, dtype, shape, data, scales, flags=flags)


def _tiny_moe_raw(rng: np.random.Generator, E: int, w1_shape, w2_shape, scale=0.06):
    raw_w1 = []
    raw_w2 = []
    for e in range(E):
        w1 = (rng.standard_normal(w1_shape) * scale).astype(np.float32)
        w2 = (rng.standard_normal(w2_shape) * scale).astype(np.float32)
        n1, sc1 = quantize_mxfp4_matrix(w1)
        n2, sc2 = quantize_mxfp4_matrix(w2)
        u1 = (n1[:, 0::2] | (n1[:, 1::2] << 4)).astype(np.uint8)
        u2 = (n2[:, 0::2] | (n2[:, 1::2] << 4)).astype(np.uint8)
        raw_w1.append((u1, sc1.astype(np.uint8)))
        raw_w2.append((u2, sc2.astype(np.uint8)))
    return raw_w1, raw_w2


def pack_tiny(out_path: str) -> Tuple[MchkConfig, dict]:
    cfg = tiny_config()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    writer = MchkWriter(out_path, cfg, prefix_reserve=MCHK_PREFIX_RESERVE)
    rng = np.random.default_rng(20261218)
    D = cfg.dim
    V = cfg.vocab_size
    H = cfg.gdp_num_qk_heads
    Hv = cfg.gdp_num_v_heads
    dk = cfg.gdp_qk_head_dim
    dv = cfg.gdp_v_head_dim
    R = cfg.gdp_num_householder
    qdim = H * dk
    kdim = H * R * dk
    vdim = Hv * R * dv
    odim = Hv * dv
    E = cfg.moe_num_experts
    eh = cfg.moe_expert_hidden_dim
    el = cfg.moe_expert_latent_dim

    def W(shape, scale=0.06):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def ones(shape, noise=0.03):
        return (1.0 + rng.standard_normal(shape) * noise).astype(np.float32)

    # Globals
    _tiny_write_float(writer, "tok_embeddings.weight", MchkDType.INT8_ROW,
                      (V, D), W((V, D), 0.12))
    _tiny_write_float(writer, "wide_residual_readout.read_logit", MchkDType.F32,
                      (cfg.num_residual_streams,), rng.normal(0.0, 0.3, cfg.num_residual_streams))
    _tiny_write_float(writer, "norm.weight", MchkDType.F32, (D,), ones(D))
    _tiny_write_float(writer, "output.weight", MchkDType.INT8_BLK32,
                      (V, D), W((V, D), 0.06))

    moe_infos = []
    Hdsa = cfg.dsa_num_heads
    dsa_d = cfg.dsa_head_dim
    idxH = cfg.dsa_index_heads
    idxd = cfg.dsa_index_head_dim

    def write_dsa(prefix: str):
        _tiny_write_float(writer, f"{prefix}.wqkv", MchkDType.INT8_BLK32,
                          (Hdsa * dsa_d + 2 * dsa_d, D), W((Hdsa * dsa_d + 2 * dsa_d, D)))
        _tiny_write_float(writer, f"{prefix}.wo", MchkDType.INT8_BLK32,
                          (D, Hdsa * dsa_d), W((D, Hdsa * dsa_d)))
        _tiny_write_float(writer, f"{prefix}.idx.q_input_norm.weight", MchkDType.F32,
                          (D,), ones(D))
        _tiny_write_float(writer, f"{prefix}.idx.q_input_norm.bias", MchkDType.F32,
                          (D,), W((D,), 0.02))
        _tiny_write_float(writer, f"{prefix}.idx.wq_b", MchkDType.INT8_BLK32,
                          (idxH * idxd, D), W((idxH * idxd, D)))
        _tiny_write_float(writer, f"{prefix}.idx.wk", MchkDType.INT8_BLK32,
                          (idxd, D), W((idxd, D)))
        _tiny_write_float(writer, f"{prefix}.idx.weights_proj", MchkDType.F16,
                          (idxH, D), W((idxH, D)))
        _tiny_write_float(writer, f"{prefix}.idx.k_norm.weight", MchkDType.F32,
                          (idxd,), ones(idxd))
        _tiny_write_float(writer, f"{prefix}.idx.k_norm.bias", MchkDType.F32,
                          (idxd,), W((idxd,), 0.02))

    def write_gdp(prefix: str):
        _tiny_write_float(writer, f"{prefix}.gdp.wqkv_gate", MchkDType.MXFP4,
                          (qdim + kdim + vdim + odim, D),
                          W((qdim + kdim + vdim + odim, D)))
        _tiny_write_float(writer, f"{prefix}.gdp.w_decay_beta", MchkDType.F16,
                          (Hv + Hv * R, D), W((Hv + Hv * R, D)))
        _tiny_write_float(writer, f"{prefix}.gdp.conv1d", MchkDType.F16,
                          (qdim + kdim + vdim, cfg.gdp_conv_kernel),
                          W((qdim + kdim + vdim, cfg.gdp_conv_kernel)))
        _tiny_write_float(writer, f"{prefix}.gdp.A_log", MchkDType.F32,
                          (Hv,), rng.uniform(-1.5, -0.2, Hv))
        _tiny_write_float(writer, f"{prefix}.gdp.dt_bias", MchkDType.F32,
                          (Hv,), rng.normal(0.0, 0.3, Hv))
        _tiny_write_float(writer, f"{prefix}.gdp.o_norm.weight", MchkDType.F32,
                          (odim,), ones(odim))
        _tiny_write_float(writer, f"{prefix}.gdp.wo", MchkDType.MXFP4,
                          (D, odim), W((D, odim), 0.06))

    def write_dense(prefix: str):
        _tiny_write_float(writer, f"{prefix}.ffn.w1", MchkDType.MXFP4,
                          (cfg.dense_hidden_dim, D), W((cfg.dense_hidden_dim, D)))
        _tiny_write_float(writer, f"{prefix}.ffn.w2", MchkDType.MXFP4,
                          (D, cfg.dense_hidden_dim), W((D, cfg.dense_hidden_dim)))

    def write_moe(prefix: str, mix: np.random.Generator, layer_key: str):
        _tiny_write_float(writer, f"{prefix}.moe.shortcut_norm.weight", MchkDType.F32,
                          (D,), ones(D))
        _tiny_write_float(writer, f"{prefix}.moe.gate.weight", MchkDType.F16,
                          (E, D), W((E, D)))
        _tiny_write_float(writer, f"{prefix}.moe.router_biases", MchkDType.F32,
                          (E,), W((E,), 0.05))
        _tiny_write_float(writer, f"{prefix}.moe.down_proj", MchkDType.F16,
                          (el, D), W((el, D)))
        _tiny_write_float(writer, f"{prefix}.moe.up_proj", MchkDType.F16,
                          (D, el), W((D, el)))
        _tiny_write_float(writer, f"{prefix}.moe.expert_norm.weight", MchkDType.F32,
                          (el,), ones(el))
        _tiny_write_float(writer, f"{prefix}.moe.shared.w1", MchkDType.MXFP4,
                          (eh, D), W((eh, D)))
        _tiny_write_float(writer, f"{prefix}.moe.shared.w2", MchkDType.MXFP4,
                          (D, eh), W((D, eh)))
        raw_w1, raw_w2 = _tiny_moe_raw(mix, E, (eh, el), (el, eh))
        # deterministic mix of native MXFP4 and Bit-Sliced MXFP3 per expert/matrix
        flags1 = np.array([(e + 0) % 3 == 0 for e in range(E)], dtype=bool)
        flags2 = np.array([(e + 1) % 3 == 0 for e in range(E)], dtype=bool)
        info = write_moe_group_from_raw(
            writer, f"{prefix}.moe", raw_w1, raw_w2, (eh, el), (el, eh),
            flags1, flags2)
        info["layer_key"] = layer_key
        moe_infos.append(info)

    for b in range(cfg.num_blocks):
        p = f"blocks.{b}"
        _tiny_write_float(writer, f"{p}.attn_norm.weight", MchkDType.F32, (D,), ones(D))
        _tiny_write_float(writer, f"{p}.attn_conn.read_logit", MchkDType.F32, (3,),
                          rng.normal(0.0, 0.2, 3))
        _tiny_write_float(writer, f"{p}.attn_conn.write_logit", MchkDType.F32, (3,),
                          rng.normal(0.0, 0.2, 3))
        _tiny_write_float(writer, f"{p}.attn_conn.retention_logit", MchkDType.F32, (3,),
                          rng.normal(0.0, 0.2, 3))
        if cfg.block_mixer_type[b] == MchkMixerType.GDP:
            write_gdp(p)
        else:
            write_dsa(f"{p}.dsa")
        if cfg.block_ffn_type[b] == MchkFfnType.DENSE:
            _tiny_write_float(writer, f"{p}.ffn_norm.weight", MchkDType.F32, (D,), ones(D))
            _tiny_write_float(writer, f"{p}.ffn_conn.read_logit", MchkDType.F32, (3,),
                              rng.normal(0.0, 0.2, 3))
            _tiny_write_float(writer, f"{p}.ffn_conn.write_logit", MchkDType.F32, (3,),
                              rng.normal(0.0, 0.2, 3))
            _tiny_write_float(writer, f"{p}.ffn_conn.retention_logit", MchkDType.F32, (3,),
                              rng.normal(0.0, 0.2, 3))
            write_dense(p)
        elif cfg.block_ffn_type[b] == MchkFfnType.MOE:
            _tiny_write_float(writer, f"{p}.ffn_norm.weight", MchkDType.F32, (D,), ones(D))
            _tiny_write_float(writer, f"{p}.ffn_conn.read_logit", MchkDType.F32, (3,),
                              rng.normal(0.0, 0.2, 3))
            _tiny_write_float(writer, f"{p}.ffn_conn.write_logit", MchkDType.F32, (3,),
                              rng.normal(0.0, 0.2, 3))
            _tiny_write_float(writer, f"{p}.ffn_conn.retention_logit", MchkDType.F32, (3,),
                              rng.normal(0.0, 0.2, 3))
            _tiny_write_float(writer, f"{p}.moe.shortcut_read_logit", MchkDType.F32,
                              (3,), rng.normal(0.0, 0.2, 3))
            write_moe(p, rng, p)

    # MTP
    _tiny_write_float(writer, "mtp.norm_e.weight", MchkDType.F32, (D,), ones(D))
    _tiny_write_float(writer, "mtp.norm_h.weight", MchkDType.F32, (D,), ones(D))
    _tiny_write_float(writer, "mtp.norm.weight", MchkDType.F32, (D,), ones(D))
    _tiny_write_float(writer, "mtp.linear", MchkDType.INT8_BLK32, (D, 2 * D),
                      W((D, 2 * D)))
    _tiny_write_float(writer, "mtp.attn_norm.weight", MchkDType.F32, (D,), ones(D))
    _tiny_write_float(writer, "mtp.ffn_norm.weight", MchkDType.F32, (D,), ones(D))
    write_dsa("mtp.dsa")
    # mtp.moe has no shortcut_read_logit
    _tiny_write_float(writer, "mtp.moe.shortcut_norm.weight", MchkDType.F32, (D,), ones(D))
    _tiny_write_float(writer, "mtp.moe.gate.weight", MchkDType.F16, (E, D), W((E, D)))
    _tiny_write_float(writer, "mtp.moe.router_biases", MchkDType.F32, (E,),
                      W((E,), 0.05))
    _tiny_write_float(writer, "mtp.moe.down_proj", MchkDType.F16, (el, D), W((el, D)))
    _tiny_write_float(writer, "mtp.moe.up_proj", MchkDType.F16, (D, el), W((D, el)))
    _tiny_write_float(writer, "mtp.moe.expert_norm.weight", MchkDType.F32, (el,),
                      ones(el))
    _tiny_write_float(writer, "mtp.moe.shared.w1", MchkDType.MXFP4, (eh, D),
                      W((eh, D)))
    _tiny_write_float(writer, "mtp.moe.shared.w2", MchkDType.MXFP4, (D, eh),
                      W((D, eh)))
    raw_w1, raw_w2 = _tiny_moe_raw(rng, E, (eh, el), (el, eh))
    flags1 = np.array([(e + 0) % 3 == 0 for e in range(E)], dtype=bool)
    flags2 = np.array([(e + 1) % 3 == 0 for e in range(E)], dtype=bool)
    info = write_moe_group_from_raw(
        writer, "mtp.moe", raw_w1, raw_w2, (eh, el), (el, eh), flags1, flags2)
    info["layer_key"] = "mtp.moe"
    moe_infos.append(info)

    header = writer.finalize(enforce_hard_cap=True)
    enforce_hard_cap_bytes(header.total_file_bytes)
    meta = {
        "mode": "synthetic-tiny",
        "out": out_path,
        "total_file_bytes": int(header.total_file_bytes),
        "num_tensors": int(header.num_tensors),
        "num_slabs": int(header.num_slabs),
        "moe_layers": moe_infos,
        "config": {
            "dim": cfg.dim, "num_blocks": cfg.num_blocks,
            "vocab_size": cfg.vocab_size,
            "moe_num_experts": cfg.moe_num_experts,
            "moe_top_k": cfg.moe_top_k,
            "moe_expert_latent_dim": cfg.moe_expert_latent_dim,
            "moe_expert_hidden_dim": cfg.moe_expert_hidden_dim,
        },
    }
    print(f"[tiny] wrote {out_path}: {header.total_file_bytes:,} bytes, "
          f"{header.num_tensors} tensors, {header.num_slabs} slabs", flush=True)
    return cfg, meta


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Machonk offline quantizer/packer")
    ap.add_argument("--out", default=None, help="Full model .mchk output path")
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--calib", default="eval/calib_stats.npz")
    ap.add_argument("--target-gb", type=float, default=44.5,
                    help="Target output size in decimal GB (<=45.0 hard cap)")
    ap.add_argument("--report", default=None, help="Optional JSON report path")
    ap.add_argument("--synthetic-tiny", default=None, metavar="OUT_MCHK",
                    help="Generate tiny synthetic model .mchk and its reference outputs")
    ap.add_argument("--tiny-eval-dir", default="eval",
                    help="Directory for tiny_ref_logits.bin and tiny_layer_dumps/")
    ap.add_argument("--tiny-report", default=None)
    args = ap.parse_args()

    if args.synthetic_tiny:
        cfg, meta = pack_tiny(args.synthetic_tiny)
        # Run exact reference math by loading the packed .mchk back
        from reference_runner import MchkWeights, run_reference
        weights = MchkWeights(args.synthetic_tiny)
        tiny_prompts = [
            {"id": "tiny_prompt_0",
             "token_ids": [1, 7, 23, 99, 256, 311, 42, 128, 500, 3]},
            {"id": "tiny_prompt_1",
             "token_ids": [2, 400, 17, 88, 255, 301, 45, 511]},
        ]
        os.makedirs(args.tiny_eval_dir, exist_ok=True)
        out_logits = os.path.join(args.tiny_eval_dir, "tiny_ref_logits.bin")
        out_dumps = os.path.join(args.tiny_eval_dir, "tiny_layer_dumps")
        meta["prompts"] = tiny_prompts
        run_reference(
            weights, cfg, tiny_prompts,
            out_logits=out_logits,
            out_calib=None,
            out_layer_dumps=out_dumps,
            dump_prompt_index=0,
            dump_blocks=list(range(cfg.num_blocks)),
            verbose=True,
            extra_manifest={"model": "synthetic-tiny", "mchk_path": args.synthetic_tiny,
                            "tiny_prompts": tiny_prompts},
        )
        meta["tiny_ref_logits"] = out_logits
        meta["tiny_layer_dumps"] = out_dumps
        if args.tiny_report:
            with open(args.tiny_report, "w") as f:
                json.dump(meta, f, indent=2)
        print(f"[tiny] reference outputs: {out_logits}, {out_dumps}", flush=True)
        return

    if not args.out:
        raise SystemExit("--out is required unless --synthetic-tiny is used")
    pack_full(args)


if __name__ == "__main__":
    main()
