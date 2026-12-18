#!/usr/bin/env python3
"""Shared Machonk .mchk v1 format structs, layout helpers, and quantization kernels.

Everything in this module matches `include/machonk/format.h` byte-for-byte
(standard C/C++ struct layout, little-endian hosts) and implements the exact
tile-swizzled packing/dequantization rules from `docs/SPEC.md` and the header.
"""
from __future__ import annotations

import dataclasses
import enum
import mmap
import os
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constants (must match include/machonk/format.h)
# ---------------------------------------------------------------------------
MCHK_MAGIC = 0x4B48434D  # 'MCHK' little-endian
MCHK_VERSION = 1
MCHK_CACHE_ALIGN = 128
MCHK_PAGE_ALIGN = 16384
MCHK_HARD_CAP_BYTES = 45_000_000_000  # 45.0 GB (41.91 GiB)
# Multi-slab layout keeps each slab <= 14 GiB (below MTLBuffer maxBufferLength).
MCHK_MAX_SLAB_BYTES = 14 * 1024**3

MCHK_NUM_BLOCKS = 40
MCHK_NUM_SUBLAYERS = 72
MCHK_NUM_MOE_LAYERS = 28
MCHK_NUM_EXPERTS = 512
MCHK_NUM_RESIDUALS = 3
MCHK_MAX_SLABS = 16
MCHK_NAME_LEN = 96

# Header/file layout (ours, deterministic):
#   file offset 0      : MchkFileHeader (840 bytes + padding)
#   file offset 896    : MchkTensorDesc[num_tensors] (128-byte aligned)
#   first slab         : 16384-byte page aligned, starts after a reserved prefix
MCHK_TENSOR_TABLE_OFFSET = 896
MCHK_MAX_TENSORS_RESERVE = 2048
# 896 + 2048*184 = 377,728 -> round up to 16 KiB page = 393,216 bytes
MCHK_PREFIX_RESERVE = ((MCHK_TENSOR_TABLE_OFFSET + MCHK_MAX_TENSORS_RESERVE * 184 + MCHK_PAGE_ALIGN - 1) // MCHK_PAGE_ALIGN) * MCHK_PAGE_ALIGN

HYBRID_LAYER_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"


class MchkDType(enum.IntEnum):
    F32 = 0
    F16 = 1
    BF16 = 2
    INT8_BLK32 = 3
    MXFP4 = 4
    MXFP3 = 5
    INT8_ROW = 6


MCHK_FLAG_NONE = 0
MCHK_FLAG_FP8_SCALE = 1 << 0
MCHK_FLAG_PER_ROW_SCALE = 1 << 1
MCHK_FLAG_TRANSPOSED = 1 << 2
MCHK_FLAG_UE5M3_SCALE = 1 << 3


class MchkMixerType(enum.IntEnum):
    GDP = 0
    DSA = 1


class MchkFfnType(enum.IntEnum):
    NONE = 0
    DENSE = 1
    MOE = 2


def align_up(x: int, align: int) -> int:
    return (x + align - 1) // align * align


# ---------------------------------------------------------------------------
# Exact C-ABI struct packing
# ---------------------------------------------------------------------------
_MCHK_CONFIG_STRUCT = struct.Struct("<6I2fIf6I6If5If4I7If256s")
assert _MCHK_CONFIG_STRUCT.size == 420

_MCHK_SLAB_DESC_STRUCT = struct.Struct("<QQII")
assert _MCHK_SLAB_DESC_STRUCT.size == 24

# name[96], dtype, flags, ndim, shape[4], slab_id, reserved0, 4x pad,
# data_offset, data_bytes, scale_offset, scale_bytes, lut[8], lut_scale,
# reserved1  -> 184 bytes (C ABI size; sizeof(MchkTensorDesc) verified with clang)
_MCHK_TENSOR_DESC_STRUCT = struct.Struct("<96sIII4III4xQQQQ8bfI")
assert _MCHK_TENSOR_DESC_STRUCT.size == 184

_MCHK_FILE_HEADER_STRUCT = struct.Struct("<IIQQII" + "QQII" * 16 + "420s4x")
assert _MCHK_FILE_HEADER_STRUCT.size == 840

_MCHK_EXPERT_ENTRY_STRUCT = struct.Struct("<IIQQQQ")
assert _MCHK_EXPERT_ENTRY_STRUCT.size == 40

# Field offsets for tests / documentation
MCHK_TENSOR_DESC_OFFSETS = {
    "name": 0,
    "dtype": 96,
    "flags": 100,
    "ndim": 104,
    "shape": 108,
    "slab_id": 124,
    "reserved0": 128,
    "data_offset": 136,
    "data_bytes": 144,
    "scale_offset": 152,
    "scale_bytes": 160,
    "lut": 168,
    "lut_scale": 176,
    "reserved1": 180,
}
MCHK_FILE_HEADER_OFFSETS = {
    "magic": 0,
    "version": 4,
    "total_file_bytes": 8,
    "tensor_table_offset": 16,
    "num_tensors": 24,
    "num_slabs": 28,
    "slabs": 32,
    "config": 416,
}
MCHK_CONFIG_OFFSETS = {
    "dim": 0,
    "max_position_embeddings": 20,
    "norm_eps": 24,
    "relu2_clamp_scale": 28,
    "num_residual_streams": 32,
    "wide_residual_max_forget": 36,
    "gdp_num_qk_heads": 40,
    "dsa_num_heads": 64,
    "moe_num_experts": 92,
    "mtp_n_layers": 116,
    "vit_hidden_size": 132,
    "block_mixer_type": 164,
}


@dataclasses.dataclass
class MchkConfig:
    dim: int = 0
    num_blocks: int = 0
    num_sublayers: int = 0
    vocab_size: int = 0
    dense_hidden_dim: int = 0
    max_position_embeddings: int = 0
    norm_eps: float = 1e-5
    relu2_clamp_scale: float = 16.0

    num_residual_streams: int = 3
    wide_residual_max_forget: float = 0.1

    gdp_num_qk_heads: int = 24
    gdp_num_v_heads: int = 24
    gdp_qk_head_dim: int = 128
    gdp_v_head_dim: int = 64
    gdp_conv_kernel: int = 4
    gdp_num_householder: int = 3

    dsa_num_heads: int = 16
    dsa_num_kv_heads: int = 1
    dsa_head_dim: int = 256
    dsa_topk: int = 2048
    dsa_index_heads: int = 4
    dsa_index_head_dim: int = 128
    dsa_index_norm_eps: float = 1e-6

    moe_num_experts: int = 512
    moe_top_k: int = 10
    moe_expert_hidden_dim: int = 4096
    moe_expert_latent_dim: int = 768
    moe_num_shared_experts: int = 1
    moe_routed_scale: float = 3.16

    mtp_n_layers: int = 1
    mtp_depth: int = 3
    mtp_is_moe: int = 1
    mtp_shortcut_moe: int = 1

    vit_hidden_size: int = 2048
    vit_intermediate_size: int = 6144
    vit_num_layers: int = 30
    vit_num_heads: int = 16
    vit_patch_size: int = 14
    vit_spatial_merge_size: int = 2
    vit_image_size: int = 1540
    vit_rope_theta: float = 10000.0

    block_mixer_type: bytes = bytes(64)
    block_ffn_type: bytes = bytes(64)
    block_has_indexer: bytes = bytes(64)
    reserved_cfg: bytes = bytes(64)

    def pack(self) -> bytes:
        bm = bytes(self.block_mixer_type)[:64].ljust(64, b"\0")
        bf = bytes(self.block_ffn_type)[:64].ljust(64, b"\0")
        bi = bytes(self.block_has_indexer)[:64].ljust(64, b"\0")
        rc = bytes(self.reserved_cfg)[:64].ljust(64, b"\0")
        return _MCHK_CONFIG_STRUCT.pack(
            self.dim,
            self.num_blocks,
            self.num_sublayers,
            self.vocab_size,
            self.dense_hidden_dim,
            self.max_position_embeddings,
            float(self.norm_eps),
            float(self.relu2_clamp_scale),
            self.num_residual_streams,
            float(self.wide_residual_max_forget),
            self.gdp_num_qk_heads,
            self.gdp_num_v_heads,
            self.gdp_qk_head_dim,
            self.gdp_v_head_dim,
            self.gdp_conv_kernel,
            self.gdp_num_householder,
            self.dsa_num_heads,
            self.dsa_num_kv_heads,
            self.dsa_head_dim,
            self.dsa_topk,
            self.dsa_index_heads,
            self.dsa_index_head_dim,
            float(self.dsa_index_norm_eps),
            self.moe_num_experts,
            self.moe_top_k,
            self.moe_expert_hidden_dim,
            self.moe_expert_latent_dim,
            self.moe_num_shared_experts,
            float(self.moe_routed_scale),
            self.mtp_n_layers,
            self.mtp_depth,
            self.mtp_is_moe,
            self.mtp_shortcut_moe,
            self.vit_hidden_size,
            self.vit_intermediate_size,
            self.vit_num_layers,
            self.vit_num_heads,
            self.vit_patch_size,
            self.vit_spatial_merge_size,
            self.vit_image_size,
            float(self.vit_rope_theta),
            bm + bf + bi + rc,
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "MchkConfig":
        vals = _MCHK_CONFIG_STRUCT.unpack(buf[:420])
        (dim, num_blocks, num_sublayers, vocab_size, dense_hidden_dim,
         max_pos, norm_eps, relu2_clamp, nstreams, max_forget,
         gdp_hq, gdp_hv, gdp_dk, gdp_dv, gdp_k, gdp_r,
         dsa_h, dsa_kv, dsa_d, dsa_topk, dsa_ih, dsa_id, dsa_eps,
         moe_e, moe_k, moe_eh, moe_el, moe_ns, moe_scale,
         mtp_n, mtp_d, mtp_moe, mtp_sc,
         vh, vi, vl, vn, vp, vs, vsz, vtheta, blocks256) = vals
        return cls(
            dim=dim, num_blocks=num_blocks, num_sublayers=num_sublayers,
            vocab_size=vocab_size, dense_hidden_dim=dense_hidden_dim,
            max_position_embeddings=max_pos, norm_eps=norm_eps,
            relu2_clamp_scale=relu2_clamp, num_residual_streams=nstreams,
            wide_residual_max_forget=max_forget,
            gdp_num_qk_heads=gdp_hq, gdp_num_v_heads=gdp_hv,
            gdp_qk_head_dim=gdp_dk, gdp_v_head_dim=gdp_dv,
            gdp_conv_kernel=gdp_k, gdp_num_householder=gdp_r,
            dsa_num_heads=dsa_h, dsa_num_kv_heads=dsa_kv,
            dsa_head_dim=dsa_d, dsa_topk=dsa_topk,
            dsa_index_heads=dsa_ih, dsa_index_head_dim=dsa_id,
            dsa_index_norm_eps=dsa_eps,
            moe_num_experts=moe_e, moe_top_k=moe_k,
            moe_expert_hidden_dim=moe_eh, moe_expert_latent_dim=moe_el,
            moe_num_shared_experts=moe_ns, moe_routed_scale=moe_scale,
            mtp_n_layers=mtp_n, mtp_depth=mtp_d, mtp_is_moe=mtp_moe,
            mtp_shortcut_moe=mtp_sc,
            vit_hidden_size=vh, vit_intermediate_size=vi,
            vit_num_layers=vl, vit_num_heads=vn, vit_patch_size=vp,
            vit_spatial_merge_size=vs, vit_image_size=vsz,
            vit_rope_theta=vtheta,
            block_mixer_type=bytes(blocks256[0:64]),
            block_ffn_type=bytes(blocks256[64:128]),
            block_has_indexer=bytes(blocks256[128:192]),
            reserved_cfg=bytes(blocks256[192:256]),
        )


@dataclasses.dataclass
class MchkSlabDesc:
    file_offset: int
    byte_size: int
    slab_id: int = 0
    reserved: int = 0

    def pack(self) -> bytes:
        return _MCHK_SLAB_DESC_STRUCT.pack(self.file_offset, self.byte_size,
                                           self.slab_id, self.reserved)

    @classmethod
    def unpack(cls, buf: bytes) -> "MchkSlabDesc":
        fo, bs, sid, res = _MCHK_SLAB_DESC_STRUCT.unpack(buf[:24])
        return cls(fo, bs, sid, res)


@dataclasses.dataclass
class MchkTensorDesc:
    name: str
    dtype: int
    flags: int
    ndim: int
    shape: Tuple[int, int, int, int]
    slab_id: int
    data_offset: int
    data_bytes: int
    scale_offset: int = 0
    scale_bytes: int = 0
    lut: Tuple[int, ...] = tuple([0] * 8)
    lut_scale: float = 1.0
    reserved0: int = 0
    reserved1: int = 0

    def pack(self) -> bytes:
        nm = self.name.encode("utf-8")
        if len(nm) > MCHK_NAME_LEN - 1:
            raise ValueError(f"tensor name too long: {self.name}")
        nm = nm.ljust(MCHK_NAME_LEN, b"\0")
        shp = list(self.shape) + [0] * (4 - len(self.shape))
        lut = list(self.lut) + [0] * (8 - len(self.lut))
        return _MCHK_TENSOR_DESC_STRUCT.pack(
            nm, int(self.dtype), int(self.flags), int(self.ndim),
            int(shp[0]), int(shp[1]), int(shp[2]), int(shp[3]),
            int(self.slab_id), int(self.reserved0),
            int(self.data_offset), int(self.data_bytes),
            int(self.scale_offset), int(self.scale_bytes),
            *[int(v) for v in lut[:8]], float(self.lut_scale),
            int(self.reserved1),
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "MchkTensorDesc":
        vals = _MCHK_TENSOR_DESC_STRUCT.unpack(buf[:184])
        name = vals[0].split(b"\0", 1)[0].decode("utf-8")
        dtype, flags, ndim = vals[1], vals[2], vals[3]
        shape = tuple(int(v) for v in vals[4:8])
        slab_id, r0 = vals[8], vals[9]
        data_offset, data_bytes, scale_offset, scale_bytes = vals[10:14]
        lut = tuple(int(v) for v in vals[14:22])
        lut_scale = float(vals[22])
        r1 = int(vals[23])
        return cls(name, dtype, flags, ndim, shape, slab_id, data_offset,
                   data_bytes, scale_offset, scale_bytes, lut, lut_scale,
                   r0, r1)

    @property
    def numel(self) -> int:
        n = 1
        for i in range(self.ndim):
            n *= int(self.shape[i])
        return n


@dataclasses.dataclass
class MchkFileHeader:
    magic: int = MCHK_MAGIC
    version: int = MCHK_VERSION
    total_file_bytes: int = 0
    tensor_table_offset: int = MCHK_TENSOR_TABLE_OFFSET
    num_tensors: int = 0
    num_slabs: int = 0
    slabs: Tuple[MchkSlabDesc, ...] = tuple()
    config: MchkConfig = dataclasses.field(default_factory=MchkConfig)

    def pack(self) -> bytes:
        slabs = list(self.slabs)
        if len(slabs) > MCHK_MAX_SLABS:
            raise ValueError("too many slabs")
        slabs += [MchkSlabDesc(0, 0, 0, 0)] * (MCHK_MAX_SLABS - len(slabs))
        slab_bytes = b"".join(s.pack() for s in slabs[:MCHK_MAX_SLABS])
        return _MCHK_FILE_HEADER_STRUCT.pack(
            int(self.magic), int(self.version), int(self.total_file_bytes),
            int(self.tensor_table_offset), int(self.num_tensors),
            int(self.num_slabs), *struct.unpack("<" + "QQII" * 16, slab_bytes),
            self.config.pack(),
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "MchkFileHeader":
        vals = _MCHK_FILE_HEADER_STRUCT.unpack(buf[:840])
        magic, version, total, tto, nt, ns = vals[:6]
        raw_slabs = vals[6:6 + 64]
        cfg_bytes = vals[6 + 64]
        slabs = []
        for i in range(MCHK_MAX_SLABS):
            fo, bs, sid, res = raw_slabs[i * 4:(i + 1) * 4]
            slabs.append(MchkSlabDesc(fo, bs, sid, res))
        return cls(magic, version, total, tto, nt, ns, tuple(slabs),
                   MchkConfig.unpack(cfg_bytes))


@dataclasses.dataclass
class MchkExpertEntry:
    w1_dtype: int
    w2_dtype: int
    w1_data_offset: int
    w1_scale_offset: int
    w2_data_offset: int
    w2_scale_offset: int

    def pack(self) -> bytes:
        return _MCHK_EXPERT_ENTRY_STRUCT.pack(
            int(self.w1_dtype), int(self.w2_dtype),
            int(self.w1_data_offset), int(self.w1_scale_offset),
            int(self.w2_data_offset), int(self.w2_scale_offset),
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "MchkExpertEntry":
        return cls(*_MCHK_EXPERT_ENTRY_STRUCT.unpack(buf[:40]))


# numpy structured dtype view of MchkExpertEntry (itemsize 40, no padding)
EXPERT_ENTRY_DTYPE = np.dtype({
    "names": ["w1_dtype", "w2_dtype", "w1_data_offset", "w1_scale_offset",
              "w2_data_offset", "w2_scale_offset"],
    "formats": ["<u4", "<u4", "<u8", "<u8", "<u8", "<u8"],
    "offsets": [0, 4, 8, 16, 24, 32],
    "itemsize": 40,
})
assert EXPERT_ENTRY_DTYPE.itemsize == 40


# ---------------------------------------------------------------------------
# Architecture helpers
# ---------------------------------------------------------------------------
def parse_hybrid_layer_pattern(pattern: str = HYBRID_LAYER_PATTERN):
    """Return (mixers, ffns, blocks_of_sublayers) following Mistral's parser."""
    mixers: List[str] = []
    ffns: List[str] = []
    for sym in pattern:
        if sym in ("M", "*"):
            mixers.append("gdp" if sym == "M" else "dsa")
            ffns.append("none")
        elif sym in ("-", "E") and ffns and ffns[-1] == "none":
            ffns[-1] = "dense" if sym == "-" else "moe"
        else:
            raise ValueError(f"invalid hybrid pattern at {sym!r}")
    blocks: List[int] = []
    b = -1
    for sym in pattern:
        if sym in ("M", "*"):
            b += 1
        blocks.append(b)
    return mixers, ffns, blocks


def sublayer_indices_by_block(pattern: str = HYBRID_LAYER_PATTERN):
    """For each block return (mixer_sublayer, dense_ffn_sublayer_or_None).

    In the consolidated checkpoint, MoE weights are stored under the mixer
    sublayer index (e.g. layers.5 for block 3), while dense FFN weights live
    under the '-' sublayer index (e.g. layers.1 for block 0).
    """
    mixers, ffns, blocks = parse_hybrid_layer_pattern(pattern)
    out = []
    for b in range(len(mixers)):
        s_mixer = None
        s_dense = None
        for s, sb in enumerate(blocks):
            if sb != b:
                continue
            if pattern[s] in ("M", "*"):
                s_mixer = s
            elif pattern[s] == "-":
                s_dense = s
        out.append((s_mixer, s_dense))
    return mixers, ffns, out


def full_config() -> MchkConfig:
    cfg = MchkConfig(
        dim=3072, num_blocks=40, num_sublayers=72, vocab_size=262144,
        dense_hidden_dim=12288, max_position_embeddings=1048576,
        norm_eps=1e-5, relu2_clamp_scale=16.0,
        num_residual_streams=3, wide_residual_max_forget=0.1,
        gdp_num_qk_heads=24, gdp_num_v_heads=24, gdp_qk_head_dim=128,
        gdp_v_head_dim=64, gdp_conv_kernel=4, gdp_num_householder=3,
        dsa_num_heads=16, dsa_num_kv_heads=1, dsa_head_dim=256,
        dsa_topk=2048, dsa_index_heads=4, dsa_index_head_dim=128,
        dsa_index_norm_eps=1e-6,
        moe_num_experts=512, moe_top_k=10, moe_expert_hidden_dim=4096,
        moe_expert_latent_dim=768, moe_num_shared_experts=1,
        moe_routed_scale=3.16,
        mtp_n_layers=1, mtp_depth=3, mtp_is_moe=1, mtp_shortcut_moe=1,
        vit_hidden_size=2048, vit_intermediate_size=6144,
        vit_num_layers=30, vit_num_heads=16, vit_patch_size=14,
        vit_spatial_merge_size=2, vit_image_size=1540,
        vit_rope_theta=10000.0,
    )
    mixers, ffns, _ = parse_hybrid_layer_pattern()
    bm = bytes([MchkMixerType.GDP if m == "gdp" else MchkMixerType.DSA for m in mixers])
    bf = bytes([{"none": MchkFfnType.NONE, "dense": MchkFfnType.DENSE,
                 "moe": MchkFfnType.MOE}[f] for f in ffns])
    bi = bytes([1 if m == "dsa" else 0 for m in mixers])
    cfg.block_mixer_type = bm.ljust(64, b"\0")
    cfg.block_ffn_type = bf.ljust(64, b"\0")
    cfg.block_has_indexer = bi.ljust(64, b"\0")
    return cfg


def tiny_config() -> MchkConfig:
    """Tiny deterministic model: 4 blocks (GDP+Dense, DSA+MoE, GDP+MoE, GDP+Dense) + MTP."""
    cfg = MchkConfig(
        dim=128, num_blocks=4, num_sublayers=8, vocab_size=512,
        dense_hidden_dim=256, max_position_embeddings=1024,
        norm_eps=1e-5, relu2_clamp_scale=16.0,
        num_residual_streams=3, wide_residual_max_forget=0.1,
        gdp_num_qk_heads=2, gdp_num_v_heads=2, gdp_qk_head_dim=32,
        gdp_v_head_dim=32, gdp_conv_kernel=4, gdp_num_householder=3,
        dsa_num_heads=2, dsa_num_kv_heads=1, dsa_head_dim=64,
        dsa_topk=64, dsa_index_heads=2, dsa_index_head_dim=32,
        dsa_index_norm_eps=1e-6,
        moe_num_experts=16, moe_top_k=4, moe_expert_hidden_dim=128,
        moe_expert_latent_dim=64, moe_num_shared_experts=1,
        moe_routed_scale=3.16,
        mtp_n_layers=1, mtp_depth=3, mtp_is_moe=1, mtp_shortcut_moe=1,
        vit_hidden_size=0, vit_intermediate_size=0, vit_num_layers=0,
        vit_num_heads=0, vit_patch_size=0, vit_spatial_merge_size=0,
        vit_image_size=0, vit_rope_theta=10000.0,
    )
    bm = bytes([MchkMixerType.GDP, MchkMixerType.DSA,
                MchkMixerType.GDP, MchkMixerType.GDP])
    bf = bytes([MchkFfnType.DENSE, MchkFfnType.MOE,
                MchkFfnType.MOE, MchkFfnType.DENSE])
    bi = bytes([0, 1, 0, 0])
    cfg.block_mixer_type = bm.ljust(64, b"\0")
    cfg.block_ffn_type = bf.ljust(64, b"\0")
    cfg.block_has_indexer = bi.ljust(64, b"\0")
    return cfg


# ---------------------------------------------------------------------------
# Quantization kernels: MXFP4 / MXFP3 / INT8
# ---------------------------------------------------------------------------
# Exact OCP FP4 E2M1 values (x2 in int8 for NAX)
E2M1_X2_I8 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=np.int8,
)
E2M1_VALS = (E2M1_X2_I8.astype(np.float32) * np.float32(0.5)).astype(np.float32)


def ue8m0_to_float(e: np.ndarray) -> np.ndarray:
    e = np.asarray(e, dtype=np.uint8)
    out = np.zeros(e.shape, dtype=np.float32)
    nz = e != 0
    if np.any(nz):
        exps = e[nz].astype(np.int32) - 127
        out[nz] = np.ldexp(np.ones(exps.shape, dtype=np.float64), exps).astype(np.float32)
    return out


def amax_to_ue8m0(amax: np.ndarray, max_val: float = 6.0) -> np.ndarray:
    """Choose smallest UE8M0 power-of-two scale s=2^E with amax <= max_val * s."""
    amax = np.asarray(amax, dtype=np.float64)
    out = np.zeros(amax.shape, dtype=np.uint8)
    pos = amax > 0
    if np.any(pos):
        x = amax[pos] / max_val
        m, exp = np.frexp(x)
        # ceil(log2(x)): exact for powers of two, else exp.
        e = np.where(m == 0.5, exp - 1, exp)
        e = np.clip(e, -126, 127)
        out[pos] = (e + 127).astype(np.uint8)
    return out


def quantize_to_e2m1_nibbles(v: np.ndarray) -> np.ndarray:
    """Nearest E2M1 nibble codes for normalized values v (in E2M1 units)."""
    v = np.asarray(v, dtype=np.float32)
    sign = (v < 0).astype(np.uint8)
    a = np.clip(np.abs(v), 0.0, 6.0)
    thresholds = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
                          dtype=np.float32)
    mag = np.zeros(a.shape, dtype=np.uint8)
    for t in thresholds:
        mag += (a > t).astype(np.uint8)
    return (mag | (sign << 3)).astype(np.uint8)


def quantize_mxfp4_matrix(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize float matrix [N,K] -> (nibbles [N,K] uint8, scales [N,K/32] uint8)."""
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2 or w.shape[0] % 32 or w.shape[1] % 32:
        raise ValueError(f"MXFP4 requires 2D matrix with N,K % 32 == 0, got {w.shape}")
    N, K = w.shape
    wb = w.reshape(N, K // 32, 32)
    amax = np.max(np.abs(wb), axis=-1)
    e = amax_to_ue8m0(amax, 6.0)
    sc = ue8m0_to_float(e)
    inv = np.zeros_like(sc)
    nz = sc > 0
    inv[nz] = 1.0 / sc[nz]
    v = wb * inv[..., None]
    nib = quantize_to_e2m1_nibbles(v)
    return nib.reshape(N, K), e.reshape(N, K // 32)


def scales_tile_swizzle(scales: np.ndarray, N: int, K: int) -> np.ndarray:
    kt = K // 32
    return np.ascontiguousarray(
        np.asarray(scales, dtype=np.uint8).reshape(N // 32, 32, kt).transpose(0, 2, 1)
    )


def scales_tile_unswizzle(scale_bytes: bytes, N: int, K: int) -> np.ndarray:
    nt, kt = N // 32, K // 32
    arr = np.frombuffer(scale_bytes, dtype=np.uint8, count=nt * kt * 32)
    return np.ascontiguousarray(
        arr.reshape(nt, kt, 32).transpose(0, 2, 1).reshape(N, kt)
    )


def pack_mxfp4_data_scales(nibbles: np.ndarray, scales: np.ndarray):
    """Pack nibbles [N,K] (0..15) and UE8M0 scales [N,K/32] into tile-swizzled bytes."""
    N, K = nibbles.shape
    nt, kt = N // 32, K // 32
    d = nibbles.reshape(nt, 32, kt, 32).transpose(0, 2, 1, 3)
    lo = d[..., 0::2]
    hi = d[..., 1::2]
    packed = (lo | (hi << 4)).astype(np.uint8)
    data_bytes = np.ascontiguousarray(packed).tobytes()
    scale_bytes = scales_tile_swizzle(scales, N, K).tobytes()
    return data_bytes, scale_bytes


def pack_mxfp4_native(weight_u8: np.ndarray, scale_u8: np.ndarray):
    """Bit-exact swizzle of native row-major MXFP4 [N,K/2] + scales [N,K/32]."""
    weight_u8 = np.ascontiguousarray(weight_u8, dtype=np.uint8)
    scale_u8 = np.ascontiguousarray(scale_u8, dtype=np.uint8)
    N, Khalf = weight_u8.shape
    K = Khalf * 2
    if K % 32 or N % 32 or scale_u8.shape != (N, K // 32):
        raise ValueError("bad native MXFP4 shapes")
    nt, kt = N // 32, K // 32
    d = weight_u8.reshape(nt, 32, kt, 16).transpose(0, 2, 1, 3)
    data_bytes = np.ascontiguousarray(d).tobytes()
    scale_bytes = scales_tile_swizzle(scale_u8, N, K).tobytes()
    return data_bytes, scale_bytes


def unpack_nibbles_from_tiles(data_bytes: bytes, N: int, K: int) -> np.ndarray:
    nt, kt = N // 32, K // 32
    arr = np.frombuffer(data_bytes, dtype=np.uint8, count=nt * kt * 32 * 16)
    tile = arr.reshape(nt, kt, 32, 16)
    nib = np.empty((nt, kt, 32, 32), dtype=np.uint8)
    nib[..., 0::2] = tile & 0x0F
    nib[..., 1::2] = tile >> 4
    return np.ascontiguousarray(nib.transpose(0, 2, 1, 3).reshape(N, K))


def unpack_mxfp4_native(weight_u8: np.ndarray, scale_u8: np.ndarray):
    """Dequantize native row-major MXFP4 [N,K/2] uint8 + UE8M0 scales [N,K/32]."""
    weight_u8 = np.asarray(weight_u8, dtype=np.uint8)
    N, Khalf = weight_u8.shape
    K = Khalf * 2
    nib = np.empty((N, K), dtype=np.uint8)
    nib[:, 0::2] = weight_u8 & 0x0F
    nib[:, 1::2] = weight_u8 >> 4
    vals = E2M1_VALS[nib].reshape(N, K // 32, 32)
    sc = ue8m0_to_float(np.asarray(scale_u8, dtype=np.uint8))
    return (vals * sc[..., None]).reshape(N, K).astype(np.float32)


def dequant_mxfp4_tiles(data_bytes: bytes, scale_bytes: bytes, N: int, K: int,
                        flags: int = 0) -> np.ndarray:
    nib = unpack_nibbles_from_tiles(data_bytes, N, K)
    sc_u8 = scales_tile_unswizzle(scale_bytes, N, K)
    sc = ue5m3_to_float(sc_u8) if (flags & MCHK_FLAG_UE5M3_SCALE) else ue8m0_to_float(sc_u8)
    vals = E2M1_VALS[nib].reshape(N, K // 32, 32)
    return (vals * sc[..., None]).reshape(N, K).astype(np.float32)


def dequant_mxfp4_from_nibbles(nibbles: np.ndarray, scales: np.ndarray) -> np.ndarray:
    N, K = nibbles.shape
    vals = E2M1_VALS[nibbles].reshape(N, K // 32, 32)
    sc = ue8m0_to_float(scales)
    return (vals * sc[..., None]).reshape(N, K).astype(np.float32)


# --- INT8_BLK32 ---
def pack_int8_blk32_from_q(q: np.ndarray, scales_f16: np.ndarray):
    """q: int8 [N,K]; scales_f16: float16 [N,K/32]."""
    N, K = q.shape
    nt, kt = N // 32, K // 32
    d = q.reshape(nt, 32, kt, 32).transpose(0, 2, 1, 3)
    data_bytes = np.ascontiguousarray(d, dtype=np.int8).tobytes()
    s = scales_f16.reshape(nt, 32, kt).transpose(0, 2, 1)
    scale_bytes = np.ascontiguousarray(s, dtype="<f2").tobytes()
    return data_bytes, scale_bytes


def quantize_int8_blk32_matrix(w: np.ndarray):
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2 or w.shape[0] % 32 or w.shape[1] % 32:
        raise ValueError(f"INT8_BLK32 requires 2D matrix N,K % 32 == 0, got {w.shape}")
    N, K = w.shape
    wb = w.reshape(N, K // 32, 32)
    amax = np.max(np.abs(wb), axis=-1)
    scale = (amax / 127.0).astype(np.float16)
    s32 = scale.astype(np.float32)
    nz = s32 > 0
    q = np.rint(wb / np.where(nz, s32, 1.0)[..., None])
    q = np.clip(q, -127, 127).astype(np.int8)
    q = np.where(nz[..., None], q, np.int8(0)).astype(np.int8)
    data_bytes, scale_bytes = pack_int8_blk32_from_q(q.reshape(N, K),
                                                     scale.reshape(N, K // 32))
    return data_bytes, scale_bytes


def dequant_int8_blk32_tiles(data_bytes: bytes, scale_bytes: bytes, N: int, K: int) -> np.ndarray:
    nt, kt = N // 32, K // 32
    q = np.frombuffer(data_bytes, dtype=np.int8, count=nt * kt * 1024)
    q = q.reshape(nt, kt, 32, 32).transpose(0, 2, 1, 3).reshape(N, K)
    s = np.frombuffer(scale_bytes, dtype="<f2", count=nt * kt * 32)
    s = s.reshape(nt, kt, 32).transpose(0, 2, 1).reshape(N, K // 32).astype(np.float32)
    return (q.astype(np.float32).reshape(N, K // 32, 32) * s[..., None]).reshape(N, K)


# --- INT8_ROW ---
def quantize_int8_row_matrix(w: np.ndarray, per_row_scale: bool = False):
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError("INT8_ROW requires 2D matrix")
    N, K = w.shape
    if per_row_scale:
        amax = np.max(np.abs(w), axis=-1)
        scale = (amax / 127.0).astype(np.float16)
        s32 = scale.astype(np.float32)
        nz = s32 > 0
        q = np.rint(w / np.where(nz, s32, 1.0)[:, None])
        q = np.clip(q, -127, 127).astype(np.int8)
        q = np.where(nz[:, None], q, np.int8(0)).astype(np.int8)
        return np.ascontiguousarray(q).tobytes(), np.ascontiguousarray(scale, dtype="<f2").tobytes()
    if K % 32:
        raise ValueError("INT8_ROW block32 requires K % 32 == 0")
    wb = w.reshape(N, K // 32, 32)
    amax = np.max(np.abs(wb), axis=-1)
    scale = (amax / 127.0).astype(np.float16)
    s32 = scale.astype(np.float32)
    nz = s32 > 0
    q = np.rint(wb / np.where(nz, s32, 1.0)[..., None])
    q = np.clip(q, -127, 127).astype(np.int8)
    q = np.where(nz[..., None], q, np.int8(0)).astype(np.int8)
    return np.ascontiguousarray(q.reshape(N, K)).tobytes(), np.ascontiguousarray(scale, dtype="<f2").tobytes()


def dequant_int8_row(data_bytes: bytes, scale_bytes: bytes, N: int, K: int,
                     per_row_scale: bool = False) -> np.ndarray:
    q = np.frombuffer(data_bytes, dtype=np.int8, count=N * K).reshape(N, K).astype(np.float32)
    if per_row_scale:
        s = np.frombuffer(scale_bytes, dtype="<f2", count=N).astype(np.float32)
        return q * s[:, None]
    s = np.frombuffer(scale_bytes, dtype="<f2", count=N * (K // 32)).astype(np.float32).reshape(N, K // 32)
    return (q.reshape(N, K // 32, 32) * s[..., None]).reshape(N, K)


# --- Bit-Sliced MXFP3 ---
def fit_mxfp3_lut(nibble_hist: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray, dict]:
    """Globally optimal 1-D 8-level Lloyd-Max quantizer on E2M1 values.

    Uses weighted 1-D k-means dynamic programming over the (<=15) distinct
    E2M1 values; deterministic and exact for the weighted MSE objective.
    Returns (lut_int8[8], lut_scale, nibble_to_code[16], stats).
    """
    hist = np.asarray(nibble_hist, dtype=np.float64).reshape(16)
    vals16 = E2M1_VALS.astype(np.float64)
    uniq, inv = np.unique(vals16, return_inverse=True)
    weights = np.bincount(inv, weights=hist, minlength=len(uniq)).astype(np.float64)
    if weights.sum() <= 0:
        weights = np.ones_like(weights)
    n = len(uniq)
    k = 8
    # Prefix sums for weighted cluster cost
    wsum = np.concatenate([[0.0], np.cumsum(weights)])
    wx = np.concatenate([[0.0], np.cumsum(weights * uniq)])
    wx2 = np.concatenate([[0.0], np.cumsum(weights * uniq * uniq)])

    def cost(i: int, j: int) -> float:
        # cluster over [i, j)
        w = wsum[j] - wsum[i]
        if w <= 0:
            return 0.0
        s = wx[j] - wx[i]
        s2 = wx2[j] - wx2[i]
        return s2 - (s * s) / w

    INF = float("inf")
    dp = [[INF] * (k + 1) for _ in range(n + 1)]
    back = [[-1] * (k + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for j in range(1, n + 1):
        for m in range(1, k + 1):
            best = INF
            bi = -1
            for i in range(m - 1, j):
                if dp[i][m - 1] == INF:
                    continue
                c = dp[i][m - 1] + cost(i, j)
                if c < best - 1e-15:
                    best = c
                    bi = i
            dp[j][m] = best
            back[j][m] = bi
    # Reconstruct clusters
    splits = []
    j, m = n, k
    while m > 0:
        i = back[j][m]
        if i < 0:
            i = max(0, j - 1)
        splits.append((i, j))
        j, m = i, m - 1
    splits.reverse()
    centroids = []
    for i, j in splits:
        w = wsum[j] - wsum[i]
        if w > 0:
            centroids.append((wx[j] - wx[i]) / w)
        else:
            # empty cluster: linearly interpolate
            centroids.append(float(uniq[min(i, n - 1)]))
    centroids = np.sort(np.array(centroids, dtype=np.float64))
    if len(centroids) < k:
        centroids = np.pad(centroids, (0, k - len(centroids)),
                           mode="edge")
    max_abs = float(np.max(np.abs(centroids)))
    if max_abs <= 0:
        lut_scale = 1.0 / 127.0
        lut = np.zeros(8, dtype=np.int8)
    else:
        lut_scale = max_abs / 127.0
        lut = np.clip(np.rint(centroids / lut_scale), -127, 127).astype(np.int8)
    rec = lut.astype(np.float64) * lut_scale  # reconstructed centroids
    # Map each unique E2M1 value to nearest reconstructed centroid
    ucode = np.zeros(n, dtype=np.uint8)
    for ui in range(n):
        ucode[ui] = int(np.argmin(np.abs(rec - uniq[ui])))
    nibble_to_code = ucode[inv].astype(np.uint8)
    # Code ordering for lut is sorted ascending already; compute MSE
    recon16 = rec[nibble_to_code]
    mse = float(np.sum(hist * (vals16 - recon16) ** 2) / max(hist.sum(), 1e-30))
    energy = float(np.sum(hist * vals16 ** 2) / max(hist.sum(), 1e-30))
    stats = {
        "mse": mse,
        "energy": energy,
        "rel_mse": mse / energy if energy > 0 else 0.0,
        "centroids": centroids.tolist(),
    }
    return lut.astype(np.int8), float(lut_scale), nibble_to_code, stats


def encode_mxfp3_from_codes(codes: np.ndarray, scales: np.ndarray):
    """Bit-slice codes [N,K] uint8 (0..7) into 384B MchkMxfp3Tile + 32B scales per tile."""
    codes = np.asarray(codes, dtype=np.uint8)
    N, K = codes.shape
    nt, kt = N // 32, K // 32
    c = codes.reshape(nt, 32, kt, 32).transpose(0, 2, 1, 3)  # [nt,kt,32r,32k]
    lo2 = (c & 3).astype(np.uint32)
    hi1 = ((c >> 2) & 1).astype(np.uint32)
    lo_shift = (np.uint32(2) * np.arange(16, dtype=np.uint32)).reshape(1, 1, 1, 1, 16)
    lo_parts = lo2.reshape(nt, kt, 32, 2, 16) << lo_shift
    lo_u32 = np.bitwise_or.reduce(lo_parts, axis=-1).reshape(nt, kt, 64)
    hi_shift = np.arange(32, dtype=np.uint32).reshape(1, 1, 1, 32)
    hi_u32 = np.bitwise_or.reduce(hi1 << hi_shift, axis=-1)  # [nt,kt,32]
    tiles = np.concatenate([lo_u32, hi_u32], axis=-1)  # [nt,kt,96]
    data_bytes = np.ascontiguousarray(tiles.astype("<u4")).tobytes()
    scale_bytes = scales_tile_swizzle(scales, N, K).tobytes()
    return data_bytes, scale_bytes


def decode_mxfp3_codes(data_bytes: bytes, N: int, K: int) -> np.ndarray:
    nt, kt = N // 32, K // 32
    tiles = np.frombuffer(data_bytes, dtype="<u4", count=nt * kt * 96)
    tiles = tiles.reshape(nt, kt, 96)
    lo = tiles[..., :64].reshape(nt, kt, 32, 2)
    hi = tiles[..., 64:]
    shifts_lo = (2 * np.arange(16, dtype=np.uint32)).reshape(1, 1, 1, 1, 16)
    lo2 = ((lo[..., None] >> shifts_lo) & 3).astype(np.uint8).reshape(nt, kt, 32, 32)
    shifts_hi = np.arange(32, dtype=np.uint32).reshape(1, 1, 1, 32)
    hi1 = ((hi[..., None] >> shifts_hi) & 1).astype(np.uint8)
    codes = ((hi1 << 2) | lo2)
    return np.ascontiguousarray(codes.transpose(0, 2, 1, 3).reshape(N, K))


def dequant_mxfp3_tiles(data_bytes: bytes, scale_bytes: bytes, N: int, K: int,
                        lut: Sequence[int], lut_scale: float, flags: int = 0) -> np.ndarray:
    codes = decode_mxfp3_codes(data_bytes, N, K)
    lut_f = np.asarray(lut, dtype=np.float32)
    vals = (lut_f[codes] * np.float32(lut_scale)).reshape(N, K // 32, 32)
    sc_u8 = scales_tile_unswizzle(scale_bytes, N, K)
    sc = ue5m3_to_float(sc_u8) if (flags & MCHK_FLAG_UE5M3_SCALE) else ue8m0_to_float(sc_u8)
    return (vals * sc[..., None]).reshape(N, K).astype(np.float32)


def encode_mxfp3_from_nibbles(nibbles: np.ndarray, scales: np.ndarray,
                              nibble_to_code: np.ndarray):
    codes = np.asarray(nibble_to_code, dtype=np.uint8)[np.asarray(nibbles, dtype=np.uint8)]
    return encode_mxfp3_from_codes(codes, scales)


def encode_mxfp3_from_native(weight_u8: np.ndarray, scale_u8: np.ndarray,
                             nibble_to_code: np.ndarray):
    """Convert native row-major MXFP4 [N,K/2] to Bit-Sliced MXFP3 tiles + scales."""
    weight_u8 = np.asarray(weight_u8, dtype=np.uint8)
    N, Khalf = weight_u8.shape
    K = Khalf * 2
    nibbles = np.empty((N, K), dtype=np.uint8)
    nibbles[:, 0::2] = weight_u8 & 0x0F
    nibbles[:, 1::2] = weight_u8 >> 4
    return encode_mxfp3_from_nibbles(nibbles, scale_u8, nibble_to_code)


# ---------------------------------------------------------------------------
# UE5M3 block-scale codecs (unsigned 5-bit exp bias=23 + 3-bit mantissa)
# Bit-exact with MSL mchk_ue5m3_to_float: e==0 -> 0; else (1 + m/8)*2^(e-23)
# ---------------------------------------------------------------------------
def float_to_ue5m3(x: np.ndarray) -> np.ndarray:
    x = np.maximum(np.asarray(x, dtype=np.float32), 0.0)
    out = np.zeros(x.shape, dtype=np.uint8)
    nz = x > 0
    if not np.any(nz):
        return out
    v = x[nz]
    exp = np.floor(np.log2(v)).astype(np.int32)
    mant = np.rint((v / np.ldexp(np.float32(1.0), exp) - 1.0) * 8.0).astype(np.int32)
    carry = mant >= 8
    exp = np.where(carry, exp + 1, exp)
    mant = np.where(carry, 0, mant)
    eb = exp + 23
    under = eb <= 0
    over = eb >= 31
    eb = np.clip(eb, 1, 31)
    mant = np.where(over, 7, np.clip(mant, 0, 7))
    out[nz] = np.where(under, 0, (eb << 3) | mant).astype(np.uint8)
    return out


def ue5m3_to_float(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=np.uint32)
    e = b >> 3
    m = b & 7
    bits = np.where(e == 0, np.uint32(0), ((e + np.uint32(104)) << np.uint32(23)) | (m << np.uint32(20)))
    return bits.view(np.float32)


def _get_mps_device():
    try:
        import torch
        if torch.backends.mps.is_available():
            return torch.device("mps")
    except Exception:
        pass
    return None


def _torch_float_to_ue5m3(x):
    import torch
    x = torch.clamp(x, min=0.0)
    nz = x > 0
    safe = torch.where(nz, x, torch.ones_like(x))
    exp = torch.floor(torch.log2(safe)).to(torch.int32)
    mant = torch.round((safe / torch.ldexp(torch.ones_like(safe), exp) - 1.0) * 8.0).to(torch.int32)
    carry = mant >= 8
    exp = torch.where(carry, exp + 1, exp)
    mant = torch.where(carry, torch.zeros_like(mant), mant)
    eb = exp + 23
    under = (eb <= 0) | (~nz)
    over = eb >= 31
    eb = torch.clamp(eb, 1, 31)
    mant = torch.where(over, torch.full_like(mant, 7), torch.clamp(mant, 0, 7))
    return torch.where(under, torch.zeros_like(eb), (eb << 3) | mant).to(torch.uint8)


def _torch_ue5m3_to_f32(b):
    import torch
    bi = b.to(torch.int32)
    e = bi >> 3
    m = bi & 7
    val = torch.ldexp(1.0 + m.to(torch.float32) * 0.125, e - 23)
    return torch.where(e == 0, torch.zeros_like(val), val)


def _torch_ue8m0_to_f32(s):
    import torch
    return torch.where(s == 0, torch.zeros_like(s, dtype=torch.float32),
                       torch.ldexp(torch.ones_like(s, dtype=torch.float32), s.to(torch.int32) - 127))


def quantize_mxfp4_ue5m3_matrix(w: np.ndarray,
                                mults: Sequence[float] = (0.74, 0.80, 0.86, 0.92, 0.98, 1.04, 1.12, 1.20)):
    """Quantize float32 [N,K] to MXFP4 (E2M1) with MSE-optimal UE5M3 block scales."""
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2 or w.shape[0] % 32 or w.shape[1] % 32:
        raise ValueError(f"MXFP4 requires 2D matrix N,K % 32 == 0, got {w.shape}")
    N, K = w.shape
    dev = _get_mps_device()
    if dev is not None:
        import torch
        pos_vals = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=dev)
        pos_mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32, device=dev)
        wb = torch.from_numpy(np.ascontiguousarray(w)).to(dev).view(N, K // 32, 32)
        amax = wb.abs().amax(dim=-1)
        best_err = torch.full(amax.shape, float("inf"), dtype=torch.float32, device=dev)
        best_sc = torch.zeros(amax.shape, dtype=torch.uint8, device=dev)
        best_nib = torch.zeros(wb.shape, dtype=torch.uint8, device=dev)
        sign_bit = (wb < 0).to(torch.uint8) << 3
        abs_wb = wb.abs()
        for mult in mults:
            sc_u8 = _torch_float_to_ue5m3(amax * (mult / 6.0))
            sc_f = _torch_ue5m3_to_f32(sc_u8)
            inv = torch.where(sc_f > 0, 1.0 / torch.where(sc_f > 0, sc_f, torch.ones_like(sc_f)),
                              torch.zeros_like(sc_f))
            mag_idx = torch.bucketize(abs_wb * inv.unsqueeze(-1), pos_mids)
            dq_mag = pos_vals[mag_idx] * sc_f.unsqueeze(-1)
            err = ((abs_wb - dq_mag) ** 2).mean(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_sc = torch.where(better, sc_u8, best_sc)
            nib = (sign_bit | mag_idx.to(torch.uint8))
            nib = torch.where(mag_idx == 0, torch.zeros_like(nib), nib)
            best_nib = torch.where(better.unsqueeze(-1), nib, best_nib)
        nib_np = best_nib.view(N, K).cpu().numpy()
        sc_np = best_sc.cpu().numpy()
        return nib_np, sc_np

    wb = w.reshape(N, K // 32, 32)
    amax = np.max(np.abs(wb), axis=-1)
    best_err = np.full(amax.shape, np.inf, dtype=np.float32)
    best_sc = np.zeros(amax.shape, dtype=np.uint8)
    best_nib = np.zeros(wb.shape, dtype=np.uint8)
    for mult in mults:
        sc_u8 = float_to_ue5m3(amax * (mult / 6.0))
        sc_f = ue5m3_to_float(sc_u8)
        inv = np.where(sc_f > 0, 1.0 / np.where(sc_f > 0, sc_f, 1.0), 0.0)
        nib = quantize_to_e2m1_nibbles(wb * inv[..., None])
        dq = E2M1_VALS[nib] * sc_f[..., None]
        err = np.mean((wb - dq) ** 2, axis=-1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_sc = np.where(better, sc_u8, best_sc)
        best_nib = np.where(better[..., None], nib, best_nib)
    return best_nib.reshape(N, K), best_sc.reshape(N, K // 32)


def fit_mxfp3_ue5m3_lut_from_raw(raw_list: Sequence[Tuple[np.ndarray, np.ndarray]],
                                 exp_weights: Optional[np.ndarray] = None,
                                 sample_experts: int = 48) -> Tuple[np.ndarray, float, dict]:
    """Fit per-layer 8-entry int8 LUT for UE5M3 block-rescaled Bit-Sliced MXFP3.

    Evaluates candidate LUTs (Free Lloyd-Max on block-normalized weights,
    zero-pinned Lloyd-Max, and E2M1-log-aligned zero-exact LUT) under actual
    UE5M3 + scale-search MSE on a weighted sample of experts and picks the best.
    """
    E = len(raw_list)
    ew = np.ones(E, dtype=np.float64) if exp_weights is None else np.asarray(exp_weights, dtype=np.float64)
    order = np.argsort(-ew)[:min(E, sample_experts)]

    norm_chunks = []
    sample_blocks = []
    for ei in order[:min(len(order), 16)]:
        w_f = unpack_mxfp4_native(raw_list[ei][0], raw_list[ei][1])
        N, K = w_f.shape
        wb = w_f.reshape(N, K // 32, 32)
        amax = np.max(np.abs(wb), axis=-1)
        nz = amax > 0
        if np.any(nz):
            nv = (wb[nz] / amax[nz][..., None]).ravel()
            # Subsample evenly so fitting stays < 0.2s per layer
            step = max(1, nv.size // 200000)
            norm_chunks.append(nv[::step])
        if len(sample_blocks) < 6:
            sample_blocks.append(wb)
    norm_vals = np.concatenate(norm_chunks) if norm_chunks else np.linspace(-1.0, 1.0, 1000, dtype=np.float32)

    candidates = []
    # Candidate 1: Free Lloyd-Max seeded with asymmetric log spacing
    c1 = np.array([-1.0, -0.60, -0.30, -0.04, 0.13, 0.30, 0.60, 1.0], dtype=np.float32)
    for _ in range(18):
        mids = 0.5 * (c1[:-1] + c1[1:])
        ic = np.searchsorted(mids, norm_vals)
        for k in range(8):
            mk = (ic == k)
            if np.any(mk):
                c1[k] = norm_vals[mk].mean()
    c1_max = max(float(np.max(np.abs(c1))), 1e-6)
    candidates.append(np.clip(np.rint(c1 / c1_max * 127.0), -127, 127).astype(np.int8))

    # Candidate 2: Zero-pinned Lloyd-Max
    c2 = np.array([-1.0, -0.58, -0.29, 0.0, 0.14, 0.31, 0.60, 1.0], dtype=np.float32)
    for _ in range(18):
        mids = 0.5 * (c2[:-1] + c2[1:])
        ic = np.searchsorted(mids, norm_vals)
        for k in range(8):
            if k == 3:
                c2[k] = 0.0
                continue
            mk = (ic == k)
            if np.any(mk):
                c2[k] = norm_vals[mk].mean()
    c2_max = max(float(np.max(np.abs(c2))), 1e-6)
    candidates.append(np.clip(np.rint(c2 / c2_max * 127.0), -127, 127).astype(np.int8))

    # Candidate 3: E2M1-log-aligned with exact 0
    candidates.append(np.array([-127, -74, -38, 0, 16, 38, 74, 127], dtype=np.int8))

    # Pick candidate with lowest actual UE5M3+scale-search MSE on sample_blocks
    eval_wb = np.concatenate(sample_blocks, axis=0)
    eval_amax = np.max(np.abs(eval_wb), axis=-1)
    energy = float(np.mean(eval_wb ** 2)) + 1e-30
    best_lut = candidates[0]
    best_rel_mse = float("inf")
    dev = _get_mps_device()
    if dev is not None:
        import torch
        wb_t = torch.from_numpy(eval_wb).to(dev)
        am_t = torch.from_numpy(eval_amax).to(dev)
        for lut_i8 in candidates:
            ln = torch.tensor(lut_i8.astype(np.float32) / 127.0, device=dev)
            mids = 0.5 * (ln[:-1] + ln[1:])
            berr = torch.full(am_t.shape, float("inf"), device=dev)
            for mult in (0.80, 0.90, 1.00, 1.12, 1.24):
                sc_u8 = _torch_float_to_ue5m3(am_t * mult)
                sc_f = _torch_ue5m3_to_f32(sc_u8)
                inv = torch.where(sc_f > 0, 1.0 / torch.where(sc_f > 0, sc_f, torch.ones_like(sc_f)),
                                  torch.zeros_like(sc_f))
                codes = torch.bucketize(wb_t * inv.unsqueeze(-1), mids).to(torch.int32)
                dq = ln[codes] * sc_f.unsqueeze(-1)
                err = ((wb_t - dq) ** 2).mean(dim=-1)
                berr = torch.minimum(berr, err)
            rel_mse = float(berr.mean().item()) / energy
            if rel_mse < best_rel_mse:
                best_rel_mse = rel_mse
                best_lut = lut_i8
    else:
        for lut_i8 in candidates:
            ln = lut_i8.astype(np.float32) / 127.0
            mids = 0.5 * (ln[:-1] + ln[1:])
            berr = np.full(eval_amax.shape, np.inf, dtype=np.float32)
            for mult in (0.80, 0.90, 1.00, 1.12, 1.24):
                sc_u8 = float_to_ue5m3(eval_amax * mult)
                sc_f = ue5m3_to_float(sc_u8)
                inv = np.where(sc_f > 0, 1.0 / np.where(sc_f > 0, sc_f, 1.0), 0.0)
                codes = np.searchsorted(mids, eval_wb * inv[..., None])
                dq = ln[codes] * sc_f[..., None]
                err = np.mean((eval_wb - dq) ** 2, axis=-1)
                berr = np.minimum(berr, err)
            rel_mse = float(np.mean(berr)) / energy
            if rel_mse < best_rel_mse:
                best_rel_mse = rel_mse
                best_lut = lut_i8

    lut_scale = 1.0 / 127.0
    stats = {"rel_mse": best_rel_mse, "lut": [int(x) for x in best_lut]}
    return best_lut.astype(np.int8), float(lut_scale), stats


def encode_mxfp3_ue5m3_batch(raw_batch: Sequence[Tuple[np.ndarray, np.ndarray]],
                             lut_i8: np.ndarray,
                             lut_scale: float,
                             mults: Sequence[float] = (0.82, 0.91, 1.00, 1.10, 1.22)):
    """Convert a batch of native MXFP4 (weight_u8, scale_u8) to Bit-Sliced MXFP3 with UE5M3 scales.

    Uses MPS GPU for scale search AND bit-slicing when available (fast + bit-exact).
    Returns list of (data_bytes, scale_bytes) matching raw_batch.
    """
    if not raw_batch:
        return []
    B = len(raw_batch)
    N, Kh = raw_batch[0][0].shape
    K = Kh * 2
    nt, kt = N // 32, K // 32
    dev = _get_mps_device()
    if dev is not None:
        import torch
        e2m1_t = torch.tensor(E2M1_VALS, dtype=torch.float32, device=dev)
        lut_f = torch.tensor(lut_i8.astype(np.float32) * np.float32(lut_scale), dtype=torch.float32, device=dev)
        mids = 0.5 * (lut_f[:-1] + lut_f[1:])

        w_stack = torch.from_numpy(np.stack([r[0] for r in raw_batch], axis=0)).to(dev)  # [B, N, K/2]
        s_stack = torch.from_numpy(np.stack([r[1] for r in raw_batch], axis=0)).to(dev)  # [B, N, K/32]
        nib = torch.empty((B, N, K), dtype=torch.int32, device=dev)
        nib[..., 0::2] = (w_stack & 0x0F).to(torch.int32)
        nib[..., 1::2] = (w_stack >> 4).to(torch.int32)
        wb = e2m1_t[nib].view(B, N, kt, 32) * _torch_ue8m0_to_f32(s_stack).unsqueeze(-1)
        amax = wb.abs().amax(dim=-1)

        best_err = torch.full((B, N, kt), float("inf"), dtype=torch.float32, device=dev)
        best_sc = torch.zeros((B, N, kt), dtype=torch.uint8, device=dev)
        best_codes = torch.zeros((B, N, kt, 32), dtype=torch.uint8, device=dev)
        for mult in mults:
            sc_u8 = _torch_float_to_ue5m3(amax * mult)
            sc_f = _torch_ue5m3_to_f32(sc_u8)
            inv = torch.where(sc_f > 0, 1.0 / torch.where(sc_f > 0, sc_f, torch.ones_like(sc_f)),
                              torch.zeros_like(sc_f))
            codes = torch.bucketize(wb * inv.unsqueeze(-1), mids).to(torch.uint8)
            dq = lut_f[codes.to(torch.int32)] * sc_f.unsqueeze(-1)
            err = ((wb - dq) ** 2).mean(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_sc = torch.where(better, sc_u8, best_sc)
            best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)

        # Bit-slice on GPU directly into [B, nt, kt, 96] int32 (bitwise exact with encode_mxfp3_from_codes!)
        c = best_codes.view(B, nt, 32, kt, 32).permute(0, 1, 3, 2, 4).to(torch.int32)  # [B,nt,kt,32,32]
        lo2 = c & 3
        hi1 = (c >> 2) & 1
        lo_shift = (2 * torch.arange(16, dtype=torch.int32, device=dev)).view(1, 1, 1, 1, 1, 16)
        lo_parts = lo2.view(B, nt, kt, 32, 2, 16) << lo_shift
        # Sum of disjoint shifted 2-bit fields == bitwise OR (safe in int32 via int64 sum -> uint32!)
        lo_u32 = lo_parts.to(torch.int64).sum(dim=-1).view(B, nt, kt, 64)
        hi_shift = torch.arange(32, dtype=torch.int64, device=dev).view(1, 1, 1, 1, 32)
        hi_u32 = (hi1.to(torch.int64) << hi_shift).sum(dim=-1)  # [B, nt, kt, 32]
        tiles_u32 = torch.cat([lo_u32, hi_u32], dim=-1).cpu().numpy().astype("<u4")
        sc_swz = best_sc.view(B, nt, 32, kt).permute(0, 1, 3, 2).contiguous().cpu().numpy()
        out = []
        for bi in range(B):
            out.append((np.ascontiguousarray(tiles_u32[bi]).tobytes(),
                        np.ascontiguousarray(sc_swz[bi]).tobytes()))
        return out

    # CPU fallback
    lut_f = lut_i8.astype(np.float32) * np.float32(lut_scale)
    mids = 0.5 * (lut_f[:-1] + lut_f[1:])
    out = []
    for w_u8, s_u8 in raw_batch:
        w_f = unpack_mxfp4_native(w_u8, s_u8)
        wb = w_f.reshape(N, kt, 32)
        amax = np.max(np.abs(wb), axis=-1)
        best_err = np.full(amax.shape, np.inf, dtype=np.float32)
        best_sc = np.zeros(amax.shape, dtype=np.uint8)
        best_codes = np.zeros(wb.shape, dtype=np.uint8)
        for mult in mults:
            sc_u8 = float_to_ue5m3(amax * mult)
            sc_f = ue5m3_to_float(sc_u8)
            inv = np.where(sc_f > 0, 1.0 / np.where(sc_f > 0, sc_f, 1.0), 0.0)
            codes = np.searchsorted(mids, wb * inv[..., None]).astype(np.uint8)
            dq = lut_f[codes] * sc_f[..., None]
            err = np.mean((wb - dq) ** 2, axis=-1)
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_sc = np.where(better, sc_u8, best_sc)
            best_codes = np.where(better[..., None], codes, best_codes)
        out.append(encode_mxfp3_from_codes(best_codes.reshape(N, K), best_sc.reshape(N, kt)))
    return out


def quantize_mxfp3_ue5m3_matrix(w: np.ndarray,
                                mults: Sequence[float] = (0.78, 0.86, 0.93, 1.00, 1.09, 1.19, 1.30)):
    """Quantize float32 [N,K] directly to Bit-Sliced MXFP3 with UE5M3 block scales."""
    w = np.asarray(w, dtype=np.float32)
    N, K = w.shape
    kt = K // 32
    wb = w.reshape(N, kt, 32)
    amax = np.max(np.abs(wb), axis=-1)
    nz = amax > 0
    nv = (wb[nz] / amax[nz][..., None]).ravel() if np.any(nz) else np.linspace(-1.0, 1.0, 256, dtype=np.float32)
    step = max(1, nv.size // 200000)
    nv = nv[::step]
    c = np.array([-1.0, -0.58, -0.29, 0.0, 0.14, 0.31, 0.60, 1.0], dtype=np.float32)
    for _ in range(15):
        mids = 0.5 * (c[:-1] + c[1:])
        ic = np.searchsorted(mids, nv)
        for k in range(8):
            mk = (ic == k)
            if np.any(mk):
                c[k] = nv[mk].mean()
    c_max = max(float(np.max(np.abs(c))), 1e-6)
    lut_i8 = np.clip(np.rint(c / c_max * 127.0), -127, 127).astype(np.int8)
    lut_scale = 1.0 / 127.0
    lut_f = lut_i8.astype(np.float32) * np.float32(lut_scale)
    mids = 0.5 * (lut_f[:-1] + lut_f[1:])

    dev = _get_mps_device()
    if dev is not None:
        import torch
        wb_t = torch.from_numpy(np.ascontiguousarray(wb)).to(dev)
        am_t = torch.from_numpy(np.ascontiguousarray(amax)).to(dev)
        lf_t = torch.tensor(lut_f, dtype=torch.float32, device=dev)
        md_t = torch.tensor(mids, dtype=torch.float32, device=dev)
        berr = torch.full(am_t.shape, float("inf"), device=dev)
        bsc = torch.zeros(am_t.shape, dtype=torch.uint8, device=dev)
        bcodes = torch.zeros(wb_t.shape, dtype=torch.uint8, device=dev)
        for mult in mults:
            sc_u8 = _torch_float_to_ue5m3(am_t * mult)
            sc_f = _torch_ue5m3_to_f32(sc_u8)
            inv = torch.where(sc_f > 0, 1.0 / torch.where(sc_f > 0, sc_f, torch.ones_like(sc_f)),
                              torch.zeros_like(sc_f))
            codes = torch.bucketize(wb_t * inv.unsqueeze(-1), md_t).to(torch.uint8)
            dq = lf_t[codes.to(torch.int32)] * sc_f.unsqueeze(-1)
            err = ((wb_t - dq) ** 2).mean(dim=-1)
            better = err < berr
            berr = torch.where(better, err, berr)
            bsc = torch.where(better, sc_u8, bsc)
            bcodes = torch.where(better.unsqueeze(-1), codes, bcodes)
        data_b, scale_b = encode_mxfp3_from_codes(bcodes.view(N, K).cpu().numpy(), bsc.cpu().numpy())
        return data_b, scale_b, lut_i8, float(lut_scale)

    berr = np.full(amax.shape, np.inf, dtype=np.float32)
    bsc = np.zeros(amax.shape, dtype=np.uint8)
    bcodes = np.zeros(wb.shape, dtype=np.uint8)
    for mult in mults:
        sc_u8 = float_to_ue5m3(amax * mult)
        sc_f = ue5m3_to_float(sc_u8)
        inv = np.where(sc_f > 0, 1.0 / np.where(sc_f > 0, sc_f, 1.0), 0.0)
        codes = np.searchsorted(mids, wb * inv[..., None]).astype(np.uint8)
        dq = lut_f[codes] * sc_f[..., None]
        err = np.mean((wb - dq) ** 2, axis=-1)
        better = err < berr
        berr = np.where(better, err, berr)
        bsc = np.where(better, sc_u8, bsc)
        bcodes = np.where(better[..., None], codes, bcodes)
    data_b, scale_b = encode_mxfp3_from_codes(bcodes.reshape(N, K), bsc.reshape(N, kt))
    return data_b, scale_b, lut_i8, float(lut_scale)


def nibble_histogram_from_native(weight_u8: np.ndarray, hist: Optional[np.ndarray] = None) -> np.ndarray:
    if hist is None:
        hist = np.zeros(16, dtype=np.float64)
    w = np.asarray(weight_u8, dtype=np.uint8)
    # Process in chunks to avoid huge temporaries
    flat = w.reshape(-1)
    stride = 1 << 22
    for i in range(0, flat.size, stride):
        chunk = flat[i:i + stride]
        hist += np.bincount(chunk & 15, minlength=16).astype(np.float64)
        hist += np.bincount(chunk >> 4, minlength=16).astype(np.float64)
    return hist


# ---------------------------------------------------------------------------
# Slab layout + file writer
# ---------------------------------------------------------------------------
class MchkLayout:
    """Computes multi-slab (<=14 GiB, 16 KiB page-aligned) allocations.

    The first slab starts at `prefix_reserve` (a 16 KiB multiple). All payloads
    within a slab are 128-byte aligned. Slab byte_size is padded to 16 KiB.
    """

    def __init__(self, prefix_reserve: int = MCHK_PREFIX_RESERVE,
                 max_slab_bytes: int = MCHK_MAX_SLAB_BYTES,
                 page_align: int = MCHK_PAGE_ALIGN,
                 cache_align: int = MCHK_CACHE_ALIGN):
        assert prefix_reserve % page_align == 0
        self.prefix_reserve = prefix_reserve
        self.max_slab_bytes = max_slab_bytes
        self.page_align = page_align
        self.cache_align = cache_align
        self.slabs: List[dict] = []
        self._new_slab()

    def _new_slab(self):
        if self.slabs:
            prev = self.slabs[-1]
            prev["byte_size"] = align_up(prev["used"], self.page_align)
            if prev["byte_size"] > self.max_slab_bytes:
                raise ValueError("slab exceeds max_slab_bytes after page padding")
            start = prev["file_offset"] + prev["byte_size"]
        else:
            start = self.prefix_reserve
        sid = len(self.slabs)
        if sid >= MCHK_MAX_SLABS:
            raise ValueError("too many slabs")
        self.slabs.append({"file_offset": start, "used": 0, "byte_size": 0,
                           "slab_id": sid})

    @property
    def current(self) -> dict:
        return self.slabs[-1]

    def _align_used(self, used: int) -> int:
        return align_up(used, self.cache_align)

    def can_fit(self, size: int) -> bool:
        used = self._align_used(self.current["used"])
        return used + size <= self.max_slab_bytes

    def alloc(self, size: int) -> Tuple[int, int, int]:
        """Allocate `size` bytes (128B aligned) in current/new slab.

        Returns (slab_id, offset_in_slab, absolute_file_offset).
        """
        if size < 0:
            raise ValueError("negative size")
        used = self._align_used(self.current["used"])
        if used + size > self.max_slab_bytes:
            self._new_slab()
            used = 0
        cur = self.current
        cur["used"] = used + size
        return cur["slab_id"], used, cur["file_offset"] + used

    def alloc_group(self, sizes: Sequence[int]) -> List[Tuple[int, int, int]]:
        """Allocate multiple payloads contiguously within one slab (each 128B aligned)."""
        sizes = [int(s) for s in sizes]
        start = self._align_used(self.current["used"])
        total = sum(align_up(s, self.cache_align) for s in sizes)
        if start + total > self.max_slab_bytes:
            self._new_slab()
            start = 0
        cur = self.current
        out = []
        pos = start
        for s in sizes:
            out.append((cur["slab_id"], pos, cur["file_offset"] + pos))
            pos += align_up(s, self.cache_align)
        cur["used"] = pos
        return out

    def finalize(self) -> Tuple[List[MchkSlabDesc], int]:
        if self.slabs:
            last = self.slabs[-1]
            last["byte_size"] = align_up(last["used"], self.page_align)
            if last["byte_size"] > self.max_slab_bytes:
                raise ValueError("last slab exceeds max_slab_bytes")
            total = last["file_offset"] + last["byte_size"]
        else:
            total = self.prefix_reserve
        descs = [MchkSlabDesc(s["file_offset"], s["byte_size"], s["slab_id"], 0)
                 for s in self.slabs]
        return descs, total


class MchkWriter:
    """Streaming .mchk writer that builds descriptors while writing payloads."""

    def __init__(self, path: str, config: MchkConfig,
                 prefix_reserve: int = MCHK_PREFIX_RESERVE):
        self.path = path
        self.config = config
        self.layout = MchkLayout(prefix_reserve=prefix_reserve)
        self._f = open(path, "wb")
        self._f.write(bytes(prefix_reserve))
        self._f.flush()
        self.descs: List[MchkTensorDesc] = []
        self.names = set()
        self._finalized = False

    def _write_at(self, abs_off: int, data) -> None:
        self._f.seek(abs_off)
        if isinstance(data, (bytes, bytearray, memoryview)):
            self._f.write(data)
        else:
            arr = np.ascontiguousarray(data)
            self._f.write(arr.tobytes())

    def add_tensor(self, name: str, dtype: int, shape: Sequence[int],
                   data, scales=None, flags: int = 0,
                   lut: Sequence[int] = tuple([0] * 8),
                   lut_scale: float = 1.0) -> MchkTensorDesc:
        if name in self.names:
            raise ValueError(f"duplicate tensor name {name}")
        if len(self.descs) >= MCHK_MAX_TENSORS_RESERVE:
            raise ValueError("exceeded max tensor reserve")
        shape_t = tuple(int(v) for v in shape)
        ndim = len(shape_t)
        if not (1 <= ndim <= 4):
            raise ValueError(f"bad ndim for {name}: {ndim}")
        shape4 = tuple(list(shape_t) + [0] * (4 - ndim))
        data_bytes = _as_bytes(data)
        scale_bytes = b"" if scales is None else _as_bytes(scales)
        if data_bytes and scale_bytes:
            (sid, doff, dabs), (ssid, soff, sabs) = self.layout.alloc_group(
                [len(data_bytes), len(scale_bytes)])
            assert sid == ssid
            self._write_at(dabs, data_bytes)
            self._write_at(sabs, scale_bytes)
        elif data_bytes:
            sid, doff, dabs = self.layout.alloc(len(data_bytes))
            self._write_at(dabs, data_bytes)
            soff = 0
        elif scale_bytes:
            sid, soff, sabs = self.layout.alloc(len(scale_bytes))
            doff = 0
            self._write_at(sabs, scale_bytes)
        else:
            sid, doff, soff = self.layout.current["slab_id"], 0, 0
        self.names.add(name)
        desc = MchkTensorDesc(
            name=name, dtype=int(dtype), flags=int(flags), ndim=ndim,
            shape=shape4, slab_id=sid, data_offset=doff,
            data_bytes=len(data_bytes), scale_offset=soff,
            scale_bytes=len(scale_bytes),
            lut=tuple(int(v) for v in list(lut)[:8]),
            lut_scale=float(lut_scale),
        )
        self.descs.append(desc)
        return desc

    def add_moe_group(self, prefix: str, num_experts: int, w1_shape: Tuple[int, int],
                      w2_shape: Tuple[int, int], w1_sizes: Sequence[int],
                      w2_sizes: Sequence[int], lut_w1, lut_scale_w1,
                      lut_w2, lut_scale_w2, flags_w1: int = 0, flags_w2: int = 0):
        """Reserve table+w1 blob+w2 blob in one slab and return layout offsets.

        The caller writes payloads directly with `write_at`. Returns
        (entry_table_writer_callback_info): (table_abs, table_rel, w1_abs, w1_rel,
        w2_abs, w2_rel, slab_id).
        """
        table_bytes = num_experts * 40
        w1_blob = sum(int(s) for s in w1_sizes)
        w2_blob = sum(int(s) for s in w2_sizes)
        # ensure table & both blobs each effectively 128 aligned already
        (t_sid, t_rel, t_abs), (w1_sid, w1_rel, w1_abs), (w2_sid, w2_rel, w2_abs) = \
            self.layout.alloc_group([table_bytes, w1_blob, w2_blob])
        assert t_sid == w1_sid == w2_sid
        # table descriptor written by caller after filling entries; register later
        self._pending_group = {
            "prefix": prefix, "num_experts": num_experts,
            "w1_shape": w1_shape, "w2_shape": w2_shape,
            "table_sid": t_sid, "table_rel": t_rel, "table_abs": t_abs,
            "w1_sid": w1_sid, "w1_rel": w1_rel, "w1_abs": w1_abs, "w1_bytes": w1_blob,
            "w2_sid": w2_sid, "w2_rel": w2_rel, "w2_abs": w2_abs, "w2_bytes": w2_blob,
            "lut_w1": tuple(int(v) for v in lut_w1[:8]),
            "lut_scale_w1": float(lut_scale_w1),
            "lut_w2": tuple(int(v) for v in lut_w2[:8]),
            "lut_scale_w2": float(lut_scale_w2),
            "flags_w1": int(flags_w1),
            "flags_w2": int(flags_w2),
        }
        return self._pending_group

    def finish_moe_group(self, table_entries_bytes: bytes):
        g = self._pending_group
        if len(table_entries_bytes) != g["num_experts"] * 40:
            raise ValueError("bad expert table size")
        self._write_at(g["table_abs"], table_entries_bytes)
        prefix = g["prefix"]
        entries = g["num_experts"]
        shape_t = (entries, 10)  # 512 * 10 float32 = 512 * 40 bytes
        self._register_existing(
            f"{prefix}.expert_table", MchkDType.F32, 0, shape_t,
            g["table_sid"], g["table_rel"], entries * 40, 0, 0,
            (0,) * 8, 1.0,
        )
        self._register_existing(
            f"{prefix}.experts_w1_blob", MchkDType.MXFP3, g["flags_w1"],
            (entries, int(g["w1_shape"][0]), int(g["w1_shape"][1])),
            g["w1_sid"], g["w1_rel"], g["w1_bytes"], 0, 0,
            g["lut_w1"], g["lut_scale_w1"],
        )
        self._register_existing(
            f"{prefix}.experts_w2_blob", MchkDType.MXFP3, g["flags_w2"],
            (entries, int(g["w2_shape"][0]), int(g["w2_shape"][1])),
            g["w2_sid"], g["w2_rel"], g["w2_bytes"], 0, 0,
            g["lut_w2"], g["lut_scale_w2"],
        )
        self._pending_group = None

    def _register_existing(self, name, dtype, flags, shape, slab_id, rel_off,
                           data_bytes, scale_rel, scale_bytes, lut, lut_scale):
        if name in self.names:
            raise ValueError(f"duplicate tensor name {name}")
        if len(self.descs) >= MCHK_MAX_TENSORS_RESERVE:
            raise ValueError("exceeded max tensor reserve")
        shape = tuple(int(v) for v in shape)
        shape4 = tuple(list(shape) + [0] * (4 - len(shape)))
        self.names.add(name)
        self.descs.append(MchkTensorDesc(
            name=name, dtype=int(dtype), flags=int(flags), ndim=len(shape),
            shape=shape4, slab_id=slab_id, data_offset=rel_off,
            data_bytes=data_bytes, scale_offset=scale_rel,
            scale_bytes=scale_bytes,
            lut=tuple(int(v) for v in list(lut)[:8]),
            lut_scale=float(lut_scale),
        ))

    def finalize(self, enforce_hard_cap: bool = True) -> MchkFileHeader:
        if self._finalized:
            raise RuntimeError("already finalized")
        slabs, total = self.layout.finalize()
        if enforce_hard_cap:
            enforce_hard_cap_bytes(total)
        table_end = MCHK_TENSOR_TABLE_OFFSET + len(self.descs) * 184
        if table_end > self.layout.prefix_reserve:
            raise ValueError("tensor table does not fit reserved prefix")
        first_slab = slabs[0].file_offset
        if table_end > first_slab:
            raise ValueError("tensor table overlaps slabs")
        header = MchkFileHeader(
            magic=MCHK_MAGIC, version=MCHK_VERSION, total_file_bytes=total,
            tensor_table_offset=MCHK_TENSOR_TABLE_OFFSET,
            num_tensors=len(self.descs), num_slabs=len(slabs),
            slabs=tuple(slabs), config=self.config,
        )
        # Write header + tensor table (zeros fill rest of prefix)
        self._f.seek(0)
        self._f.write(header.pack())
        tbl = b"".join(d.pack() for d in self.descs)
        self._f.seek(MCHK_TENSOR_TABLE_OFFSET)
        self._f.write(tbl)
        self._f.flush()
        self._f.truncate(total)
        self._f.close()
        self._finalized = True
        return header


def enforce_hard_cap_bytes(total_file_bytes: int) -> None:
    assert total_file_bytes <= MCHK_HARD_CAP_BYTES, (
        f".mchk file size {total_file_bytes:,} bytes exceeds HARD CAP "
        f"{MCHK_HARD_CAP_BYTES:,} bytes (45.0 GB)"
    )


def _as_bytes(data) -> bytes:
    if isinstance(data, bytes):
        return data
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    arr = np.ascontiguousarray(data)
    return arr.tobytes()


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------
class MchkFile:
    """Read-only mmap reader for .mchk v1 files."""

    def __init__(self, path: str, validate: bool = True):
        self.path = path
        self.file_size = os.path.getsize(path)
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        if self.file_size < 840:
            raise ValueError("file too small to be .mchk")
        self.header = MchkFileHeader.unpack(self._mm[:840])
        if self.header.magic != MCHK_MAGIC:
            raise ValueError(f"bad magic {self.header.magic:#x}")
        if self.header.version != MCHK_VERSION:
            raise ValueError(f"unsupported version {self.header.version}")
        self.config = self.header.config
        tto = self.header.tensor_table_offset
        n = self.header.num_tensors
        raw = self._mm[tto:tto + n * 184]
        if len(raw) != n * 184:
            raise ValueError("tensor table truncated")
        self.desc_list = [MchkTensorDesc.unpack(raw[i * 184:(i + 1) * 184])
                          for i in range(n)]
        self.tensors: Dict[str, MchkTensorDesc] = {}
        for d in self.desc_list:
            if d.name in self.tensors:
                raise ValueError(f"duplicate tensor {d.name}")
            self.tensors[d.name] = d
        self.slabs = list(self.header.slabs[:self.header.num_slabs])
        if validate:
            self.validate()

    def validate(self) -> None:
        h = self.header
        assert h.total_file_bytes == self.file_size, (
            f"header total_file_bytes {h.total_file_bytes} != file size {self.file_size}")
        enforce_hard_cap_bytes(self.file_size)
        assert h.num_slabs <= MCHK_MAX_SLABS
        assert h.tensor_table_offset % 128 == 0
        assert h.tensor_table_offset >= 840
        end_table = h.tensor_table_offset + h.num_tensors * 184
        assert end_table <= h.total_file_bytes
        prev_end = 0
        first_slab = None
        for i in range(h.num_slabs):
            s = self.slabs[i]
            assert s.slab_id == i
            assert s.file_offset % MCHK_PAGE_ALIGN == 0, "slab not page aligned"
            assert s.byte_size % MCHK_PAGE_ALIGN == 0, "slab size not page aligned"
            assert s.byte_size <= MCHK_MAX_SLAB_BYTES, "slab exceeds 14 GiB"
            assert s.file_offset >= end_table, "slab overlaps tensor table"
            if i > 0:
                prev = self.slabs[i - 1]
                assert s.file_offset >= prev.file_offset + prev.byte_size
            if first_slab is None:
                first_slab = s.file_offset
            prev_end = s.file_offset + s.byte_size
        if h.num_slabs > 0:
            assert prev_end <= h.total_file_bytes
        for d in self.desc_list:
            assert len(d.name) > 0
            assert 1 <= d.ndim <= 4
            assert 0 <= d.slab_id < h.num_slabs, f"{d.name}: bad slab_id"
            s = self.slabs[d.slab_id]
            assert d.data_offset % 128 == 0, f"{d.name}: data not 128B aligned"
            assert d.data_offset + d.data_bytes <= s.byte_size, (
                f"{d.name}: data out of slab bounds")
            if d.scale_bytes > 0:
                assert d.scale_offset % 128 == 0, f"{d.name}: scale not 128B aligned"
                assert d.scale_offset + d.scale_bytes <= s.byte_size, (
                    f"{d.name}: scales out of slab bounds")
                assert d.scale_offset >= d.data_offset + d.data_bytes, (
                    f"{d.name}: overlap data/scales")

    def slab_slice(self, slab_id: int, offset: int, size: int) -> np.ndarray:
        s = self.slabs[slab_id]
        abs_off = s.file_offset + offset
        return np.frombuffer(self._mm, dtype=np.uint8, count=size, offset=abs_off)

    def raw_bytes(self, desc: MchkTensorDesc, which: str = "data") -> bytes:
        if which == "data":
            return bytes(self.slab_slice(desc.slab_id, desc.data_offset, desc.data_bytes))
        return bytes(self.slab_slice(desc.slab_id, desc.scale_offset, desc.scale_bytes))

    def _get(self, name: str) -> MchkTensorDesc:
        try:
            return self.tensors[name]
        except KeyError:
            raise KeyError(f"missing tensor {name}")

    def read_array(self, name: str) -> np.ndarray:
        """Read contiguous unquantized F32/F16/BF16 tensor (or raw int8)."""
        d = self._get(name)
        shape = tuple(int(d.shape[i]) for i in range(d.ndim))
        raw = self.slab_slice(d.slab_id, d.data_offset, d.data_bytes)
        if d.dtype == MchkDType.F32:
            arr = np.frombuffer(raw, dtype="<f4", count=int(np.prod(shape)))
            return np.ascontiguousarray(arr.reshape(shape))
        if d.dtype == MchkDType.F16:
            arr = np.frombuffer(raw, dtype="<f2", count=int(np.prod(shape)))
            return np.ascontiguousarray(arr.reshape(shape))
        if d.dtype == MchkDType.BF16:
            u16 = np.frombuffer(raw, dtype="<u2", count=int(np.prod(shape)))
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
            return np.ascontiguousarray(arr.reshape(shape))
        if d.dtype == MchkDType.INT8_ROW:
            return np.ascontiguousarray(np.frombuffer(raw, dtype=np.int8, count=int(np.prod(shape))).reshape(shape))
        raise ValueError(f"tensor {name} dtype {d.dtype} is not raw array")

    def dequant_tensor(self, name: str) -> np.ndarray:
        d = self._get(name)
        shape = tuple(int(d.shape[i]) for i in range(d.ndim))
        if d.dtype in (MchkDType.F32, MchkDType.F16, MchkDType.BF16):
            return self.read_array(name).astype(np.float32 if d.dtype != MchkDType.F32 else np.float32)
        data = self.raw_bytes(d, "data")
        scales = self.raw_bytes(d, "scale")
        if d.dtype == MchkDType.INT8_BLK32:
            assert d.ndim == 2
            return dequant_int8_blk32_tiles(data, scales, shape[0], shape[1])
        if d.dtype == MchkDType.INT8_ROW:
            assert d.ndim == 2
            per_row = bool(d.flags & MCHK_FLAG_PER_ROW_SCALE)
            return dequant_int8_row(data, scales, shape[0], shape[1], per_row)
        if d.dtype == MchkDType.MXFP4:
            assert d.ndim == 2
            return dequant_mxfp4_tiles(data, scales, shape[0], shape[1], flags=d.flags)
        if d.dtype == MchkDType.MXFP3:
            assert d.ndim == 2
            return dequant_mxfp3_tiles(data, scales, shape[0], shape[1], d.lut, d.lut_scale, flags=d.flags)
        raise ValueError(f"cannot dequantize tensor {name} dtype {d.dtype}")

    def expert_entries(self, layer_prefix: str) -> np.ndarray:
        d = self._get(f"{layer_prefix}.expert_table")
        raw = self.slab_slice(d.slab_id, d.data_offset, d.data_bytes)
        return np.frombuffer(raw, dtype=EXPERT_ENTRY_DTYPE).copy()

    def dequant_expert(self, layer_prefix: str, expert_id: int, which: str = "w1") -> np.ndarray:
        entries = self.expert_entries(layer_prefix)
        e = entries[expert_id]
        blob = self._get(f"{layer_prefix}.experts_{which}_blob")
        if blob.ndim != 3:
            raise ValueError("blob descriptor must be 3D [E, N, K]")
        N, K = int(blob.shape[1]), int(blob.shape[2])
        dtype = int(e[f"{which}_dtype"])
        d_off = int(e[f"{which}_data_offset"])
        s_off = int(e[f"{which}_scale_offset"])
        nt, kt = N // 32, K // 32
        if dtype == MchkDType.MXFP4:
            d_bytes = nt * kt * 512
            s_bytes = nt * kt * 32
            data = bytes(self.slab_slice(blob.slab_id, d_off, d_bytes))
            scales = bytes(self.slab_slice(blob.slab_id, s_off, s_bytes))
            return dequant_mxfp4_tiles(data, scales, N, K)
        if dtype == MchkDType.MXFP3:
            d_bytes = nt * kt * 384
            s_bytes = nt * kt * 32
            data = bytes(self.slab_slice(blob.slab_id, d_off, d_bytes))
            scales = bytes(self.slab_slice(blob.slab_id, s_off, s_bytes))
            return dequant_mxfp3_tiles(data, scales, N, K, blob.lut, blob.lut_scale, flags=blob.flags)
        raise ValueError(f"bad expert dtype {dtype}")

    def close(self):
        self._mm.close()
        self._f.close()
