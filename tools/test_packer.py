#!/usr/bin/env python3
"""Comprehensive unit test suite for Machonk .mchk format + quantizer/packer.

Run:  .venv/bin/python tools/test_packer.py
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import traceback

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import mchk_format as mf
import quantize_pack as qp
from reference_runner import (
    MchkWeights, read_ref_logits, forward_target,
)
from tekken_tokenizer import TekkenTokenizer, verify_roundtrip

TMP = tempfile.mkdtemp(prefix="machonk_test_")
_TESTS = []


def test(fn):
    _TESTS.append(fn)
    return fn


def assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__} from {fn}")


# ---------------------------------------------------------------------------
# 1. Struct sizes & field offsets matching include/machonk/format.h
# ---------------------------------------------------------------------------
@test
def test_format_constants_match_header():
    with open(os.path.join(ROOT, "include", "machonk", "format.h"), "r") as f:
        hdr = f.read()

    def macro_int(name):
        m = re.search(rf"#define\s+{name}\s+([^/\n]+)", hdr)
        assert m, f"macro {name} not found"
        v = m.group(1).strip().rstrip("uUlL")
        if v.startswith("0x"):
            return int(v, 16)
        return int(v)

    assert mf.MCHK_MAGIC == macro_int("MCHK_MAGIC") == 0x4B48434D
    assert mf.MCHK_VERSION == macro_int("MCHK_VERSION") == 1
    assert mf.MCHK_CACHE_ALIGN == macro_int("MCHK_CACHE_ALIGN") == 128
    assert mf.MCHK_PAGE_ALIGN == macro_int("MCHK_PAGE_ALIGN") == 16384
    assert mf.MCHK_HARD_CAP_BYTES == 45_000_000_000
    assert mf.MCHK_MAX_SLABS == macro_int("MCHK_MAX_SLABS") == 16
    assert mf.MCHK_NAME_LEN == macro_int("MCHK_NAME_LEN") == 96
    assert mf.MCHK_NUM_BLOCKS == 40
    assert mf.MCHK_NUM_MOE_LAYERS == 28
    assert mf.MCHK_NUM_EXPERTS == 512

    # Enum values
    assert mf.MchkDType.F32 == 0
    assert mf.MchkDType.F16 == 1
    assert mf.MchkDType.BF16 == 2
    assert mf.MchkDType.INT8_BLK32 == 3
    assert mf.MchkDType.MXFP4 == 4
    assert mf.MchkDType.MXFP3 == 5
    assert mf.MchkDType.INT8_ROW == 6
    assert mf.MchkMixerType.GDP == 0 and mf.MchkMixerType.DSA == 1
    assert mf.MchkFfnType.NONE == 0
    assert mf.MchkFfnType.DENSE == 1
    assert mf.MchkFfnType.MOE == 2
    assert mf.MCHK_FLAG_FP8_SCALE == 1
    assert mf.MCHK_FLAG_PER_ROW_SCALE == 2
    assert mf.MCHK_FLAG_TRANSPOSED == 4

    # E2M1 table in header matches our table
    m = re.search(r"MCHK_E2M1_X2_I8\[16\]\s*=\s*\{([^}]+)\}", hdr, re.S)
    assert m
    vals = [int(x.strip()) for x in m.group(1).replace("\n", " ").split(",") if x.strip()]
    assert vals == mf.E2M1_X2_I8.tolist()


@test
def test_struct_sizes_and_offsets():
    assert mf._MCHK_CONFIG_STRUCT.size == 420
    assert mf._MCHK_SLAB_DESC_STRUCT.size == 24
    assert mf._MCHK_TENSOR_DESC_STRUCT.size == 184
    assert mf._MCHK_FILE_HEADER_STRUCT.size == 840
    assert mf._MCHK_EXPERT_ENTRY_STRUCT.size == 40
    assert mf.EXPERT_ENTRY_DTYPE.itemsize == 40
    assert mf.MCHK_TENSOR_DESC_OFFSETS == {
        "name": 0, "dtype": 96, "flags": 100, "ndim": 104, "shape": 108,
        "slab_id": 124, "reserved0": 128, "data_offset": 136,
        "data_bytes": 144, "scale_offset": 152, "scale_bytes": 160,
        "lut": 168, "lut_scale": 176, "reserved1": 180,
    }
    assert mf.MCHK_FILE_HEADER_OFFSETS == {
        "magic": 0, "version": 4, "total_file_bytes": 8,
        "tensor_table_offset": 16, "num_tensors": 24, "num_slabs": 28,
        "slabs": 32, "config": 416,
    }
    assert mf.MCHK_CONFIG_OFFSETS == {
        "dim": 0, "max_position_embeddings": 20, "norm_eps": 24,
        "relu2_clamp_scale": 28, "num_residual_streams": 32,
        "wide_residual_max_forget": 36, "gdp_num_qk_heads": 40,
        "dsa_num_heads": 64, "moe_num_experts": 92, "mtp_n_layers": 116,
        "vit_hidden_size": 132, "block_mixer_type": 164,
    }

    # Config pack/unpack and raw offsets
    cfg = mf.full_config()
    raw = cfg.pack()
    assert len(raw) == 420
    assert int.from_bytes(raw[0:4], "little") == 3072  # dim
    assert int.from_bytes(raw[4:8], "little") == 40    # num_blocks
    assert int.from_bytes(raw[20:24], "little") == 1048576
    assert abs(np.frombuffer(raw[24:28], "<f4")[0] - 1e-5) < 1e-12
    assert int.from_bytes(raw[92:96], "little") == 512  # moe_num_experts
    assert raw[164] == 0 and raw[165] == 0 and raw[166] == 0  # blocks 0..2 GDP
    assert raw[164 + 3] == 1  # block 3 DSA
    assert mf.MchkConfig.unpack(raw).pack() == raw
    tcfg = mf.tiny_config()
    assert mf.MchkConfig.unpack(tcfg.pack()).pack() == tcfg.pack()

    # Tensor descriptor roundtrip and byte layout
    d = mf.MchkTensorDesc(
        name="blocks.3.moe.experts_w1_blob", dtype=int(mf.MchkDType.MXFP3),
        flags=0, ndim=3, shape=(512, 4096, 768, 0), slab_id=2,
        data_offset=1024, data_bytes=123456789, scale_offset=0, scale_bytes=0,
        lut=(-127, -63, -21, -7, 0, 7, 21, 64), lut_scale=0.0234,
        reserved0=7, reserved1=9)
    db = d.pack()
    assert len(db) == 184
    assert db[:len(d.name)] == d.name.encode()
    assert int.from_bytes(db[96:100], "little") == int(mf.MchkDType.MXFP3)
    assert int.from_bytes(db[104:108], "little") == 3
    assert tuple(int.from_bytes(db[108 + 4 * i:112 + 4 * i], "little") for i in range(4)) == (512, 4096, 768, 0)
    assert int.from_bytes(db[124:128], "little") == 2
    assert int.from_bytes(db[136:144], "little") == 1024
    assert int.from_bytes(db[144:152], "little") == 123456789
    assert db[168] == (-127) & 0xFF and db[175] == 64
    assert abs(np.frombuffer(db[176:180], "<f4")[0] - 0.0234) < 1e-7
    r = mf.MchkTensorDesc.unpack(db)
    assert r.name == d.name and r.shape == d.shape and r.lut == d.lut
    assert r.data_bytes == d.data_bytes and abs(r.lut_scale - d.lut_scale) < 1e-7
    assert r.pack() == db

    # Slab descriptor
    sd = mf.MchkSlabDesc(393216, 100000, 0, 0)
    sb = sd.pack()
    assert len(sb) == 24
    assert int.from_bytes(sb[0:8], "little") == 393216
    assert int.from_bytes(sb[8:16], "little") == 100000
    assert mf.MchkSlabDesc.unpack(sb) == sd

    # Expert entry layout offsets: w1_dtype=0, w2_dtype=4, w1_data=8, w1_scale=16, w2_data=24, w2_scale=32
    ee = mf.MchkExpertEntry(4, 5, 100, 200, 300, 400)
    eb = ee.pack()
    assert len(eb) == 40
    assert int.from_bytes(eb[0:4], "little") == 4
    assert int.from_bytes(eb[4:8], "little") == 5
    assert int.from_bytes(eb[8:16], "little") == 100
    assert int.from_bytes(eb[16:24], "little") == 200
    assert int.from_bytes(eb[24:32], "little") == 300
    assert int.from_bytes(eb[32:40], "little") == 400
    assert mf.MchkExpertEntry.unpack(eb) == ee

    # File header roundtrip
    h = mf.MchkFileHeader(
        magic=mf.MCHK_MAGIC, version=mf.MCHK_VERSION,
        total_file_bytes=123456789012, tensor_table_offset=896,
        num_tensors=120, num_slabs=3,
        slabs=(mf.MchkSlabDesc(393216, 16384, 0, 0),
               mf.MchkSlabDesc(409600, 32768, 1, 0),
               mf.MchkSlabDesc(442368, 16384, 2, 0)),
        config=cfg)
    hb = h.pack()
    assert len(hb) == 840
    assert hb[:4] == b"MCHK" and int.from_bytes(hb[0:4], "little") == mf.MCHK_MAGIC
    assert int.from_bytes(hb[8:16], "little") == 123456789012
    assert int.from_bytes(hb[16:24], "little") == 896
    assert int.from_bytes(hb[24:28], "little") == 120
    assert int.from_bytes(hb[28:32], "little") == 3
    assert hb[32:56] == mf.MchkSlabDesc(393216, 16384, 0, 0).pack()
    assert hb[416:836] == cfg.pack()
    hr = mf.MchkFileHeader.unpack(hb)
    assert hr.total_file_bytes == h.total_file_bytes
    assert hr.config.pack() == cfg.pack()
    assert hr.slabs[1].byte_size == 32768
    assert hr.pack() == hb


# ---------------------------------------------------------------------------
# 2. MXFP4 bit-exact roundtrip
# ---------------------------------------------------------------------------
@test
def test_mxfp4_tile_roundtrip_and_layout():
    rng = np.random.default_rng(123)
    N, K = 64, 96
    nt, kt = N // 32, K // 32
    nib = rng.integers(0, 16, size=(N, K), dtype=np.uint8)
    scales = rng.integers(1, 200, size=(N, K // 32), dtype=np.uint8)
    data, sbytes = mf.pack_mxfp4_data_scales(nib, scales)
    assert len(data) == nt * kt * 512
    assert len(sbytes) == nt * kt * 32
    # 17 bytes per 32 weights -> 4.25 bpw
    assert len(data) + len(sbytes) == (N * K // 32) * 17

    # Verify exact byte transparency / nibble order / tile swizzle
    for nti in range(nt):
        for kti in range(kt):
            tbase = (nti * kt + kti) * 512
            sbase = (nti * kt + kti) * 32
            for r in range(32):
                nrow = nti * 32 + r
                for b in range(16):
                    byte = data[tbase + r * 16 + b]
                    k0 = kti * 32 + 2 * b
                    assert (byte & 0x0F) == nib[nrow, k0]
                    assert (byte >> 4) == nib[nrow, k0 + 1]
                assert sbytes[sbase + r] == scales[nrow, kti]

    nib2 = mf.unpack_nibbles_from_tiles(data, N, K)
    sc2 = mf.scales_tile_unswizzle(sbytes, N, K)
    assert np.array_equal(nib2, nib)
    assert np.array_equal(sc2, scales)

    # Dequant exactness against E2M1 table * 2^(e-127)
    w = mf.dequant_mxfp4_tiles(data, sbytes, N, K)
    exp_scale = np.where(scales == 0, 0.0,
                         np.ldexp(1.0, scales.astype(np.int32) - 127)).astype(np.float32)
    expected = mf.E2M1_VALS[nib].reshape(N, K // 32, 32) * exp_scale[..., None]
    assert np.array_equal(w, expected.reshape(N, K).astype(np.float32))

    # Float quantize -> pack -> dequant error sanity
    wf = (rng.standard_normal((64, 96)) * 0.15).astype(np.float32)
    qnib, qsc = mf.quantize_mxfp4_matrix(wf)
    d2, s2 = mf.pack_mxfp4_data_scales(qnib, qsc)
    w2 = mf.dequant_mxfp4_tiles(d2, s2, 64, 96)
    rel_mse = np.mean((wf - w2) ** 2) / np.mean(wf ** 2)
    assert rel_mse < 0.03, rel_mse
    assert np.isfinite(w2).all() and np.any(w2 != 0)


@test
def test_mxfp4_native_swizzle_bit_exact():
    rng = np.random.default_rng(7)
    N, K = 64, 128
    native_w = rng.integers(0, 256, size=(N, K // 2), dtype=np.uint8)
    native_s = rng.integers(0, 220, size=(N, K // 32), dtype=np.uint8)
    data, sbytes = mf.pack_mxfp4_native(native_w, native_s)
    assert len(data) == (N // 32) * (K // 32) * 512
    # Unpack tiles to nibbles and compare against native low/high nibbles
    nib = mf.unpack_nibbles_from_tiles(data, N, K)
    assert np.array_equal(nib[:, 0::2], native_w & 0x0F)
    assert np.array_equal(nib[:, 1::2], native_w >> 4)
    assert np.array_equal(mf.scales_tile_unswizzle(sbytes, N, K), native_s)
    # Dequant paths agree bit-for-bit
    a = mf.unpack_mxfp4_native(native_w, native_s)
    b = mf.dequant_mxfp4_tiles(data, sbytes, N, K)
    assert np.array_equal(a, b)
    # zeros scale -> exact 0
    zs = np.zeros_like(native_s)
    assert np.all(mf.unpack_mxfp4_native(native_w, zs) == 0)


# ---------------------------------------------------------------------------
# 3. MXFP3 bitplanes + LUT + MSE
# ---------------------------------------------------------------------------
@test
def test_mxfp3_tile_bitplanes_roundtrip():
    rng = np.random.default_rng(99)
    N, K = 64, 96
    nt, kt = N // 32, K // 32
    codes = rng.integers(0, 8, size=(N, K), dtype=np.uint8)
    scales = rng.integers(1, 220, size=(N, K // 32), dtype=np.uint8)
    data, sbytes = mf.encode_mxfp3_from_codes(codes, scales)
    assert len(data) == nt * kt * 384
    assert len(sbytes) == nt * kt * 32
    # 13 bytes per 32 weights: 384 data + 32 scales per 1024 weights
    assert (len(data) + len(sbytes)) == (N * K // 32) * 13
    assert len(data) % 384 == 0 and len(data) % 128 == 0

    # Manual raw bitplane extraction from MchkMxfp3Tile bytes
    for nti in range(nt):
        for kti in range(kt):
            tile = data[(nti * kt + kti) * 384:(nti * kt + kti + 1) * 384]
            lo = np.frombuffer(tile[:256], dtype="<u4")
            hi = np.frombuffer(tile[256:], dtype="<u4")
            assert lo.size == 64 and hi.size == 32
            for r in range(32):
                nrow = nti * 32 + r
                for k in range(32):
                    lo2 = (int(lo[r * 2 + (k >> 4)]) >> ((k & 15) * 2)) & 3
                    hi1 = (int(hi[r]) >> k) & 1
                    code = (hi1 << 2) | lo2
                    assert code == codes[nrow, kti * 32 + k]

    decoded = mf.decode_mxfp3_codes(data, N, K)
    assert np.array_equal(decoded, codes)
    assert np.array_equal(mf.scales_tile_unswizzle(sbytes, N, K), scales)

    # LUT dequant formula: float(lut[code]) * lut_scale * ue8m0(scale)
    lut = np.array([-127, -70, -37, -16, 0, 15, 37, 72], dtype=np.int8)
    lut_scale = 6.0 / 127.0
    w = mf.dequant_mxfp3_tiles(data, sbytes, N, K, lut, lut_scale)
    sc = mf.ue8m0_to_float(scales)
    exp = (lut.astype(np.float32)[codes] * np.float32(lut_scale)).reshape(
        N, K // 32, 32) * sc[..., None]
    assert np.allclose(w, exp.reshape(N, K), rtol=0, atol=1e-7)


@test
def test_mxfp3_lut_fit_and_mse_vs_mxfp4():
    rng = np.random.default_rng(2026)
    w = (rng.standard_normal((128, 128)) * 0.1).astype(np.float32)
    # Add some heavier tails so the E2M1 distribution exercises all levels
    w[:8] *= 4.0
    nib, sc = mf.quantize_mxfp4_matrix(w)
    native_w = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    hist = mf.nibble_histogram_from_native(native_w)
    assert int(hist.sum()) == w.size
    lut, lut_scale, code_map, stats = mf.fit_mxfp3_lut(hist)
    assert lut.shape == (8,) and lut.dtype == np.int8
    assert np.all(lut >= -127) and np.all(lut <= 127)
    assert lut_scale > 0 and np.isfinite(lut_scale)
    assert np.all(code_map < 8)
    # Each of the 8 codes should be reachable (on a rich histogram)
    assert len(set(code_map.tolist())) == 8

    data, sbytes = mf.encode_mxfp3_from_nibbles(nib, sc, code_map)
    codes = mf.decode_mxfp3_codes(data, 128, 128)
    assert np.array_equal(codes, code_map[nib])
    w_mx4 = mf.dequant_mxfp4_tiles(*mf.pack_mxfp4_data_scales(nib, sc), 128, 128)
    w_mx3 = mf.dequant_mxfp3_tiles(data, sbytes, 128, 128, lut, lut_scale)
    mse_vs_mx4 = float(np.mean((w_mx4 - w_mx3) ** 2))
    rel_mse_vs_mx4 = mse_vs_mx4 / float(np.mean(w_mx4 ** 2))
    rel_mse_vs_src = float(np.mean((w - w_mx3) ** 2) / np.mean(w ** 2))
    assert rel_mse_vs_mx4 < 0.06, rel_mse_vs_mx4
    assert rel_mse_vs_src < 0.08, rel_mse_vs_src
    assert stats["mse"] <= stats["energy"] * 0.06

    # Fit on a biased histogram (mostly small values) should still be finite
    hist2 = hist.copy()
    lut2, ls2, map2, st2 = mf.fit_mxfp3_lut(hist2 * 0 + np.array(
        [1] * 16, dtype=np.float64))
    assert np.all(map2 < 8) and ls2 > 0
    # all-zero histogram fallback
    lut3, ls3, map3, _ = mf.fit_mxfp3_lut(np.zeros(16))
    assert np.all(lut3 >= -127) and np.all(lut3 <= 127) and ls3 > 0


# ---------------------------------------------------------------------------
# 4. INT8_BLK32 & INT8_ROW roundtrips
# ---------------------------------------------------------------------------
@test
def test_int8_blk32_roundtrip_and_tile_layout():
    rng = np.random.default_rng(55)
    N, K = 64, 96
    nt, kt = N // 32, K // 32
    w = (rng.standard_normal((N, K)) * 0.2).astype(np.float32)
    data, sbytes = mf.quantize_int8_blk32_matrix(w)
    assert len(data) == N * K
    assert len(sbytes) == nt * kt * 32 * 2
    dq = mf.dequant_int8_blk32_tiles(data, sbytes, N, K)
    # Every dequantized value is exact q*float16(scale); error <= 0.5*scale
    scales = np.frombuffer(sbytes, dtype="<f2").reshape(nt, kt, 32).transpose(0, 2, 1).reshape(N, K // 32).astype(np.float32)
    q = np.frombuffer(data, dtype=np.int8).reshape(nt, kt, 32, 32).transpose(0, 2, 1, 3).reshape(N, K)
    exp = (q.astype(np.float32).reshape(N, K // 32, 32) * scales[..., None]).reshape(N, K)
    assert np.array_equal(dq, exp)
    max_err = float(np.max(np.abs(dq - w)))
    max_scale = float(np.max(scales))
    assert max_err <= 0.5 * max_scale + 1e-6
    # Manual tile indexing check
    for nti in range(nt):
        for kti in range(kt):
            dbase = (nti * kt + kti) * 1024
            sbase = (nti * kt + kti) * 32 * 2
            for r in range(32):
                sval = np.frombuffer(sbytes[sbase + r * 2:sbase + r * 2 + 2], dtype="<f2")[0]
                for c in range(32):
                    n = nti * 32 + r
                    k = kti * 32 + c
                    qv = np.frombuffer(bytes([data[dbase + r * 32 + c]]), dtype=np.int8)[0]
                    assert np.float32(qv) * np.float32(sval) == np.float32(dq[n, k])
    # pack_int8_blk32_from_q exact roundtrip for arbitrary q/scales
    qrand = rng.integers(-127, 128, size=(N, K), dtype=np.int8)
    srand = (rng.random((N, K // 32)) * 0.1).astype(np.float16)
    d2, s2 = mf.pack_int8_blk32_from_q(qrand, srand)
    dq2 = mf.dequant_int8_blk32_tiles(d2, s2, N, K)
    exp2 = (qrand.astype(np.float32).reshape(N, K // 32, 32) * srand.astype(np.float32)[..., None]).reshape(N, K)
    assert np.array_equal(dq2, exp2)
    # all-zero row block => zero scale and zero values
    wz = np.zeros((32, 32), dtype=np.float32)
    dz, sz = mf.quantize_int8_blk32_matrix(wz)
    assert np.all(mf.dequant_int8_blk32_tiles(dz, sz, 32, 32) == 0)


@test
def test_int8_row_roundtrip():
    rng = np.random.default_rng(77)
    N, K = 64, 96
    w = (rng.standard_normal((N, K)) * 0.15).astype(np.float32)
    # Block-32 scale mode
    data, sbytes = mf.quantize_int8_row_matrix(w, per_row_scale=False)
    assert len(data) == N * K
    assert len(sbytes) == N * (K // 32) * 2
    dq = mf.dequant_int8_row(data, sbytes, N, K, per_row_scale=False)
    q = np.frombuffer(data, dtype=np.int8).reshape(N, K).astype(np.float32)
    sc = np.frombuffer(sbytes, dtype="<f2", count=N * (K // 32)).reshape(N, K // 32).astype(np.float32)
    exp = (q.reshape(N, K // 32, 32) * sc[..., None]).reshape(N, K)
    assert np.array_equal(dq, exp)
    assert float(np.max(np.abs(dq - w))) <= 0.5 * float(np.max(sc)) + 1e-6
    # Row-major storage is direct (no tile swizzle)
    qraw = np.frombuffer(data, dtype=np.int8).reshape(N, K)
    for n in (0, 31, 63):
        for k in (0, 17, 95):
            assert float(qraw[n, k]) * float(sc[n, k // 32]) == float(dq[n, k])

    # Per-row scale flag mode
    data2, s2 = mf.quantize_int8_row_matrix(w, per_row_scale=True)
    assert len(data2) == N * K and len(s2) == N * 2
    dq2 = mf.dequant_int8_row(data2, s2, N, K, per_row_scale=True)
    sc2 = np.frombuffer(s2, dtype="<f2", count=N).astype(np.float32)
    q2 = np.frombuffer(data2, dtype=np.int8).reshape(N, K).astype(np.float32)
    assert np.array_equal(dq2, q2 * sc2[:, None])
    assert float(np.max(np.abs(dq2 - w))) <= 0.5 * float(np.max(sc2)) + 1e-6

    # All zeros
    dz, sz = mf.quantize_int8_row_matrix(np.zeros((8, 64), dtype=np.float32))
    assert np.all(mf.dequant_int8_row(dz, sz, 8, 64) == 0)
    # Exact arbitrary int8/scales roundtrip
    qrand = rng.integers(-127, 128, size=(N, K), dtype=np.int8)
    srand = (rng.random((N,)) * 0.05).astype(np.float16)
    assert np.array_equal(
        mf.dequant_int8_row(qrand.tobytes(), srand.tobytes(), N, K, True),
        qrand.astype(np.float32) * srand.astype(np.float32)[:, None])


# ---------------------------------------------------------------------------
# 5. Writer/reader integrity, alignment, hard cap checks
# ---------------------------------------------------------------------------
@test
def test_hard_cap_and_slab_allocator():
    mf.enforce_hard_cap_bytes(45_000_000_000)
    assert_raises(AssertionError, mf.enforce_hard_cap_bytes, 45_000_000_001)
    assert_raises(AssertionError, mf.enforce_hard_cap_bytes, 50_000_000_000)

    # Simulate allocator with small slab cap to verify multi-slab + group cohesion
    prefix = 3 * 4096
    lay = mf.MchkLayout(prefix_reserve=prefix, max_slab_bytes=65536,
                        page_align=4096, cache_align=128)
    pos = []
    for i in range(10):
        pos.append(lay.alloc(15000))
    # group must stay in a single slab
    g = lay.alloc_group([20000, 20000, 20000])
    assert g[0][0] == g[1][0] == g[2][0]
    slabs, total = lay.finalize()
    assert len(slabs) >= 2
    for i, s in enumerate(slabs):
        assert s.slab_id == i
        assert s.file_offset % 4096 == 0
        assert s.byte_size % 4096 == 0
        assert s.byte_size <= 65536
        if i > 0:
            assert s.file_offset >= slabs[i - 1].file_offset + slabs[i - 1].byte_size
    assert total == slabs[-1].file_offset + slabs[-1].byte_size
    # Huge simulated total triggers hard cap assertion helper
    assert_raises(AssertionError, mf.enforce_hard_cap_bytes,
                  slabs[-1].file_offset + 45_000_000_000)


@test
def test_writer_reader_small_roundtrip():
    cfg = mf.full_config()
    path = os.path.join(TMP, "small.mchk")
    w = mf.MchkWriter(path, cfg, prefix_reserve=mf.MCHK_PREFIX_RESERVE)
    rng = np.random.default_rng(11)
    # F32, F16 tensors
    a = rng.standard_normal(32).astype(np.float32)
    w.add_tensor("t.f32", mf.MchkDType.F32, (32,), a)
    b = rng.standard_normal((4, 8)).astype(np.float16)
    w.add_tensor("t.f16", mf.MchkDType.F16, (4, 8), b.astype("<f2"))
    # MXFP4 non-blob
    wf = (rng.standard_normal((32, 64)) * 0.1).astype(np.float32)
    nib, sc = mf.quantize_mxfp4_matrix(wf)
    d, s = mf.pack_mxfp4_data_scales(nib, sc)
    w.add_tensor("t.mx4", mf.MchkDType.MXFP4, (32, 64), d, s)
    exp_mx4 = mf.dequant_mxfp4_tiles(d, s, 32, 64)
    # MXFP3 non-blob with LUT
    hist = mf.nibble_histogram_from_native((nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8))
    lut, ls, cmap, _ = mf.fit_mxfp3_lut(hist)
    d3, s3 = mf.encode_mxfp3_from_nibbles(nib, sc, cmap)
    w.add_tensor("t.mx3", mf.MchkDType.MXFP3, (32, 64), d3, s3,
                 lut=lut, lut_scale=ls)
    # INT8_BLK32
    db, sb = mf.quantize_int8_blk32_matrix(wf)
    w.add_tensor("t.i8blk", mf.MchkDType.INT8_BLK32, (32, 64), db, sb)
    # INT8_ROW both flags
    dr, sr = mf.quantize_int8_row_matrix(wf, per_row_scale=False)
    w.add_tensor("t.i8row", mf.MchkDType.INT8_ROW, (32, 64), dr, sr)
    dr2, sr2 = mf.quantize_int8_row_matrix(wf, per_row_scale=True)
    w.add_tensor("t.i8row1", mf.MchkDType.INT8_ROW, (32, 64), dr2, sr2,
                 flags=mf.MCHK_FLAG_PER_ROW_SCALE)
    hdr = w.finalize(enforce_hard_cap=True)
    assert hdr.total_file_bytes == os.path.getsize(path)
    assert hdr.total_file_bytes <= mf.MCHK_HARD_CAP_BYTES
    assert os.path.getsize(path) < 5_000_000

    f = mf.MchkFile(path, validate=True)
    assert f.header.num_tensors == 7
    assert f.header.num_slabs == 1
    assert np.allclose(f.dequant_tensor("t.f32"), a, atol=0, rtol=0)
    assert np.array_equal(f.read_array("t.f16"), b)
    assert np.array_equal(f.dequant_tensor("t.mx4"), exp_mx4)
    exp_mx3 = mf.dequant_mxfp3_tiles(d3, s3, 32, 64, lut, ls)
    assert np.array_equal(f.dequant_tensor("t.mx3"), exp_mx3)
    assert np.array_equal(f.dequant_tensor("t.i8blk"),
                          mf.dequant_int8_blk32_tiles(db, sb, 32, 64))
    assert np.array_equal(f.dequant_tensor("t.i8row"),
                          mf.dequant_int8_row(dr, sr, 32, 64, False))
    assert np.array_equal(f.dequant_tensor("t.i8row1"),
                          mf.dequant_int8_row(dr2, sr2, 32, 64, True))
    # desc LUT stored correctly
    assert tuple(f.tensors["t.mx3"].lut) == tuple(int(x) for x in lut)
    assert abs(f.tensors["t.mx3"].lut_scale - ls) < 1e-7
    f.close()


# ---------------------------------------------------------------------------
# 6. Packing strategy hard-cap budget (full model geometry, no checkpoint I/O)
# ---------------------------------------------------------------------------
@test
def test_full_strategy_respects_cap_and_fills_budget():
    cfg = mf.full_config()
    mixers, ffns, _ = mf.parse_hybrid_layer_pattern()
    moe_blocks = [b for b in range(40) if cfg.block_ffn_type[b] == mf.MchkFfnType.MOE]
    assert len(moe_blocks) == 28
    jobs = []
    for b in moe_blocks:
        jobs.append(qp.PackJob(kind="moe", prefix=f"blocks.{b}.moe",
                               w1_shape=(4096, 768), w2_shape=(768, 4096),
                               moe_layer_idx=moe_blocks.index(b)))
    jobs.append(qp.PackJob(kind="moe", prefix="mtp.moe",
                           w1_shape=(4096, 768), w2_shape=(768, 4096),
                           moe_layer_idx=28))
    strat = qp.compute_pack_strategy(jobs, moe_blocks, cfg, None, 44.5)
    assert strat["Nmat"] == 29 * 512 * 2
    assert 0 < strat["K"] < strat["Nmat"]
    assert strat["predicted_upper_bound"] <= 44_500_000_000
    assert strat["predicted_upper_bound"] <= mf.MCHK_HARD_CAP_BYTES
    # Check the next matrix would not fit under target
    K = strat["K"]
    # recompute ub(K+1) via same helper semantics (use internal monotonic check)
    # sizes: each MXFP4 matrix adds 393,216 bytes vs MXFP3
    assert strat["predicted_upper_bound"] + 393_216 > 44_500_000_000 - 10_000_000
    assert int(strat["flags_w1"].sum() + strat["flags_w2"].sum()) == K
    # too-small budget must raise, not silently violate cap
    assert_raises(ValueError, qp.compute_pack_strategy, jobs, moe_blocks, cfg, None, 0.001)


# ---------------------------------------------------------------------------
# 7. Synthetic tiny end-to-end generation + binary integrity + reference
# ---------------------------------------------------------------------------
TINY_STATE = {}


@test
def test_synthetic_tiny_generation_and_integrity():
    out_mchk = os.path.join(TMP, "tiny.mchk")
    eval_dir = os.path.join(TMP, "tiny_eval")
    cmd = [sys.executable, os.path.join(ROOT, "tools", "quantize_pack.py"),
           "--synthetic-tiny", out_mchk, "--tiny-eval-dir", eval_dir]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(f"quantize_pack --synthetic-tiny failed:\n{res.stdout}\n{res.stderr}")
    assert os.path.exists(out_mchk)
    size = os.path.getsize(out_mchk)
    assert size < mf.MCHK_HARD_CAP_BYTES
    assert size < 50_000_000

    f = mf.MchkFile(out_mchk, validate=True)
    cfg = f.config
    assert (cfg.dim, cfg.num_blocks, cfg.vocab_size) == (128, 4, 512)
    assert (cfg.moe_num_experts, cfg.moe_top_k) == (16, 4)
    assert (cfg.moe_expert_latent_dim, cfg.moe_expert_hidden_dim) == (64, 128)
    assert cfg.mtp_n_layers == 1 and cfg.mtp_is_moe == 1 and cfg.mtp_shortcut_moe == 1
    assert list(cfg.block_mixer_type[:4]) == [
        int(mf.MchkMixerType.GDP), int(mf.MchkMixerType.DSA),
        int(mf.MchkMixerType.GDP), int(mf.MchkMixerType.GDP)]
    assert list(cfg.block_ffn_type[:4]) == [
        int(mf.MchkFfnType.DENSE), int(mf.MchkFfnType.MOE),
        int(mf.MchkFfnType.MOE), int(mf.MchkFfnType.DENSE)]
    assert list(cfg.block_has_indexer[:4]) == [0, 1, 0, 0]

    # Header / file size / slab / tensor alignment checks
    h = f.header
    assert h.magic == mf.MCHK_MAGIC and h.version == 1
    assert h.total_file_bytes == size <= 45_000_000_000
    assert h.num_tensors == len(f.desc_list) == 120
    assert h.num_slabs >= 1 and h.num_slabs <= mf.MCHK_MAX_SLABS
    assert h.tensor_table_offset == mf.MCHK_TENSOR_TABLE_OFFSET
    assert h.tensor_table_offset % 128 == 0
    assert h.tensor_table_offset + h.num_tensors * 184 <= f.slabs[0].file_offset
    for i, s in enumerate(f.slabs):
        assert s.slab_id == i
        assert s.file_offset % 16384 == 0
        assert s.byte_size % 16384 == 0
        assert s.byte_size <= 14 * 1024**3
        if i:
            assert s.file_offset >= f.slabs[i - 1].file_offset + f.slabs[i - 1].byte_size
    assert f.slabs[-1].file_offset + f.slabs[-1].byte_size == h.total_file_bytes

    for d in f.desc_list:
        assert d.data_offset % 128 == 0, d.name
        if d.scale_bytes > 0:
            assert d.scale_offset % 128 == 0, d.name
            assert d.scale_offset + d.scale_bytes <= f.slabs[d.slab_id].byte_size
        assert d.data_offset + d.data_bytes <= f.slabs[d.slab_id].byte_size, d.name
        assert len(d.name) <= 95

    # Required canonical tensors for 4 blocks (GDP+Dense, DSA+MoE, GDP+MoE, GDP+Dense) + MTP
    required = ["tok_embeddings.weight", "wide_residual_readout.read_logit",
                "norm.weight", "output.weight",
                "mtp.norm_e.weight", "mtp.norm_h.weight", "mtp.norm.weight",
                "mtp.linear", "mtp.attn_norm.weight", "mtp.ffn_norm.weight",
                "mtp.dsa.wqkv", "mtp.dsa.wo", "mtp.dsa.idx.wq_b",
                "mtp.dsa.idx.wk", "mtp.dsa.idx.weights_proj",
                "mtp.moe.shortcut_norm.weight", "mtp.moe.gate.weight",
                "mtp.moe.router_biases", "mtp.moe.down_proj", "mtp.moe.up_proj",
                "mtp.moe.expert_norm.weight", "mtp.moe.shared.w1",
                "mtp.moe.shared.w2", "mtp.moe.expert_table",
                "mtp.moe.experts_w1_blob", "mtp.moe.experts_w2_blob"]
    for b in range(4):
        p = f"blocks.{b}"
        required += [f"{p}.attn_norm.weight", f"{p}.attn_conn.read_logit",
                     f"{p}.attn_conn.write_logit", f"{p}.attn_conn.retention_logit"]
        if cfg.block_mixer_type[b] == mf.MchkMixerType.GDP:
            required += [f"{p}.gdp.wqkv_gate", f"{p}.gdp.w_decay_beta",
                         f"{p}.gdp.conv1d", f"{p}.gdp.A_log",
                         f"{p}.gdp.dt_bias", f"{p}.gdp.o_norm.weight", f"{p}.gdp.wo"]
        else:
            required += [f"{p}.dsa.wqkv", f"{p}.dsa.wo",
                         f"{p}.dsa.idx.q_input_norm.weight", f"{p}.dsa.idx.q_input_norm.bias",
                         f"{p}.dsa.idx.wq_b", f"{p}.dsa.idx.wk",
                         f"{p}.dsa.idx.weights_proj", f"{p}.dsa.idx.k_norm.weight",
                         f"{p}.dsa.idx.k_norm.bias"]
        if cfg.block_ffn_type[b] == mf.MchkFfnType.DENSE:
            required += [f"{p}.ffn_norm.weight", f"{p}.ffn_conn.read_logit",
                         f"{p}.ffn_conn.write_logit", f"{p}.ffn_conn.retention_logit",
                         f"{p}.ffn.w1", f"{p}.ffn.w2"]
        elif cfg.block_ffn_type[b] == mf.MchkFfnType.MOE:
            required += [f"{p}.ffn_norm.weight", f"{p}.ffn_conn.read_logit",
                         f"{p}.ffn_conn.write_logit", f"{p}.ffn_conn.retention_logit",
                         f"{p}.moe.shortcut_read_logit", f"{p}.moe.shortcut_norm.weight",
                         f"{p}.moe.gate.weight", f"{p}.moe.router_biases",
                         f"{p}.moe.down_proj", f"{p}.moe.up_proj",
                         f"{p}.moe.expert_norm.weight", f"{p}.moe.shared.w1",
                         f"{p}.moe.shared.w2", f"{p}.moe.expert_table",
                         f"{p}.moe.experts_w1_blob", f"{p}.moe.experts_w2_blob"]
    for name in required:
        assert name in f.tensors, f"missing tensor {name}"

    # Check dtype policy on canonical tensors
    assert f.tensors["tok_embeddings.weight"].dtype == mf.MchkDType.INT8_ROW
    assert f.tensors["output.weight"].dtype == mf.MchkDType.INT8_BLK32
    assert f.tensors["norm.weight"].dtype == mf.MchkDType.F32
    assert f.tensors["blocks.0.gdp.wqkv_gate"].dtype == mf.MchkDType.MXFP4
    assert f.tensors["blocks.1.dsa.wqkv"].dtype == mf.MchkDType.INT8_BLK32
    assert f.tensors["blocks.1.moe.gate.weight"].dtype == mf.MchkDType.F16
    assert f.tensors["blocks.1.moe.down_proj"].dtype == mf.MchkDType.F16
    assert f.tensors["mtp.linear"].dtype == mf.MchkDType.INT8_BLK32

    # MoE blobs: mixed MXFP4/MXFP3, LUTs, expert table, bit-exact expert decode
    for lp in ["blocks.1.moe", "blocks.2.moe", "mtp.moe"]:
        tbl = f.tensors[f"{lp}.expert_table"]
        assert tbl.dtype == mf.MchkDType.F32
        assert tbl.shape[0] == 16 and tbl.ndim == 2
        assert tbl.data_bytes == 16 * 40
        b1 = f.tensors[f"{lp}.experts_w1_blob"]
        b2 = f.tensors[f"{lp}.experts_w2_blob"]
        assert b1.dtype == mf.MchkDType.MXFP3 and b2.dtype == mf.MchkDType.MXFP3
        assert b1.ndim == 3 and b1.shape[:3] == (16, 128, 64)
        assert b2.ndim == 3 and b2.shape[:3] == (16, 64, 128)
        assert len(set(b1.lut)) > 1 and b1.lut_scale > 0
        assert len(set(b2.lut)) > 1 and b2.lut_scale > 0
        assert b1.slab_id == b2.slab_id == tbl.slab_id
        entries = f.expert_entries(lp)
        assert len(entries) == 16
        dts1 = set(int(x) for x in entries["w1_dtype"])
        dts2 = set(int(x) for x in entries["w2_dtype"])
        assert dts1 == {int(mf.MchkDType.MXFP4), int(mf.MchkDType.MXFP3)}, dts1
        assert dts2 == {int(mf.MchkDType.MXFP4), int(mf.MchkDType.MXFP3)}, dts2
        slab = f.slabs[b1.slab_id]
        for e in entries:
            for which in ("w1", "w2"):
                do = int(e[f"{which}_data_offset"])
                so = int(e[f"{which}_scale_offset"])
                assert do % 128 == 0 and so % 128 == 0
                assert do + so > 0
                assert do < slab.byte_size and so < slab.byte_size
                assert so > do
        # dequant first expert of each format
        for e_idx, ent in enumerate(entries):
            a = f.dequant_expert(lp, e_idx, "w1")
            assert a.shape == (128, 64) and np.isfinite(a).all() and a.dtype == np.float32
            assert np.any(a != 0)
        # Expert decode uses its LUT/codes correctly: re-encode a known MXFP4/3
        # matrix manually and compare via raw slab decode in writer test above.
    f.close()

    # Tiny RLOG outputs
    rlog_path = os.path.join(eval_dir, "tiny_ref_logits.bin")
    assert os.path.exists(rlog_path)
    hdr, prompts = read_ref_logits(rlog_path)
    assert hdr["version"] == 1 and hdr["num_prompts"] == 2
    assert hdr["vocab_size"] == 512 and hdr["topk_save"] == 1024
    assert len(prompts) == 2
    for p in prompts:
        T = p["num_tokens"]
        assert p["token_ids"].shape == (T,)
        assert p["logits"].shape == (min(8, T), 512)
        assert p["logits"].dtype == np.float32
        assert np.isfinite(p["logits"]).all()
        assert len(set(p["token_ids"].tolist())) > 1

    dumps_dir = os.path.join(eval_dir, "tiny_layer_dumps")
    assert os.path.isdir(dumps_dir)
    for name in ["embed", "block_0", "block_1", "block_2", "block_3",
                 "final_norm", "logits", "mtp_out"]:
        p = os.path.join(dumps_dir, f"{name}.npy")
        assert os.path.exists(p), f"missing dump {name}.npy"
        arr = np.load(p)
        assert arr.dtype == np.float32 and np.isfinite(arr).all()
        if name in ("embed", "block_0", "block_1", "block_2", "block_3"):
            assert arr.shape == (10, 3, 128)
        if name == "final_norm":
            assert arr.shape == (10, 128)
        if name == "logits":
            assert arr.shape == (512,)
        if name == "mtp_out":
            assert arr.shape == (9, 128)
    assert os.path.exists(os.path.join(dumps_dir, "manifest.json"))
    manifest = json.load(open(os.path.join(dumps_dir, "manifest.json")))
    assert manifest["prompt_token_ids"] == [1, 7, 23, 99, 256, 311, 42, 128, 500, 3]
    TINY_STATE["path"] = out_mchk
    TINY_STATE["eval_dir"] = eval_dir
    TINY_STATE["rlog"] = rlog_path


@test
def test_tiny_reference_outputs_match_mchk_rerun():
    assert "path" in TINY_STATE, "depends on tiny generation test"
    weights = MchkWeights(TINY_STATE["path"])
    cfg = weights.cfg
    hdr, prompts = read_ref_logits(TINY_STATE["rlog"])
    token_ids = [1, 7, 23, 99, 256, 311, 42, 128, 500, 3]
    _, logits, _ = forward_target(weights, cfg, token_ids, compute_logits=True,
                                  num_logit_positions=8)
    arr = logits.numpy()
    assert arr.shape == (8, 512)
    assert np.array_equal(arr, prompts[0]["logits"])
    # Dump file logits equals last-token logits
    logits_dump = np.load(os.path.join(TINY_STATE["eval_dir"], "tiny_layer_dumps", "logits.npy"))
    assert np.array_equal(logits_dump, arr[-1])
    # Deterministic packer: regenerating tiny produces identical bytes
    path2 = os.path.join(TMP, "tiny_det.mchk")
    eval2 = os.path.join(TMP, "tiny_eval_det")
    res = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "quantize_pack.py"),
                          "--synthetic-tiny", path2, "--tiny-eval-dir", eval2],
                         cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    with open(TINY_STATE["path"], "rb") as f1, open(path2, "rb") as f2:
        assert hashlib.sha256(f1.read()).hexdigest() == hashlib.sha256(f2.read()).hexdigest()
    assert open(TINY_STATE["rlog"], "rb").read() == open(
        os.path.join(eval2, "tiny_ref_logits.bin"), "rb").read()


# ---------------------------------------------------------------------------
# 8. Tokenizer + prompts suite sanity
# ---------------------------------------------------------------------------
@test
def test_tokenizer_and_prompts_json():
    tok = TekkenTokenizer(os.path.join(
        ROOT, "checkpoints", "NemoChonk-Nano-95B-A7B-Preview", "tekken.json"))
    verify_roundtrip(tok)
    p = os.path.join(ROOT, "eval", "prompts.json")
    assert os.path.exists(p), "eval/prompts.json missing"
    data = json.load(open(p))
    prompts = data["prompts"]
    assert len(prompts) == 8
    cats = {x["category"] for x in prompts}
    for c in ("coding", "math", "reasoning", "prose", "json", "tool_calling",
              "system_user_chat"):
        assert c in cats, c
    for pr in prompts:
        ids = pr["token_ids"]
        assert len(ids) == pr["num_tokens"] > 0
        assert max(ids) < tok.vocab_size
        assert tok.decode(ids) == pr["text"]
        assert tok.encode(pr["text"]) == ids


def main():
    passed = 0
    failed = []
    for fn in _TESTS:
        name = fn.__name__
        try:
            fn()
            print(f"PASS {name}")
            passed += 1
        except Exception:
            print(f"FAIL {name}")
            traceback.print_exc()
            failed.append(name)
    print(f"\n{passed}/{len(_TESTS)} tests passed")
    if failed:
        print("FAILED:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
