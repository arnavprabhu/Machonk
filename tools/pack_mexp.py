#!/usr/bin/env python3
"""Pack all 29 MoE layers x 512 routed experts in 100% bit-exact Native MXFP4
into a contiguous 16 KiB-aligned .mexp file for Shortcut MoE Async SSD Offload.

Usage:
    .venv/bin/python tools/pack_mexp.py \
        --checkpoint checkpoints/NemoChonk-Nano-95B-A7B-Preview \
        --out models/nemochonk-95b-mxfp4.mexp
"""
from __future__ import annotations

import argparse
import fcntl
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mchk_format import (
    MchkDType,
    MchkFfnType,
    MCHK_PAGE_ALIGN,
    align_up,
    full_config,
    pack_mxfp4_native,
    sublayer_indices_by_block,
)
from reference_runner import CheckpointStore

MEXP_MAGIC = 0x5058454D  # 'MEXP'
MEXP_VERSION = 1
MEXP_MAX_LAYERS = 32
F_NOCACHE = 48  # macOS fcntl


def build_mexp(checkpoint_dir: str, out_path: str, workers: int = 8) -> None:
    t0 = time.perf_counter()
    cfg = full_config()
    E = cfg.moe_num_experts  # 512

    # Build ordered list of MoE sublayers matching Engine::Impl block order:
    # trunk MoE layers 0..27 followed by mtp_layers.0 (layer 28).
    _, _, sublayers_by_blk = sublayer_indices_by_block()
    moe_sublayers: list[tuple[str, object]] = []
    for b in range(cfg.num_blocks):
        if cfg.block_ffn_type[b] == int(MchkFfnType.MOE):
            s_mix, _ = sublayers_by_blk[b]
            assert s_mix is not None
            moe_sublayers.append((f"blocks.{b}.moe", s_mix))
    moe_sublayers.append(("mtp.moe", "mtp_layers.0"))
    L = len(moe_sublayers)
    assert L == 29, f"expected 29 MoE layers, got {L}"

    # Native MXFP4 payload layout per expert (128B & 16 KiB aligned!):
    # w1: [4096, 768] -> 3072 tiles -> data 1,572,864 B + scale 98,304 B = 1,671,168 B
    # w2: [768, 4096] -> 3072 tiles -> data 1,572,864 B + scale 98,304 B = 1,671,168 B
    # Total = 3,342,336 B = 204 * 16384 B (exact 16 KiB page multiple!)
    w1_data_bytes = 3072 * 512
    w1_scale_bytes = 3072 * 32
    w2_data_bytes = 3072 * 512
    w2_scale_bytes = 3072 * 32
    w1_data_rel = 0
    w1_scale_rel = w1_data_rel + w1_data_bytes
    w2_data_rel = w1_scale_rel + w1_scale_bytes
    w2_scale_rel = w2_data_rel + w2_data_bytes
    read_bytes = w2_scale_rel + w2_scale_bytes
    max_slot_bytes = align_up(read_bytes, MCHK_PAGE_ALIGN)
    assert read_bytes == max_slot_bytes == 3342336

    table_offset = MCHK_PAGE_ALIGN  # 16384
    entry_fmt = "<QIIIIIIII"
    entry_size = struct.calcsize(entry_fmt)
    assert entry_size == 40
    table_bytes = L * E * entry_size
    data_offset = align_up(table_offset + table_bytes, MCHK_PAGE_ALIGN)
    total_file_bytes = data_offset + L * E * max_slot_bytes

    print(
        f"[pack_mexp] packing {L} layers x {E} experts = {L*E} experts "
        f"(100% Native MXFP4, {read_bytes:,} B/expert, total {total_file_bytes/1e9:.3f} GB)",
        flush=True,
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp"
    fd = os.open(tmp_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    try:
        try:
            fcntl.fcntl(fd, F_NOCACHE, 1)
        except OSError:
            pass

        # Build header (matches MexpHeader in src/engine.mm byte-for-byte)
        # u32 magic, version, num_layers, num_experts, max_slot_bytes, reserved0
        # u64 table_offset, data_offset, total_file_bytes
        # i8 w1_lut[32][8], i8 w2_lut[32][8], f32 w1_lut_scale[32], f32 w2_lut_scale[32],
        # u32 w1_flags[32], u32 w2_flags[32]
        hdr_prefix = struct.pack(
            "<IIIIIIQQQ",
            MEXP_MAGIC,
            MEXP_VERSION,
            L,
            E,
            max_slot_bytes,
            0,
            table_offset,
            data_offset,
            total_file_bytes,
        )
        hdr_rest = bytearray(
            MEXP_MAX_LAYERS * 8  # w1_lut
            + MEXP_MAX_LAYERS * 8  # w2_lut
            + MEXP_MAX_LAYERS * 4  # w1_lut_scale
            + MEXP_MAX_LAYERS * 4  # w2_lut_scale
            + MEXP_MAX_LAYERS * 4  # w1_flags (0 = UE8M0 native MXFP4)
            + MEXP_MAX_LAYERS * 4  # w2_flags (0 = UE8M0 native MXFP4)
        )
        hdr = hdr_prefix + bytes(hdr_rest)
        assert len(hdr) == 1072, len(hdr)

        # Build full entry table
        table = bytearray(table_bytes)
        pos = 0
        for li in range(L):
            for e in range(E):
                foff = data_offset + (li * E + e) * max_slot_bytes
                struct.pack_into(
                    entry_fmt,
                    table,
                    pos,
                    foff,
                    read_bytes,
                    int(MchkDType.MXFP4),
                    int(MchkDType.MXFP4),
                    w1_data_rel,
                    w1_scale_rel,
                    w2_data_rel,
                    w2_scale_rel,
                    0,
                )
                pos += entry_size

        # Write header + zero pad + table + zero pad up to data_offset
        prefix_buf = bytearray(data_offset)
        prefix_buf[: len(hdr)] = hdr
        prefix_buf[table_offset : table_offset + len(table)] = table
        os.pwrite(fd, prefix_buf, 0)

        store = CheckpointStore(checkpoint_dir)

        def pack_one_expert(item):
            e, w1_u8, s1_u8, w2_u8, s2_u8 = item
            d1, sc1 = pack_mxfp4_native(w1_u8, s1_u8)
            d2, sc2 = pack_mxfp4_native(w2_u8, s2_u8)
            buf = bytearray(read_bytes)
            buf[w1_data_rel : w1_data_rel + w1_data_bytes] = d1
            buf[w1_scale_rel : w1_scale_rel + w1_scale_bytes] = sc1
            buf[w2_data_rel : w2_data_rel + w2_data_bytes] = d2
            buf[w2_scale_rel : w2_scale_rel + w2_scale_bytes] = sc2
            return e, bytes(buf)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for li, (prefix, sublayer) in enumerate(moe_sublayers):
                tl0 = time.perf_counter()
                if sublayer == "mtp_layers.0":
                    base_fn = lambda e: f"mtp_layers.0.experts.{e}"
                else:
                    base_fn = lambda e, sl=sublayer: f"layers.{sl}.experts.{e}"

                # Process in batches of 64 experts (~214 MB) to keep RAM low & writes sequential
                BATCH = 64
                for e0 in range(0, E, BATCH):
                    batch_items = []
                    for e in range(e0, min(E, e0 + BATCH)):
                        base = base_fn(e)
                        w1 = store.get_tensor(base + ".w1.weight").contiguous().numpy().astype(np.uint8, copy=False)
                        s1 = store.get_tensor(base + ".w1.weight_scale").contiguous().numpy().astype(np.uint8, copy=False)
                        w2 = store.get_tensor(base + ".w2.weight").contiguous().numpy().astype(np.uint8, copy=False)
                        s2 = store.get_tensor(base + ".w2.weight_scale").contiguous().numpy().astype(np.uint8, copy=False)
                        batch_items.append((e, w1, s1, w2, s2))

                    packed = list(ex.map(pack_one_expert, batch_items))
                    packed.sort(key=lambda x: x[0])
                    chunk_buf = b"".join(p[1] for p in packed)
                    foff = data_offset + (li * E + e0) * max_slot_bytes
                    # Write full batch sequentially
                    written = 0
                    mv = memoryview(chunk_buf)
                    while written < len(chunk_buf):
                        n = os.pwrite(fd, mv[written:], foff + written)
                        if n <= 0:
                            raise OSError("short pwrite")
                        written += n

                dt_l = time.perf_counter() - tl0
                print(
                    f"  [{li+1:2d}/{L}] {prefix:14s} (sublayer={str(sublayer):12s}) "
                    f"packed 512 native MXFP4 experts in {dt_l:.2f}s ({E*read_bytes/1e9/dt_l:.2f} GB/s)",
                    flush=True,
                )

        os.fsync(fd)
        st = os.fstat(fd)
        assert st.st_size == total_file_bytes, (st.st_size, total_file_bytes)
    finally:
        os.close(fd)

    os.replace(tmp_path, out_path)
    dt = time.perf_counter() - t0
    print(
        f"[pack_mexp] DONE: {out_path} ({total_file_bytes:,} bytes = {total_file_bytes/1e9:.3f} GB) "
        f"in {dt:.1f}s ({total_file_bytes/1e9/dt:.2f} GB/s)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoint",
        default="checkpoints/NemoChonk-Nano-95B-A7B-Preview",
    )
    ap.add_argument(
        "--out",
        default="models/nemochonk-95b-mxfp4.mexp",
    )
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    build_mexp(args.checkpoint, args.out, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
