#!/usr/bin/env python3
"""Fast dense-only .mchk packer for Machonk Pareto dense-precision tiers.

Packs all non-routed-expert text tensors from the NemoChonk BF16/MXFP4 checkpoint
into a compact .mchk file paired with --offload-experts models/nemochonk-95b-mxfp4.mexp.

Tiers:
  d1 : FP16 tok_embeddings + DSA + dense_ffn + MTP; INT8_BLK32 GDP + shared + output (~6.5 GiB)
  d2 : d1 + FP16 output.weight + FP16 shared_experts (~7.9 GiB)
  d3 : 100% FP16 text dense trunk (all text linear/embed/output in FP16, norms/scales in F32) (~9.6 GiB)
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mchk_format as mf
from mchk_format import MchkDType, MchkWriter, full_config
import quantize_pack as qp
from reference_runner import CheckpointStore


def should_use_fp16(name: str, tier: str) -> bool:
    if tier == "d3":
        return True
    if tier == "d3_i8lm":
        return name != "output.weight"
    if name == "tok_embeddings.weight":
        return tier in ("d1", "d2", "d3")
    if name == "output.weight":
        return tier in ("d2", "d3")
    if ".dsa." in name or ".ffn." in name or name.startswith("mtp."):
        return tier in ("d1", "d2", "d3")
    if ".shared." in name:
        return tier in ("d2", "d3")
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=qp.DEFAULT_CKPT)
    ap.add_argument("--tier", choices=["d1", "d2", "d3", "d3_i8lm"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    store = CheckpointStore(args.checkpoint)
    cfg = full_config()
    all_jobs, _ = qp.build_full_jobs(store, cfg)

    # Filter to text-only dense tensors (skip routed MoE blobs and ViT)
    jobs = []
    for job in all_jobs:
        if job.kind != "arr":
            continue
        if job.name.startswith("vit."):
            continue
        if job.dtype in (MchkDType.INT8_BLK32, MchkDType.INT8_ROW) and should_use_fp16(job.name, args.tier):
            job.dtype = int(MchkDType.F16)
            job.flags = 0
        jobs.append(job)

    est_bytes = sum(qp.tensor_aligned_contribution(j.dtype, j.shape, j.flags) for j in jobs)
    print(f"[pack_dense] tier={args.tier} tensors={len(jobs)} est={est_bytes/1e9:.3f} GB ({est_bytes/(1024**3):.3f} GiB)")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    writer = MchkWriter(args.out, cfg)
    for i, job in enumerate(jobs):
        if job.dtype == MchkDType.F32:
            arr = qp.load_fused_float32(store, job.src_keys).numpy().astype("<f4", copy=False)
            writer.add_tensor(job.name, job.dtype, job.shape, arr, flags=job.flags)
        elif job.dtype == MchkDType.F16:
            if job.chunked and len(job.src_keys) == 1:
                N, K = job.shape
                arr = np.empty((N, K), dtype="<f2")
                chunk = max(1, (1 << 26) // max(K, 1))
                for start in range(0, N, chunk):
                    end = min(N, start + chunk)
                    arr[start:end] = store.get_range(job.src_keys[0], start, end).float().numpy().astype("<f2")
                writer.add_tensor(job.name, job.dtype, job.shape, arr, flags=job.flags)
            else:
                arr = qp.load_fused_float32(store, job.src_keys).numpy().astype("<f2", copy=False)
                writer.add_tensor(job.name, job.dtype, job.shape, arr, flags=job.flags)
        elif job.dtype == MchkDType.INT8_ROW:
            qp._chunked_int8_row_write(writer, job, store)
        elif job.dtype == MchkDType.INT8_BLK32:
            if job.chunked and len(job.src_keys) == 1:
                qp._chunked_int8_blk32_write(writer, job, store)
            else:
                w = qp.load_fused_float32(store, job.src_keys).numpy()
                d, s = qp.quantize_matrix_bytes(w, job.dtype, job.flags)
                writer.add_tensor(job.name, job.dtype, job.shape, d, s, flags=job.flags)
        else:
            raise ValueError(f"unexpected dtype {job.dtype} for {job.name}")
        if (i + 1) % 100 == 0 or (i + 1) == len(jobs):
            print(f"  [{i+1}/{len(jobs)}] {time.time()-t0:.1f}s")
    writer.finalize()

    sz = os.path.getsize(args.out)
    print(f"[pack_dense] DONE {args.out}: {sz/1e9:.3f} GB ({sz/(1024**3):.3f} GiB) in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
