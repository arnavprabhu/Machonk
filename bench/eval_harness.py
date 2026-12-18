#!/usr/bin/env python3
"""Machonk deterministic evaluation & benchmark harness.

Run with the project venv, e.g.:
    .venv/bin/python bench/eval_harness.py
    .venv/bin/python bench/eval_harness.py --quick

Measures:
  1. Prefill tok/s at 512, 4K, 32K, 128K (configurable)
  2. Decode C=1 tok/s: raw M=1 and MTP-assisted (with mean accepted tokens/step)
  3. Exact KL divergence KL(P_ref || P_engine) in FP64 from full-vocab logits
  4. Top-1% token agreement and Top-1 exact match rate vs eval/ref_logits.bin
  5. Peak wired GPU memory and serialized weight footprint
     (hard asserts weights <= 45.0 GB and peak GPU memory < 60 GB)
  6. Appends a structured Markdown row + details to BENCHMARK_LOG.md

The harness is deterministic: greedy decoding (temperature 0), fixed token
sequences for prefill/decode benchmarks, and no random sampling.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "machonk"
TOKENIZER = ROOT / "checkpoints" / "NemoChonk-Nano-95B-A7B-Preview" / "tekken.json"
VOCAB_SIZE = 262144
WEIGHT_CAP_BYTES = 45_000_000_000  # 45.0 GB hard cap
GPU_MEM_LIMIT_BYTES = 60_000_000_000  # < 60 GB
LOGITS_MAGIC = b"MCHKLG01"


def find_default_model() -> Path | None:
    candidates = []
    for pattern_dir in [ROOT / "models", ROOT, ROOT / "build", ROOT / "checkpoints"]:
        if pattern_dir.is_dir():
            candidates.extend(sorted(pattern_dir.glob("*.mchk")))
    return candidates[0] if candidates else None


def run_cmd(cmd: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    print("[harness] $", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], cwd=ROOT, text=True, capture_output=True, timeout=timeout)


def load_logits_file(path: Path, vocab_hint: int = VOCAB_SIZE) -> tuple[np.ndarray, list[dict]]:
    """Loads logits from RLOG v1 (preferred), Machonk MCHKLG01, .npy, or raw fp32.

    Returns (rows_fp64 [R, vocab], prompt_records) where prompt_records is a list
    of dicts describing per-prompt metadata when available.
    """
    raw = path.read_bytes()
    # RLOG v1 (tools/reference_runner.py and `machonk --dump-logits`):
    #   header: magic "RLOG", version u32=1, num_prompts u32, vocab_size u32,
    #           topk_save u32
    #   per prompt: num_tokens u32, token_ids i32[T],
    #               logits f32[min(8, T), vocab_size]
    if raw[:4] == b"RLOG":
        magic, version, n_prompts, vocab, topk_save = struct.unpack("<4sIIII", raw[:20])
        if magic != b"RLOG" or version != 1:
            raise ValueError(f"{path}: unsupported RLOG header (version {version})")
        off = 20
        rows = []
        records = []
        for _ in range(n_prompts):
            (T,) = struct.unpack_from("<I", raw, off)
            off += 4
            ids = np.frombuffer(raw, dtype="<i4", count=T, offset=off).copy()
            off += 4 * T
            n_saved = min(8, T)
            logits = np.frombuffer(raw, dtype="<f4", count=n_saved * vocab, offset=off)
            off += 4 * n_saved * vocab
            rows.append(logits.reshape(n_saved, vocab).astype(np.float64, copy=False))
            records.append({"num_tokens": int(T), "token_ids": ids, "n_saved": n_saved})
        if off != len(raw):
            raise ValueError(f"{path}: RLOG trailing bytes ({len(raw) - off})")
        return np.vstack(rows) if rows else np.zeros((0, vocab), dtype=np.float64), records
    if raw[:8] == LOGITS_MAGIC:
        magic, n_prompts, vocab, flags, reserved = struct.unpack("<8sIIII", raw[:24])
        data = np.frombuffer(raw, dtype="<f4", offset=24)
        if data.size != n_prompts * vocab:
            raise ValueError(f"{path}: header says {n_prompts}x{vocab}, got {data.size} floats")
        return data.reshape(n_prompts, vocab).astype(np.float64, copy=False), []
    if raw[:6] == b"\x93NUMPY":
        arr = np.load(path)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr.astype(np.float64, copy=False), []
    # Try a couple of plausible self-describing headers produced by other tools:
    #   [u32 magic][u32 n][u32 vocab] payload, or [u32 n][u32 vocab] payload.
    for hdr_bytes, endian in [(12, "<"), (8, "<")]:
        if len(raw) > hdr_bytes:
            vals = struct.unpack(endian + "I" * (hdr_bytes // 4), raw[:hdr_bytes])
            n, vocab = vals[-2], vals[-1]
            payload = (len(raw) - hdr_bytes) // 4
            if vocab > 1000 and n > 0 and n * vocab == payload:
                arr = np.frombuffer(raw, dtype=endian + "f4", offset=hdr_bytes)
                return arr.reshape(n, vocab).astype(np.float64, copy=False), []
    # Fallback: raw float32 row-major [N, vocab]
    if len(raw) % (4 * vocab_hint) == 0:
        n = len(raw) // (4 * vocab_hint)
        arr = np.frombuffer(raw, dtype="<f4")
        return arr.reshape(n, vocab_hint).astype(np.float64, copy=False), []
    raise ValueError(
        f"{path}: unrecognized logits format ({len(raw)} bytes); expected RLOG v1, MCHKLG01, .npy, or raw fp32 [N, {vocab_hint}]"
    )


def log_softmax_fp64(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64, copy=True)
    x -= np.max(x, axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(x), axis=-1, keepdims=True))
    return x - lse


def compute_logits_metrics(engine: np.ndarray, ref: np.ndarray) -> dict:
    if engine.shape != ref.shape:
        raise ValueError(f"logits shape mismatch: engine {engine.shape} vs ref {ref.shape}")
    n_prompts, vocab = engine.shape
    k = max(1, vocab // 100)  # top-1%
    kl_per_prompt = []
    top1_matches = 0
    top1pct_overlaps = []
    for i in range(n_prompts):
        e = engine[i]
        r = ref[i]
        logp_e = log_softmax_fp64(e)
        logp_r = log_softmax_fp64(r)
        p_r = np.exp(logp_r)
        kl = float(np.sum(p_r * (logp_r - logp_e), dtype=np.float64))
        kl_per_prompt.append(kl)
        if int(np.argmax(e)) == int(np.argmax(r)):
            top1_matches += 1
        # Top-1% set agreement: |topk(engine) ∩ topk(ref)| / k
        top_e = np.argpartition(e, -k)[-k:]
        top_r = np.argpartition(r, -k)[-k:]
        inter = np.intersect1d(top_e, top_r, assume_unique=False).size
        top1pct_overlaps.append(inter / float(k))
    return {
        "n_prompts": int(n_prompts),
        "vocab": int(vocab),
        "kl_mean": float(np.mean(kl_per_prompt)),
        "kl_max": float(np.max(kl_per_prompt)),
        "kl_per_prompt": kl_per_prompt,
        "top1_exact_match_rate": top1_matches / float(n_prompts),
        "top1pct_token_agreement": float(np.mean(top1pct_overlaps)),
        "top1pct_overlap_per_prompt": top1pct_overlaps,
        "topk": int(k),
    }


def parse_bench_json(stdout: str) -> list[dict]:
    rows = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("BENCH_JSON "):
            rows.append(json.loads(line[len("BENCH_JSON ") :]))
    return rows


def fmt(x: float, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "n/a"
    return f"{x:.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="Path to .mchk model (auto-detected if omitted)")
    ap.add_argument("--tokenizer", default=str(TOKENIZER))
    ap.add_argument("--prompts", default=str(ROOT / "eval" / "prompts.json"))
    ap.add_argument("--ref-logits", default=str(ROOT / "eval" / "ref_logits.bin"))
    ap.add_argument("--engine-logits", default=str(ROOT / "build" / "engine_logits.bin"))
    ap.add_argument("--prefill-lens", default="512,4096,32768,131072")
    ap.add_argument("--decode-steps", type=int, default=64)
    ap.add_argument("--decode-context", type=int, default=4096)
    ap.add_argument("--mtp", type=int, default=4)
    ap.add_argument("--log", default=str(ROOT / "BENCHMARK_LOG.md"))
    ap.add_argument("--skip-logits", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help="Smoke-test configuration: 512,1024 prefill; 8 decode steps; small context")
    ap.add_argument("--timeout", type=float, default=None)
    args = ap.parse_args()

    model = Path(args.model) if args.model else find_default_model()
    prefill_lens = args.prefill_lens
    decode_steps = args.decode_steps
    decode_context = args.decode_context
    if args.quick:
        prefill_lens = "512,1024"
        decode_steps = min(decode_steps, 8)
        decode_context = min(decode_context, 512)

    if model is None or not model.exists():
        print(f"[harness] ERROR: no .mchk model found (pass --model). Looked for *.mchk under models/, ., build/", file=sys.stderr)
        return 2
    if not BIN.exists():
        print(f"[harness] ERROR: {BIN} not found; build with: cmake -B build -G Ninja && cmake --build build", file=sys.stderr)
        return 2

    weight_bytes = model.stat().st_size
    print(f"[harness] model={model} size={weight_bytes/1e9:.3f} GB")
    if weight_bytes > WEIGHT_CAP_BYTES:
        print(f"[harness] FATAL: model file {weight_bytes} bytes exceeds 45.0 GB hard cap ({WEIGHT_CAP_BYTES})", file=sys.stderr)
        return 1

    results: dict = {"model": str(model), "weight_bytes": weight_bytes, "status": "ok"}

    # ------------------------------------------------------------------
    # 1) Logits dump + KL / top-1% agreement
    # ------------------------------------------------------------------
    if not args.skip_logits:
        prompts = Path(args.prompts)
        ref_path = Path(args.ref_logits)
        if not prompts.exists():
            print(f"[harness] ERROR: prompts file missing: {prompts}", file=sys.stderr)
            return 2
        if not ref_path.exists():
            print(f"[harness] ERROR: reference logits missing: {ref_path}", file=sys.stderr)
            return 2
        eng_out = Path(args.engine_logits)
        eng_out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [BIN, "--model", model, "--dump-logits", "--prompts", prompts, "--out", eng_out]
        if Path(args.tokenizer).exists():
            cmd += ["--tokenizer", args.tokenizer]
        t0 = time.perf_counter()
        cp = run_cmd(cmd, timeout=args.timeout)
        if cp.returncode != 0:
            print(cp.stdout)
            print(cp.stderr, file=sys.stderr)
            print("[harness] ERROR: dump-logits failed", file=sys.stderr)
            return 1
        if cp.stderr.strip():
            print(cp.stderr.strip())
        print(f"[harness] dump-logits finished in {time.perf_counter() - t0:.1f}s")
        ref, ref_recs = load_logits_file(ref_path)
        eng, eng_recs = load_logits_file(eng_out)
        if ref_recs and eng_recs:
            if len(ref_recs) != len(eng_recs):
                print(f"[harness] ERROR: prompt count mismatch ref={len(ref_recs)} engine={len(eng_recs)}", file=sys.stderr)
                return 1
            for i, (a, b) in enumerate(zip(ref_recs, eng_recs)):
                if a["num_tokens"] != b["num_tokens"] or not np.array_equal(a["token_ids"], b["token_ids"]):
                    print(f"[harness] ERROR: prompt {i} token_ids mismatch between ref and engine dumps", file=sys.stderr)
                    return 1
        metrics = compute_logits_metrics(eng, ref)
        results["logits"] = metrics
        print(
            f"[harness] KL(FP64) mean={metrics['kl_mean']:.6e} max={metrics['kl_max']:.6e} | "
            f"Top-1% agreement={metrics['top1pct_token_agreement']*100:.3f}% | "
            f"Top-1 exact={metrics['top1_exact_match_rate']*100:.2f}%"
        )

    # ------------------------------------------------------------------
    # 2) Benchmarks (prefill lengths + decode raw & MTP)
    # ------------------------------------------------------------------
    if not args.skip_bench:
        cmd = [
            BIN,
            "--model", model,
            "--bench",
            "--prefill-lens", prefill_lens,
            "--decode-steps", str(decode_steps),
            "--decode-context", str(decode_context),
            "--mtp", str(args.mtp),
        ]
        t0 = time.perf_counter()
        cp = run_cmd(cmd, timeout=args.timeout)
        if cp.returncode != 0:
            print(cp.stdout)
            print(cp.stderr, file=sys.stderr)
            print("[harness] ERROR: bench failed", file=sys.stderr)
            return 1
        if cp.stderr.strip():
            print(cp.stderr.strip())
        rows = parse_bench_json(cp.stdout)
        prefill_rows = [r for r in rows if r.get("kind") == "prefill"]
        decode_raw = [r for r in rows if r.get("kind") == "decode" and r.get("mode") == "raw"]
        decode_mtp = [r for r in rows if r.get("kind") == "decode" and r.get("mode") == "mtp"]
        results["prefill"] = prefill_rows
        results["decode_raw"] = decode_raw[0] if decode_raw else None
        results["decode_mtp"] = decode_mtp[0] if decode_mtp else None
        results["bench_wall_s"] = time.perf_counter() - t0
        for r in prefill_rows:
            print(f"[harness] prefill {r['prefill_len']:>6} tokens: {r['prefill_tok_s']:8.2f} tok/s ({r['prefill_ms']:.1f} ms)")
        if decode_raw:
            r = decode_raw[0]
            print(f"[harness] decode raw M=1: {r['decode_tok_s']:.2f} tok/s ({r['ms_per_step']:.2f} ms/token)")
        if decode_mtp:
            r = decode_mtp[0]
            print(
                f"[harness] decode MTP K={r['mtp']}: {r['decode_tok_s']:.2f} tok/s, "
                f"mean accepted tokens/step={r['mean_accepted_tokens_per_step']:.3f}, "
                f"mean accepted drafts={r.get('mean_accepted_drafts', 0.0):.3f}"
            )

    # Memory checks (from bench rows if available, else weight size)
    peak_gpu_bytes = 0
    for key in ("prefill",):
        for r in results.get(key, []) or []:
            peak_gpu_bytes = max(peak_gpu_bytes, int(r.get("peak_gpu_bytes", 0)))
    for key in ("decode_raw", "decode_mtp"):
        r = results.get(key)
        if r:
            peak_gpu_bytes = max(peak_gpu_bytes, int(r.get("peak_gpu_bytes", 0)))
    results["peak_gpu_bytes"] = peak_gpu_bytes

    errors = []
    if weight_bytes > WEIGHT_CAP_BYTES:
        errors.append(f"weights {weight_bytes/1e9:.3f} GB > 45.0 GB")
    if peak_gpu_bytes and peak_gpu_bytes >= GPU_MEM_LIMIT_BYTES:
        errors.append(f"peak GPU memory {peak_gpu_bytes/1024**3:.2f} GiB >= 60 GB")
    if errors:
        results["status"] = "FAIL: " + "; ".join(errors)
    print(
        f"[harness] weights={weight_bytes/1e9:.3f} GB (<= 45.0 GB) | "
        f"peak wired GPU={peak_gpu_bytes/1024**3:.2f} GiB (< 60 GB) | status={results['status']}"
    )

    # ------------------------------------------------------------------
    # 3) Append structured Markdown row + details to BENCHMARK_LOG.md
    # ------------------------------------------------------------------
    log_path = Path(args.log)
    prefill_by_len = {int(r["prefill_len"]): r for r in results.get("prefill", []) or []}
    logits = results.get("logits")
    raw = results.get("decode_raw")
    mtp_row = results.get("decode_mtp")

    def p_speed(n: int) -> str:
        r = prefill_by_len.get(n)
        return fmt(r["prefill_tok_s"]) if r else "n/a"

    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    log_exists = log_path.exists()
    with open(log_path, "a", encoding="utf-8") as f:
        if not log_exists:
            f.write("# Machonk Benchmark Log\n\n")
            f.write(
                "| Date | Prefill 512 tok/s | Prefill 4K tok/s | Prefill 32K tok/s | Prefill 128K tok/s | "
                "Decode raw tok/s | Decode MTP tok/s | Mean accepted tokens/step | KL(FP64) | "
                "Top-1% agreement | Top-1 match | Weights GB | Peak GPU GiB | Status |\n"
            )
            f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        row = [
            now,
            p_speed(512),
            p_speed(4096),
            p_speed(32768),
            p_speed(131072),
            fmt(raw["decode_tok_s"]) if raw else "n/a",
            fmt(mtp_row["decode_tok_s"]) if mtp_row else "n/a",
            fmt(mtp_row["mean_accepted_tokens_per_step"], 3) if mtp_row else "n/a",
            f"{logits['kl_mean']:.6e}" if logits else "n/a",
            f"{logits['top1pct_token_agreement']*100:.3f}%" if logits else "n/a",
            f"{logits['top1_exact_match_rate']*100:.2f}%" if logits else "n/a",
            f"{weight_bytes/1e9:.3f}",
            f"{peak_gpu_bytes/1024**3:.2f}" if peak_gpu_bytes else "n/a",
            results["status"],
        ]
        f.write("| " + " | ".join(str(x) for x in row) + " |\n")
        f.write("\n<details><summary>Details</summary>\n\n")
        try:
            display_model = str(model.resolve().relative_to(ROOT))
        except ValueError:
            display_model = str(model)
        f.write(f"- Model: `{display_model}` ({weight_bytes:,} bytes, {weight_bytes/1e9:.4f} GB)\n")
        f.write(f"- Date: {now}\n")
        f.write(f"- Prefill lengths requested: {prefill_lens}; decode steps: {decode_steps}; decode context: {decode_context}; MTP K: {args.mtp}\n")
        for r in results.get("prefill", []) or []:
            f.write(
                f"  - Prefill {r['prefill_len']}: {r['prefill_tok_s']:.3f} tok/s "
                f"({r['prefill_ms']:.2f} ms), peak GPU {r['peak_gpu_bytes']/1024**3:.2f} GiB\n"
            )
        if raw:
            f.write(
                f"- Decode raw M=1: {raw['decode_tok_s']:.3f} tok/s, {raw['ms_per_step']:.3f} ms/token, "
                f"{raw['decode_steps']} steps, context {raw['context_len']}\n"
            )
        if mtp_row:
            f.write(
                f"- Decode MTP K={mtp_row['mtp']}: {mtp_row['decode_tok_s']:.3f} tok/s, "
                f"{mtp_row['ms_per_step']:.3f} ms/round, {mtp_row.get('committed_tokens', 0)} tokens in "
                f"{mtp_row['rounds']} rounds, mean accepted tokens/step={mtp_row['mean_accepted_tokens_per_step']:.4f}, "
                f"mean accepted drafts={mtp_row.get('mean_accepted_drafts', 0.0):.4f}, context {mtp_row['context_len']}\n"
            )
        if logits:
            f.write(
                f"- Logits: {logits['n_prompts']} prompts, vocab {logits['vocab']}, "
                f"KL(FP64) mean={logits['kl_mean']:.6e}, max={logits['kl_max']:.6e}, "
                f"top-1% (k={logits['topk']}) agreement={logits['top1pct_token_agreement']:.6f}, "
                f"top-1 exact match={logits['top1_exact_match_rate']:.6f}\n"
            )
        f.write(f"- Peak wired GPU memory: {peak_gpu_bytes:,} bytes ({peak_gpu_bytes/1024**3:.2f} GiB) [limit < 60 GB]\n")
        f.write(f"- Serialized weight footprint: {weight_bytes:,} bytes ({weight_bytes/1e9:.4f} GB) [cap <= 45.0 GB]\n")
        f.write(f"- Status: {results['status']}\n\n</details>\n\n")

    # Also emit machine-readable JSON next to the log for automation.
    results_path = ROOT / "build" / "eval_results.json"
    try:
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(results, indent=2))
    except OSError:
        pass
    return 0 if results["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
