#!/usr/bin/env python3
"""Build a 29.7 KB MWRM frequency-ordered warm-start table for OffloadExpertManager
from eval/calib_stats.npz routing_freq statistics."""
import argparse
import struct
from pathlib import Path
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="eval/calib_stats.npz")
    ap.add_argument("--out", default="models/nemochonk-95b-mxfp4.mexp.warm")
    args = ap.parse_args()

    d = np.load(args.calib)
    layers = list(d["layer_names"])
    nl = len(layers)
    ne = int(d[f"{layers[0]}.routing_freq"].shape[0])

    order = np.zeros((nl, ne), dtype=np.uint16)
    for li, ln in enumerate(layers):
        freq = d[f"{ln}.routing_freq"].astype(np.float64)
        # Stable descending order by frequency
        idx = np.argsort(-freq, kind="mergesort")
        order[li] = idx.astype(np.uint16)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"MWRM", nl, ne))
        f.write(order.tobytes())

    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes, {nl} layers x {ne} experts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
