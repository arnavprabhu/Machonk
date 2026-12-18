# Machonk Benchmark Log

| Date | Prefill 512 tok/s | Prefill 4K tok/s | Prefill 32K tok/s | Prefill 128K tok/s | Decode raw tok/s | Decode MTP tok/s | Mean accepted tokens/step | KL(FP64) | Top-1% agreement | Top-1 match | Weights GB | Peak GPU GiB | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-18 08:20 UTC | 205.52 | n/a | n/a | n/a | 29.25 | 7.59 | 1.800 | 2.145895e+00 | 50.587% | 37.50% | 44.499 | 45.23 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,499,402,752 bytes, 44.4994 GB)
- Date: 2026-12-18 08:20 UTC
- Prefill lengths requested: 512,1024; decode steps: 8; decode context: 512; MTP K: 2
  - Prefill 512: 205.520 tok/s (2491.24 ms), peak GPU 45.23 GiB
  - Prefill 1024: 187.265 tok/s (5468.19 ms), peak GPU 45.23 GiB
- Decode raw M=1: 29.248 tok/s, 34.191 ms/token, 8 steps, context 512
- Decode MTP K=2: 7.595 tok/s, 236.983 ms/round, 9 tokens in 5 rounds, mean accepted tokens/step=1.8000, mean accepted drafts=0.8000, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=2.145895e+00, max=9.647580e+00, top-1% (k=2621) agreement=0.505872, top-1 exact match=0.375000
- Peak wired GPU memory: 48,566,846,544 bytes (45.23 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,499,402,752 bytes (44.4994 GB) [cap <= 45.0 GB]
- Status: ok

</details>

| 2026-12-18 08:28 UTC | 204.77 | n/a | n/a | n/a | 16.85 | 23.71 | 1.333 | 4.514390e-01 | 66.410% | 65.62% | 44.499 | 45.23 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,499,402,752 bytes, 44.4994 GB)
- Date: 2026-12-18 08:28 UTC
- Prefill lengths requested: 512; decode steps: 16; decode context: 512; MTP K: 2
  - Prefill 512: 204.766 tok/s (2500.42 ms), peak GPU 45.23 GiB
- Decode raw M=1: 16.847 tok/s, 59.357 ms/token, 16 steps, context 512
- Decode MTP K=2: 23.714 tok/s, 56.227 ms/round, 16 tokens in 12 rounds, mean accepted tokens/step=1.3333, mean accepted drafts=0.3333, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=4.514390e-01, max=2.162196e+00, top-1% (k=2621) agreement=0.664101, top-1 exact match=0.656250
- Peak wired GPU memory: 48,567,583,896 bytes (45.23 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,499,402,752 bytes (44.4994 GB) [cap <= 45.0 GB]
- Status: ok

</details>

