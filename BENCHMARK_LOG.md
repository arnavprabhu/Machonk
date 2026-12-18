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

| 2026-12-18 08:40 UTC | 221.35 | n/a | n/a | n/a | 25.70 | 14.25 | 1.316 | 4.581237e-01 | 66.321% | 65.62% | 44.499 | 45.26 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,499,402,752 bytes, 44.4994 GB)
- Date: 2026-12-18 08:40 UTC
- Prefill lengths requested: 512; decode steps: 24; decode context: 512; MTP K: 3
  - Prefill 512: 221.346 tok/s (2313.12 ms), peak GPU 45.26 GiB
- Decode raw M=1: 25.698 tok/s, 38.914 ms/token, 24 steps, context 512
- Decode MTP K=3: 14.251 tok/s, 92.332 ms/round, 25 tokens in 19 rounds, mean accepted tokens/step=1.3158, mean accepted drafts=0.3158, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=4.581237e-01, max=2.215217e+00, top-1% (k=2621) agreement=0.663207, top-1 exact match=0.656250
- Peak wired GPU memory: 48,598,303,728 bytes (45.26 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,499,402,752 bytes (44.4994 GB) [cap <= 45.0 GB]
- Status: ok

</details>

| 2026-12-18 09:39 UTC | 961.01 | n/a | n/a | n/a | 39.11 | 42.24 | 2.400 | 3.129492e-02 | 89.163% | 92.19% | 44.950 | 45.72 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,949,651,456 bytes, 44.9497 GB)
- Date: 2026-12-18 09:39 UTC
- Prefill lengths requested: 512; decode steps: 24; decode context: 512; MTP K: 3
  - Prefill 512: 961.008 tok/s (532.77 ms), peak GPU 45.72 GiB
- Decode raw M=1: 39.111 tok/s, 25.568 ms/token, 24 steps, context 512
- Decode MTP K=3: 42.242 tok/s, 56.815 ms/round, 24 tokens in 10 rounds, mean accepted tokens/step=2.4000, mean accepted drafts=1.4000, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=3.129492e-02, max=2.379461e-01, top-1% (k=2621) agreement=0.891627, top-1 exact match=0.921875
- Peak wired GPU memory: 49,095,459,848 bytes (45.72 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,949,651,456 bytes (44.9497 GB) [cap <= 45.0 GB]
- Status: ok

</details>

| 2026-12-18 09:56 UTC | 972.76 | 865.34 | n/a | n/a | 42.18 | 71.90 | 2.667 | 3.129492e-02 | 89.163% | 92.19% | 44.950 | 45.73 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,949,651,456 bytes, 44.9497 GB)
- Date: 2026-12-18 09:56 UTC
- Prefill lengths requested: 512,4096; decode steps: 32; decode context: 512; MTP K: 3
  - Prefill 512: 972.759 tok/s (526.34 ms), peak GPU 45.72 GiB
  - Prefill 4096: 865.337 tok/s (4733.41 ms), peak GPU 45.72 GiB
- Decode raw M=1: 42.176 tok/s, 23.710 ms/token, 32 steps, context 512
- Decode MTP K=3: 71.904 tok/s, 37.087 ms/round, 32 tokens in 12 rounds, mean accepted tokens/step=2.6667, mean accepted drafts=1.6667, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=3.129492e-02, max=2.379461e-01, top-1% (k=2621) agreement=0.891627, top-1 exact match=0.921875
- Peak wired GPU memory: 49,101,030,456 bytes (45.73 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,949,651,456 bytes (44.9497 GB) [cap <= 45.0 GB]
- Status: ok

</details>

| 2026-12-18 10:03 UTC | 980.34 | 867.49 | n/a | n/a | 44.12 | 79.88 | 2.667 | 3.337689e-02 | 89.176% | 92.19% | 44.950 | 45.73 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,949,651,456 bytes, 44.9497 GB)
- Date: 2026-12-18 10:03 UTC
- Prefill lengths requested: 512,4096; decode steps: 32; decode context: 512; MTP K: 3
  - Prefill 512: 980.342 tok/s (522.27 ms), peak GPU 45.72 GiB
  - Prefill 4096: 867.489 tok/s (4721.68 ms), peak GPU 45.72 GiB
- Decode raw M=1: 44.117 tok/s, 22.667 ms/token, 32 steps, context 512
- Decode MTP K=3: 79.878 tok/s, 33.384 ms/round, 32 tokens in 12 rounds, mean accepted tokens/step=2.6667, mean accepted drafts=1.6667, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=3.337689e-02, max=3.293282e-01, top-1% (k=2621) agreement=0.891764, top-1 exact match=0.921875
- Peak wired GPU memory: 49,100,424,320 bytes (45.73 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,949,651,456 bytes (44.9497 GB) [cap <= 45.0 GB]
- Status: ok

</details>

| 2026-12-18 10:06 UTC | 978.25 | 867.07 | n/a | n/a | 44.06 | 79.70 | 2.667 | 3.326661e-02 | 89.240% | 92.19% | 44.950 | 45.73 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,949,651,456 bytes, 44.9497 GB)
- Date: 2026-12-18 10:06 UTC
- Prefill lengths requested: 512,4096; decode steps: 32; decode context: 512; MTP K: 3
  - Prefill 512: 978.253 tok/s (523.38 ms), peak GPU 45.72 GiB
  - Prefill 4096: 867.066 tok/s (4723.98 ms), peak GPU 45.72 GiB
- Decode raw M=1: 44.060 tok/s, 22.696 ms/token, 32 steps, context 512
- Decode MTP K=3: 79.704 tok/s, 33.457 ms/round, 32 tokens in 12 rounds, mean accepted tokens/step=2.6667, mean accepted drafts=1.6667, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=3.326661e-02, max=2.500586e-01, top-1% (k=2621) agreement=0.892396, top-1 exact match=0.921875
- Peak wired GPU memory: 49,100,325,920 bytes (45.73 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,949,651,456 bytes (44.9497 GB) [cap <= 45.0 GB]
- Status: ok

</details>

| 2026-12-18 10:09 UTC | 1229.01 | 1056.37 | n/a | n/a | 44.34 | 79.59 | 2.667 | 3.166860e-02 | 89.300% | 92.19% | 44.950 | 45.73 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,949,651,456 bytes, 44.9497 GB)
- Date: 2026-12-18 10:09 UTC
- Prefill lengths requested: 512,4096; decode steps: 32; decode context: 512; MTP K: 3
  - Prefill 512: 1229.009 tok/s (416.60 ms), peak GPU 45.72 GiB
  - Prefill 4096: 1056.369 tok/s (3877.43 ms), peak GPU 45.72 GiB
- Decode raw M=1: 44.344 tok/s, 22.551 ms/token, 32 steps, context 512
- Decode MTP K=3: 79.588 tok/s, 33.506 ms/round, 32 tokens in 12 rounds, mean accepted tokens/step=2.6667, mean accepted drafts=1.6667, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=3.166860e-02, max=1.860259e-01, top-1% (k=2621) agreement=0.892998, top-1 exact match=0.921875
- Peak wired GPU memory: 49,100,227,640 bytes (45.73 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,949,651,456 bytes (44.9497 GB) [cap <= 45.0 GB]
- Status: ok

</details>

| 2026-12-18 10:15 UTC | 1280.84 | 1098.57 | n/a | n/a | 43.64 | 80.13 | 2.667 | 3.655599e-02 | 88.688% | 92.19% | 44.950 | 45.73 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,949,651,456 bytes, 44.9497 GB)
- Date: 2026-12-18 10:15 UTC
- Prefill lengths requested: 512,4096; decode steps: 32; decode context: 512; MTP K: 3
  - Prefill 512: 1280.843 tok/s (399.74 ms), peak GPU 45.73 GiB
  - Prefill 4096: 1098.572 tok/s (3728.47 ms), peak GPU 45.73 GiB
- Decode raw M=1: 43.640 tok/s, 22.915 ms/token, 32 steps, context 512
- Decode MTP K=3: 80.131 tok/s, 33.279 ms/round, 32 tokens in 12 rounds, mean accepted tokens/step=2.6667, mean accepted drafts=1.6667, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=3.655599e-02, max=4.811390e-01, top-1% (k=2621) agreement=0.886875, top-1 exact match=0.921875
- Peak wired GPU memory: 49,101,210,752 bytes (45.73 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,949,651,456 bytes (44.9497 GB) [cap <= 45.0 GB]
- Status: ok

</details>

| 2026-12-18 10:16 UTC | 1288.19 | 1098.68 | n/a | n/a | 44.34 | 80.00 | 2.667 | 3.191804e-02 | 88.942% | 92.19% | 44.950 | 45.73 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,949,651,456 bytes, 44.9497 GB)
- Date: 2026-12-18 10:16 UTC
- Prefill lengths requested: 512,4096; decode steps: 32; decode context: 512; MTP K: 3
  - Prefill 512: 1288.190 tok/s (397.46 ms), peak GPU 45.73 GiB
  - Prefill 4096: 1098.685 tok/s (3728.09 ms), peak GPU 45.73 GiB
- Decode raw M=1: 44.343 tok/s, 22.551 ms/token, 32 steps, context 512
- Decode MTP K=3: 80.004 tok/s, 33.332 ms/round, 32 tokens in 12 rounds, mean accepted tokens/step=2.6667, mean accepted drafts=1.6667, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=3.191804e-02, max=2.445382e-01, top-1% (k=2621) agreement=0.889421, top-1 exact match=0.921875
- Peak wired GPU memory: 49,101,161,576 bytes (45.73 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,949,651,456 bytes (44.9497 GB) [cap <= 45.0 GB]
- Status: ok

</details>

| 2026-12-18 10:21 UTC | 1286.96 | 1210.27 | 1108.48 | n/a | 44.17 | 79.59 | 2.667 | 3.191804e-02 | 88.942% | 92.19% | 44.950 | 45.79 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,949,651,456 bytes, 44.9497 GB)
- Date: 2026-12-18 10:21 UTC
- Prefill lengths requested: 512,4096,32768; decode steps: 32; decode context: 512; MTP K: 3
  - Prefill 512: 1286.963 tok/s (397.84 ms), peak GPU 45.79 GiB
  - Prefill 4096: 1210.271 tok/s (3384.37 ms), peak GPU 45.79 GiB
  - Prefill 32768: 1108.485 tok/s (29561.07 ms), peak GPU 45.79 GiB
- Decode raw M=1: 44.168 tok/s, 22.641 ms/token, 32 steps, context 512
- Decode MTP K=3: 79.591 tok/s, 33.504 ms/round, 32 tokens in 12 rounds, mean accepted tokens/step=2.6667, mean accepted drafts=1.6667, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=3.191804e-02, max=2.445382e-01, top-1% (k=2621) agreement=0.889421, top-1 exact match=0.921875
- Peak wired GPU memory: 49,168,335,976 bytes (45.79 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,949,651,456 bytes (44.9497 GB) [cap <= 45.0 GB]
- Status: ok

</details>

| 2026-12-18 10:25 UTC | 1403.37 | 1605.90 | 1299.39 | n/a | 44.27 | 73.90 | 2.462 | 3.022535e-02 | 89.117% | 92.19% | 44.950 | 46.82 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,949,651,456 bytes, 44.9497 GB)
- Date: 2026-12-18 10:25 UTC
- Prefill lengths requested: 512,4096,32768; decode steps: 32; decode context: 512; MTP K: 3
  - Prefill 512: 1403.373 tok/s (364.83 ms), peak GPU 46.81 GiB
  - Prefill 4096: 1605.902 tok/s (2550.59 ms), peak GPU 46.82 GiB
  - Prefill 32768: 1299.392 tok/s (25217.95 ms), peak GPU 46.82 GiB
- Decode raw M=1: 44.273 tok/s, 22.587 ms/token, 32 steps, context 512
- Decode MTP K=3: 73.904 tok/s, 33.307 ms/round, 32 tokens in 13 rounds, mean accepted tokens/step=2.4615, mean accepted drafts=1.4615, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=3.022535e-02, max=2.053101e-01, top-1% (k=2621) agreement=0.891167, top-1 exact match=0.921875
- Peak wired GPU memory: 50,271,618,176 bytes (46.82 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,949,651,456 bytes (44.9497 GB) [cap <= 45.0 GB]
- Status: ok

</details>

| 2026-12-18 10:28 UTC | 1392.34 | 1256.93 | 1159.82 | n/a | 44.13 | 80.03 | 2.667 | 3.284658e-02 | 89.320% | 90.62% | 44.950 | 45.73 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,949,651,456 bytes, 44.9497 GB)
- Date: 2026-12-18 10:28 UTC
- Prefill lengths requested: 512,4096,32768; decode steps: 32; decode context: 512; MTP K: 3
  - Prefill 512: 1392.337 tok/s (367.73 ms), peak GPU 45.73 GiB
  - Prefill 4096: 1256.934 tok/s (3258.72 ms), peak GPU 45.73 GiB
  - Prefill 32768: 1159.815 tok/s (28252.78 ms), peak GPU 45.73 GiB
- Decode raw M=1: 44.134 tok/s, 22.658 ms/token, 32 steps, context 512
- Decode MTP K=3: 80.033 tok/s, 33.320 ms/round, 32 tokens in 12 rounds, mean accepted tokens/step=2.6667, mean accepted drafts=1.6667, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=3.284658e-02, max=3.298906e-01, top-1% (k=2621) agreement=0.893200, top-1 exact match=0.906250
- Peak wired GPU memory: 49,102,783,640 bytes (45.73 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,949,651,456 bytes (44.9497 GB) [cap <= 45.0 GB]
- Status: ok

</details>

| 2026-12-18 10:31 UTC | 1420.06 | 1781.43 | 1554.18 | n/a | 44.03 | 79.99 | 2.667 | 3.443095e-02 | 89.157% | 90.62% | 44.950 | 45.73 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,949,651,456 bytes, 44.9497 GB)
- Date: 2026-12-18 10:31 UTC
- Prefill lengths requested: 512,4096,32768; decode steps: 32; decode context: 512; MTP K: 3
  - Prefill 512: 1420.058 tok/s (360.55 ms), peak GPU 45.73 GiB
  - Prefill 4096: 1781.435 tok/s (2299.27 ms), peak GPU 45.73 GiB
  - Prefill 32768: 1554.178 tok/s (21083.82 ms), peak GPU 45.73 GiB
- Decode raw M=1: 44.031 tok/s, 22.711 ms/token, 32 steps, context 512
- Decode MTP K=3: 79.987 tok/s, 33.339 ms/round, 32 tokens in 12 rounds, mean accepted tokens/step=2.6667, mean accepted drafts=1.6667, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=3.443095e-02, max=3.339650e-01, top-1% (k=2621) agreement=0.891567, top-1 exact match=0.906250
- Peak wired GPU memory: 49,103,717,504 bytes (45.73 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,949,651,456 bytes (44.9497 GB) [cap <= 45.0 GB]
- Status: ok

</details>

| 2026-12-18 10:38 UTC | 1417.13 | 1778.68 | 1569.93 | n/a | 44.25 | 79.81 | 2.667 | 3.159365e-02 | 89.595% | 92.19% | 44.950 | 45.80 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,949,651,456 bytes, 44.9497 GB)
- Date: 2026-12-18 10:38 UTC
- Prefill lengths requested: 512,4096,32768; decode steps: 32; decode context: 512; MTP K: 3
  - Prefill 512: 1417.126 tok/s (361.30 ms), peak GPU 45.80 GiB
  - Prefill 4096: 1778.679 tok/s (2302.83 ms), peak GPU 45.80 GiB
  - Prefill 32768: 1569.929 tok/s (20872.29 ms), peak GPU 45.80 GiB
- Decode raw M=1: 44.250 tok/s, 22.599 ms/token, 32 steps, context 512
- Decode MTP K=3: 79.815 tok/s, 33.411 ms/round, 32 tokens in 12 rounds, mean accepted tokens/step=2.6667, mean accepted drafts=1.6667, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=3.159365e-02, max=2.046004e-01, top-1% (k=2621) agreement=0.895955, top-1 exact match=0.921875
- Peak wired GPU memory: 49,181,623,424 bytes (45.80 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,949,651,456 bytes (44.9497 GB) [cap <= 45.0 GB]
- Status: ok

</details>

| 2026-12-18 10:42 UTC | 1405.09 | 1764.17 | 1516.06 | 1272.44 | 44.20 | 94.40 | 3.200 | 3.159365e-02 | 89.595% | 92.19% | 44.950 | 45.80 | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,949,651,456 bytes, 44.9497 GB)
- Date: 2026-12-18 10:42 UTC
- Prefill lengths requested: 512,4096,32768,131072; decode steps: 64; decode context: 512; MTP K: 3
  - Prefill 512: 1405.088 tok/s (364.39 ms), peak GPU 45.80 GiB
  - Prefill 4096: 1764.167 tok/s (2321.78 ms), peak GPU 45.80 GiB
  - Prefill 32768: 1516.064 tok/s (21613.86 ms), peak GPU 45.80 GiB
  - Prefill 131072: 1272.441 tok/s (103008.30 ms), peak GPU 45.80 GiB
- Decode raw M=1: 44.198 tok/s, 22.626 ms/token, 64 steps, context 512
- Decode MTP K=3: 94.397 tok/s, 33.899 ms/round, 64 tokens in 20 rounds, mean accepted tokens/step=3.2000, mean accepted drafts=2.2000, context 512
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=3.159365e-02, max=2.046004e-01, top-1% (k=2621) agreement=0.895955, top-1 exact match=0.921875
- Peak wired GPU memory: 49,181,574,296 bytes (45.80 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,949,651,456 bytes (44.9497 GB) [cap <= 45.0 GB]
- Status: ok

</details>

| 2026-12-18 18:32 UTC | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 3.159365e-02 | 89.595% | 92.19% | 44.950 | n/a | ok |

<details><summary>Details</summary>

- Model: `models/nemochonk-95b.mchk` (44,949,651,456 bytes, 44.9497 GB)
- Date: 2026-12-18 18:32 UTC
- Prefill lengths requested: 512,4096,32768,131072; decode steps: 64; decode context: 4096; MTP K: 4
- Logits: 64 prompts, vocab 262144, KL(FP64) mean=3.159365e-02, max=2.046004e-01, top-1% (k=2621) agreement=0.895955, top-1 exact match=0.921875
- Peak wired GPU memory: 0 bytes (0.00 GiB) [limit < 60 GB]
- Serialized weight footprint: 44,949,651,456 bytes (44.9497 GB) [cap <= 45.0 GB]
- Status: ok

</details>


## Session 2 Final Verified Pareto Frontier (Commit `0337d1c` — Native MXFP4 + 4×256K=1M FP16 KV + Continuous Batching)

| Profile | Prefill 4K tok/s | Decode C=1 tok/s | Decode C=4 agg tok/s (med) | C=4 @ 4×256K=1M tok/s | C=1 @ 1×1M tok/s | Expert Hit (C=4) | KL(FP64) mean / max | Top-1% | Top-1 Exact | 8K 4-Agent NIAH | Peak GPU GiB |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **Baseline (In-RAM MXFP3/4, 128K)** | 1764.2 | 44.20 | n/a (now 124.69 / 125.00) | n/a | n/a | 100.0% | `3.159e-02` / `2.046e-01` | 89.60% | 92.19% (59/64) | n/a | 45.80 |
| **High-Speed Native MXFP4 (`d0` + 1M FP16 KV, 36–40 GB warm)** | **1808.1** | **39.45** (med **40.25**) | **109.51** (**112.63**) | **103.28** (25.82/ag) | **26.43** | **99.5%** | `3.980e-03` / `4.929e-02` (`3.691e-03` w/ NAX FP16 MoE) | 95.93% | 95.31% (61/64) | **4/4 PASS** | 51.8–55.6 |
| **High-Fidelity Sweet Spot (`d3_i8lm` + 1M FP16 KV, 36 GB warm)** | ~1250 | 28.14 (med 28.93) | **87.33** (**88.76**) | — | — | **99.1%** | **`8.798e-04`** / **`6.905e-03`** | **97.88%** | **98.44% (63/64)** | — | 54.72 |
| **Ultra-Fidelity Native MXFP4 (`d3` 100% FP16 Dense + 1M FP16 KV, 34 GB warm)** | 1225.8 | 25.86 (med 26.75) | **82.11** (**83.33**) | **79.94** (19.99/ag) | **18.40** | **98.9%** | **`8.006e-04`** / **`6.634e-03`** | **97.98%** | **98.44% (63/64)** | **4/4 PASS** | 53.56 |

- `C=4 vs C=1` exact greedy equivalence: **64/64 (100.00%) [PASS]** across all profiles.
- Shared-prefix 4-agent TTFT speedup (2048 shared + unique task): **17.1×–27.5×** (`32/36` physical KV pages shared zero-copy, `73.9%` prefix token hit = 100% of shared prefix).
- MTP K=3 real-prompt offload (`d0`, 36 GB warm, 1M FP16 KV): **46.77 tok/s** warm median (`max 52.99`, cold `39.00 tok/s`).
- System state: AC Power, **0 swapouts** across the full qualification suite.
