# Machonk Offline Quantization & Verification Tools

Files:
- `tekken_tokenizer.py` — pure-Python Tekken v15 tokenizer (`encode`/`decode`/chat
  formatting), verified roundtrip on English, code, JSON, special tokens, chat.
- `mchk_format.py` — shared `.mchk` v1 C-ABI structs, quantization kernels
  (MXFP4/INT8_BLK32), bit-sliced MXFP3 tile codec + Lloyd-Max LUT fitter,
  multi-slab layout writer and mmap reader.
- `reference_runner.py` — exact FP32 streaming reference forward pass,
  calibration-stats extractor, RLOG writer/reader (`read_ref_logits`), and
  FP32 layer-dump writer.  Peak RSS verified 3.74 GiB (< 6 GB) via
  per-block safetensors handle recycling.
- `quantize_pack.py` — streaming full-model packer (`--out`, `--calib`,
  `--target-gb`, hard cap 45,000,000,000 bytes) and `--synthetic-tiny` mode.
- `test_packer.py` — 14 unit/integration tests (`14/14 tests passed`).

## Generated evaluation artifacts
- `eval/prompts.json` — 8 diverse pre-tokenized Tekken v15 prompts.
- `eval/ref_logits.bin` — RLOG v1: header `<4sIIII` = `RLOG`, version=1,
  num_prompts, vocab_size, topk_save=1024; per prompt: `uint32 num_tokens`,
  `int32 token_ids[T]`, `float32 logits[min(8,T), vocab_size]` (full-vocab
  logits for the last 8 prompt tokens). Use
  `reference_runner.read_ref_logits(path)` to parse.
- `eval/calib_stats.npz` — per-MoE-layer `*.routing_freq[E]`,
  `*.expert_importance[E]`, `*.input_rms[latent]`, `*.act_rms[hidden]` for all
  28 trunk MoE blocks plus `mtp.moe`.
- `eval/layer_dumps/` — prompt-0 FP32 `.npy` dumps: `embed` (`[T,3,D]` streams),
  `embed_tokens`, `block_0`, `block_3`, `block_4`, `block_39`, `final_norm`,
  `logits` (`[V]` last token), `mtp_out` (`[T-1,D]` shifted MTP hidden), plus
  `manifest.json`.
- `eval/tiny.mchk`, `eval/tiny_ref_logits.bin`, `eval/tiny_layer_dumps/` —
  tiny `dim=128` 4-block model (GDP+Dense, DSA+MoE, GDP+MoE, GDP+Dense + MTP,
  `num_experts=16`, `top_k=4`, `latent=64`, `hidden=128`, `vocab=512`) and its
  exact reference outputs.

## `.mchk` implementation notes
- `MchkTensorDesc` is the natural C-ABI 184-byte struct (clang-verified; its
  fields have 4 bytes padding before `data_offset`), even though the header
  comment says 160.  `MchkFileHeader` is 840 bytes.
- Header at 0, tensor table at offset 896 (128B aligned), first slab at
  393,216 (16 KiB aligned).  Every slab is 16 KiB page aligned, <= 14 GiB.
- MoE `expert_table` is a `MCHK_F32` tensor with logical shape `[E, 10]`
  (5120 float32 = 512 × 40-byte `MchkExpertEntry` raw bytes).
- `experts_w{1,2}_blob` descriptors are 3D `[E, N, K]`, `dtype=MCHK_MXFP3`
  with the per-layer fitted `lut[8]`/`lut_scale` in the descriptor; each
  expert's actual format is stored in its `MchkExpertEntry`
  (`w1_dtype`/`w2_dtype` = `MCHK_MXFP4` or `MCHK_MXFP3`).  The blob
  `data_bytes` spans packed data + packed scales for all experts.
- All `MchkExpertEntry` offsets are **slab-relative** 128-byte aligned
  offsets (per `include/machonk/format.h`).  The layer's expert_table, w1
  blob and w2 blob are always placed in the same slab.
- Native checkpoint MXFP4 experts are tile-swizzled bit-exactly for MXFP4
  experts; MXFP3 experts reuse the source UE8M0 scales and remap nibbles
  through the fitted 16→3-bit code map.
