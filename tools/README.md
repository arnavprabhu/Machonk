# Machonk Offline Tools

- `pack_mexp.py` — packs all 29 MoE layers × 512 routed experts bit-exact in native MXFP4 into `models/nemochonk-95b-mxfp4.mexp` (49.63 GB, 16 KiB NVMe page-aligned).
- `pack_dense.py` — fast dense-only `.mchk` packer (`--tier d3` 100% FP16 text trunk `9.5 GiB`, `--tier d3_i8lm` FP16 trunk + INT8 `lm_head` `8.8 GiB`, etc.) for pairing with `--offload-experts`.
- `build_warm_table.py` — builds the 29 KB `MWRM` frequency-ordered expert warm-start table (`models/nemochonk-95b-mxfp4.mexp.warm`) from `eval/calib_stats.npz`.
- `quantize_pack.py` — streaming standalone `<=45.0 GB` hybrid MXFP4/MXFP3 `.mchk` packer (`--out`, `--calib`, `--target-gb`, `--synthetic-tiny`).
- `reference_runner.py` — low-RAM (`<4 GiB`) streaming FP32 reference forward pass, calibration stats extractor (`eval/calib_stats.npz`), RLOG v1 logit writer (`eval/ref_logits.bin`), and `.npy` layer dumper (`eval/layer_dumps/`).
- `mchk_format.py` — `.mchk` v1 C-ABI structs, tile-swizzled MXFP4/INT8/MXFP3 codecs, Lloyd-Max LUT fitter, and multi-slab writer/reader.
- `tekken_tokenizer.py` — pure-Python Tekken v15 tokenizer reference.
- `test_packer.py` — 14 unit and roundtrip tests for the packer and binary formats.
