# Machonk Engine Specification (`mistralai/NemoChonk-Nano-95B-A7B-Preview`)

This document is the authoritative contract shared by the offline quantizer/packer, reference verifier, Metal 4 runtime, and evaluation/benchmark harness. Every formula below is verified directly against Mistral's official `NemoChonk-Nano-95B-A7B-Preview` checkpoint weights and reference forward pass.

---

## 1. Exact Model Architecture (`params.json`)

- **Hidden dimension (`D`)**: `3072`
- **Vocab size (`V`)**: `262144` (Tekken v15 tokenizer, untied `tok_embeddings.weight` and `output.weight`)
- **RMSNorm eps**: `1e-5` (indexer LayerNorm eps: `1e-6`)
- **Activation**: Non-gated clamped squared ReLU (`clamped_relu2`):
  ```
  clamped = 16.0f * tanh(float(x) / 16.0f)
  y = max(0.0f, clamped)^2
  ```
- **Wide Residual (`S = 3` streams, `max_forget = 0.1`)**:
  - Initial state: `streams[t, s, :] = embed[t, :]` for `s in {0, 1, 2}` (shape `[T, 3, 3072]`).
  - Read: `factors[s] = sigmoid(read_logit[s])`, `mix[t, :] = sum_s factors[s] * streams[t, s, :]`.
  - Write: `w[s] = 2.0f * sigmoid(write_logit[s])`, `r[s] = 1.0f - 0.1f * sigmoid(-retention_logit[s])`,
    `streams[t, s, :] = streams[t, s, :] * r[s] + update[t, :] * w[s]`.
  - Final readout after block 39: `final_h = RMSNorm(read(streams, wide_residual_readout.read_logit), norm.weight)`.
  - LM head: `logits = float(final_h) @ float(output.weight)^T` (`unemb_logits_in_fp32 = true`).

- **72 Sublayers -> 40 Decoder Blocks**:
  Pattern: `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`
  - Each `M` (GDP linear attention) or `*` (DSA sparse MQA) starts a new block (`b = 0..39`).
  - An immediately following `-` (Dense FFN) or `E` (Latent Shortcut MoE) belongs to that block.
  - Totals: 32 GDP blocks, 8 DSA blocks (indices `3, 7, 12, 17, 22, 27, 32, 36`, all with indexer), 4 Dense FFN blocks (`0, 1, 38, 39`), 28 MoE blocks, 8 No-FFN blocks (`2, 6, 11, 16, 21, 26, 31, 35`).

### Block Execution Order (CRITICAL — `shortcut_moe_pos1 = true`)
For block `b`:
1. `x_mixer = RMSNorm(read(streams, attn_read_logit), attn_norm_w)`
2. **If block `b` is MoE**: capture shortcut input BEFORE mixer write:
   `x_shortcut = RMSNorm(read(streams, shortcut_read_logit), shortcut_norm_w)`
3. `mixer_out = Mixer(x_mixer)` (GDP or DSA)
4. `streams = write(streams, mixer_out, attn_write_logit, attn_retention_logit)`
5. **If Dense FFN**:
   - `x_ffn = RMSNorm(read(streams, ffn_read_logit), ffn_norm_w)`
   - `ffn_out = ffn.w2(clamped_relu2(ffn.w1(x_ffn), 16.0))`
   - `streams = write(streams, ffn_out, ffn_write_logit, ffn_retention_logit)`
6. **If MoE FFN**:
   - `x_ffn = RMSNorm(read(streams, ffn_read_logit), ffn_norm_w)`
   - `shared_out = shared.w2(clamped_relu2(shared.w1(x_ffn), 16.0))`
   - Routed path (from `x_shortcut` captured in step 2!):
     - `router_logits = fp32_mm(x_shortcut, gate.weight)` (`[T, 512]`, FP32!)
     - `scores = sigmoid(router_logits)`
     - `keys = scores + router_biases` (`bias_space = "score"`)
     - `topk_ids = topk(keys, 10)`
     - `topk_w = scores[topk_ids]`; `topk_w = topk_w / sum(topk_w) * 3.16f`
     - `latent = x_shortcut @ routed_expert_down_proj.T` (`[T, 768]`)
     - `routed_latent = sum_{k=0}^{9} topk_w[k] * (expert[id_k].w2(clamped_relu2(expert[id_k].w1(latent), 16.0)))` (`[T, 768]`)
     - `routed_out = RMSNorm(routed_latent, routed_expert_norm.weight) @ routed_expert_up_proj.T` (`[T, 3072]`)
   - `streams = write(streams, shared_out + routed_out, ffn_write_logit, ffn_retention_logit)`

### Mixer 1: GDP Linear Attention (`M`, 32 blocks)
- `H_qk = 24`, `H_v = 24`, `d_k = 128`, `d_v = 64`, `R = 3` (num_householder), `K_conv = 4`.
- Projections from `x_mixer` (`[T, 3072]`):
  - `q_raw = x @ wq.T` (`[T, 3072]`)
  - `k_raw = x @ wk.T` (`[T, 9216]`)
  - `v_raw = x @ wv.T` (`[T, 4608]`)
  - `gate  = x @ wo_gate.T` (`[T, 1536]`)
  - `decay_logits = x @ w_decay.T` (`[T, 24]`)
  - `beta_logits  = x @ w_beta.T` (`[T, 72]`, reshaped `[T, 24, 3]`)
- Causal Depthwise Conv1D (`kernel_size=4`, zero-padded left, NO bias) + **SiLU** activation on concatenated `[q_raw, k_raw, v_raw]` (width `3072 + 9216 + 4608 = 16896`), weights stacked `[q_conv1d, k_conv1d, v_conv1d]` (`[16896, 4]`).
  - Reshape after conv+SiLU:
    - `q`: `[T, 24, 128]`
    - `k`: `[T, 24, 3, 128]`
    - `v`: `[T, 24, 3, 64]`
- Recurrent state `S` per head: `[24, 64, 128]` in **FP32** (initialized to 0).
- Log decay: `g[t, h] = -exp(A_log[h]) * softplus(decay_logits[t, h] + dt_bias[h])` (FP32).
- Update strength: `beta[t, h, r] = sigmoid(beta_logits[t, h, r])` (FP32).
- For each token `t`, head `h`:
  1. `S[h] *= exp(g[t, h])`
  2. For `r = 0, 1, 2`:
     - `k_norm = k[t, h, r] / sqrt(sum(k[t, h, r]^2) + 1e-6f)`
     - `v_hat = S[h] @ k_norm` (`[64]`)
     - `delta = beta[t, h, r] * (v[t, h, r] - v_hat)`
     - `S[h] += outer(delta, k_norm)`
  3. `q_norm = (q[t, h] / sqrt(sum(q[t, h]^2) + 1e-6f)) * (128.0f ^ -0.5f)`
  4. `y[t, h] = S[h] @ q_norm` (`[64]`)
- Gated Group RMSNorm (`o_norm`, `group_size=64`, `norm_before_gate=False`, `activation="silu"`, `eps=1e-5`):
  - `z = y * silu(gate)` (`[T, 1536]`)
  - Per head `h in 0..23` (64 dims): `z_norm[h] = z[h] * rsqrt(mean(z[h]^2) + 1e-5f)`
  - `o_in = z_norm * o_norm.weight`
- Output projection: `mixer_out = o_in @ wo.T` (`[T, 3072]`).

### Mixer 2: DSA Sparse MQA + Lightning Indexer (`*`, 8 blocks + 1 MTP block)
- **NoPE** (`nope = "nope"`, NO RoPE on Q/K!).
- `H_q = 16`, `H_kv = 1`, `head_dim = 256`, `scale = 256^-0.5 = 1/16`, `topk = 2048`.
- QKV projections: `q = x @ wq.T` (`[T, 16, 256]`), `k = x @ wk.T` (`[T, 256]`), `v = x @ wv.T` (`[T, 256]`).
- **Lightning Indexer** (`n_heads = 4`, `head_dim = 128`, `norm_eps = 1e-6`):
  - `q_idx = LayerNorm(x, q_input_norm.w, q_input_norm.b, 1e-6) @ indexer.wq_b.T` -> `[T, 4, 128]`
  - `k_idx = LayerNorm(x @ indexer.wk.T, k_norm.w, k_norm.b, 1e-6)` -> `[T, 128]` (cached per token!)
  - `w_idx = (x @ indexer.weights_proj.T) * (128^-0.5 * 4^-0.5)` -> `[T, 4]`
  - For query position `i`, causal keys `j <= i`:
    `index_score(i, j) = sum_{h=0}^{3} w_idx[i, h] * max(0.0f, dot(q_idx[i, h], k_idx[j]))`
  - Select top `min(i + 1, 2048)` key indices `J_i`. (When `seq_len <= 2048`, all causal keys `0..i` are selected!).
- **Sparse MQA**:
  - For each query head `h in 0..15`, compute standard scaled dot-product attention over `j in J_i` using `q[i, h]`, `k[j]`, `v[j]` with scale `1/16`.
  - Output projection: `mixer_out = attn_out @ wo.T` (`[T, 3072]`).

### MTP Sequential Drafter (`mtp_layers.0.*`, `mtp_linear`, `mtp_norm*`)
- Shares `tok_embeddings` and `output` (LM head) with target model.
- Single residual stream (NO wide residual).
- Inputs: `token_id` (shifted next token) + `prev_hidden` (target post-final-norm hidden state, or previous MTP step output).
- `e = RMSNorm(embed(token_id), mtp_norm_e.weight, 1e-5)`
- `h = RMSNorm(prev_hidden, mtp_norm_h.weight, 1e-5)`
- `x = concat([e, h]) @ mtp_linear.weight.T` (`[T, 6144] -> [T, 3072]`)
- Single decoder layer (`mtp_layers.0`):
  - `residual = x`, `shortcut_in = residual`
  - `attn_out = DSA_SparseMQA(RMSNorm(x, mtp_layers.0.attention_norm.weight))`
  - `residual = residual + attn_out`
  - `normed_ffn = RMSNorm(residual, mtp_layers.0.ffn_norm.weight)`
  - `routed_in = RMSNorm(shortcut_in, mtp_layers.0.shortcut_moe_pre_norm.weight)`
  - `routed_out, shared_out = LatentMoE(normed_ffn, routed_in)`
  - `x_out = RMSNorm(residual + routed_out + shared_out, mtp_norm.weight)`
- Draft logits: `fp32(x_out) @ fp32(output.weight)^T`. Can run sequentially up to `K = 3..6` steps!

### Vision Encoder (Pixtral 30-layer ViT + Patch Merger + VL Adapter)
- `vision_encoder.patch_conv.weight`: `[2048, 3, 14, 14]`
- `vision_encoder.ln_pre.weight`: RMSNorm `[2048]`
- 30 transformer layers with 2D RoPE (`rope_theta = 10000.0`), SwiGLU (`w1, w2, w3`, `inter=6144`), 16 heads (`head_dim=128`).
- `pre_mm_projector_norm.weight` (RMSNorm `[2048]`) -> `patch_merger.merging_layer.weight` (2x2 spatial merge `[2048, 8192]`) -> `vision_language_adapter.w_in` (`[3072, 2048]`) -> GELU(tanh) -> `vision_language_adapter.w_out` (`[3072, 3072]`).

---

## 2. Checkpoint `qscale_weight` Handling (CRITICAL!)
In `consolidated-00001..00004.safetensors`:
- Routed experts (`layers.N.experts.E.w{1,2}.weight` & `.weight_scale`, `mtp_layers.0.experts.*`):
  - Already packed **MXFP4**! `weight` is `uint8 [N, K/2]`, `weight_scale` is `uint8 [N, K/32]` (UE8M0 biased exponent: `scale = 2^(e8m0 - 127)`).
  - Verify nibble order against PyTorch/CuTe: low nibble = even index `2*j`, high nibble = odd index `2*j+1`.
- Modules WITH `qscale_weight` (DSA `wq, wk, wv, wo, indexer.wq_b`; Dense FFN `w1, w2`; Shared Experts `w1, w2`; `mtp_linear`):
  - Check tensor dtype in safetensors header!
  - If `weight.dtype == float8_e4m3fn`: dequantize via `weight.float().view(m, bm, n, bn) * scale_f32.view(m, 1, n, 1)` where `scale_f32 = (scale.int32 << 23).view(float32)` if `uint8` else `scale.float()`.
  - If `weight.dtype == bfloat16`: the weight is ALREADY in BF16 (`qscale_weight` is the precomputed MXFP8 quantization scale for online BF16->MXFP8 conversion, NOT a multiplier to apply on top of BF16!).
  - **CRITICAL ASSERTION**: The converter and reference script MUST inspect the actual `weight.dtype` from safetensors and NEVER multiply a BF16 weight by `qscale_weight`!

---

## 3. Quantization & Hard 45.0 GB Budget Policy

Target: **<= 45,000,000,000 bytes (45.0 GB / 41.91 GiB)** total serialized `.mchk` file size (hard asserted in quantizer and verified by runtime!).
1. **FP32**: All RMSNorm/LayerNorm weights & biases, `router_biases`, `A_log`, `dt_bias`, wide-residual logits (`read/write/retention`).
2. **FP16**: Router `gate.weight` (29 layers), `w_decay`, `w_beta`, `conv1d`, `indexer.weights_proj`, `routed_expert_down_proj`, `routed_expert_up_proj`, vision patch_conv / patch_merger / VL adapter.
3. **INT8_BLK32 / INT8_ROW**: `tok_embeddings.weight` (`MCHK_INT8_ROW`), `output.weight` (`MCHK_INT8_BLK32`), DSA `wq, wk, wv, wo`, `indexer.wq_b`, `indexer.wk`, `mtp_linear`.
4. **MXFP4 (4.25 bpw)**: GDP `wq, wk, wv, wo_gate, wo`, Dense FFN `w1, w2`, Shared Experts `w1, w2`, Vision Encoder transformer linear layers.
5. **Heterogeneous Routed Experts (28 trunk + 1 MTP = 29 × 512 × 2 = 29,696 matrices, 93.4B params)**:
   - Each `(layer, expert, w1/w2)` matrix is scored by calibration importance (layer position priority for early/late MoE layers + w2 down-projection priority + Hessian/routing-frequency importance from calibration).
   - Highest-importance matrices are kept in **bit-exact native MXFP4 (4.25 bpw)** up to the exact byte budget `<= 44.6 GB` (preserving full precision on the hottest/most sensitive ~20–30% routed experts!).
   - Remaining routed experts are converted to **Bit-Sliced MXFP3 (3.25 bpw, 13 bytes / 32 weights)** using per-layer calibrated 8-entry symmetric/non-uniform INT8 register LUTs fitted via Lloyd-Max / weighted MSE minimization on the MXFP4 E2M1 distribution.

---

## 4. Canonical `.mchk` Tensor Naming Convention

- Globals:
  - `tok_embeddings.weight`
  - `wide_residual_readout.read_logit`
  - `norm.weight`
  - `output.weight`
- Per decoder block `b in 0..39`:
  - `blocks.{b}.attn_norm.weight`
  - `blocks.{b}.attn_conn.read_logit`, `write_logit`, `retention_logit`
  - If GDP:
    - `blocks.{b}.gdp.wqkv_gate` (fused `[3072+9216+4608+1536 = 18432, 3072]`)
    - `blocks.{b}.gdp.w_decay_beta` (fused `[24+72 = 96, 3072]`, F16)
    - `blocks.{b}.gdp.conv1d` (fused `[16896, 4]`, F16)
    - `blocks.{b}.gdp.A_log`, `blocks.{b}.gdp.dt_bias` (`[24]`, F32)
    - `blocks.{b}.gdp.o_norm.weight` (`[1536]`, F32)
    - `blocks.{b}.gdp.wo` (`[3072, 1536]`)
  - If DSA:
    - `blocks.{b}.dsa.wqkv` (fused `[4096+256+256 = 4608, 3072]`)
    - `blocks.{b}.dsa.wo` (`[3072, 4096]`)
    - `blocks.{b}.dsa.idx.q_input_norm.weight`, `.bias` (`[3072]`, F32)
    - `blocks.{b}.dsa.idx.wq_b` (`[512, 3072]`)
    - `blocks.{b}.dsa.idx.wk` (`[128, 3072]`)
    - `blocks.{b}.dsa.idx.weights_proj` (`[4, 3072]`, F16)
    - `blocks.{b}.dsa.idx.k_norm.weight`, `.bias` (`[128]`, F32)
  - If Dense FFN:
    - `blocks.{b}.ffn_norm.weight`
    - `blocks.{b}.ffn_conn.read_logit`, `write_logit`, `retention_logit`
    - `blocks.{b}.ffn.w1` (`[12288, 3072]`), `blocks.{b}.ffn.w2` (`[3072, 12288]`)
  - If MoE FFN:
    - `blocks.{b}.ffn_norm.weight`
    - `blocks.{b}.ffn_conn.read_logit`, `write_logit`, `retention_logit`
    - `blocks.{b}.moe.shortcut_read_logit` (`[3]`, F32)
    - `blocks.{b}.moe.shortcut_norm.weight` (`[3072]`, F32)
    - `blocks.{b}.moe.gate.weight` (`[512, 3072]`, F16)
    - `blocks.{b}.moe.router_biases` (`[512]`, F32)
    - `blocks.{b}.moe.down_proj` (`[768, 3072]`, F16)
    - `blocks.{b}.moe.up_proj` (`[3072, 768]`, F16)
    - `blocks.{b}.moe.expert_norm.weight` (`[768]`, F32)
    - `blocks.{b}.moe.shared.w1` (`[4096, 3072]`), `blocks.{b}.moe.shared.w2` (`[3072, 4096]`)
    - `blocks.{b}.moe.expert_table` (512 × `MchkExpertEntry`, raw bytes stored as F32 descriptor)
    - `blocks.{b}.moe.experts_w1_blob` (packed w1 data + scales for all 512 experts, with per-layer `lut` & `lut_scale` in its `MchkTensorDesc`!)
    - `blocks.{b}.moe.experts_w2_blob` (packed w2 data + scales for all 512 experts, with per-layer `lut` & `lut_scale` in its `MchkTensorDesc`!)
- MTP (`mtp.*`):
  - `mtp.norm_e.weight`, `mtp.norm_h.weight`, `mtp.norm.weight` (`[3072]`, F32)
  - `mtp.linear` (`[3072, 6144]`)
  - `mtp.attn_norm.weight`, `mtp.ffn_norm.weight`
  - `mtp.dsa.*` (same subnames as decoder DSA block!)
  - `mtp.moe.shortcut_norm.weight`, `mtp.moe.gate.weight`, `mtp.moe.router_biases`, `mtp.moe.down_proj`, `mtp.moe.up_proj`, `mtp.moe.expert_norm.weight`, `mtp.moe.shared.w1`, `mtp.moe.shared.w2`, `mtp.moe.expert_table`, `mtp.moe.experts_w1_blob`, `mtp.moe.experts_w2_blob`
- Vision (`vit.*`):
  - `vit.patch_conv`, `vit.ln_pre.weight`, `vit.layers.{0..29}.*`, `vit.pre_proj_norm.weight`, `vit.patch_merger`, `vit.adapter.w_in`, `vit.adapter.w_out`.

---

## 5. Metal 4 Build & Runtime Notes (Apple M5 Pro, macOS 26.2+)

- **Metal shader compiler**:
  `xcrun -sdk macosx metal -std=metal4.0 -F /Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks -c <src.metal> -o <out.air>`
- **NAX `matmul2d` syntax** (verified on this machine):
  ```metal
  #include <metal_stdlib>
  #include <metal_tensor>
  #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
  using namespace metal;
  using namespace mpp::tensor_ops;
  // Use tensor_inline for device/threadgroup pointers!
  // Use cT.is_valid_element(i) and #pragma clang loop unroll(full)!
  ```
- **Device limits**:
  - `recommendedMaxWorkingSetSize`: 60.80 GiB
  - `maxBufferLength`: 38.88 GiB -> Use multiple `<= 16 GiB` `MTLBuffer` slabs via `newBufferWithBytesNoCopy:` on `mmap`'d `.mchk`, all pinned in ONE `MTLResidencySet` (`[queue addResidencySet:residencySet]`).
  - `maxThreadgroupMemoryLength`: 32768 bytes.
