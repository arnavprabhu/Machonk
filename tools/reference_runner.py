#!/usr/bin/env python3
"""Exact layer-by-layer streaming reference runner for NemoChonk-Nano-95B-A7B.

Implements docs/SPEC.md exactly in FP32:
  * 3-stream Wide Residual (max_forget=0.1)
  * 40 blocks: 32 GDP linear-attention, 8 DSA sparse MQA + Lightning Indexer,
    4 Dense clamped-ReLU2 FFNs, 28 Latent Shortcut MoE blocks
  * MTP sequential drafter (`mtp.*`)
  * FP32 LM head (chunked over vocabulary to stay well below 6 GB peak RAM)
  * Streaming checkpoint access via `safetensors.safe_open` (one block at a
    time; routed experts dequantized one expert at a time on demand).

CRITICAL: every `qscale_weight` pair's actual `weight.dtype` is inspected.
BF16 weights are NEVER multiplied by `qscale_weight`; only FP8 E4M3 weights
are dequantized with their scale.  A full verification report is printed.

Outputs:
  --out-logits PATH  : RLOG v1 binary:
      header: magic b"RLOG" (4s), version u32=1, num_prompts u32,
              vocab_size u32, topk_save u32=1024
      per prompt: num_tokens u32, token_ids i32[num_tokens],
                  logits f32[min(8,num_tokens), vocab_size]  (last 8 tokens)
  --out-calib PATH   : npz calibration stats for all 28 trunk MoE + 1 MTP MoE
  --out-layer-dumps DIR : FP32 .npy dumps on prompt 0
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import struct
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mchk_format as mf
from mchk_format import (
    MchkConfig, MchkDType, MchkMixerType, MchkFfnType,
    full_config, sublayer_indices_by_block, HYBRID_LAYER_PATTERN,
    unpack_mxfp4_native,
)

DEFAULT_CKPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "checkpoints", "NemoChonk-Nano-95B-A7B-Preview",
)
DEFAULT_PROMPTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "eval", "prompts.json",
)


# ---------------------------------------------------------------------------
# Primitive ops (FP32)
# ---------------------------------------------------------------------------
def as_f32(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.float()
    return torch.from_numpy(np.asarray(x, dtype=np.float32))


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    w = weight.float()
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * w


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    mean = x.mean(dim=-1, keepdim=True)
    var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
    return (x - mean) * torch.rsqrt(var + eps) * weight.float() + bias.float()


def silu(x: torch.Tensor) -> torch.Tensor:
    return F.silu(x.float())


def clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    clamped = clamp_scale * torch.tanh(x.float() / clamp_scale)
    return torch.relu(clamped).square()


def causal_conv1d_silu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """x: [T, C], weight: [C, K] where weight[:, i] multiplies x[t-(K-1-i)]."""
    T, C = x.shape
    K = weight.shape[1]
    # depthwise conv1d with left zero padding K-1; take first T outputs
    xt = x.float().transpose(0, 1).unsqueeze(0)  # [1,C,T]
    w = weight.float().unsqueeze(1)  # [C,1,K]
    y = F.conv1d(xt, w, bias=None, stride=1, padding=K - 1, groups=C)[0, :, :T]
    return silu(y.transpose(0, 1))


# ---------------------------------------------------------------------------
# Wide residual
# ---------------------------------------------------------------------------
def wide_read(streams: torch.Tensor, read_logit: torch.Tensor) -> torch.Tensor:
    factors = torch.sigmoid(read_logit.float())  # [S]
    return (streams.float() * factors.view(1, -1, 1)).sum(dim=1)


def wide_write(streams: torch.Tensor, update: torch.Tensor,
               write_logit: torch.Tensor, retention_logit: torch.Tensor,
               max_forget: float) -> torch.Tensor:
    w = 2.0 * torch.sigmoid(write_logit.float())  # [S]
    r = 1.0 - max_forget * torch.sigmoid(-retention_logit.float())  # [S]
    return streams.float() * r.view(1, -1, 1) + update.float().unsqueeze(1) * w.view(1, -1, 1)


# ---------------------------------------------------------------------------
# Calibration stats
# ---------------------------------------------------------------------------
class CalibStatsAccumulator:
    def __init__(self, cfg: MchkConfig, layer_prefixes: Sequence[str]):
        self.cfg = cfg
        self.layer_prefixes = list(layer_prefixes)
        self.data: Dict[str, dict] = {}
        for lp in self.layer_prefixes:
            self.data[lp] = {
                "counts": np.zeros(cfg.moe_num_experts, dtype=np.float64),
                "importance": np.zeros(cfg.moe_num_experts, dtype=np.float64),
                "latent_sq": np.zeros(cfg.moe_expert_latent_dim, dtype=np.float64),
                "latent_n": 0,
                "act_sq": np.zeros(cfg.moe_expert_hidden_dim, dtype=np.float64),
                "act_n": 0,
            }

    def ensure(self, prefix: str) -> dict:
        if prefix not in self.data:
            self.data[prefix] = {
                "counts": np.zeros(self.cfg.moe_num_experts, dtype=np.float64),
                "importance": np.zeros(self.cfg.moe_num_experts, dtype=np.float64),
                "latent_sq": np.zeros(self.cfg.moe_expert_latent_dim, dtype=np.float64),
                "latent_n": 0,
                "act_sq": np.zeros(self.cfg.moe_expert_hidden_dim, dtype=np.float64),
                "act_n": 0,
            }
        return self.data[prefix]

    def save(self, path: str) -> None:
        order = [p for p in self.layer_prefixes if p in self.data]
        for p in self.data:
            if p not in order:
                order.append(p)
        arrays = {}
        arrays["layer_names"] = np.array(order, dtype="U64")
        trunk = [p for p in order if p.startswith("blocks.")]
        arrays["trunk_moe_prefixes"] = np.array(trunk, dtype="U64")
        for lp in order:
            d = self.data[lp]
            counts = d["counts"]
            rf = counts / counts.sum() if counts.sum() > 0 else counts
            imp = d["importance"]
            imp_n = imp / imp.sum() if imp.sum() > 0 else imp
            inrms = np.sqrt(d["latent_sq"] / max(d["latent_n"], 1)).astype(np.float32)
            actrms = np.sqrt(d["act_sq"] / max(d["act_n"], 1)).astype(np.float32)
            arrays[f"{lp}.routing_freq"] = rf.astype(np.float32)
            arrays[f"{lp}.expert_importance"] = imp_n.astype(np.float32)
            arrays[f"{lp}.input_rms"] = inrms
            arrays[f"{lp}.act_rms"] = actrms
            arrays[f"{lp}.num_tokens"] = np.array(d["latent_n"], dtype=np.int64)
            arrays[f"{lp}.num_assignments"] = np.array(d["act_n"], dtype=np.int64)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, **arrays)


# ---------------------------------------------------------------------------
# Legal weight accessor protocol
# ---------------------------------------------------------------------------
class WeightBackend:
    # Subclasses implement:
    #   tensor(name) -> torch float32 tensor
    #   embed_tokens(ids) -> torch float32 [T,D]
    #   output_chunk(start,end) -> torch float32 [rows,D]
    #   expert_matrix(layer_prefix, expert_id, which) -> torch float32 [N,K]
    #   block_scope(block_idx) context manager
    #   clear_cache()
    #   moe_prefixes() -> sorted list of trunk MoE prefixes + mtp.moe
    pass


# ---------------------------------------------------------------------------
# Forward: GDP mixer
# ---------------------------------------------------------------------------
def forward_gdp(weights: WeightBackend, cfg: MchkConfig, prefix: str,
                x: torch.Tensor) -> torch.Tensor:
    T = x.shape[0]
    H = cfg.gdp_num_qk_heads
    Hv = cfg.gdp_num_v_heads
    if H != Hv:
        raise NotImplementedError("GDP requires gdp_num_qk_heads == gdp_num_v_heads")
    dk = cfg.gdp_qk_head_dim
    dv = cfg.gdp_v_head_dim
    R = cfg.gdp_num_householder
    qdim = H * dk
    kdim = H * R * dk
    vdim = Hv * R * dv
    odim = Hv * dv

    wqkv_gate = weights.tensor(f"{prefix}.gdp.wqkv_gate")  # [q+k+v+o, D]
    proj = x @ wqkv_gate.T
    q_raw, k_raw, v_raw, gate = torch.split(proj, [qdim, kdim, vdim, odim], dim=-1)

    conv_w = weights.tensor(f"{prefix}.gdp.conv1d")  # [qdim+kdim+vdim, K]
    conv_in = torch.cat([q_raw, k_raw, v_raw], dim=-1)
    conv_out = causal_conv1d_silu(conv_in, conv_w)
    q_flat, k_flat, v_flat = torch.split(conv_out, [qdim, kdim, vdim], dim=-1)
    q = q_flat.reshape(T, H, dk)
    k = k_flat.reshape(T, H, R, dk)
    v = v_flat.reshape(T, Hv, R, dv)

    w_decay_beta = weights.tensor(f"{prefix}.gdp.w_decay_beta")  # [Hv + Hv*R, D]
    db = x @ w_decay_beta.T
    decay_logits = db[:, :Hv]
    beta_logits = db[:, Hv:].reshape(T, Hv, R)
    A_log = weights.tensor(f"{prefix}.gdp.A_log")
    dt_bias = weights.tensor(f"{prefix}.gdp.dt_bias")
    g = -torch.exp(A_log.float()) * F.softplus(decay_logits.float() + dt_bias.float())
    beta = torch.sigmoid(beta_logits.float())

    # Recurrent state S[h] is [dv, dk] in FP32.
    S = torch.zeros(Hv, dv, dk, dtype=torch.float32)
    y = torch.empty(T, Hv, dv, dtype=torch.float32)
    l2_eps = 1e-6
    q_scale = float(dk) ** -0.5
    for t in range(T):
        S = S * torch.exp(g[t])[:, None, None]
        for r in range(R):
            kt = k[t, :, r, :]  # [H,dk]
            kn = kt / torch.sqrt((kt * kt).sum(dim=-1, keepdim=True) + l2_eps)
            vhat = torch.matmul(S, kn.unsqueeze(-1)).squeeze(-1)  # [H,dv]
            delta = beta[t, :, r][:, None] * (v[t, :, r, :] - vhat)
            S = S + delta.unsqueeze(-1) * kn.unsqueeze(-2)
        qt = q[t]  # [H,dk]
        qn = qt / torch.sqrt((qt * qt).sum(dim=-1, keepdim=True) + l2_eps) * q_scale
        y[t] = torch.matmul(S, qn.unsqueeze(-1)).squeeze(-1)

    gate_3d = gate.reshape(T, Hv, dv)
    z = y * silu(gate_3d)  # norm_before_gate=False: gated input to group RMSNorm
    var = z.pow(2).mean(dim=-1, keepdim=True)
    o_norm_w = weights.tensor(f"{prefix}.gdp.o_norm.weight").reshape(Hv, dv)
    o_in = (z * torch.rsqrt(var + cfg.norm_eps) * o_norm_w.view(1, Hv, dv)).reshape(T, odim)
    wo = weights.tensor(f"{prefix}.gdp.wo")  # [D, odim]
    return o_in @ wo.T


# ---------------------------------------------------------------------------
# Forward: DSA Sparse MQA + Lightning Indexer
# ---------------------------------------------------------------------------
def forward_dsa(weights: WeightBackend, cfg: MchkConfig, prefix: str,
                x: torch.Tensor) -> torch.Tensor:
    T = x.shape[0]
    H = cfg.dsa_num_heads
    d = cfg.dsa_head_dim
    Hidx = cfg.dsa_index_heads
    didx = cfg.dsa_index_head_dim
    topk = cfg.dsa_topk
    eps_idx = cfg.dsa_index_norm_eps

    wqkv = weights.tensor(f"{prefix}.wqkv")  # [H*d + d + d, D]
    q_flat, k, v = torch.split(wqkv @ x.T, [H * d, d, d], dim=0)
    q = q_flat.T.reshape(T, H, d)  # [T,H,d]
    k = k.T.contiguous()  # [T,d]
    v = v.T.contiguous()  # [T,d]

    q_in_norm_w = weights.tensor(f"{prefix}.idx.q_input_norm.weight")
    q_in_norm_b = weights.tensor(f"{prefix}.idx.q_input_norm.bias")
    q_idx_in = layer_norm(x, q_in_norm_w, q_in_norm_b, eps_idx)
    q_idx = (q_idx_in @ weights.tensor(f"{prefix}.idx.wq_b").T).reshape(T, Hidx, didx)
    k_idx_raw = x @ weights.tensor(f"{prefix}.idx.wk").T
    k_norm_w = weights.tensor(f"{prefix}.idx.k_norm.weight")
    k_norm_b = weights.tensor(f"{prefix}.idx.k_norm.bias")
    k_idx = layer_norm(k_idx_raw, k_norm_w, k_norm_b, eps_idx)
    w_idx = (x @ weights.tensor(f"{prefix}.idx.weights_proj").T) * (
        float(didx) ** -0.5 * float(Hidx) ** -0.5
    )  # [T,Hidx]

    scale = float(d) ** -0.5
    out = torch.empty(T, H, d, dtype=torch.float32)
    if T <= topk:
        # Every causal key is selected; dense causal attention.
        scores = torch.einsum("thd,sd->ths", q, k) * scale
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(1), float("-inf"))
        probs = torch.softmax(scores.float(), dim=-1)
        out = torch.einsum("ths,sd->thd", probs, v)
    else:
        for i in range(T):
            causal = slice(0, i + 1)
            dots = torch.clamp(
                torch.einsum("hd,sd->hs", q_idx[i], k_idx[causal]), min=0.0
            )  # [Hidx, i+1]
            idx_scores = (w_idx[i][:, None] * dots).sum(dim=0)  # [i+1]
            nsel = min(i + 1, topk)
            if i + 1 > topk:
                sel = torch.topk(idx_scores, k=nsel, dim=-1).indices
                sel = torch.sort(sel).values
            else:
                sel = torch.arange(i + 1)
            k_sel = k[sel]
            v_sel = v[sel]
            sc = (q[i] @ k_sel.T) * scale  # [H,nsel]
            pr = torch.softmax(sc.float(), dim=-1)
            out[i] = pr @ v_sel

    out_flat = out.reshape(T, H * d)
    wo = weights.tensor(f"{prefix}.wo")  # [D, H*d]
    return out_flat @ wo.T


# ---------------------------------------------------------------------------
# Forward: Latent Shortcut MoE
# ---------------------------------------------------------------------------
def forward_moe(weights: WeightBackend, cfg: MchkConfig, prefix: str,
                x_ffn: torch.Tensor, routed_in: torch.Tensor,
                stats: Optional[CalibStatsAccumulator] = None):
    T = x_ffn.shape[0]
    E = cfg.moe_num_experts
    topk = cfg.moe_top_k
    latent_dim = cfg.moe_expert_latent_dim
    hidden_dim = cfg.moe_expert_hidden_dim
    clamp_scale = cfg.relu2_clamp_scale

    # Shared expert reads x_ffn
    shared_w1 = weights.tensor(f"{prefix}.shared.w1")  # [H,D]
    shared_w2 = weights.tensor(f"{prefix}.shared.w2")  # [D,H]
    shared_out = clamped_relu2(x_ffn @ shared_w1.T, clamp_scale) @ shared_w2.T

    # Routed path reads normed shortcut (routed_in)
    gate_w = weights.tensor(f"{prefix}.gate.weight")  # [E,D]
    router_logits = routed_in @ gate_w.float().T  # FP32
    scores = torch.sigmoid(router_logits.float())
    router_biases = weights.tensor(f"{prefix}.router_biases").float()
    keys = scores + router_biases.unsqueeze(0)
    _, topk_ids = torch.topk(keys, k=topk, dim=-1)
    topk_w = torch.gather(scores, 1, topk_ids)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True) * float(cfg.moe_routed_scale)

    down_proj = weights.tensor(f"{prefix}.down_proj")  # [latent,D]
    latent = routed_in @ down_proj.T
    routed_latent = torch.zeros(T, latent_dim, dtype=torch.float32)

    flat_ids = topk_ids.reshape(-1)  # [T*topk]
    flat_w = topk_w.reshape(-1)
    order = torch.argsort(flat_ids, stable=True)
    sorted_ids = flat_ids[order]
    unique_e, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts

    st = stats.ensure(prefix) if stats is not None else None
    if st is not None:
        st["counts"] += np.bincount(flat_ids.numpy(), minlength=E).astype(np.float64)
        st["latent_sq"] += latent.detach().pow(2).sum(dim=0).numpy().astype(np.float64)
        st["latent_n"] += T

    for gi in range(len(unique_e)):
        e = int(unique_e[gi])
        start = int(starts[gi])
        end = start + int(counts[gi])
        assign_pos = order[start:end]
        tok_idx = assign_pos // topk
        ws = flat_w[assign_pos].float()
        w1 = weights.expert_matrix(prefix, e, "w1")  # [hidden, latent]
        w2 = weights.expert_matrix(prefix, e, "w2")  # [latent, hidden]
        act = clamped_relu2(latent[tok_idx] @ w1.T, clamp_scale)  # [n, hidden]
        out_e = act @ w2.T  # [n, latent]
        routed_latent.index_add_(0, tok_idx, out_e * ws.unsqueeze(-1))
        if st is not None:
            st["importance"][e] += float((ws * act.detach().pow(2).mean(dim=-1)).sum())
            st["act_sq"] += act.detach().pow(2).sum(dim=0).numpy().astype(np.float64)
            st["act_n"] += int(act.shape[0])

    expert_norm_w = weights.tensor(f"{prefix}.expert_norm.weight")
    routed_norm = rms_norm(routed_latent, expert_norm_w, cfg.norm_eps)
    up_proj = weights.tensor(f"{prefix}.up_proj")  # [D, latent]
    routed_out = routed_norm @ up_proj.T
    return routed_out, shared_out


# ---------------------------------------------------------------------------
# Forward: target decoder + MTP
# ---------------------------------------------------------------------------
def forward_target(weights: WeightBackend, cfg: MchkConfig, token_ids: Sequence[int],
                   stats: Optional[CalibStatsAccumulator] = None,
                   capture: Optional[dict] = None,
                   capture_blocks: Sequence[int] = (),
                   num_logit_positions: int = 8,
                   compute_logits: bool = True):
    ids = torch.as_tensor(list(token_ids), dtype=torch.long)
    T = ids.numel()
    if T == 0:
        raise ValueError("empty prompt")
    D = cfg.dim
    S = cfg.num_residual_streams
    eps = cfg.norm_eps
    max_forget = cfg.wide_residual_max_forget

    embed = weights.embed_tokens(ids)  # [T,D]
    streams = embed.unsqueeze(1).repeat(1, S, 1)  # [T,S,D]
    if capture is not None:
        capture["embed"] = streams.detach().clone()
        capture["embed_tokens"] = embed.detach().clone()

    capture_blocks = set(int(b) for b in capture_blocks)
    for b in range(cfg.num_blocks):
        if b >= len(cfg.block_mixer_type):
            raise ValueError("bad block config")
        with weights.block_scope(b):
            prefix = f"blocks.{b}"
            mixer_type = cfg.block_mixer_type[b]
            ffn_type = cfg.block_ffn_type[b]
            attn_norm_w = weights.tensor(f"{prefix}.attn_norm.weight")
            attn_read = weights.tensor(f"{prefix}.attn_conn.read_logit")
            attn_write = weights.tensor(f"{prefix}.attn_conn.write_logit")
            attn_ret = weights.tensor(f"{prefix}.attn_conn.retention_logit")

            x_mixer = rms_norm(wide_read(streams, attn_read), attn_norm_w, eps)
            x_shortcut = None
            if ffn_type == MchkFfnType.MOE:
                sc_read = weights.tensor(f"{prefix}.moe.shortcut_read_logit")
                sc_norm = weights.tensor(f"{prefix}.moe.shortcut_norm.weight")
                x_shortcut = rms_norm(wide_read(streams, sc_read), sc_norm, eps)

            if mixer_type == MchkMixerType.GDP:
                mixer_out = forward_gdp(weights, cfg, prefix, x_mixer)
            elif mixer_type == MchkMixerType.DSA:
                mixer_out = forward_dsa(weights, cfg, f"{prefix}.dsa", x_mixer)
            else:
                raise ValueError(f"bad mixer type {mixer_type}")

            streams = wide_write(streams, mixer_out, attn_write, attn_ret, max_forget)

            if ffn_type == MchkFfnType.DENSE:
                ffn_norm_w = weights.tensor(f"{prefix}.ffn_norm.weight")
                ffn_read = weights.tensor(f"{prefix}.ffn_conn.read_logit")
                ffn_write = weights.tensor(f"{prefix}.ffn_conn.write_logit")
                ffn_ret = weights.tensor(f"{prefix}.ffn_conn.retention_logit")
                x_ffn = rms_norm(wide_read(streams, ffn_read), ffn_norm_w, eps)
                w1 = weights.tensor(f"{prefix}.ffn.w1")
                w2 = weights.tensor(f"{prefix}.ffn.w2")
                ffn_out = clamped_relu2(x_ffn @ w1.T, cfg.relu2_clamp_scale) @ w2.T
                streams = wide_write(streams, ffn_out, ffn_write, ffn_ret, max_forget)
            elif ffn_type == MchkFfnType.MOE:
                ffn_norm_w = weights.tensor(f"{prefix}.ffn_norm.weight")
                ffn_read = weights.tensor(f"{prefix}.ffn_conn.read_logit")
                ffn_write = weights.tensor(f"{prefix}.ffn_conn.write_logit")
                ffn_ret = weights.tensor(f"{prefix}.ffn_conn.retention_logit")
                x_ffn = rms_norm(wide_read(streams, ffn_read), ffn_norm_w, eps)
                routed_out, shared_out = forward_moe(
                    weights, cfg, f"{prefix}.moe", x_ffn, x_shortcut, stats=stats)
                streams = wide_write(streams, shared_out + routed_out,
                                     ffn_write, ffn_ret, max_forget)
            elif ffn_type == MchkFfnType.NONE:
                pass
            else:
                raise ValueError(f"bad ffn type {ffn_type}")

            if capture is not None and b in capture_blocks:
                capture[f"block_{b}"] = streams.detach().clone()

    final_read = weights.tensor("wide_residual_readout.read_logit")
    norm_w = weights.tensor("norm.weight")
    final_h = rms_norm(wide_read(streams, final_read), norm_w, eps)
    if capture is not None:
        capture["final_norm"] = final_h.detach().clone()

    logits = None
    if compute_logits:
        n_save = min(int(num_logit_positions), T)
        h_sub = final_h[T - n_save:]
        V = cfg.vocab_size
        logits = torch.empty(n_save, V, dtype=torch.float32)
        chunk = 16384
        for start in range(0, V, chunk):
            end = min(V, start + chunk)
            w_chunk = weights.output_chunk(start, end)
            logits[:, start:end] = h_sub @ w_chunk.T
        if capture is not None:
            capture["logits"] = logits[-1].detach().clone()
    return final_h, logits, streams


def forward_mtp(weights: WeightBackend, cfg: MchkConfig,
                token_ids_shifted: Sequence[int], prev_hidden: torch.Tensor,
                stats: Optional[CalibStatsAccumulator] = None,
                capture: Optional[dict] = None) -> torch.Tensor:
    ids = torch.as_tensor(list(token_ids_shifted), dtype=torch.long)
    Ts = ids.numel()
    if Ts == 0:
        return torch.zeros(0, cfg.dim, dtype=torch.float32)
    eps = cfg.norm_eps
    e = rms_norm(weights.embed_tokens(ids), weights.tensor("mtp.norm_e.weight"), eps)
    h = rms_norm(prev_hidden.float(), weights.tensor("mtp.norm_h.weight"), eps)
    lin = weights.tensor("mtp.linear")  # [D, 2D]
    x = torch.cat([e, h], dim=-1) @ lin.T  # [Ts,D]

    residual = x
    shortcut_in = x
    normed_attn = rms_norm(x, weights.tensor("mtp.attn_norm.weight"), eps)
    attn_out = forward_dsa(weights, cfg, "mtp.dsa", normed_attn)
    residual = residual + attn_out

    normed_ffn = rms_norm(residual, weights.tensor("mtp.ffn_norm.weight"), eps)
    routed_in = rms_norm(shortcut_in, weights.tensor("mtp.moe.shortcut_norm.weight"), eps)
    routed_out, shared_out = forward_moe(weights, cfg, "mtp.moe",
                                         normed_ffn, routed_in, stats=stats)
    x_out = rms_norm(residual + routed_out + shared_out,
                     weights.tensor("mtp.norm.weight"), eps)
    if capture is not None:
        capture["mtp_out"] = x_out.detach().clone()
    return x_out


# ---------------------------------------------------------------------------
# Checkpoint store + streaming weight backend
# ---------------------------------------------------------------------------
class CheckpointStore:
    def __init__(self, checkpoint_dir: str):
        import safetensors
        self.dir = checkpoint_dir
        idx_path = os.path.join(checkpoint_dir, "consolidated.safetensors.index.json")
        with open(idx_path, "r") as f:
            self.index = json.load(f)
        self.weight_map: Dict[str, str] = self.index["weight_map"]
        self.shard_files = sorted(set(self.weight_map.values()))
        for shard in self.shard_files:
            p = os.path.join(checkpoint_dir, shard)
            if not os.path.exists(p):
                raise FileNotFoundError(f"missing checkpoint shard {p}")
        # Handles are opened lazily and periodically closed/reopened via
        # `reopen_shards()` to release touched mmap pages (keeps RSS << 6 GB).
        self.handles: Dict[str, object] = {}
        self._dtype_cache: Dict[str, str] = {}
        self._shape_cache: Dict[str, Tuple[int, ...]] = {}
        self._slice_cache: Dict[str, object] = {}

    def _open_shard(self, shard: str):
        import safetensors
        h = self.handles.get(shard)
        if h is None:
            p = os.path.join(self.dir, shard)
            h = safetensors.safe_open(p, framework="pt", device="cpu")
            self.handles[shard] = h
        return h

    def reopen_shards(self) -> None:
        """Drop all mmap-backed handles/slices so touched shard pages are released."""
        import gc
        self._slice_cache.clear()
        old = self.handles
        self.handles = {}
        for h in old.values():
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass
        del old
        gc.collect()

    def _handle(self, key: str):
        shard = self.weight_map.get(key)
        if shard is None:
            raise KeyError(f"key {key} not in checkpoint index")
        return self._open_shard(shard)

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def slice(self, key: str):
        if key not in self._slice_cache:
            self._slice_cache[key] = self._handle(key).get_slice(key)
        return self._slice_cache[key]

    def dtype(self, key: str) -> str:
        if key not in self._dtype_cache:
            self._dtype_cache[key] = self.slice(key).get_dtype()
        return self._dtype_cache[key]

    def shape(self, key: str) -> Tuple[int, ...]:
        if key not in self._shape_cache:
            self._shape_cache[key] = tuple(self.slice(key).get_shape())
        return self._shape_cache[key]

    def get_tensor(self, key: str) -> torch.Tensor:
        return self._handle(key).get_tensor(key)

    def get_rows(self, key: str, rows: torch.Tensor) -> torch.Tensor:
        """Rows via safetensors fancy slicing (avoids loading giant tables)."""
        sl = self.slice(key)
        return sl[rows.long()]

    def get_range(self, key: str, start: int, end: int) -> torch.Tensor:
        return self.slice(key)[start:end]

    def load_weight_float32(self, key: str) -> torch.Tensor:
        """Load a weight tensor honoring the qscale_weight contract.

        BF16/F16/F32 weights are returned as-is (cast to float32); a paired
        `qscale_weight` is NEVER applied to them.  Only FP8 E4M3 weights are
        dequantized with their paired scale.
        """
        t = self.get_tensor(key)
        if t.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz) or str(t.dtype).startswith("torch.float8"):
            base = key[:-len(".weight")] if key.endswith(".weight") else key
            qkey = base + ".qscale_weight"
            if not self.has(qkey):
                qkey = base + ".weight_scale"
            if not self.has(qkey):
                raise KeyError(f"FP8 weight {key} has no qscale_weight/weight_scale")
            scale = self.get_tensor(qkey)
            if scale.dtype == torch.uint8:
                scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
            else:
                scale_f32 = scale.float()
            if scale_f32.ndim == 0 or scale_f32.numel() == 1:
                return (t.float() * scale_f32).to(torch.float32)
            m, n = scale_f32.shape
            bm = t.shape[0] // m
            bn = t.shape[1] // n
            deq = t.float().view(m, bm, n, bn) * scale_f32.view(m, 1, n, 1)
            return deq.reshape(t.shape).to(torch.float32)
        # BF16 / F16 / F32: passthrough; ignore any qscale_weight.
        return t.float()


def verify_qscale_dtypes(store: CheckpointStore, verbose: bool = True) -> dict:
    """Inspect and report every qscale_weight tensor dtype from safetensors."""
    qkeys = sorted(k for k in store.weight_map if k.endswith(".qscale_weight"))
    rows = []
    counts = {}
    for qk in qkeys:
        base = qk[:-len(".qscale_weight")]
        wk = base + ".weight"
        if not store.has(wk):
            raise KeyError(f"qscale_weight {qk} has no paired weight {wk}")
        wd = store.dtype(wk)
        qd = store.dtype(qk)
        wshape = store.shape(wk)
        qshape = store.shape(qk)
        is_fp8 = wd in ("F8_E4M3", "F8_E4M3FN", "F8_E4M3FNUZ", "FP8")
        action = "DEQUANT_FP8_WITH_SCALE" if is_fp8 else "PASSTHROUGH_NO_MULTIPLY"
        if not is_fp8 and wd != "BF16":
            # F16/F32 weights paired with qscale are also passthrough; report clearly
            pass
        key = (wd, qd, action)
        counts[key] = counts.get(key, 0) + 1
        rows.append((base, wd, qd, wshape, qshape, action))
        if verbose:
            print(f"[qscale] {base}: weight_dtype={wd} shape={list(wshape)} | "
                  f"qscale_dtype={qd} shape={list(qshape)} -> {action}")
    if verbose:
        print(f"[qscale] VERIFIED {len(rows)} qscale_weight pairs; summary:")
        for (wd, qd, action), n in sorted(counts.items()):
            print(f"[qscale]   {n:3d} x weight_dtype={wd} qscale_dtype={qd} -> {action}")
        if not any(r[1] in ("F8_E4M3", "F8_E4M3FN", "F8_E4M3FNUZ", "FP8") for r in rows):
            print("[qscale] All paired weights are BF16: qscale_weight is NEVER multiplied "
                  "onto BF16 weights (MXFP8 online scale passthrough).")
    return {"num_pairs": len(rows), "counts": {str(k): v for k, v in counts.items()},
            "rows": rows}


class CheckpointWeights(WeightBackend):
    def __init__(self, store: CheckpointStore, cfg: MchkConfig):
        self.store = store
        self.cfg = cfg
        mixers, ffns, sub = sublayer_indices_by_block()
        self.sublayers = sub
        self.mixers = mixers
        self.ffns = ffns
        self._cache: Dict[str, torch.Tensor] = {}
        self._current_block: Optional[int] = None
        self._moe_prefix_to_sublayer: Dict[str, object] = {}
        for b in range(cfg.num_blocks):
            if ffns[b] == "moe":
                self._moe_prefix_to_sublayer[f"blocks.{b}.moe"] = sub[b][0]
        self._moe_prefix_to_sublayer["mtp.moe"] = "mtp_layers.0"

    def moe_prefixes(self) -> List[str]:
        return [f"blocks.{b}.moe" for b in range(self.cfg.num_blocks)
                if self.cfg.block_ffn_type[b] == MchkFfnType.MOE] + ["mtp.moe"]

    def clear_cache(self):
        self._cache.clear()

    def release_memory(self):
        self._cache.clear()
        self.store.reopen_shards()

    @contextlib.contextmanager
    def block_scope(self, block_idx: int):
        old = self._current_block
        self._current_block = block_idx
        self._cache.clear()
        try:
            yield
        finally:
            self._cache.clear()
            self._current_block = old
            # Release touched safetensors mmap pages from this block.
            self.store.reopen_shards()

    def _resolve_keys(self, name: str) -> List[str]:
        if name in ("tok_embeddings.weight", "wide_residual_readout.read_logit",
                    "norm.weight", "output.weight"):
            return [name]
        if name.startswith("mtp."):
            return self._resolve_mtp(name)
        if name.startswith("blocks."):
            parts = name.split(".")
            b = int(parts[1])
            suffix = ".".join(parts[2:])
            b = self._current_block if self._current_block is not None else b
            s_mix, s_dense = self.sublayers[b]
            return self._resolve_block_suffix(b, s_mix, s_dense, suffix)
        raise KeyError(name)

    def _resolve_block_suffix(self, b: int, s_mix: int, s_dense: Optional[int],
                              suffix: str) -> List[str]:
        mix = f"layers.{s_mix}."
        if suffix == "attn_norm.weight":
            return [mix + "attention_norm.weight"]
        if suffix == "attn_conn.read_logit":
            return [mix + "attention_connection.reader.read_logit"]
        if suffix == "attn_conn.write_logit":
            return [mix + "attention_connection.writer.write_logit"]
        if suffix == "attn_conn.retention_logit":
            return [mix + "attention_connection.writer.discount.retention_logit"]
        if suffix == "gdp.wqkv_gate":
            return [mix + f"attention.{w}.weight" for w in ("wq", "wk", "wv", "wo_gate")]
        if suffix == "gdp.w_decay_beta":
            return [mix + f"attention.{w}.weight" for w in ("w_decay", "w_beta")]
        if suffix == "gdp.conv1d":
            return [mix + f"attention.{w}.weight" for w in ("q_conv1d", "k_conv1d", "v_conv1d")]
        if suffix == "gdp.A_log":
            return [mix + "attention.decay.A_log"]
        if suffix == "gdp.dt_bias":
            return [mix + "attention.decay.dt_bias"]
        if suffix == "gdp.o_norm.weight":
            return [mix + "attention.o_norm.weight"]
        if suffix == "gdp.wo":
            return [mix + "attention.wo.weight"]
        if suffix == "dsa.wqkv":
            return [mix + f"attention.{w}.weight" for w in ("wq", "wk", "wv")]
        if suffix == "dsa.wo":
            return [mix + "attention.wo.weight"]
        if suffix.startswith("dsa.idx."):
            rest = suffix[len("dsa.idx."):]
            if rest in ("q_input_norm.weight", "q_input_norm.bias",
                        "wq_b", "wk", "weights_proj", "k_norm.weight", "k_norm.bias"):
                if rest in ("wq_b", "wk", "weights_proj"):
                    return [mix + f"attention.indexer.{rest}.weight"]
                return [mix + f"attention.indexer.{rest}"]
            raise KeyError(suffix)
        if suffix == "ffn_norm.weight":
            s = s_dense if s_dense is not None else s_mix
            return [f"layers.{s}.ffn_norm.weight"]
        if suffix == "ffn_conn.read_logit":
            s = s_dense if s_dense is not None else s_mix
            return [f"layers.{s}.ffn_connection.reader.read_logit"]
        if suffix == "ffn_conn.write_logit":
            s = s_dense if s_dense is not None else s_mix
            return [f"layers.{s}.ffn_connection.writer.write_logit"]
        if suffix == "ffn_conn.retention_logit":
            s = s_dense if s_dense is not None else s_mix
            return [f"layers.{s}.ffn_connection.writer.discount.retention_logit"]
        if suffix == "ffn.w1":
            return [f"layers.{s_dense}.ffn.ffn.w1.weight"]
        if suffix == "ffn.w2":
            return [f"layers.{s_dense}.ffn.ffn.w2.weight"]
        if suffix == "moe.shortcut_read_logit":
            return [mix + "shortcut_moe_reader.read_logit"]
        if suffix == "moe.shortcut_norm.weight":
            return [mix + "shortcut_moe_pre_norm.weight"]
        if suffix == "moe.gate.weight":
            return [mix + "gate.weight"]
        if suffix == "moe.router_biases":
            return [mix + "router_biases"]
        if suffix == "moe.down_proj":
            return [mix + "routed_expert_down_proj.weight"]
        if suffix == "moe.up_proj":
            return [mix + "routed_expert_up_proj.weight"]
        if suffix == "moe.expert_norm.weight":
            return [mix + "routed_expert_norm.weight"]
        if suffix == "moe.shared.w1":
            return [mix + "shared_experts.w1.weight"]
        if suffix == "moe.shared.w2":
            return [mix + "shared_experts.w2.weight"]
        raise KeyError(suffix)

    def _resolve_mtp(self, name: str) -> List[str]:
        if name == "mtp.norm_e.weight":
            return ["mtp_norm_e.weight"]
        if name == "mtp.norm_h.weight":
            return ["mtp_norm_h.weight"]
        if name == "mtp.norm.weight":
            return ["mtp_norm.weight"]
        if name == "mtp.linear":
            return ["mtp_linear.weight"]
        if name == "mtp.attn_norm.weight":
            return ["mtp_layers.0.attention_norm.weight"]
        if name == "mtp.ffn_norm.weight":
            return ["mtp_layers.0.ffn_norm.weight"]
        pref = "mtp_layers.0."
        if name == "mtp.dsa.wqkv":
            return [pref + f"attention.{w}.weight" for w in ("wq", "wk", "wv")]
        if name == "mtp.dsa.wo":
            return [pref + "attention.wo.weight"]
        if name.startswith("mtp.dsa.idx."):
            rest = name[len("mtp.dsa.idx."):]
            if rest in ("wq_b", "wk", "weights_proj"):
                return [pref + f"attention.indexer.{rest}.weight"]
            return [pref + f"attention.indexer.{rest}"]
        if name == "mtp.moe.shortcut_norm.weight":
            return [pref + "shortcut_moe_pre_norm.weight"]
        if name == "mtp.moe.gate.weight":
            return [pref + "gate.weight"]
        if name == "mtp.moe.router_biases":
            return [pref + "router_biases"]
        if name == "mtp.moe.down_proj":
            return [pref + "routed_expert_down_proj.weight"]
        if name == "mtp.moe.up_proj":
            return [pref + "routed_expert_up_proj.weight"]
        if name == "mtp.moe.expert_norm.weight":
            return [pref + "routed_expert_norm.weight"]
        if name == "mtp.moe.shared.w1":
            return [pref + "shared_experts.w1.weight"]
        if name == "mtp.moe.shared.w2":
            return [pref + "shared_experts.w2.weight"]
        raise KeyError(name)

    def tensor(self, name: str) -> torch.Tensor:
        if name in self._cache:
            return self._cache[name]
        keys = self._resolve_keys(name)
        if len(keys) == 1:
            t = self.store.load_weight_float32(keys[0])
        else:
            parts = [self.store.load_weight_float32(k) for k in keys]
            t = torch.cat(parts, dim=0)
        self._cache[name] = t
        return t

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        return self.store.get_rows("tok_embeddings.weight", ids).float()

    def output_chunk(self, start: int, end: int) -> torch.Tensor:
        return self.store.get_range("output.weight", start, end).float()

    def expert_matrix(self, layer_prefix: str, expert_id: int, which: str) -> torch.Tensor:
        s = self._moe_prefix_to_sublayer[layer_prefix]
        if s == "mtp_layers.0":
            base = f"mtp_layers.0.experts.{expert_id}.{which}"
        else:
            base = f"layers.{s}.experts.{expert_id}.{which}"
        w = self.store.get_tensor(base + ".weight")
        sc = self.store.get_tensor(base + ".weight_scale")
        wn = w.contiguous().numpy().astype(np.uint8)
        sn = sc.contiguous().numpy().astype(np.uint8)
        mat = unpack_mxfp4_native(wn, sn)
        return torch.from_numpy(mat)


class MchkWeights(WeightBackend):
    """Weight backend reading dequantized weights from a .mchk file (used for tiny)."""

    def __init__(self, path: str):
        self.mchk = mf.MchkFile(path, validate=True)
        self.cfg = self.mchk.config
        self._cache: Dict[str, torch.Tensor] = {}
        self._expert_cache: Dict[Tuple[str, int, str], torch.Tensor] = {}

    def moe_prefixes(self) -> List[str]:
        return [f"blocks.{b}.moe" for b in range(self.cfg.num_blocks)
                if self.cfg.block_ffn_type[b] == MchkFfnType.MOE] + ["mtp.moe"]

    def clear_cache(self):
        self._cache.clear()
        self._expert_cache.clear()

    def release_memory(self):
        pass

    @contextlib.contextmanager
    def block_scope(self, block_idx: int):
        yield

    def tensor(self, name: str) -> torch.Tensor:
        if name not in self._cache:
            if name not in self.mchk.tensors:
                raise KeyError(f"missing tensor {name} in {self.mchk.path}")
            self._cache[name] = torch.from_numpy(self.mchk.dequant_tensor(name)).float()
        return self._cache[name]

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        # tiny vocab: full dequant + row gather
        w = self.tensor("tok_embeddings.weight")
        return w[ids.long()]

    def output_chunk(self, start: int, end: int) -> torch.Tensor:
        w = self.tensor("output.weight")
        return w[start:end]

    def expert_matrix(self, layer_prefix: str, expert_id: int, which: str) -> torch.Tensor:
        key = (layer_prefix, int(expert_id), which)
        if key not in self._expert_cache:
            arr = self.mchk.dequant_expert(layer_prefix, int(expert_id), which)
            self._expert_cache[key] = torch.from_numpy(arr)
        return self._expert_cache[key]


# ---------------------------------------------------------------------------
# Reference output writers
# ---------------------------------------------------------------------------
RLOG_MAGIC = b"RLOG"
RLOG_VERSION = 1
RLOG_TOPK_SAVE = 1024


def write_ref_logits_header(f, num_prompts: int, vocab_size: int):
    f.write(struct.pack("<4sIIII", RLOG_MAGIC, RLOG_VERSION, int(num_prompts),
                        int(vocab_size), RLOG_TOPK_SAVE))


def write_ref_logits_prompt(f, token_ids: Sequence[int], logits: np.ndarray):
    """logits: float32 [n_saved, vocab] for the last n_saved=min(8,T) tokens."""
    T = len(token_ids)
    ids_arr = np.asarray(token_ids, dtype="<i4")
    f.write(struct.pack("<I", T))
    f.write(ids_arr.tobytes())
    n_saved = min(8, T)
    logits = np.asarray(logits, dtype="<f4")
    assert logits.ndim == 2 and logits.shape[0] == n_saved, logits.shape
    f.write(np.ascontiguousarray(logits).tobytes())


def read_ref_logits(path: str):
    """Reader for RLOG v1 files. Returns (header dict, list of prompt records)."""
    with open(path, "rb") as f:
        magic, version, num_prompts, vocab_size, topk_save = struct.unpack(
            "<4sIIII", f.read(20))
        assert magic == RLOG_MAGIC
        assert version == RLOG_VERSION
        prompts = []
        for _ in range(num_prompts):
            (T,) = struct.unpack("<I", f.read(4))
            ids = np.frombuffer(f.read(4 * T), dtype="<i4").copy()
            n_saved = min(8, T)
            logits = np.frombuffer(f.read(4 * n_saved * vocab_size), dtype="<f4").reshape(
                n_saved, vocab_size).copy()
            prompts.append({"num_tokens": T, "token_ids": ids, "logits": logits})
    return {"version": version, "num_prompts": num_prompts,
            "vocab_size": vocab_size, "topk_save": topk_save}, prompts


def save_layer_dumps(capture: dict, out_dir: str, prompt_token_ids: Sequence[int],
                     extra_manifest: Optional[dict] = None):
    os.makedirs(out_dir, exist_ok=True)
    saved = {}
    for name, tensor in capture.items():
        arr = tensor.detach().cpu().numpy().astype(np.float32)
        np.save(os.path.join(out_dir, f"{name}.npy"), arr)
        saved[name] = {"shape": list(arr.shape), "dtype": "float32"}
    manifest = {
        "prompt_token_ids": [int(x) for x in prompt_token_ids],
        "dumps": saved,
        "notes": {
            "embed": "[T, S, D] wide-residual streams after embedding init",
            "embed_tokens": "[T, D] token embeddings before stream replication",
            "block_N": "[T, S, D] wide-residual streams after decoder block N",
            "final_norm": "[T, D] hidden state after final wide-readout + RMSNorm",
            "logits": "[vocab_size] last-token FP32 LM-head logits",
            "mtp_out": "[T-1, D] MTP drafter hidden after mtp.norm for shifted inputs "
                       "(token_ids[1:], final_hidden[:-1])",
        },
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def run_reference(weights: WeightBackend, cfg: MchkConfig,
                  prompts: Sequence[dict],
                  out_logits: Optional[str] = None,
                  out_calib: Optional[str] = None,
                  out_layer_dumps: Optional[str] = None,
                  num_logit_positions: int = 8,
                  dump_prompt_index: int = 0,
                  dump_blocks: Optional[Sequence[int]] = None,
                  verbose: bool = True,
                  extra_manifest: Optional[dict] = None):
    """Run all prompts through the model, writing RLOG/calib/dumps."""
    if dump_blocks is None:
        if cfg.num_blocks <= 8:
            dump_blocks = list(range(cfg.num_blocks))
        else:
            dump_blocks = [0, 3, 4, 39]
    dump_blocks = [b for b in dump_blocks if 0 <= int(b) < cfg.num_blocks]
    moe_prefixes = weights.moe_prefixes()
    stats = CalibStatsAccumulator(cfg, moe_prefixes) if out_calib else None

    logf = None
    if out_logits:
        os.makedirs(os.path.dirname(os.path.abspath(out_logits)), exist_ok=True)
        logf = open(out_logits, "wb")
        write_ref_logits_header(logf, len(prompts), cfg.vocab_size)

    dump_capture = None
    dump_prompt_ids = None
    t0 = time.time()
    for pi, p in enumerate(prompts):
        if isinstance(p, dict):
            token_ids = p.get("token_ids")
            if token_ids is None:
                raise ValueError("prompt record missing token_ids")
            pid = p.get("id", f"prompt_{pi}")
        else:
            token_ids = list(p)
            pid = f"prompt_{pi}"
        token_ids = [int(t) for t in token_ids]
        if any(t < 0 or t >= cfg.vocab_size for t in token_ids):
            raise ValueError(f"token id out of range for {pid}")
        need_dump = out_layer_dumps is not None and pi == dump_prompt_index
        cap = {} if need_dump else None
        tp = time.time()
        final_h, logits, _ = forward_target(
            weights, cfg, token_ids, stats=stats, capture=cap,
            capture_blocks=dump_blocks,
            num_logit_positions=num_logit_positions, compute_logits=True,
        )
        if logf is not None:
            write_ref_logits_prompt(logf, token_ids, logits.numpy())
        mtp_hidden = None
        if len(token_ids) > 1:
            mtp_tokens = token_ids[1:]
            mtp_hidden = forward_mtp(weights, cfg, mtp_tokens, final_h[:-1],
                                     stats=stats, capture=cap if need_dump else None)
        if need_dump:
            dump_capture = cap
            dump_prompt_ids = token_ids
        if verbose:
            extra = ""
            if logits is not None:
                extra = f" logits_shape={tuple(logits.shape)}"
            print(f"[ref] prompt {pi+1}/{len(prompts)} {pid}: T={len(token_ids)} "
                  f"time={time.time()-tp:.2f}s{extra}", flush=True)
        weights.clear_cache()
        weights.release_memory()

    if logf is not None:
        logf.close()
    if out_calib:
        stats.save(out_calib)
    if out_layer_dumps and dump_capture is not None:
        save_layer_dumps(dump_capture, out_layer_dumps, dump_prompt_ids,
                         extra_manifest=extra_manifest)
    if verbose:
        print(f"[ref] done in {time.time()-t0:.2f}s", flush=True)
    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Machonk exact streaming reference runner")
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--prompts", default=DEFAULT_PROMPTS)
    ap.add_argument("--out-logits", default="eval/ref_logits.bin")
    ap.add_argument("--out-calib", default="eval/calib_stats.npz")
    ap.add_argument("--out-layer-dumps", default="eval/layer_dumps")
    ap.add_argument("--prompt-limit", type=int, default=0)
    ap.add_argument("--logit-positions", type=int, default=8)
    ap.add_argument("--dump-prompt-index", type=int, default=0)
    ap.add_argument("--mchk", default=None,
                    help="Optional: run a tiny/other .mchk file instead of checkpoint")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    if args.mchk:
        weights = MchkWeights(args.mchk)
        cfg = weights.cfg
        print(f"[ref] using MchkWeights {args.mchk} config dim={cfg.dim} "
              f"blocks={cfg.num_blocks} vocab={cfg.vocab_size}", flush=True)
    else:
        cfg = full_config()
        store = CheckpointStore(args.checkpoint)
        report = verify_qscale_dtypes(store, verbose=True)
        weights = CheckpointWeights(store, cfg)
        print(f"[ref] Qscale verification summary: {report['counts']}", flush=True)

    with open(args.prompts, "r", encoding="utf-8") as f:
        pdata = json.load(f)
    prompts = pdata["prompts"] if isinstance(pdata, dict) else pdata
    if args.prompt_limit > 0:
        prompts = prompts[:args.prompt_limit]

    # RLOG stores full-vocab FP32 logits for the last 8 prompt tokens.
    if args.logit_positions not in (0, 8):
        print(f"[ref] --logit-positions={args.logit_positions} ignored; RLOG stores last 8 tokens")
    run_reference(weights, cfg, prompts,
                  out_logits=args.out_logits,
                  out_calib=args.out_calib,
                  out_layer_dumps=args.out_layer_dumps,
                  num_logit_positions=8,
                  dump_prompt_index=args.dump_prompt_index)


if __name__ == "__main__":
    main()
