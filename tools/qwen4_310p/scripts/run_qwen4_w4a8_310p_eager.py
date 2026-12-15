#!/usr/bin/env python3
"""Standalone 40-layer Qwen4-35B-A3B W4A8 eager inference runner on Atlas 310P3 (single NPU).

Architecture faithfully follows ascend310p-llm/runtime/vllm_ascend/_310p/models/qwen4/:
- Non-expert weights & activations: FP16 on npu:0 (310P3 native)
- 40 layers x 256 routed MoE experts: W4A8 via qwen36_int4_custom.so on npu:0 (~16.4 GiB HBM)
- Layer-1 20B PLE n-gram table: LazyPleEmbedding file-backed mmap on host RAM (~38 GiB)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from safetensors import safe_open
from torch import Tensor, nn
from transformers import AutoTokenizer

sys.path.insert(0, "/root/llm/src/ascend310p-llm/tools")
sys.path.insert(0, "/root/llm/src/ascend310p-llm/runtime")
from check_w4_repeatability_310 import native_metadata, native_weight  # noqa: E402
from vllm_ascend._310p.models.qwen4.loader_contract import qwen4_ple_hash_metadata  # noqa: E402
from vllm_ascend._310p.models.qwen4.ple_mmap import LazyPleEmbedding, qwen4_ngram_row_ids  # noqa: E402

DEFAULT_MODEL_DIR = Path("/root/llm/models/qwen4-35b-a3b-w4a8")
DEFAULT_LIB_PATH = "/root/llm/build-ascend310p-native/artifacts/qwen36_int4_custom.so"
DTYPE = torch.float16


class RMSNorm310(nn.Module):
    """Zero-centered RMSNorm: normalized * (1 + weight)."""

    def __init__(self, width: int, eps: float, group_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width, dtype=DTYPE), requires_grad=False)
        self.eps = eps
        self.group_size = group_size

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        grouped = x.float().unflatten(-1, (-1, self.group_size))
        normed = grouped * (grouped.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        return (normed.flatten(-2) * (1.0 + self.weight.float())).to(DTYPE)


class GatedNorm310(nn.Module):
    """One-centered RMSNorm * sigmoid(gate) for Qwen4 GDN output (output_gate_type='sigmoid')."""

    def __init__(self, width: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=DTYPE), requires_grad=False)
        self.eps = eps

    @torch.no_grad()
    def forward(self, x: Tensor, gate: Tensor) -> Tensor:
        xf = x.float()
        normed = xf * (xf.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        return ((normed.to(DTYPE) * self.weight).float() * gate.float().sigmoid()).to(DTYPE)


class FinalMixer310(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.count = int(cfg["hc_count"])
        self.hidden = int(cfg["hidden_size"])
        width = self.count * self.hidden
        self.hc_norm = RMSNorm310(width, float(cfg["rms_norm_eps"]), self.hidden)
        self.input_mix_weight_down = nn.Linear(width, int(cfg["hc_lowrank"]), bias=False, dtype=DTYPE)
        self.input_mix_weight_up = nn.Linear(int(cfg["hc_lowrank"]), width, bias=False, dtype=DTYPE)

    @torch.no_grad()
    def _mix(self, normed: Tensor) -> Tensor:
        low = F.silu(self.input_mix_weight_down(normed).float() / self.count).to(DTYPE)
        w = self.input_mix_weight_up(low).float().sigmoid()
        return (w * normed.float()).unflatten(-1, (self.count, self.hidden)).mean(-2).to(DTYPE)

    @torch.no_grad()
    def forward(self, streams: Tensor) -> Tensor:
        return self._mix(self.hc_norm(streams))


class GatedResidual310(FinalMixer310):
    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.block_inject_weight = nn.Linear(self.count * self.hidden, self.count, bias=False, dtype=DTYPE)

    @torch.no_grad()
    def mix(self, streams: Tensor) -> tuple[Tensor, Tensor]:
        normed = self.hc_norm(streams)
        inj = (2.0 * (self.block_inject_weight(normed).float() / self.count).sigmoid()).to(DTYPE)
        return self._mix(normed), inj

    @torch.no_grad()
    def inject(self, streams: Tensor, block_out: Tensor, weights: Tensor) -> Tensor:
        return streams.float() + (block_out.float()[:, None, :] * weights.float()[:, :, None]).flatten(1)


class Ple310(nn.Module):
    def __init__(self, full_cfg: dict, table: LazyPleEmbedding):
        super().__init__()
        cfg = full_cfg["text_config"]
        self.table = table
        self.metadata = qwen4_ple_hash_metadata(full_cfg, 2)
        self.hidden = int(cfg["hidden_size"])
        self.count = int(cfg["hc_count"])
        self.dilation = int(cfg["ngram_size"])
        self.eos_token_id = int(cfg.get("eos_token_id", 248044))
        emb_w = int(cfg["ple_embed_dim"])
        self.embedding_dim = emb_w // len(self.metadata.vocab_sizes)
        kernel = int(cfg["ple_conv_kernel_size"])
        self.short_state = (kernel - 1) * self.dilation
        eps = float(cfg["rms_norm_eps"])

        self.key_proj = nn.Linear(emb_w, self.count * self.hidden, bias=False, dtype=DTYPE)
        self.value_proj = nn.Linear(emb_w, self.hidden, bias=False, dtype=DTYPE)
        self.norm_key = RMSNorm310(self.count * self.hidden, eps, self.hidden)
        self.norm_query = RMSNorm310(self.count * self.hidden, eps, self.hidden)
        self.norm_conv = RMSNorm310(self.count * self.hidden, eps, self.hidden)
        self.conv_weight = nn.Parameter(torch.zeros(self.count * self.hidden, kernel, dtype=torch.float32), requires_grad=False)

    @staticmethod
    def _row_fp16(raw: bytes) -> Tensor:
        # LazyPleEmbedding returns raw BF16 bytes; decode BF16 -> FP16 on CPU
        return torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16).to(DTYPE)

    @torch.no_grad()
    def forward(self, streams: Tensor, token_ids: list[int], state: dict) -> Tensor:
        prev = state["previous_ids"]
        rows = []
        history = [prev[0], prev[1]]
        for tok in token_ids:
            if tok == self.eos_token_id:
                window = (self.eos_token_id,) * 3
            elif history[-1] == self.eos_token_id:
                window = (tok, self.eos_token_id, self.eos_token_id)
            else:
                window = (tok, history[-1], history[-2])
            row_ids = qwen4_ngram_row_ids(window, self.metadata)
            vals = [self._row_fp16(self.table.lookup_row(r)) for r in row_ids]
            rows.append(torch.cat(vals))
            history = [self.eos_token_id, self.eos_token_id] if tok == self.eos_token_id else [history[-1], tok]
        state["previous_ids"] = (history[0], history[1])

        emb = torch.stack(rows).to(streams.device)
        key = self.norm_key(self.key_proj(emb)).unflatten(-1, (self.count, self.hidden))
        val = self.value_proj(emb)
        query = self.norm_query(streams).unflatten(-1, (self.count, self.hidden))
        gate = (key.float() * query.float()).sum(-1, keepdim=True) / math.sqrt(self.hidden)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (gate.sigmoid() * val.float()[:, None, :]).flatten(-2).to(DTYPE)
        normed = self.norm_conv(gated)

        conv_state = state["conv"]  # [C, short_state]
        joined = torch.cat((conv_state, normed.T), dim=1)
        window = joined.unfold(1, self.short_state + 1, 1)[:, -len(token_ids):, ::self.dilation]
        conv = (window.float() * self.conv_weight[:, None, :]).sum(-1).T
        state["conv"] = joined[:, -self.short_state:].clone()
        return (gated.float() + F.silu(conv)).to(DTYPE)


class Gdn310(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.hidden = int(cfg["hidden_size"])
        self.hk = int(cfg["linear_num_key_heads"])
        self.hv = int(cfg["linear_num_value_heads"])
        self.dk = int(cfg["linear_key_head_dim"])
        self.dv = int(cfg["linear_value_head_dim"])
        self.key_w = self.hk * self.dk
        self.val_w = self.hv * self.dv
        self.channels = self.key_w * 2 + self.val_w
        self.kernel = int(cfg["linear_conv_kernel_dim"])
        self.repeat = self.hv // self.hk

        self.in_proj_qkv = nn.Linear(self.hidden, self.channels, bias=False, dtype=DTYPE)
        self.in_proj_z = nn.Linear(self.hidden, self.val_w, bias=False, dtype=DTYPE)
        self.in_proj_b = nn.Linear(self.hidden, self.hv, bias=False, dtype=DTYPE)
        self.in_proj_a = nn.Linear(self.hidden, self.hv, bias=False, dtype=DTYPE)
        self.conv_weight = nn.Parameter(torch.zeros(self.channels, self.kernel, dtype=torch.float32), requires_grad=False)
        self.A_log = nn.Parameter(torch.zeros(self.hv, dtype=torch.float32), requires_grad=False)
        self.dt_bias = nn.Parameter(torch.ones(self.hv, dtype=torch.float32), requires_grad=False)
        self.norm = GatedNorm310(self.dv, float(cfg["rms_norm_eps"]))
        self.out_proj = nn.Linear(self.val_w, self.hidden, bias=False, dtype=DTYPE)

    def new_state(self, device: torch.device) -> dict:
        return {
            "conv": torch.zeros(self.channels, self.kernel - 1, dtype=DTYPE, device=device),
            "recurrent": torch.zeros(self.hv, self.dv, self.dk, dtype=torch.float32, device=device),
        }

    @torch.no_grad()
    def forward(self, hidden: Tensor, state: dict) -> Tensor:
        T = hidden.size(0)
        qkv_in = self.in_proj_qkv(hidden)  # [T, C]
        z_all = self.in_proj_z(hidden).reshape(T, self.hv, self.dv)
        a_all = self.in_proj_a(hidden).float()
        b_all = self.in_proj_b(hidden).float().sigmoid()

        # Vectorized causal depthwise conv1d across all T tokens
        hist = state["conv"]  # [C, K-1]
        joined = torch.cat((hist, qkv_in.T), dim=1)  # [C, K-1+T]
        windows = joined.unfold(1, self.kernel, 1)   # [C, T, K]
        qkv_conv = F.silu((windows.float() * self.conv_weight[:, None, :]).sum(-1)).T  # [T, C]
        state["conv"] = joined[:, -(self.kernel - 1):].clone()

        q_all, k_all, v_all = qkv_conv.split((self.key_w, self.key_w, self.val_w), dim=-1)
        q_all = q_all.reshape(T, self.hk, self.dk)
        k_all = k_all.reshape(T, self.hk, self.dk)
        v_all = v_all.reshape(T, self.hv, self.dv)

        q_all = q_all * (q_all.square().sum(-1, keepdim=True) + 1e-6).rsqrt() * (self.dk ** -0.5)
        k_all = k_all * (k_all.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        q_all = q_all.repeat_interleave(self.repeat, dim=1)
        k_all = k_all.repeat_interleave(self.repeat, dim=1)

        g_all = (-self.A_log.exp()[None, :] * F.softplus(a_all + self.dt_bias[None, :])).exp()

        recurrent = state["recurrent"]
        outs = []
        for t in range(T):
            decayed = recurrent * g_all[t][:, None, None]
            read = (decayed * k_all[t][:, None, :]).sum(-1)
            delta = (v_all[t] - read) * b_all[t][:, None]
            recurrent = decayed + delta[:, :, None] * k_all[t][:, None, :]
            outs.append((recurrent * q_all[t][:, None, :]).sum(-1))
        state["recurrent"] = recurrent
        val = torch.stack(outs, dim=0).to(DTYPE)  # [T, Hv, Dv]
        return self.out_proj(self.norm(val, z_all).reshape(T, -1))


def apply_partial_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    rw = cos.size(-1)
    prefix, rest = x[..., :rw], x[..., rw:]
    first, second = prefix.float().chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    out = (prefix.float() * cos.float() + rotated * sin.float()).to(x.dtype)
    return torch.cat((out, rest), dim=-1)


class Qsa310(nn.Module):
    """Full-attention layer (exact causal attention for context <= indexer_budget=2048)."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.hidden = int(cfg["hidden_size"])
        self.q_heads = int(cfg["num_attention_heads"])
        self.kv_heads = int(cfg["num_key_value_heads"])
        self.dim = int(cfg["head_dim"])
        self.repeat = self.q_heads // self.kv_heads
        eps = float(cfg["rms_norm_eps"])

        self.q_proj = nn.Linear(self.hidden, 2 * self.q_heads * self.dim, bias=False, dtype=DTYPE)
        self.k_proj = nn.Linear(self.hidden, self.kv_heads * self.dim, bias=False, dtype=DTYPE)
        self.v_proj = nn.Linear(self.hidden, self.kv_heads * self.dim, bias=False, dtype=DTYPE)
        self.o_proj = nn.Linear(self.q_heads * self.dim, self.hidden, bias=False, dtype=DTYPE)
        self.q_norm = RMSNorm310(self.dim, eps, self.dim)
        self.k_norm = RMSNorm310(self.dim, eps, self.dim)

    def new_state(self, max_len: int, device: torch.device) -> dict:
        return {
            "k": torch.empty(max_len, self.kv_heads, self.dim, dtype=DTYPE, device=device),
            "v": torch.empty(max_len, self.kv_heads, self.dim, dtype=DTYPE, device=device),
            "len": 0,
        }

    @torch.no_grad()
    def forward(self, hidden: Tensor, cos: Tensor, sin: Tensor, state: dict) -> Tensor:
        T = hidden.size(0)
        start = state["len"]
        end = start + T

        q, gate = self.q_proj(hidden).reshape(T, self.q_heads, 2 * self.dim).chunk(2, dim=-1)
        q = apply_partial_rotary(self.q_norm(q), cos[:, None, :], sin[:, None, :])
        k = apply_partial_rotary(self.k_norm(self.k_proj(hidden).reshape(T, self.kv_heads, self.dim)), cos[:, None, :], sin[:, None, :])
        v = self.v_proj(hidden).reshape(T, self.kv_heads, self.dim)

        state["k"][start:end] = k
        state["v"][start:end] = v
        state["len"] = end

        k_all = state["k"][:end].repeat_interleave(self.repeat, dim=1)  # [S, Hq, D]
        v_all = state["v"][:end].repeat_interleave(self.repeat, dim=1)  # [S, Hq, D]

        # [Hq, T, D] @ [Hq, D, S] -> [Hq, T, S]
        scores = torch.matmul(q.transpose(0, 1).float(), k_all.permute(1, 2, 0).float()) * (self.dim ** -0.5)
        if T > 1:
            q_pos = torch.arange(start, end, device=hidden.device)[:, None]
            k_pos = torch.arange(0, end, device=hidden.device)[None, :]
            scores = scores.masked_fill((k_pos > q_pos)[None, :, :], float("-inf"))
        attn = torch.matmul(scores.softmax(dim=-1), v_all.transpose(0, 1).float()).transpose(0, 1)  # [T, Hq, D]
        gated = (attn * gate.float().sigmoid()).to(DTYPE).flatten(1)
        return self.o_proj(gated)


class W4A8Moe310(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.hidden = int(cfg["hidden_size"])
        self.num_experts = int(cfg["num_experts"])
        self.top_k = int(cfg["num_experts_per_tok"])
        sh_w = int(cfg["shared_expert_intermediate_size"])

        self.gate = nn.Linear(self.hidden, self.num_experts, bias=False, dtype=DTYPE)
        self.shared_gate = nn.Linear(self.hidden, sh_w, bias=False, dtype=DTYPE)
        self.shared_up = nn.Linear(self.hidden, sh_w, bias=False, dtype=DTYPE)
        self.shared_down = nn.Linear(sh_w, self.hidden, bias=False, dtype=DTYPE)
        self.shared_expert_gate = nn.Linear(self.hidden, 1, bias=False, dtype=DTYPE)

        # Populated during W4A8 bank load
        self.gu_bank: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
        self.dn_bank: tuple[Tensor, Tensor, Tensor, Tensor] | None = None

    @torch.no_grad()
    def forward(self, hidden: Tensor) -> Tensor:
        T = hidden.size(0)
        probs = self.gate(hidden).float().softmax(dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

        flat_e_cpu = topk_idx.reshape(-1).cpu()
        flat_tok_cpu = torch.arange(T).repeat_interleave(self.top_k)
        order_cpu = torch.argsort(flat_e_cpu, stable=True)
        sorted_e_cpu = flat_e_cpu[order_cpu]
        sorted_tok = flat_tok_cpu[order_cpu].to(hidden.device)
        sorted_w = topk_w.reshape(-1).to(DTYPE).index_select(0, order_cpu.to(hidden.device))
        counts = torch.bincount(sorted_e_cpu, minlength=self.num_experts)
        group_ends = torch.cumsum(counts, dim=0).to(torch.int64).to(hidden.device)

        x_g = hidden.index_select(0, sorted_tok)
        p_in = torch.ops.qwen36_int4.pack(x_g)
        gu_out = torch.ops.qwen36_int4.matmul(*p_in, *self.gu_bank, group_ends)
        if gu_out.shape[0] <= 128:
            p_mid = torch.ops.qwen36_int4.swiglu_pack(gu_out)
        else:
            g, u = gu_out.chunk(2, dim=-1)
            p_mid = torch.ops.qwen36_int4.pack((F.silu(g) * u).contiguous())
        dn_out = torch.ops.qwen36_int4.matmul(*p_mid, *self.dn_bank, group_ends)

        out = torch.zeros_like(hidden)
        out.index_add_(0, sorted_tok, dn_out * sorted_w.unsqueeze(-1))

        # Shared expert
        sh_act = F.silu(self.shared_gate(hidden).float()) * self.shared_up(hidden).float()
        sh_out = self.shared_down(sh_act.to(DTYPE)).float() * self.shared_expert_gate(hidden).float().sigmoid()
        return (out.float() + sh_out).to(DTYPE)


class DecoderLayer310(nn.Module):
    def __init__(self, full_cfg: dict, layer_idx: int, ple: Ple310 | None):
        super().__init__()
        cfg = full_cfg["text_config"]
        self.layer_idx = layer_idx
        self.layer_type = cfg["layer_types"][layer_idx]
        self.attention = Gdn310(cfg) if self.layer_type == "linear_attention" else Qsa310(cfg)
        self.attn_hc = GatedResidual310(cfg)
        self.mlp_hc = GatedResidual310(cfg)
        self.mlp = W4A8Moe310(cfg)
        self.ple = ple

    @torch.no_grad()
    def forward(self, streams: Tensor, cos: Tensor, sin: Tensor, token_ids: list[int], state: dict, ple_state: dict | None) -> Tensor:
        if self.ple is not None:
            streams = streams.float() + self.ple(streams, token_ids, ple_state).float()
        mixed, w = self.attn_hc.mix(streams)
        if self.layer_type == "linear_attention":
            blk = self.attention(mixed, state)
        else:
            blk = self.attention(mixed, cos, sin, state)
        streams = self.attn_hc.inject(streams, blk, w)
        mixed, w = self.mlp_hc.mix(streams)
        streams = self.mlp_hc.inject(streams, self.mlp(mixed), w)
        return streams


def build_rope_cache(cfg: dict, max_len: int, device: torch.device) -> tuple[Tensor, Tensor]:
    rw = int(cfg["head_dim"] * cfg["partial_rotary_factor"])
    theta = float(cfg["rope_parameters"].get("rope_theta", 10000000))
    pos = torch.arange(max_len, dtype=torch.float32)
    inv = 1.0 / (theta ** (torch.arange(0, rw, 2, dtype=torch.float32) / rw))
    ang = pos[:, None] * inv[None, :]
    cos = torch.cat((ang.cos(), ang.cos()), dim=-1).to(DTYPE).to(device)
    sin = torch.cat((ang.sin(), ang.sin()), dim=-1).to(DTYPE).to(device)
    return cos, sin


def load_model(model_dir: Path, device: torch.device, workers: int = 32):
    t0 = time.perf_counter()
    full_cfg = json.loads((model_dir / "config.json").read_text())
    cfg = full_cfg["text_config"]
    wmap = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    n_layers = int(cfg["num_hidden_layers"])
    n_experts = int(cfg["num_experts"])

    ple_meta = qwen4_ple_hash_metadata(full_cfg, 2)
    div = int(cfg.get("make_ngram_vocab_size_divisible_by", 512))
    raw_total = sum(ple_meta.vocab_sizes)
    padded_total = ((raw_total + div - 1) // div) * div
    ple_table = LazyPleEmbedding(
        model_dir,
        num_embeddings=padded_total,
        embedding_dim=int(cfg["ple_embed_dim"]) // len(ple_meta.vocab_sizes),
        split_ngram_parts=int(cfg["split_ngram_parts"]),
    )
    ple_mod = Ple310(full_cfg, ple_table)

    embed_tokens = nn.Embedding(int(cfg["vocab_size"]), int(cfg["hidden_size"]), dtype=DTYPE)
    lm_head = nn.Linear(int(cfg["hidden_size"]), int(cfg["vocab_size"]), bias=False, dtype=DTYPE)
    final_mixer = FinalMixer310(cfg)
    layers = nn.ModuleList([DecoderLayer310(full_cfg, i, ple_mod if i == 1 else None) for i in range(n_layers)])

    # Group non-expert non-shard keys by file for fast sequential reads
    by_file: dict[str, list[str]] = {}
    for k, fn in wmap.items():
        if ".mlp.experts." in k or ".ngram_embedding.shard_" in k or "ple_embedding." in k:
            continue
        by_file.setdefault(fn, []).append(k)

    def assign_non_expert(k: str, t: Tensor) -> None:
        if k == "model.language_model.embed_tokens.weight":
            embed_tokens.weight.data.copy_(t.to(DTYPE))
        elif k == "lm_head.weight":
            lm_head.weight.data.copy_(t.to(DTYPE))
        elif k == "model.language_model.hyper_connection_mixer.hc_norm.weight":
            final_mixer.hc_norm.weight.data.copy_(t.to(DTYPE))
        elif k == "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight":
            final_mixer.input_mix_weight_down.weight.data.copy_(t.to(DTYPE))
        elif k == "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight":
            final_mixer.input_mix_weight_up.weight.data.copy_(t.to(DTYPE))
        elif k.startswith("model.language_model.layers."):
            parts = k.split(".")
            li = int(parts[3])
            rest = ".".join(parts[4:])
            ly = layers[li]
            if rest == "attn_hyper_connection.hc_norm.weight":
                ly.attn_hc.hc_norm.weight.data.copy_(t.to(DTYPE))
            elif rest == "attn_hyper_connection.input_mix_weight_down.weight":
                ly.attn_hc.input_mix_weight_down.weight.data.copy_(t.to(DTYPE))
            elif rest == "attn_hyper_connection.input_mix_weight_up.weight":
                ly.attn_hc.input_mix_weight_up.weight.data.copy_(t.to(DTYPE))
            elif rest == "attn_hyper_connection.block_inject_weight.weight":
                ly.attn_hc.block_inject_weight.weight.data.copy_(t.to(DTYPE))
            elif rest == "mlp_hyper_connection.hc_norm.weight":
                ly.mlp_hc.hc_norm.weight.data.copy_(t.to(DTYPE))
            elif rest == "mlp_hyper_connection.input_mix_weight_down.weight":
                ly.mlp_hc.input_mix_weight_down.weight.data.copy_(t.to(DTYPE))
            elif rest == "mlp_hyper_connection.input_mix_weight_up.weight":
                ly.mlp_hc.input_mix_weight_up.weight.data.copy_(t.to(DTYPE))
            elif rest == "mlp_hyper_connection.block_inject_weight.weight":
                ly.mlp_hc.block_inject_weight.weight.data.copy_(t.to(DTYPE))
            elif rest == "mlp.gate.weight":
                ly.mlp.gate.weight.data.copy_(t.to(DTYPE))
            elif rest == "mlp.shared_expert.gate_proj.weight":
                ly.mlp.shared_gate.weight.data.copy_(t.to(DTYPE))
            elif rest == "mlp.shared_expert.up_proj.weight":
                ly.mlp.shared_up.weight.data.copy_(t.to(DTYPE))
            elif rest == "mlp.shared_expert.down_proj.weight":
                ly.mlp.shared_down.weight.data.copy_(t.to(DTYPE))
            elif rest == "mlp.shared_expert_gate.weight":
                ly.mlp.shared_expert_gate.weight.data.copy_(t.to(DTYPE))
            elif rest.startswith("linear_attn."):
                sub = rest[len("linear_attn."):]
                att = ly.attention
                if sub == "in_proj_qkv.weight":
                    att.in_proj_qkv.weight.data.copy_(t.to(DTYPE))
                elif sub == "in_proj_z.weight":
                    att.in_proj_z.weight.data.copy_(t.to(DTYPE))
                elif sub == "in_proj_b.weight":
                    att.in_proj_b.weight.data.copy_(t.to(DTYPE))
                elif sub == "in_proj_a.weight":
                    att.in_proj_a.weight.data.copy_(t.to(DTYPE))
                elif sub == "out_proj.weight":
                    att.out_proj.weight.data.copy_(t.to(DTYPE))
                elif sub == "norm.weight":
                    att.norm.weight.data.copy_(t.to(DTYPE))
                elif sub == "conv1d.weight":
                    att.conv_weight.data.copy_(t.squeeze(1).float())
                elif sub == "A_log":
                    att.A_log.data.copy_(t.float())
                elif sub == "dt_bias":
                    att.dt_bias.data.copy_(t.float())
            elif rest.startswith("self_attn."):
                sub = rest[len("self_attn."):]
                att = ly.attention
                if sub == "q_proj.weight":
                    att.q_proj.weight.data.copy_(t.to(DTYPE))
                elif sub == "k_proj.weight":
                    att.k_proj.weight.data.copy_(t.to(DTYPE))
                elif sub == "v_proj.weight":
                    att.v_proj.weight.data.copy_(t.to(DTYPE))
                elif sub == "o_proj.weight":
                    att.o_proj.weight.data.copy_(t.to(DTYPE))
                elif sub == "q_norm.weight":
                    att.q_norm.weight.data.copy_(t.to(DTYPE))
                elif sub == "k_norm.weight":
                    att.k_norm.weight.data.copy_(t.to(DTYPE))
            elif rest.startswith("ple."):
                sub = rest[len("ple."):]
                p = ly.ple
                if sub == "key_proj.weight":
                    p.key_proj.weight.data.copy_(t.to(DTYPE))
                elif sub == "value_proj.weight":
                    p.value_proj.weight.data.copy_(t.to(DTYPE))
                elif sub == "norm_key.weight":
                    p.norm_key.weight.data.copy_(t.to(DTYPE))
                elif sub == "norm_query.weight":
                    p.norm_query.weight.data.copy_(t.to(DTYPE))
                elif sub == "norm_conv.weight":
                    p.norm_conv.weight.data.copy_(t.to(DTYPE))
                elif sub == "conv1d.weight":
                    p.conv_weight.data.copy_(t.squeeze(1).float())

    print("[load] Loading non-expert weights...", flush=True)
    for fn, keys in sorted(by_file.items()):
        with safe_open(str(model_dir / fn), framework="pt", device="cpu") as f:
            for k in keys:
                assign_non_expert(k, f.get_tensor(k))

    embed_tokens.to(device)
    lm_head.to(device)
    final_mixer.to(device)
    layers.to(device)
    torch.npu.synchronize()
    print(f"[load] Non-expert weights on {device} in {time.perf_counter()-t0:.1f}s | HBM={torch.npu.memory_allocated()/1024**3:.2f} GiB", flush=True)

    # Load all 40 layers W4A8 expert banks with thread-pool native_weight packing
    t_w4 = time.perf_counter()
    open_w4: dict[str, object] = {}
    for fn in sorted({v for k, v in wmap.items() if ".mlp.experts." in k}):
        open_w4[fn] = safe_open(str(model_dir / fn), framework="pt", device="cpu")

    def pack_one_expert_gu(li: int, e: int):
        parts = []
        for proj in ("gate_proj", "up_proj"):
            ts = []
            for suf in ("weight", "weight_scale", "weight_offset"):
                k = f"model.language_model.layers.{li}.mlp.experts.{e}.{proj}.{suf}"
                ts.append(open_w4[wmap[k]].get_tensor(k))
            parts.append(ts)
        codes, scales, offsets = [torch.cat(col, dim=0) for col in zip(*parts)]
        nat_w, w_sum = native_weight(codes)
        return nat_w, native_metadata(scales), native_metadata(offsets), w_sum

    def pack_one_expert_dn(li: int, e: int):
        ts = []
        for suf in ("weight", "weight_scale", "weight_offset"):
            k = f"model.language_model.layers.{li}.mlp.experts.{e}.down_proj.{suf}"
            ts.append(open_w4[wmap[k]].get_tensor(k))
        codes, scales, offsets = ts
        nat_w, w_sum = native_weight(codes)
        return nat_w, native_metadata(scales), native_metadata(offsets), w_sum

    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for li in range(n_layers):
                gu_res = list(ex.map(lambda e: pack_one_expert_gu(li, e), range(n_experts)))
                dn_res = list(ex.map(lambda e: pack_one_expert_dn(li, e), range(n_experts)))
                layers[li].mlp.gu_bank = tuple(torch.stack([r[i] for r in gu_res], dim=0).to(device) for i in range(4))
                layers[li].mlp.dn_bank = tuple(torch.stack([r[i] for r in dn_res], dim=0).to(device) for i in range(4))
                if (li + 1) % 10 == 0 or li == n_layers - 1:
                    torch.npu.synchronize()
                    print(
                        f"[load] W4A8 layer {li+1:2d}/{n_layers} | elapsed={time.perf_counter()-t_w4:.1f}s | HBM={torch.npu.memory_allocated()/1024**3:.2f} GiB",
                        flush=True,
                    )
    finally:
        for sf in open_w4.values():
            sf.__exit__(None, None, None)

    return full_cfg, embed_tokens, layers, final_mixer, lm_head, ple_table


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--library", type=str, default=DEFAULT_LIB_PATH)
    ap.add_argument("--prompt", type=str, default="你好，请用一句话介绍一下你自己。")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--max-context", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    torch.npu.set_compile_mode(jit_compile=False)
    torch.ops.load_library(args.library)
    device = torch.device("npu:0")
    print(f"Device: {torch.npu.get_device_name(0)}", flush=True)

    tok_dir = args.model / "tokenizer-compat"
    if not tok_dir.exists():
        tok_dir = Path("/root/llm/models/qwen4-35b-a3b/tokenizer-compat")
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    messages = [{"role": "user", "content": args.prompt}]
    prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tok.encode(prompt_text, add_special_tokens=False)
    print(f"Prompt tokens ({len(input_ids)}): {args.prompt}", flush=True)

    full_cfg, embed_tokens, layers, final_mixer, lm_head, ple_table = load_model(args.model, device, workers=args.workers)
    cfg = full_cfg["text_config"]
    hc_count = int(cfg["hc_count"])
    eos_ids = {248044, 248046}

    cos_cache, sin_cache = build_rope_cache(cfg, args.max_context, device)
    states = [
        ly.attention.new_state(device) if ly.layer_type == "linear_attention" else ly.attention.new_state(args.max_context, device)
        for ly in layers
    ]
    ple_state = {
        "previous_ids": (int(cfg.get("eos_token_id", 248044)), int(cfg.get("eos_token_id", 248044))),
        "conv": torch.zeros(hc_count * int(cfg["hidden_size"]), layers[1].ple.short_state, dtype=DTYPE, device=device),
    }

    def forward_step(step_ids: list[int], start_pos: int, debug: bool = False) -> Tensor:
        ids_t = torch.tensor(step_ids, dtype=torch.long, device=device)
        streams = embed_tokens(ids_t).float().repeat(1, hc_count)
        cos = cos_cache[start_pos : start_pos + len(step_ids)]
        sin = sin_cache[start_pos : start_pos + len(step_ids)]
        for li, ly in enumerate(layers):
            streams = ly(streams, cos, sin, step_ids, states[li], ple_state if li == 1 else None)
            if debug and li in (0, 1, 3, 10, 20, 30, 39):
                print(f"  [dbg] layer {li:2d} streams max={streams.abs().max().item():.2f} finite={bool(torch.isfinite(streams).all().item())}", flush=True)
        hidden = final_mixer(streams[-1:])
        return lm_head(hidden).float()

    # Prefill
    print("[run] Starting prefill...", flush=True)
    torch.npu.synchronize()
    t_pf0 = time.perf_counter()
    logits = forward_step(input_ids, 0, debug=True)
    torch.npu.synchronize()
    t_pf = time.perf_counter() - t_pf0
    next_id = int(logits[0].argmax().item())
    generated = [next_id]
    pos = len(input_ids)
    print(f"[run] Prefill done in {t_pf:.3f}s ({len(input_ids)/t_pf:.2f} tok/s). Streaming decode:", flush=True)
    print(tok.decode([next_id], skip_special_tokens=False), end="", flush=True)

    # Decode (stream each token immediately; also time first vs steady-state decode)
    dec_times: list[float] = []
    for step_i in range(args.max_new_tokens - 1):
        if next_id in eos_ids:
            break
        t_s0 = time.perf_counter()
        logits = forward_step([next_id], pos)
        torch.npu.synchronize()
        dec_times.append(time.perf_counter() - t_s0)
        next_id = int(logits[0].argmax().item())
        generated.append(next_id)
        pos += 1
        print(tok.decode([next_id], skip_special_tokens=False), end="", flush=True)
    print("\n", flush=True)

    t_dec = sum(dec_times)
    n_dec = max(1, len(dec_times))
    steady_times = dec_times[2:] if len(dec_times) > 3 else dec_times
    steady_ms = (sum(steady_times) / max(1, len(steady_times))) * 1000.0
    print("=== Performance Summary (Single Ascend 310P3, Eager W4A8) ===", flush=True)
    print(f"  HBM allocated : {torch.npu.memory_allocated()/1024**3:.2f} GiB / peak {torch.npu.max_memory_allocated()/1024**3:.2f} GiB", flush=True)
    print(f"  Prefill       : {len(input_ids)} tokens in {t_pf:.3f}s ({len(input_ids)/t_pf:.2f} tok/s)", flush=True)
    print(f"  Decode (all)  : {n_dec} tokens in {t_dec:.3f}s ({n_dec/max(t_dec,1e-6):.2f} tok/s, {t_dec/n_dec*1000:.1f} ms/tok)", flush=True)
    print(f"  Decode (steady): {1000.0/max(steady_ms,1e-6):.2f} tok/s ({steady_ms:.1f} ms/tok)", flush=True)
    ple_table.close()


if __name__ == "__main__":
    main()
