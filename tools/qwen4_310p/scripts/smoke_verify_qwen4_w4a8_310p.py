#!/usr/bin/env python3
"""Layer-0 Qwen4-35B-A3B 310P W4A8 operator accuracy & speed smoke verification."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from safetensors import safe_open

sys.path.insert(0, "/root/llm/src/ascend310p-llm/tools")
from check_w4_grouped_prefill_310 import signed_nibbles  # noqa: E402
from check_w4_repeatability_310 import native_metadata, native_weight  # noqa: E402

ORIG_DIR = Path("/root/llm/models/qwen4-35b-a3b")
W4A8_DIR = Path("/root/llm/models/qwen4-35b-a3b-w4a8")
LIB_PATH = "/root/llm/build-ascend310p-native/artifacts/qwen36_int4_custom.so"


def load_tensor(model_dir: Path, weight_map: dict[str, str], key: str) -> torch.Tensor:
    with safe_open(str(model_dir / weight_map[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def build_layer0_w4_banks(w4_dir: Path, w4_map: dict[str, str], num_experts: int = 256):
    # Open each unique shard once for fast loading
    shards: dict[str, dict[str, torch.Tensor]] = {}
    needed_files = set()
    for e in range(num_experts):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for suf in ("weight", "weight_scale", "weight_offset"):
                k = f"model.language_model.layers.0.mlp.experts.{e}.{proj}.{suf}"
                needed_files.add(w4_map[k])

    open_files = {fn: safe_open(str(w4_dir / fn), framework="pt", device="cpu") for fn in needed_files}
    try:
        gu_codes, gu_scales, gu_offsets, gu_sums = [], [], [], []
        dn_codes, dn_scales, dn_offsets, dn_sums = [], [], [], []
        for e in range(num_experts):
            # gate_up = cat([gate_proj, up_proj], dim=0) -> [1024, 2048] logical
            parts = []
            for proj in ("gate_proj", "up_proj"):
                ts = []
                for suf in ("weight", "weight_scale", "weight_offset"):
                    k = f"model.language_model.layers.0.mlp.experts.{e}.{proj}.{suf}"
                    ts.append(open_files[w4_map[k]].get_tensor(k))
                parts.append(ts)
            codes, scales, offsets = [torch.cat(col, dim=0) for col in zip(*parts)]
            nat_w, w_sum = native_weight(codes)
            gu_codes.append(nat_w)
            gu_scales.append(native_metadata(scales))
            gu_offsets.append(native_metadata(offsets))
            gu_sums.append(w_sum)

            # down_proj -> [2048, 512] logical
            ts = []
            for suf in ("weight", "weight_scale", "weight_offset"):
                k = f"model.language_model.layers.0.mlp.experts.{e}.down_proj.{suf}"
                ts.append(open_files[w4_map[k]].get_tensor(k))
            codes, scales, offsets = ts
            nat_w, w_sum = native_weight(codes)
            dn_codes.append(nat_w)
            dn_scales.append(native_metadata(scales))
            dn_offsets.append(native_metadata(offsets))
            dn_sums.append(w_sum)
    finally:
        for sf in open_files.values():
            sf.__exit__(None, None, None)

    gu_bank = (
        torch.stack(gu_codes, dim=0).npu(),
        torch.stack(gu_scales, dim=0).npu(),
        torch.stack(gu_offsets, dim=0).npu(),
        torch.stack(gu_sums, dim=0).npu(),
    )
    dn_bank = (
        torch.stack(dn_codes, dim=0).npu(),
        torch.stack(dn_scales, dim=0).npu(),
        torch.stack(dn_offsets, dim=0).npu(),
        torch.stack(dn_sums, dim=0).npu(),
    )
    return gu_bank, dn_bank


def metrics(actual: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    a = actual.float().cpu()
    r = ref.float().cpu()
    diff = a - r
    cos = F.cosine_similarity(a.reshape(1, -1), r.reshape(1, -1)).item()
    rel_l2 = (diff.norm() / (r.norm() + 1e-12)).item()
    return {
        "cos_sim": round(cos, 6),
        "rel_l2": round(rel_l2, 6),
        "max_abs": round(diff.abs().max().item(), 6),
        "mean_abs": round(diff.abs().mean().item(), 6),
    }


def main() -> None:
    torch.manual_seed(20261215)
    torch.ops.load_library(LIB_PATH)
    print(f"Device: {torch.npu.get_device_name(0)}, loaded {LIB_PATH}")

    orig_map = json.loads((ORIG_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    w4_map = json.loads((W4A8_DIR / "model.safetensors.index.json").read_text())["weight_map"]

    # 1. Exact kernel check on expert 0 (gate_up & down) vs INT4xINT8 FP32 golden
    print("\n=== [1] Kernel Numerical Exactness (Expert 0 vs INT4xINT8 Golden) ===")
    for label, projs in (("gate_up", ("gate_proj", "up_proj")), ("down", ("down_proj",))):
        parts = []
        for p in projs:
            ts = [load_tensor(W4A8_DIR, w4_map, f"model.language_model.layers.0.mlp.experts.0.{p}.{s}")
                  for s in ("weight", "weight_scale", "weight_offset")]
            parts.append(ts)
        codes, scales, offsets = [torch.cat(col, dim=0) for col in zip(*parts)]
        w_int4 = signed_nibbles(codes).to(torch.int8)
        n, k = w_int4.shape
        nat_w, w_sum = native_weight(codes)
        bank = (
            nat_w.unsqueeze(0).npu(),
            native_metadata(scales).unsqueeze(0).npu(),
            native_metadata(offsets).unsqueeze(0).npu(),
            w_sum.unsqueeze(0).npu(),
        )
        for m in (1, 16, 128):
            x = (torch.randn(m, k) * 0.2).half().npu()
            packed = torch.ops.qwen36_int4.pack(x)
            lo, hi, ps, _ = [t.cpu() for t in packed]
            a_int8 = (signed_nibbles(lo) + 16 * signed_nibbles(hi) + 8).to(torch.int8)
            act_scale = ps[:, 0, 0].float()
            golden = (a_int8.float() @ w_int4.float().T) * act_scale[:, None] * scales[:, 0].float()[None, :]
            ends = torch.tensor([m], dtype=torch.int64, device="npu:0")
            out = torch.ops.qwen36_int4.matmul(*packed, *bank, ends)
            torch.npu.synchronize()
            m_err = metrics(out, golden)
            print(f"  {label:7s} M={m:3d} ({n}x{k}): {m_err}")

    # 2. Load full Layer-0 (all 256 experts) W4A8 banks & original BF16 weights
    print("\n=== [2] Full Layer-0 (256 experts, top-8 routed) End-to-End Accuracy & Speed ===")
    t0 = time.perf_counter()
    gu_bank, dn_bank = build_layer0_w4_banks(W4A8_DIR, w4_map, num_experts=256)
    torch.npu.synchronize()
    w4_bytes = sum(t.numel() * t.element_size() for t in (*gu_bank, *dn_bank))
    print(f"  Loaded 256 W4A8 experts to npu:0 in {time.perf_counter()-t0:.2f}s | HBM={w4_bytes/1024**2:.1f} MiB")

    orig_gu = load_tensor(ORIG_DIR, orig_map, "model.language_model.layers.0.mlp.experts.gate_up_proj")  # [256, 1024, 2048]
    orig_dn = load_tensor(ORIG_DIR, orig_map, "model.language_model.layers.0.mlp.experts.down_proj")     # [256, 2048, 512]
    router_w = load_tensor(ORIG_DIR, orig_map, "model.language_model.layers.0.mlp.gate.weight").float()  # [256, 2048]
    fp16_bytes = (orig_gu.numel() + orig_dn.numel()) * 2
    print(f"  Original BF16/FP16 256 experts size: {fp16_bytes/1024**2:.1f} MiB (compression: {fp16_bytes/w4_bytes:.2f}x)")

    # Keep FP16 weights on NPU for latency comparison
    fp16_gu_npu = orig_gu.half().npu()
    fp16_dn_npu = orig_dn.half().npu()
    router_npu = router_w.half().npu()
    torch.npu.synchronize()

    num_experts = 256
    top_k = 8

    for m in (1, 8, 32, 128, 512):
        x_cpu = torch.randn(m, 2048, dtype=torch.float32) * 0.2
        x_npu = x_cpu.half().npu()

        # Real router top-8 (normalize topk softmax as in Qwen MoE)
        logits = x_cpu @ router_w.T
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

        # Prepare grouped token dispatch on NPU (sorted by expert id 0..255)
        flat_e = topk_idx.reshape(-1)
        flat_tok = torch.arange(m).repeat_interleave(top_k)
        flat_w = topk_w.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        sorted_tok_cpu = flat_tok[order]
        sorted_w_cpu = flat_w[order]
        sorted_tok = sorted_tok_cpu.npu()
        sorted_w = sorted_w_cpu.half().npu()
        counts = torch.bincount(sorted_e, minlength=num_experts)
        group_ends_cpu = torch.cumsum(counts, dim=0)
        group_ends = group_ends_cpu.to(torch.int64).npu()

        # Fast grouped CPU FP32 reference from original BF16 weights
        x_g_cpu = x_cpu.index_select(0, sorted_tok_cpu)
        out_g_cpu = torch.empty_like(x_g_cpu)
        prev = 0
        for e_id, end in enumerate(group_ends_cpu.tolist()):
            if end == prev:
                continue
            gu = x_g_cpu[prev:end] @ orig_gu[e_id].float().T
            g, u = gu.chunk(2, dim=-1)
            out_g_cpu[prev:end] = (F.silu(g) * u) @ orig_dn[e_id].float().T
            prev = end
        ref_out = torch.zeros(m, 2048, dtype=torch.float32)
        ref_out.index_add_(0, sorted_tok_cpu, out_g_cpu * sorted_w_cpu.unsqueeze(-1))

        def run_w4a8():
            x_g = x_npu.index_select(0, sorted_tok)
            p_in = torch.ops.qwen36_int4.pack(x_g)
            gu_out = torch.ops.qwen36_int4.matmul(*p_in, *gu_bank, group_ends)
            if gu_out.shape[0] <= 128:
                p_mid = torch.ops.qwen36_int4.swiglu_pack(gu_out)
            else:
                g, u = gu_out.chunk(2, dim=-1)
                p_mid = torch.ops.qwen36_int4.pack((F.silu(g) * u).contiguous())
            dn_out = torch.ops.qwen36_int4.matmul(*p_mid, *dn_bank, group_ends)
            out = torch.zeros_like(x_npu)
            out.index_add_(0, sorted_tok, dn_out * sorted_w.unsqueeze(-1))
            return out

        def run_fp16_ref_npu():
            # Per-active-expert FP16 matmul baseline on NPU
            x_g = x_npu.index_select(0, sorted_tok)
            out_g = torch.empty_like(x_g)
            ends_cpu = group_ends.cpu().tolist()
            prev = 0
            for e_id, end in enumerate(ends_cpu):
                if end == prev:
                    continue
                seg = x_g[prev:end]
                gu = seg @ fp16_gu_npu[e_id].T
                g, u = gu.chunk(2, dim=-1)
                act = F.silu(g) * u
                out_g[prev:end] = act @ fp16_dn_npu[e_id].T
                prev = end
            out = torch.zeros_like(x_npu)
            out.index_add_(0, sorted_tok, out_g * sorted_w.unsqueeze(-1))
            return out

        # Accuracy check
        w4_out = run_w4a8()
        fp16_out = run_fp16_ref_npu()
        torch.npu.synchronize()
        acc_w4 = metrics(w4_out, ref_out)
        acc_fp16 = metrics(fp16_out, ref_out)

        # Speed benchmark (5 warmup + 20 repeats)
        for _ in range(5):
            run_w4a8()
        torch.npu.synchronize()
        w4_times = []
        for _ in range(20):
            ts = time.perf_counter()
            run_w4a8()
            torch.npu.synchronize()
            w4_times.append((time.perf_counter() - ts) * 1000.0)

        for _ in range(3):
            run_fp16_ref_npu()
        torch.npu.synchronize()
        fp16_times = []
        for _ in range(10):
            ts = time.perf_counter()
            run_fp16_ref_npu()
            torch.npu.synchronize()
            fp16_times.append((time.perf_counter() - ts) * 1000.0)

        w4_ms = median(w4_times)
        fp16_ms = median(fp16_times)
        print(
            f"  M={m:3d} (active_exps={int((counts>0).sum()):3d}) | "
            f"W4A8: {w4_ms:6.2f} ms (cos={acc_w4['cos_sim']:.5f}, rel_l2={acc_w4['rel_l2']:.4f}) | "
            f"FP16-loop: {fp16_ms:6.2f} ms (cos={acc_fp16['cos_sim']:.5f}) | "
            f"speedup={fp16_ms/w4_ms:.2f}x"
        )


if __name__ == "__main__":
    main()
