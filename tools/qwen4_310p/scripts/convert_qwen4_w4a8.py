#!/usr/bin/env python3
"""Convert Qwen4-35B-A3B routed experts to 310P W4A8 (ModelSlim SSZ) and assemble hybrid dir."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch
from safetensors import safe_open
from safetensors.torch import save_file

TOOLS_DIR = Path("/root/llm/src/ascend310p-llm/tools")
sys.path.insert(0, str(TOOLS_DIR))
from modelslim_ssz_adapter import quantize_modelslim_ssz  # noqa: E402

MAIN_EXPERT_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$"
)
MTP_EXPERT_RE = re.compile(
    r"^mtp\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$"
)


def pack_signed_int4(q: torch.Tensor) -> torch.Tensor:
    if q.ndim != 2 or q.shape[1] % 2 or q.min() < -8 or q.max() > 7:
        raise ValueError(f"Invalid INT4 tensor {tuple(q.shape)}: [{q.min().item()}, {q.max().item()}]")
    u = q.to(torch.int16)
    return ((u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)).to(torch.int8).contiguous()


def _worker_init(threads_per_worker: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
    os.environ["MKL_NUM_THREADS"] = str(threads_per_worker)
    torch.set_num_threads(threads_per_worker)


def _quantize_chunk(
    args: tuple[str, str, int, torch.Tensor, int | None]
) -> list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]]:
    prefix, proj_name, start_idx, chunk, steps = args
    results: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for offset_idx, mat in enumerate(chunk):
        expert_idx = start_idx + offset_idx
        q, scale, offset = quantize_modelslim_ssz(mat.to(torch.float32), groupwise=False, steps=steps)
        name = f"{prefix}.mlp.experts.{expert_idx}.{proj_name}"
        results.append((name, pack_signed_int4(q), scale.contiguous(), offset.contiguous()))
    return results


def quantize_expert_bank(
    prefix: str,
    key: str,
    weight: torch.Tensor,
    out_tensors: dict[str, torch.Tensor],
    steps: int | None,
    executor: ProcessPoolExecutor | None = None,
    chunk_size: int = 8,
) -> int:
    if key.endswith("gate_up_proj"):
        mid = weight.shape[1] // 2
        projs = (("gate_proj", weight[:, :mid]), ("up_proj", weight[:, mid:]))
    else:
        projs = (("down_proj", weight),)

    proj_count = 0
    if executor is None:
        for proj_name, bank in projs:
            for expert_idx, mat in enumerate(bank):
                q, scale, offset = quantize_modelslim_ssz(mat.to(torch.float32), groupwise=False, steps=steps)
                name = f"{prefix}.mlp.experts.{expert_idx}.{proj_name}"
                out_tensors[f"{name}.weight"] = pack_signed_int4(q)
                out_tensors[f"{name}.weight_scale"] = scale.contiguous()
                out_tensors[f"{name}.weight_offset"] = offset.contiguous()
                proj_count += 1
        return proj_count

    tasks = []
    for proj_name, bank in projs:
        n_exp = bank.shape[0]
        for start in range(0, n_exp, chunk_size):
            tasks.append((prefix, proj_name, start, bank[start : start + chunk_size].contiguous(), steps))

    for batch in executor.map(_quantize_chunk, tasks):
        for name, packed, scale, offset in batch:
            out_tensors[f"{name}.weight"] = packed
            out_tensors[f"{name}.weight_scale"] = scale
            out_tensors[f"{name}.weight_offset"] = offset
            proj_count += 1
    return proj_count


def parse_layers(spec: str | None, total_layers: int) -> set[int]:
    if not spec:
        return set(range(total_layers))
    selected: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = map(int, part.split("-", 1))
            selected.update(range(lo, hi + 1))
        else:
            selected.add(int(part))
    return selected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("/root/llm/models/qwen4-35b-a3b"))
    ap.add_argument("--sidecar-dir", type=Path, required=True)
    ap.add_argument("--hybrid-dir", type=Path, required=True)
    ap.add_argument("--layers", type=str, default=None, help="Subset e.g. '0' or '0-3' for smoke test")
    ap.add_argument("--include-mtp", action="store_true", help="Also quantize mtp.layers.0 experts")
    ap.add_argument("--keep-aux", action="store_true", help="Keep vision/mtp keys in hybrid index")
    ap.add_argument("--steps", type=int, default=None, help="Optional SSZ search steps override")
    ap.add_argument("--workers", type=int, default=1, help="Parallel CPU worker processes (e.g. 32 on 96-core host)")
    ap.add_argument("--threads-per-worker", type=int, default=2, help="PyTorch CPU threads per worker process")
    ap.add_argument("--chunk-size", type=int, default=8, help="Experts per worker task")
    args = ap.parse_args()

    t_start = time.perf_counter()
    src = args.input.resolve()
    sidecar = args.sidecar_dir.resolve()
    hybrid = args.hybrid_dir.resolve()
    sidecar.mkdir(parents=True, exist_ok=True)
    hybrid.mkdir(parents=True, exist_ok=True)

    config = json.loads((src / "config.json").read_text())
    text_cfg = config.get("text_config", config)
    target_layers = parse_layers(args.layers, int(text_cfg["num_hidden_layers"]))

    manifest_files = []
    quantized_source_keys: set[str] = set()
    total_projs = 0

    executor: ProcessPoolExecutor | None = None
    if args.workers > 1:
        executor = ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_worker_init,
            initargs=(args.threads_per_worker,),
        )
    else:
        torch.set_num_threads(max(1, args.threads_per_worker))

    try:
        for shard in sorted(src.glob("*.safetensors")):
            out_tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                for key in f.keys():
                    m_main = MAIN_EXPERT_RE.fullmatch(key)
                    m_mtp = MTP_EXPERT_RE.fullmatch(key) if args.include_mtp else None
                    if m_main and int(m_main.group(1)) in target_layers:
                        prefix = f"model.language_model.layers.{int(m_main.group(1))}"
                    elif m_mtp:
                        prefix = f"mtp.layers.{int(m_mtp.group(1))}"
                    else:
                        continue
                    t_key = time.perf_counter()
                    added = quantize_expert_bank(
                        prefix, key, f.get_tensor(key), out_tensors, args.steps,
                        executor=executor, chunk_size=args.chunk_size,
                    )
                    total_projs += added
                    quantized_source_keys.add(key)
                    print(
                        json.dumps({
                            "shard": shard.name,
                            "key": key,
                            "projs": added,
                            "sec": round(time.perf_counter() - t_key, 2),
                        }),
                        flush=True,
                    )

            if out_tensors:
                out_path = sidecar / f"{shard.stem}.w4a8.safetensors"
                save_file(out_tensors, str(out_path), metadata={"format": "qwen36_modelslim_ssz_w4a8_v1", "source": shard.name})
                manifest_files.append({"source": shard.name, "output": out_path.name, "tensors": len(out_tensors)})
                print(json.dumps({"saved": out_path.name, "tensors": len(out_tensors), "MiB": round(out_path.stat().st_size / 1024**2, 1)}), flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    expected_projs = len(target_layers) * int(text_cfg["num_experts"]) * 3 + (int(text_cfg["num_experts"]) * 3 if args.include_mtp else 0)
    if total_projs != expected_projs:
        raise RuntimeError(f"Projection count mismatch: got {total_projs}, expected {expected_projs}")

    quant_meta = {
        "format": "qwen36_modelslim_ssz_w4a8_v1",
        "bits": 4,
        "symmetric": True,
        "packing": "signed_int4_low_nibble_first_in_axis",
        "scale_dtype": "float16",
        "offset_dtype": "float16",
        "backend": "cube_310_int4_a8_modelslim",
        "activation_quantization": "int8_per_token",
        "group_size": 128,
        "scale_layout": "per_output_channel_repeated_g128",
        "source_expert_layout": "qwen4_packed_gate_up_down",
        "expert_projection_count": total_projs,
        "files": manifest_files,
    }
    (sidecar / "qwen4_modelslim_w4a8_metadata.json").write_text(json.dumps(quant_meta, indent=2) + "\n")

    for item in src.iterdir():
        if item.name in {"config.json", "model.safetensors.index.json", "manifest.json"} or not item.is_file():
            continue
        dst_link = hybrid / item.name
        if dst_link.exists() or dst_link.is_symlink():
            dst_link.unlink()
        os.symlink(item, dst_link)

    src_index = json.loads((src / "model.safetensors.index.json").read_text())
    new_weight_map: dict[str, str] = {}
    for k, v in src_index["weight_map"].items():
        if k in quantized_source_keys:
            continue
        if not args.keep_aux and (k.startswith("model.visual.") or k.startswith("visual.") or k.startswith("mtp.")):
            continue
        new_weight_map[k] = v

    for sc_file in sorted(sidecar.glob("*.w4a8.safetensors")):
        dst_link = hybrid / sc_file.name
        if dst_link.exists() or dst_link.is_symlink():
            dst_link.unlink()
        os.symlink(sc_file, dst_link)
        with safe_open(str(sc_file), framework="pt", device="cpu") as f:
            for k in f.keys():
                new_weight_map[k] = sc_file.name

    (hybrid / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"format": "qwen4_modelslim_ssz_w4a8_hybrid_v1"}, "weight_map": dict(sorted(new_weight_map.items()))}, indent=2) + "\n"
    )
    config.setdefault("text_config", {})["ascend_expert_quantization"] = {
        k: v for k, v in quant_meta.items() if k not in {"files", "expert_projection_count"}
    }
    (hybrid / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps({
        "hybrid_dir": str(hybrid),
        "total_indexed_tensors": len(new_weight_map),
        "quantized_projections": total_projs,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
