# Qwen4-35B-A3B W4A8 Support for Ascend Atlas 310P3 (`vllm-ascend310p`)

This directory contains the Ascend Atlas 310P3 (`AscendDeviceType._310P`) runtime patch layer and tooling for running **Qwen4-35B-A3B W4A8** on top of `vllm-project/vllm-ascend`.

## Contents

- `qwen4_310p_patch.py` — Non-invasive runtime patch adapting `AscendQwen4ExpForConditionalGeneration`, `AscendQwen4ExpMTP`, & `NPUModelRunner310V2` for Atlas 310P3:
  - Integrates `ascend310p-llm` `W4SparseMoE` and native INT4 custom ops (`qwen36_int4_custom.so` / `custom_transformer` OPP), plus `FRACTAL_NZ` (format `29`) casting for dense 2D FP16 weights (`lm_head`, MoE `gate`/`shared_*`, HC linear weights).
  - Optional selective `W8A8_DYNAMIC` (`QWEN4_310P_DENSE_W8A8=1`, default `"0"`): load-time symmetric INT8 NZ (`format=29`) quantization for large dense projections (`lm_head`, GDN `in_proj*`, QSA `qkv_proj`) using `torch_npu.npu_dynamic_quant` + `torch_npu.npu_quant_matmul`, reducing latency and saving ~1.1 GiB HBM.
  - Native **MTP (`method="mtp"`, `K=1..3`)** speculative decoding support: clears `engram_config=None` on draft config, enables `W4SparseMoE` + FP16 HC + weight loader on `AscendQwen4ExpMTP`, generalizes `_dispatch_qsa_310p` to `q_len = K + 1` verify batches inside `ACLGraph`, and eliminates `_postprocess_state_310p` NPU stream syncs (`K=0` no-op; `K>=1` pinned CPU mirror + async copy).
  - Enforces FP16 for HyperConnection (`AscendTextGatedResidual`), QSA parameters, and KV caches (310P3 has no BF16), while keeping HyperConnection math (`grouped_gemma_rmsnorm`, `hc_silu`, `hc_gate_mix`, `hc_combine`) in FP32 for lossless precision.
  - Replaces A3/A5 Triton & `aclnnTextGatedResidual` ops (HC, PLE, QSA, Sampler) with 310P-compatible ops, zero-sync `O(n)` `npu_scatter_nd_update_` / `backing_2d.index_select` for strided KV & GDN pools, exception-free `AscendRotaryEmbedding310` forward, bypassed A2/A3 `QSAIndexerMetadataBuilder` / `Qwen4ExpPreparedInputAdapter` overhead, zero-transpose `Hkv=1` (`TP=2`) & per-head BMM QSA decode, and capture-safe `ACLGraph` `FULL_DECODE_ONLY` paths (including hoisted CPU PLE staging + ETP `all_reduce`).
- `sitecustomize.py` — Auto-applies `qwen4_310p_patch.apply_patch()` in parent & worker processes when `QWEN4_310P_W4A8_PATCH=1` and `PYTHONPATH` includes this directory.
- `smoke_vllm_offline.py` — Single-card (`npu:0`) 40-layer offline `vllm.LLM` smoke test.
- `start_serve_tp2_pareto.sh` — Self-contained `TP=2 + MTP K=1 + W8A8_DYNAMIC + ACLGraph [2, 8]` OpenAI `vllm serve` launcher (includes `--trust-remote-code` for native Qwen4 chat rendering and `--compilation-config '{"mode": 0, ...}'`).
- `scripts/`:
  - `convert_qwen4_w4a8.py` — Full 40-layer Qwen4-35B-A3B W4A8 checkpoint + sidecar converter (pass `--include-mtp --keep-aux` when including `mtp.layers.0` weights).
  - `smoke_verify_qwen4_w4a8_310p.py` — Single-layer 310P W4A8 operator accuracy/speed smoke test.
  - `run_qwen4_w4a8_310p_eager.py` — Standalone 40-layer eager W4A8 inference runner on 310P3.
  - `convert_qwen4_gguf.py` — `llama.cpp` GGUF conversion helper.

## Verified Launch Configurations (40-Layer Qwen4-35B-A3B W4A8)

### Common Environment Setup

```bash
source /usr/local/Ascend/cann-9.3.0-beta.2/set_env.sh
export LD_LIBRARY_PATH="/root/llm/src/vllm-ascend/vllm_ascend:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="/root/llm/build-ascend310p-native/artifacts/opp/vendors/custom_transformer:/root/llm/src/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer:${ASCEND_CUSTOM_OPP_PATH:-}"
export PYTHONPATH="/root/llm/src/vllm-ascend310p:/root/llm/src/vllm-ascend310p/tools/qwen4_310p:${PYTHONPATH:-}"
export QWEN4_310P_W4A8_PATCH=1
export QWEN4_310P_DENSE_W8A8=1   # Set "0" for strict lossless FP16 dense projections
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export TASK_QUEUE_ENABLE=1        # Required for NPUGraph/ACLGraph capture (use 2 only for enforce_eager=True)
```

### 1. Single-Card `TP=1` + `ACLGraph`

- Base (`K=0`): `VLLM_ENABLE_V1_MULTIPROCESSING=0`, `ASCEND_RT_VISIBLE_DEVICES=0`, `enforce_eager=False`, `compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]}`.
- Native MTP-3 (`K=3`, peak single-card throughput): use MTP checkpoint (`/root/llm/models/qwen4-35b-a3b-w4a8-mtp`), add `speculative_config={"method": "mtp", "num_speculative_tokens": 3}`, `cudagraph_capture_sizes=[1, 2, 3, 4, 8, 16]` (covers `B=1 -> 4` verify, `B=4 -> 16` verify, and draft sizes).

### 2. Dual-Chip Atlas 300I Duo `TP=2` + `ACLGraph`

Set `VLLM_ENABLE_V1_MULTIPROCESSING=1`, `ASCEND_RT_VISIBLE_DEVICES=0,1`, `tensor_parallel_size=2`, `enforce_eager=False`:
- **Base (`K=0`)**: `cudagraph_capture_sizes=[1, 4]`
- **Pareto (`MTP K=1`, balanced 1-stream + `Batch=4` + `96K` KV)**: `speculative_config={"method": "mtp", "num_speculative_tokens": 1}`, `cudagraph_capture_sizes=[2, 8]` (covers `B=1 -> 2` and `B=4 -> 8` verify).
- **Max 1-stream (`MTP K=3`)**: `speculative_config={"method": "mtp", "num_speculative_tokens": 3}`, `cudagraph_capture_sizes=[1, 4]` (optimizes `B=1 -> 4` verify; `Batch=4` falls back to eager).
- **Driver event limit note (`TP=2`)**: Each 40-layer `TP=2` graph captures ~81 HCCL `all_reduce` collectives; on Atlas 310P3, 3+ captured graphs (`[1, 4, 8]` / `[1, 2, 4, 8]`) exhaust driver event / IPC notify resources (`ErrCode=207007`). Keep `cudagraph_capture_sizes` to 2 sizes on `TP=2`.

### 3. Online OpenAI Serving (`vllm serve`, `TP=2` Pareto)

Launch the persistent OpenAI-compatible HTTP service (`/v1/completions` and `/v1/chat/completions`) via `tools/qwen4_310p/start_serve_tp2_pareto.sh`:

```bash
bash tools/qwen4_310p/start_serve_tp2_pareto.sh
```

Key CLI flags on `vllm==0.34.0`:
- `--compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [2, 8]}'` (`"mode": 0` disables TorchDynamo `VLLM_COMPILE` while keeping `ACLGraph` active).
- `--trust-remote-code` (required so `Qwen4Tokenizer` loads `tokenization_qwen4.py` for `/v1/chat/completions` native chat rendering).
- `--speculative-config '{"method": "mtp", "num_speculative_tokens": 1}'`, `--language-model-only`, `--no-enable-prefix-caching`, `--max-num-seqs 8`, `--max-num-batched-tokens 2048`, `--gpu-memory-utilization 0.85`.

### MTP Checkpoint Preparation

To add quantized `mtp.layers.0` weights without re-converting all 40 main layers:
- Either convert cleanly with `scripts/convert_qwen4_w4a8.py --include-mtp --keep-aux`, **or**
- Build a symlinked directory (e.g. `/root/llm/models/qwen4-35b-a3b-w4a8-mtp`) symlinking existing `qwen4-35b-a3b-w4a8` shards, converting only `mtp.layers.0.mlp.experts.*` into a ~419 MB `mtp.w4a8.safetensors` sidecar, and merging the 29 dense `mtp.*` entries from the base checkpoint's `model.safetensors.index.json`.

## Verified Benchmark Progression (40 Layers, `max_model_len=4096`)

| Stage / Configuration | Steady 1-Stream (`p2_64` / `p2_128`) | Steady 1-Stream (`code_py`) | Concurrent `Batch=4` Agg. | Peak / Working NPU Mem | KV Cache Tokens |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B0 (`TP=1`, Eager, `7983786`)** | `2.950 tok/s` (`339.0ms`) | — | `10.708 tok/s` | `27,135 MB` alloc | `~38,684` |
| **E3.5 (`TP=1`, ACLGraph `[1,2,4]`, FP16)** | `13.255 tok/s` (`75.4ms`, **4.49×**) | — | `34.073 tok/s` (**3.18×**) | `26,357 MB` alloc | `41,870` |
| **E5 (`TP=1`, +`W8A8_DYNAMIC`)** | `14.878 tok/s` (`67.2ms`, **5.04×**) | — | `36.349 tok/s` (**3.39×**) | `25,194 MB` alloc | `45,966` |
| **E6 (`TP=1`, +`W8A8`, `MTP K=3`)** | `23.675` / `23.470 tok/s` (**8.03×**) | `25.788 tok/s` (**8.74×**) | `46.234 tok/s` (**4.32×**) | — | `17,944` |
| **E6 (`TP=2`, +`W8A8`, `MTP K=1` `[2,8]`)** | `25.771` / `25.915 tok/s` (**8.78×**) | `25.470 tok/s` | `50.829 tok/s` (**4.75×**) | `17,315 MB` (`16.9 GiB`) / chip | `96,413` |
| **E6 (`TP=2`, +`W8A8`, `MTP K=3` `[1,4]`)** | `30.996` / `31.192 tok/s` (**10.57×**) | `34.071 tok/s` (**11.55×**) | `23.670 tok/s` (eager B=4) | `17.51 GiB` / chip | `59,489` |
| **E7 (`TP=1`, `K=0` `[1,2,4]`)** | **`18.936` / `19.034 tok/s`** (**6.45×**) | `19.034 tok/s` | **`42.267 tok/s`** (**3.95×**) | `25,193 MB` alloc | `45,966` |
| **E7 (`TP=1`, `MTP K=3` `[1,2,3,4,8,16]`)** | **`29.946` / `29.652 tok/s`** (**10.15×**) | **`32.102 tok/s`** (**10.88×**) | **`52.283 tok/s`** (**4.88×**) | `25,778 MB` alloc | `17,944` |
| **E7 (`TP=2`, `MTP K=1` `[2,8]`, Pareto)** | **`32.938` / `32.663 tok/s`** (**11.17×**) | `31.637 tok/s` | **`57.668 tok/s`** (**5.39×**) | `17,929 MB` worker / chip | **`96,413`** |
| **E7 (`TP=2`, `MTP K=3` `[1,4]`, Max 1-stream)** | **`40.952` / `42.580 tok/s`** (**14.43×**) | **`45.158 tok/s`** (**15.31×**) | `23.345 tok/s` (eager B=4) | `19,607 / 18,958 MB` `npu-smi` | `59,489` |

### Online HTTP Streaming Concurrency (`vllm serve`, `TP=2` Pareto, `max_tokens=128`)

Measured via isolated `asyncio` + `aiohttp` SSE client against `/v1/chat/completions` (`temperature=0.0`, `stream=True`):

| Concurrency | Waves × Size | `ok / total` | TTFT med / p90 (ms) | TPOT (per-tok ITL) med / p90 (ms) | Per-req Decode / E2E | Aggregate Output | MTP Accepted (`%`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`c = 1`** (`ACLGraph size=2`) | `4 × 1` | `4 / 4` | `545.6 / 557.2` | `30.9 / 32.1` | `32.39 / 28.60 tok/s` | `28.57 tok/s` | `232 / 279` (`83.2%`) |
| **`c = 2`** (Eager) | `2 × 2` | `4 / 4` | `873.3 / 1249.9` | `45.4 / 48.8` | `22.11 / 19.16 tok/s` | `38.12 tok/s` | `233 / 278` (`83.8%`) |
| **`c = 4`** (`ACLGraph size=8`) | `3 × 4` | `12 / 12` | `1062.2 / 1399.0` | `44.2 / 49.3` | `22.65 / 18.89 tok/s` | **`74.08 tok/s`** | `692 / 839` (`82.5%`) |
| **`c = 8`** (Saturation / Eager) | `2 × 8` | **`16 / 16`** | `1214.5 / 1747.7` | `218.6 / 223.0` | `4.57 / 4.34 tok/s` | `34.68 tok/s` | `917 / 1121` (`81.8%`) |

Peak `npu-smi` HBM during `c=4`/`c=8`: `19,662 / 44,278 MB` (Chip 0, `79-80°C`), `19,015 / 43,693 MB` (Chip 1, `79°C`), `96,413` KV cache tokens.

## Rollback

- **Disable dense W8A8 at runtime**: `export QWEN4_310P_DENSE_W8A8=0` (default).
- **Disable MTP / ACLGraph at runtime**: Omit `speculative_config` and/or pass `enforce_eager=True` (`TASK_QUEUE_ENABLE=2`).
- **Revert to previous commits**:
  ```bash
  git -C /root/llm/src/vllm-ascend310p checkout c3f47d9 -- tools/qwen4_310p/qwen4_310p_patch.py tools/qwen4_310p/README.md
  # or baseline E0:
  git -C /root/llm/src/vllm-ascend310p checkout 7983786 -- tools/qwen4_310p/qwen4_310p_patch.py tools/qwen4_310p/README.md
  ```
