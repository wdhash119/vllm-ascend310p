# Qwen4-35B-A3B W4A8 Support for Ascend Atlas 310P3 (`vllm-ascend310p`)

This directory contains the Ascend Atlas 310P3 (`AscendDeviceType._310P`) runtime patch layer and tooling for running **Qwen4-35B-A3B W4A8** on top of `vllm-project/vllm-ascend`.

## Contents

- `qwen4_310p_patch.py` — Non-invasive runtime patch adapting `AscendQwen4ExpForConditionalGeneration` & `NPUModelRunner310V2` for Atlas 310P3:
  - Integrates `ascend310p-llm` `W4SparseMoE` and native INT4 custom ops (`qwen36_int4_custom.so` / `custom_transformer` OPP), plus `FRACTAL_NZ` (format `29`) casting for dense 2D FP16 weights (`lm_head`, MoE `gate`/`shared_*`, HC linear weights).
  - Enforces FP16 for HyperConnection (`AscendTextGatedResidual`), QSA parameters, and KV caches (310P3 has no BF16), while keeping HyperConnection math (`grouped_gemma_rmsnorm`, `hc_silu`, `hc_gate_mix`, `hc_combine`) in FP32 for lossless precision.
  - Replaces A3/A5 Triton & `aclnnTextGatedResidual` ops (HC, PLE, QSA, Sampler) with 310P-compatible ops, zero-sync `O(n)` `npu_scatter_nd_update_` / `backing_2d.index_select` for strided KV & GDN pools, exception-free `AscendRotaryEmbedding310` forward, and capture-safe decode paths (`ACLGraph` `FULL_DECODE_ONLY`, including hoisted CPU PLE staging + ETP `all_reduce`).
  - Adapts `NPUModelRunner310V2` / `AscendQwen4ExpModelState` for Qwen4's 6-group hybrid ND KV cache, MRoPE cos/sin slices, and ACLGraph input buffer refresh.
- `sitecustomize.py` — Auto-applies `qwen4_310p_patch.apply_patch()` in parent & worker processes when `QWEN4_310P_W4A8_PATCH=1` and `PYTHONPATH` includes this directory.
- `smoke_vllm_offline.py` — Single-card (`npu:0`) 40-layer offline `vllm.LLM` smoke test.
- `scripts/`:
  - `convert_qwen4_w4a8.py` — Full 40-layer Qwen4-35B-A3B W4A8 checkpoint + sidecar converter.
  - `smoke_verify_qwen4_w4a8_310p.py` — Single-layer 310P W4A8 operator accuracy/speed smoke test.
  - `run_qwen4_w4a8_310p_eager.py` — Standalone 40-layer eager W4A8 inference runner on 310P3.
  - `convert_qwen4_gguf.py` — `llama.cpp` GGUF conversion helper.

## Verified Launch Configurations (Full 40-Layer Qwen4-35B-A3B W4A8)

### 1. Single-Card `TP=1` + `ACLGraph` (`FULL_DECODE_ONLY`)

```bash
source /usr/local/Ascend/cann-9.3.0-beta.2/set_env.sh
export LD_LIBRARY_PATH="/root/llm/src/vllm-ascend/vllm_ascend:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="/root/llm/build-ascend310p-native/artifacts/opp/vendors/custom_transformer:/root/llm/src/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer:${ASCEND_CUSTOM_OPP_PATH:-}"
export PYTHONPATH="/root/llm/src/vllm-ascend310p:/root/llm/src/vllm-ascend310p/tools/qwen4_310p:${PYTHONPATH:-}"
export QWEN4_310P_W4A8_PATCH=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export ASCEND_RT_VISIBLE_DEVICES=0
export TASK_QUEUE_ENABLE=1   # Required for NPUGraph/ACLGraph capture (use 2 only for enforce_eager=True)
```

Python `LLM(...)` / `compilation_config` flags:
- `enforce_eager=False`
- `compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]}`

### 2. Dual-Chip Atlas 300I Duo `TP=2` + `ACLGraph` (`FULL_DECODE_ONLY`)

```bash
source /usr/local/Ascend/cann-9.3.0-beta.2/set_env.sh
export LD_LIBRARY_PATH="/root/llm/src/vllm-ascend/vllm_ascend:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="/root/llm/build-ascend310p-native/artifacts/opp/vendors/custom_transformer:/root/llm/src/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer:${ASCEND_CUSTOM_OPP_PATH:-}"
export PYTHONPATH="/root/llm/src/vllm-ascend310p:/root/llm/src/vllm-ascend310p/tools/qwen4_310p:${PYTHONPATH:-}"
export QWEN4_310P_W4A8_PATCH=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export ASCEND_RT_VISIBLE_DEVICES=0,1
export TASK_QUEUE_ENABLE=1   # Required for NPUGraph/ACLGraph capture
```

Python `LLM(...)` / `compilation_config` flags:
- `tensor_parallel_size=2`
- `enforce_eager=False`
- `compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 4]}`
  - **Note on `TP=2` capture sizes**: Each 40-layer `TP=2` graph captures ~81 HCCL `all_reduce` collectives; on Atlas 310P3, 3+ captured graphs (`[1, 4, 8]` / `[1, 2, 4, 8]`) exhaust hardware driver event / IPC notify resources (`ErrCode=207007: no event resource`). Keep `cudagraph_capture_sizes` to 2 sizes (e.g., `[1, 4]`) on `TP=2`.

## Verified Benchmark Summary (40 Layers, `max_model_len=4096`)

| Configuration | Steady Decode (`p2`, `max_tokens=64`) | Concurrent `Batch=4` Agg. | Peak / Working NPU Mem | KV Cache Tokens |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline (`TP=1`, Eager, `7983786`)** | `2.950 tok/s` (`339.01 ms/step`) | `10.708 tok/s` | `27,135 MB` allocated | `~38,684` |
| **`TP=1 + ACLGraph ([1, 2, 4])` (E3.5)** | **`13.255 tok/s`** (`75.44 ms/step`, **4.49×**) | **`34.073 tok/s`** (**3.18×**) | `26,357 MB` allocated | `41,870` |
| **`TP=2 + ACLGraph ([1, 4])` (E4)** | **`16.546 tok/s`** (`60.44 ms/step`, **5.61×**) | **`42.436 tok/s`** (**3.96×**) | **`17,892 MB` (`17.47 GiB`) / chip** | **`144,725` (`35.33×` @ 4k)** |

## Rollback

- **Disable ACLGraph at runtime**: Pass `enforce_eager=True` (optionally with `TASK_QUEUE_ENABLE=2`).
- **Revert patch file completely**:
  ```bash
  git -C /root/llm/src/vllm-ascend310p checkout 7983786 -- tools/qwen4_310p/qwen4_310p_patch.py tools/qwen4_310p/README.md
  ```
