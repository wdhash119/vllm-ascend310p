# Qwen4-35B-A3B W4A8 Support for Ascend Atlas 310P3 (`vllm-ascend310p`)

This directory contains the Ascend Atlas 310P3 (`AscendDeviceType._310P`) runtime patch layer and tooling for running **Qwen4-35B-A3B W4A8** on top of `vllm-project/vllm-ascend` (base commit `37e360247`).

## Contents

- `qwen4_310p_patch.py` — Non-invasive runtime patch adapting `AscendQwen4ExpForConditionalGeneration` & `NPUModelRunner310V2` for Atlas 310P3:
  - Integrates `ascend310p-llm` `W4SparseMoE` and native INT4 custom ops (`qwen36_int4_custom.so` / `custom_transformer` OPP).
  - Enforces FP16 for HyperConnection (`AscendTextGatedResidual`), QSA parameters, and KV caches (310P3 has no BF16).
  - Replaces A3/A5 Triton & `aclnnTextGatedResidual` ops (HC, PLE, QSA, Sampler) and uncompiled `_C_ascend` GDN ops with 310P-compatible pure-PyTorch / `Ascend310PSampler` equivalents.
  - Adapts `NPUModelRunner310V2` for Qwen4's 6-group hybrid ND KV cache and MRoPE.
- `sitecustomize.py` — Auto-applies `qwen4_310p_patch.apply_patch()` in parent & worker processes when `QWEN4_310P_W4A8_PATCH=1` and `PYTHONPATH` includes this directory.
- `smoke_vllm_offline.py` — Single-card (`npu:0`) 40-layer offline `vllm.LLM` smoke test.
- `scripts/`:
  - `convert_qwen4_w4a8.py` — Full 40-layer Qwen4-35B-A3B W4A8 checkpoint + sidecar converter.
  - `smoke_verify_qwen4_w4a8_310p.py` — Single-layer 310P W4A8 operator accuracy/speed smoke test.
  - `run_qwen4_w4a8_310p_eager.py` — Standalone 40-layer eager W4A8 inference runner on 310P3.
  - `convert_qwen4_gguf.py` — `llama.cpp` GGUF conversion helper.

## Quick Start (Single Atlas 310P3)

```bash
source /usr/local/Ascend/cann-9.3.0-beta.2/set_env.sh
export LD_LIBRARY_PATH="/root/llm/src/vllm-ascend/vllm_ascend:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="/root/llm/build-ascend310p-native/artifacts/opp/vendors/custom_transformer:/root/llm/src/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer:${ASCEND_CUSTOM_OPP_PATH:-}"
export PYTHONPATH="$(pwd)/tools/qwen4_310p:${PYTHONPATH:-}"
export QWEN4_310P_W4A8_PATCH=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export VLLM_ENABLE_V1_MULTIPROCESSING=0

python tools/qwen4_310p/smoke_vllm_offline.py
```

## Current Status & Next Steps

- **Verified (Full 40-layer Single Atlas 310P3)**:
  - Exact layer-by-layer parity against `scripts/run_qwen4_w4a8_310p_eager.py` across GDN, PLE, QSA, HC, and `W4SparseMoE` (`cos = 0.99977 – 1.00000` on both Prefill and Decode; identical greedy tokens).
  - Compiled & enabled all 5 native 310P AscendC GDN ops (`npu_causal_conv1d_310`, `npu_recurrent_gated_delta_rule_310`, `chunk_gated_delta_rule_fwd_h_vllm`, `chunk_fwd_o_vllm`, `chunk_gated_delta_rule_compute_wy`) with strided-pool contiguous slice wrapping + zero-sync/zero-copy GQA QSA.
  - Throughput: **`2.80 tok/s`** steady-state single-card (`+68%` over `1.67 tok/s` pure-PyTorch fallback; `23.97 GiB` weights, `25.91 GiB` allocated after warmup, `38,684` KV cache tokens).
- **TODO**:
  1. Enable `vllm serve` OpenAI API & dual-card TP2/EP2 serving (expected ~4.5–5.5 tok/s on 2× 310P3).
  2. Explore ACLGraph / NPUGraph capture for decode to further reduce eager launch overhead.
