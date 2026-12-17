#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

source /usr/local/Ascend/cann-9.3.0-beta.2/set_env.sh
export LD_LIBRARY_PATH="/root/llm/src/vllm-ascend/vllm_ascend:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="/root/llm/build-ascend310p-native/artifacts/opp/vendors/custom_transformer:/root/llm/src/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer:${ASCEND_CUSTOM_OPP_PATH:-}"
export PYTHONPATH="${REPO_ROOT}:${SCRIPT_DIR}:${PYTHONPATH:-}"
export QWEN4_310P_W4A8_PATCH=1
export QWEN4_310P_DENSE_W8A8="${QWEN4_310P_DENSE_W8A8:-1}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-1}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1}"

exec vllm serve "${MODEL_PATH:-/root/llm/models/qwen4-35b-a3b-w4a8-mtp}" \
  --served-model-name "${SERVED_MODEL_NAME:-qwen4-35b-a3b-w4a8}" \
  --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}" \
  --dtype float16 \
  --tensor-parallel-size 2 \
  --max-model-len 4096 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.85 \
  --language-model-only \
  --no-enable-prefix-caching \
  --trust-remote-code \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 1}' \
  --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [2, 8]}'