#!/usr/bin/env bash
set -euo pipefail

# Example:
#   MODEL_PATH=/trainer_env/ruoyu/model/Intern-S1-mini \
#   TENSOR_PARALLEL_SIZE=4 \
#   bash bash ./examples/union_pay/vllm_server/vllm_start_single.sh\


MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen3-8B"}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-"local-model"}
HOST=${HOST:-"0.0.0.0"}
PORT=${PORT:-8455}
DEVICE=${DEVICE:-"npu"}

TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-1}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.90}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-2048}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-32768}
DTYPE=${DTYPE:-"bfloat16"}
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-"true"}
ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-"7"}
TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1}
HCCL_ASYNC_ERROR_HANDLING=${HCCL_ASYNC_ERROR_HANDLING:-0}
HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-3600}
HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-3600}

# Optional NPU/CUDA-related env passthrough.
export VLLM_USE_V1=${VLLM_USE_V1:-1}
export ASCEND_RT_VISIBLE_DEVICES
export TASK_QUEUE_ENABLE
export HCCL_ASYNC_ERROR_HANDLING
export HCCL_EXEC_TIMEOUT
export HCCL_CONNECT_TIMEOUT
export ASCEND_RT_GRAPH_MODE=${ASCEND_RT_GRAPH_MODE:-1}

echo "Starting vLLM OpenAI server..."
echo "MODEL_PATH=${MODEL_PATH}"
echo "SERVED_MODEL_NAME=${SERVED_MODEL_NAME}"
echo "HOST=${HOST}, PORT=${PORT}, TP=${TENSOR_PARALLEL_SIZE}, DEVICE=${DEVICE}"
echo "ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES}"

CMD=(
  python3 -m vllm.entrypoints.openai.api_server
  --model "${MODEL_PATH}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --dtype "${DTYPE}"
  --trust-remote-code "${TRUST_REMOTE_CODE}"
)

"${CMD[@]}"