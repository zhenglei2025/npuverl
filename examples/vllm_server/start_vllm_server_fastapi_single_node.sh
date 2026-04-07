#!/usr/bin/env bash
set -euo pipefail

# Single-node multi-instance vLLM + FastAPI gateway.
# No nginx required.
#
# Example:
#   MODEL_PATH=/trainer_env/ruoyu/model/Intern-S1-mini \
#   DEVICE_GROUPS="0,1;2,3;4,5;6,7" \
#   GATEWAY_PORT=8000 \
#   bash examples/union_pay/vllm_service/start_vllm_server_fastapi_single_node.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen3-8B"}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-"local-model"}
DEVICE=${DEVICE:-"npu"}
DTYPE=${DTYPE:-"bfloat16"}
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-"true"}

DEVICE_GROUPS=${DEVICE_GROUPS:-"0;1;2;3;4;5;6;7"}
WORKER_HOST=${WORKER_HOST:-"127.0.0.1"}
WORKER_PORT_BASE=${WORKER_PORT_BASE:-8100}
TENSOR_PARALLEL_SIZE_PER_WORKER=${TENSOR_PARALLEL_SIZE_PER_WORKER:-0}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.9}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-2048}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-32768}

GATEWAY_HOST=${GATEWAY_HOST:-"0.0.0.0"}
GATEWAY_PORT=${GATEWAY_PORT:-8455}
RUNTIME_DIR=${RUNTIME_DIR:-"/tmp/vllm_fastapi_single"}
STOP_OLD=${STOP_OLD:-"true"}

export VLLM_USE_V1=${VLLM_USE_V1:-1}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1}
export HCCL_ASYNC_ERROR_HANDLING=${HCCL_ASYNC_ERROR_HANDLING:-0}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-3600}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-3600}
export ASCEND_RT_GRAPH_MODE=${ASCEND_RT_GRAPH_MODE:-1}

mkdir -p "${RUNTIME_DIR}"/{logs,pids}

if [[ "${STOP_OLD}" == "true" ]]; then
  pkill -f "vllm_fastapi_gateway:app" >/dev/null 2>&1 || true
  pkill -f "vllm.entrypoints.openai.api_server.*${MODEL_PATH}" >/dev/null 2>&1 || true
fi

IFS=';' read -r -a groups <<< "${DEVICE_GROUPS}"
worker_ports=()
worker_idx=0
for g in "${groups[@]}"; do
  group="$(echo "${g}" | xargs)"
  if [[ -z "${group}" ]]; then
    continue
  fi
  port=$((WORKER_PORT_BASE + worker_idx))
  worker_ports+=("${port}")

  if [[ "${TENSOR_PARALLEL_SIZE_PER_WORKER}" -gt 0 ]]; then
    tp="${TENSOR_PARALLEL_SIZE_PER_WORKER}"
  else
    comma_count=$(awk -F',' '{print NF-1}' <<< "${group}")
    tp=$((comma_count + 1))
  fi

  log_file="${RUNTIME_DIR}/logs/vllm_worker_${worker_idx}.log"
  pid_file="${RUNTIME_DIR}/pids/vllm_worker_${worker_idx}.pid"
  echo "[worker-${worker_idx}] devices=${group}, port=${port}, tp=${tp}"

  (
    export ASCEND_RT_VISIBLE_DEVICES="${group}"
    exec python3 -m vllm.entrypoints.openai.api_server \
      --model "${MODEL_PATH}" \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --host "${WORKER_HOST}" \
      --port "${port}" \
      --tensor-parallel-size "${tp}" \
      --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
      --max-model-len "${MAX_MODEL_LEN}" \
      --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
      --dtype "${DTYPE}" \
      --trust-remote-code "${TRUST_REMOTE_CODE}" \
      >> "${log_file}" 2>&1
  ) &
  echo $! > "${pid_file}"

  worker_idx=$((worker_idx + 1))
done

if [[ "${#worker_ports[@]}" -eq 0 ]]; then
  echo "[ERROR] No worker started. Check DEVICE_GROUPS."
  exit 1
fi

upstreams_csv=""
for p in "${worker_ports[@]}"; do
  if [[ -n "${upstreams_csv}" ]]; then
    upstreams_csv+=","
  fi
  upstreams_csv+="${WORKER_HOST}:${p}"
done

gateway_log="${RUNTIME_DIR}/logs/fastapi_gateway.log"
gateway_pid="${RUNTIME_DIR}/pids/fastapi_gateway.pid"
echo "[gateway] upstreams=${upstreams_csv}"

(
  export UPSTREAMS="${upstreams_csv}"
  exec python3 -m uvicorn \
    "examples.union_pay.vllm_server.vllm_fastapi_gateway:app" \
    --host "${GATEWAY_HOST}" \
    --port "${GATEWAY_PORT}" \
    >> "${gateway_log}" 2>&1
) &
echo $! > "${gateway_pid}"

echo "======================================================"
echo "Single-node vLLM + FastAPI gateway started."
echo "Unified endpoint: http://${GATEWAY_HOST}:${GATEWAY_PORT}/v1/chat/completions"
echo "Workers: ${#worker_ports[@]}, ports: ${worker_ports[*]}"
echo "Runtime dir: ${RUNTIME_DIR}"
echo "Gateway log: ${gateway_log}"
echo "======================================================"