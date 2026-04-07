#!/usr/bin/env bash
set -euo pipefail

# NPU-oriented multi-node vLLM launcher (Ray backend).
# Run this SAME script on every node.
#
# It auto-detects role:
#   - if CURRENT_IP == HEAD_ADDR -> head node (start Ray head + vLLM API)
#   - otherwise -> worker node (join Ray cluster and stay alive)
#
# Required:
#   HEAD_ADDR   e.g. 10.0.0.10
#   NNODES      total nodes, e.g. 2
#
# Optional:
#   SOCKET_IFNAME=fsb_bond1
#   NPUS_PER_NODE=8
#   MODEL_PATH=/trainer_env/ruoyu/model/Intern-S1-mini
#   TP_SIZE=8 PP_SIZE=2
#   API_PORT=8000 RAY_PORT=6789
#
# Eg:
# export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# HEAD_ADDR=<本机IP> \
# NNODES=1 \
# SOCKET_IFNAME=fsb_bond1 \
# NPUS_PER_NODE=8 \
# TP_SIZE=8 \
# PP_SIZE=1 \
# MODEL_PATH=/trainer_env/ruoyu/model/Intern-S1-mini \
# SERVED_MODEL_NAME=intern-s1-mini \
# bash ./examples/union_pay/vllm_server/vllm_start_multi.sh


HEAD_ADDR=${HEAD_ADDR:?Please set HEAD_ADDR, e.g. 10.0.0.10}
NNODES=${NNODES:?Please set NNODES, e.g. 2}

SOCKET_IFNAME=${SOCKET_IFNAME:-"fsb_bond1"}
NPUS_PER_NODE=${NPUS_PER_NODE:-8}

MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen3-8B"}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-"local-model"}
API_HOST=${API_HOST:-"0.0.0.0"}
API_PORT=${API_PORT:-8455}
RAY_PORT=${RAY_PORT:-6789}

TP_SIZE=${TP_SIZE:-1}
PP_SIZE=${PP_SIZE:-1}
DP_SIZE=${DP_SIZE:-1}
DTYPE=${DTYPE:-"bfloat16"}
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-"true"}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.90}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}

GPU_VISIBLE_DEVICES=${GPU_VISIBLE_DEVICES:-"0,1,2,3,4,5,6,7"}
CLEAN_START_RAY=${CLEAN_START_RAY:-"true"}
CLEAR_RAY_TMP=${CLEAR_RAY_TMP:-"false"}
KILL_PYTHON=${KILL_PYTHON:-"false"}
WORKER_WAIT_TIMEOUT_SECS=${WORKER_WAIT_TIMEOUT_SECS:-300}

# NPU common envs
export RAY_DEDUP_LOGS=${RAY_DEDUP_LOGS:-0}
export HYDRA_FULL_ERROR=${HYDRA_FULL_ERROR:-1}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1}
export HCCL_ASYNC_ERROR_HANDLING=${HCCL_ASYNC_ERROR_HANDLING:-0}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-3600}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-3600}
export HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-26000}
export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-"${SOCKET_IFNAME}"}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-"${SOCKET_IFNAME}"}
export VLLM_USE_V1=${VLLM_USE_V1:-1}

if [[ -n "${GPU_VISIBLE_DEVICES}" ]]; then
  export ASCEND_RT_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES}"
  export CUDA_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES}"
fi

get_current_ip() {
  if command -v ip >/dev/null 2>&1; then
    ip -4 addr show "${SOCKET_IFNAME}" | awk '/inet / {print $2}' | cut -d/ -f1 | head -n 1
    return
  fi
  if command -v ifconfig >/dev/null 2>&1; then
    ifconfig "${SOCKET_IFNAME}" | grep -Eo 'inet (addr:)?([0-9]{1,3}\.){3}[0-9]{1,3}' | awk '{print $NF}' | head -n 1
    return
  fi
  echo ""
}

CURRENT_IP=${CURRENT_IP:-$(get_current_ip)}
if [[ -z "${CURRENT_IP}" ]]; then
  echo "Failed to detect CURRENT_IP from interface ${SOCKET_IFNAME}."
  exit 1
fi

echo "========== vLLM Multi-node Ray Launcher (NPU) =========="
echo "HEAD_ADDR=${HEAD_ADDR}, CURRENT_IP=${CURRENT_IP}, SOCKET_IFNAME=${SOCKET_IFNAME}"
echo "NNODES=${NNODES}, NPUS_PER_NODE=${NPUS_PER_NODE}"
echo "MODEL_PATH=${MODEL_PATH}, TP=${TP_SIZE}, PP=${PP_SIZE}, DP=${DP_SIZE}"
echo "API=${API_HOST}:${API_PORT}, RAY_PORT=${RAY_PORT}"

if [[ "${KILL_PYTHON}" == "true" ]]; then
  pkill -9 python || true
fi

if [[ "${CLEAN_START_RAY}" == "true" ]]; then
  ray stop --force || true
fi

if [[ "${CLEAR_RAY_TMP}" == "true" ]]; then
  rm -rf /tmp/ray || true
fi

ulimit -n 32768

if [[ "${HEAD_ADDR}" == "${CURRENT_IP}" ]]; then
  echo "[head] Starting Ray head on ${CURRENT_IP}:${RAY_PORT} ..."
  ray start --head \
    --port="${RAY_PORT}" \
    --dashboard-host="${HEAD_ADDR}" \
    --dashboard-port=8260 \
    --node-ip-address="${CURRENT_IP}" \
    --resources="{\"NPU\": ${NPUS_PER_NODE}}"

  echo "[head] Waiting for ${NNODES} nodes to join..."
  elapsed=0
  while true; do
    ray_status_output=$(ray status || true)
    npu_total=$(echo "${ray_status_output}" | grep -oP '(?<=/)\d+\.\d+(?=\s*NPU)' | head -n 1 || true)
    npu_total_int=$(echo "${npu_total:-0}" | awk '{print int($1)}')
    node_count=$(( npu_total_int / NPUS_PER_NODE ))

    if [[ "${node_count}" -ge "${NNODES}" ]]; then
      echo "[head] Ray cluster ready with ${node_count} nodes (${npu_total_int} NPU)."
      ray status || true
      break
    fi

    if [[ "${elapsed}" -ge "${WORKER_WAIT_TIMEOUT_SECS}" ]]; then
      echo "[head] Timeout waiting for workers. Current nodes=${node_count}, expected=${NNODES}."
      exit 1
    fi
    echo "[head] Waiting... current nodes=${node_count}, expected=${NNODES}"
    sleep 5
    elapsed=$((elapsed + 5))
  done

  echo "[head] Starting vLLM OpenAI API server (Ray distributed)..."
  python3 -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --host "${API_HOST}" \
    --port "${API_PORT}" \
    --distributed-executor-backend ray \
    --tensor-parallel-size "${TP_SIZE}" \
    --pipeline-parallel-size "${PP_SIZE}" \
    --data-parallel-size "${DP_SIZE}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
    --dtype "${DTYPE}" \
    --trust-remote-code "${TRUST_REMOTE_CODE}"
else
  echo "[worker] Joining Ray cluster ${HEAD_ADDR}:${RAY_PORT} ..."
  while true; do
    ray start \
      --address="${HEAD_ADDR}:${RAY_PORT}" \
      --node-ip-address="${CURRENT_IP}" \
      --resources="{\"NPU\": ${NPUS_PER_NODE}}" && break
    echo "[worker] Failed to connect, retrying in 5s..."
    sleep 5
  done

  echo "[worker] Joined. Keeping process alive."
  while true; do
    sleep 3600
  done
fi