#!/usr/bin/env bash
set -euo pipefail

# Stop script for start_vllm_server_fastapi_single_node.sh
#
# Example:
#   bash examples/union_pay/vllm_service/stop_vllm_server_fastapi_single_node.sh

RUNTIME_DIR=${RUNTIME_DIR:-"/tmp/vllm_fastapi_single"}
MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen3-8B"}
WORKER_PORT_BASE=${WORKER_PORT_BASE:-8100}
PORT_RANGE_SIZE=${PORT_RANGE_SIZE:-64}
STOP_RAY=${STOP_RAY:-"true"}
CLEAR_NPU=${CLEAR_NPU:-"true"}
KILL_ALL_PYTHON=${KILL_ALL_PYTHON:-"false"}
EXTRA_KILL_PATTERN=${EXTRA_KILL_PATTERN:-"vllm|ray::|main_ppo|api_server|uvicorn"}
KILL_BY_FUSER=${KILL_BY_FUSER:-"true"}
SHOW_NPU_SMI=${SHOW_NPU_SMI:-"true"}

echo "[stop-fastapi-single] stopping fastapi gateway..."
if [[ -f "${RUNTIME_DIR}/pids/fastapi_gateway.pid" ]]; then
  pid=$(cat "${RUNTIME_DIR}/pids/fastapi_gateway.pid" || true)
  if [[ -n "${pid}" ]]; then
    kill "${pid}" >/dev/null 2>&1 || true
  fi
fi
pkill -f "vllm_fastapi_gateway:app" >/dev/null 2>&1 || true

echo "[stop-fastapi-single] stopping vllm workers..."
pkill -f "vllm.entrypoints.openai.api_server.*${MODEL_PATH}" >/dev/null 2>&1 || true
pkill -f "VLLM" >/dev/null 2>&1 || true

if [[ -n "${EXTRA_KILL_PATTERN}" ]]; then
  pkill -9 -f "${EXTRA_KILL_PATTERN}" >/dev/null 2>&1 || true
fi

if command -v lsof >/dev/null 2>&1; then
  for ((i=0; i<PORT_RANGE_SIZE; i++)); do
    p=$((WORKER_PORT_BASE + i))
    lsof -ti tcp:"${p}" 2>/dev/null | xargs -r kill -9 >/dev/null 2>&1 || true
  done
fi

if [[ "${STOP_RAY}" == "true" ]]; then
  echo "[stop-fastapi-single] stopping ray..."
  ray stop --force >/dev/null 2>&1 || true
fi

if [[ "${CLEAR_NPU}" == "true" ]]; then
  echo "[stop-fastapi-single] clearing npu holders..."
  if command -v npu-smi >/dev/null 2>&1; then
    mapfile -t npu_pids < <(npu-smi info 2>/dev/null | awk '{for (i=1;i<=NF;i++) if ($i ~ /^[0-9]+$/) print $i}' | sort -u)
    for pid in "${npu_pids[@]:-}"; do
      if [[ "${pid}" -ge 100 ]]; then
        kill -9 "${pid}" 2>/dev/null || true
      fi
    done
  fi

  if [[ "${KILL_BY_FUSER}" == "true" ]] && command -v fuser >/dev/null 2>&1; then
    for dev in /dev/davinci* /dev/hisi_hdc /dev/devmm_svm; do
      [[ -e "${dev}" ]] || continue
      fuser -k "${dev}" >/dev/null 2>&1 || true
    done
  fi
fi

if [[ "${KILL_ALL_PYTHON}" == "true" ]]; then
  pkill -9 python >/dev/null 2>&1 || true
  pkill -9 python3 >/dev/null 2>&1 || true
fi

if [[ "${SHOW_NPU_SMI}" == "true" ]] && command -v npu-smi >/dev/null 2>&1; then
  echo "[stop-fastapi-single] npu-smi info:"
  npu-smi info || true
fi

echo "[stop-fastapi-single] done."