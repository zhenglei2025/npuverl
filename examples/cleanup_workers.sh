#!/usr/bin/env bash
set -euo pipefail

# Batch call /cleanup on slave_service workers.
#
# Usage examples:
# 1) Use built-in HOSTS array:
#    bash examples/union_pay/vllm_service/cleanup_workers.sh
#
# 2) Pass hosts by env:
#    HOSTS_CSV="172.21.11.232,172.21.11.236" TOKEN=1234567890 \
#    bash examples/union_pay/vllm_service/cleanup_workers.sh
#
# 3) Pass hosts by args:
#    bash examples/union_pay/vllm_service/cleanup_workers.sh 172.21.11.232 172.21.11.236

TOKEN="${TOKEN:-1234567890}"
RUNNER_PORT="${RUNNER_PORT:-6531}"
LOG_PATH="${LOG_PATH:-$HOME/var/training_log/cleanup_logs}"
TIMEOUT_SECS="${TIMEOUT_SECS:-120}"
PARALLEL="${PARALLEL:-true}"

# Default hosts (used only when no args and no HOSTS_CSV provided).
HOSTS=(
  "172.21.11.233"
  "172.21.11.232"
)

mkdir -p "${LOG_PATH}"

resolve_hosts() {
  if [[ "$#" -gt 0 ]]; then
    printf '%s\n' "$@"
    return
  fi
  if [[ -n "${HOSTS_CSV:-}" ]]; then
    awk -F',' '{for (i=1; i<=NF; i++) print $i}' <<< "${HOSTS_CSV}" | sed 's/^ *//;s/ *$//' | awk 'NF'
    return
  fi
  printf '%s\n' "${HOSTS[@]}"
}

send_cleanup() {
  local ip="$1"
  local log_file="${LOG_PATH}/cleanup_${ip}.log"
  {
    echo "==== $(date '+%F %T') -> ${ip} /cleanup ===="
    curl -sS -m "${TIMEOUT_SECS}" -X POST "http://${ip}:${RUNNER_PORT}/cleanup" \
      -H "Authorization: Bearer ${TOKEN}" \
      -H "Content-Type: application/json" \
      -d '{}'
    rc=$?
    echo
    echo "---- curl exit code: ${rc} ----"
    echo
  } >> "${log_file}" 2>&1
}

mapfile -t hosts < <(resolve_hosts "$@")
if [[ "${#hosts[@]}" -eq 0 ]]; then
  echo "[ERROR] no hosts provided."
  exit 1
fi

echo "Target hosts: ${hosts[*]}"
echo "Logs dir: ${LOG_PATH}"

if [[ "${PARALLEL}" == "true" ]]; then
  for ip in "${hosts[@]}"; do
    echo "==> dispatch cleanup to ${ip} ..."
    send_cleanup "${ip}" &
  done
  wait
else
  for ip in "${hosts[@]}"; do
    echo "==> cleanup ${ip} ..."
    send_cleanup "${ip}"
  done
fi

echo "Cleanup requests completed. Check logs:"
echo "  ${LOG_PATH}/cleanup_<ip>.log"
