#!/usr/bin/env bash
# Description: Dispatch remote run tasks to workers' /run endpoint.
# Params payload format (new):
#   params: ["$SCRIPT_PATH", "$WORK_DIR"]
#   optional_params: {"KEY":"VALUE", ...}
# Backward compatibility is handled by slave_service.py.
# eg:
# bash examples/union_pay/vllm_service/master_start.sh \
#   start_vllm_server_multinode_ray.sh \
#   /trainer_env/ruoyu \
#   SOURCE_PATH=/trainer_env/ruoyu \
#   TARGET_PATH=/home/up_docker/verl/examples \
#   TP_SIZE=8 PP_SIZE=1 DP_SIZE=1

set -euo pipefail

# access token for the server
TOKEN="${TOKEN:-1234567890}"
RUNNER_PORT="${RUNNER_PORT:-6531}"
WORK_DIR=$1
SCRIPT_PATH=$2

LOG_PATH="${LOG_PATH:-$HOME/var/training_log/}"

## use SOURCE_PATH and TARGET_PATH for code copy

if [[ -z "${SCRIPT_PATH}" ]]; then
  echo "Usage: $0 <SCRIPT_PATH> <WORK_DIR> [KEY=VALUE ...]"
  echo "Example: $0 start_vllm_server_multinode_ray.sh /trainer_env/ruoyu TP_SIZE=8 API_PORT=8000"
  exit 1
fi

mkdir -p "$LOG_PATH"

HOSTS=(
  "172.21.11.233"
  "172.21.11.232"
)
HEAD_ADDR="${HOSTS[0]}"
NNODES="${#HOSTS[@]}"

# Extra KEY=VALUE args after the first two required args.
EXTRA_ARGS=("${@:3}")

echo $WORK_DIR
echo $SCRIPT_PATH
echo "=========="
echo "${EXTRA_ARGS[@]}"

send_request() {
  local ip="$1"
  local payload
  payload=$(python3 - "$SCRIPT_PATH" "$WORK_DIR" "$HEAD_ADDR" "$NNODES" "$ip" "${EXTRA_ARGS[@]}" <<'PY'
import json
import re
import sys

script_path = sys.argv[1]
work_dir = sys.argv[2]
head_addr = sys.argv[3]
nnodes = sys.argv[4]
ip_end = re.sub(r'[^0-9]', '', sys.argv[5].split('.')[-1].strip('"'))
extra_args = sys.argv[6:]
valid_key = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


optional_params = {
    "HEAD_ADDR": head_addr,
    "NNODES": nnodes,
    "IP_END": ip_end
}

for kv in extra_args:
    if "=" not in kv:
        print(f"Warning: skip invalid optional argument (expect KEY=VALUE): {kv}", file=sys.stderr)
        continue
    key, value = kv.split("=", 1)
    if not valid_key.match(key):
        print(f"Warning: skip invalid env key: {key}", file=sys.stderr)
        continue
    optional_params[key] = value

print(json.dumps({"params": [script_path, work_dir], "optional_params": optional_params}, ensure_ascii=False))
PY
)

  local log_file="$LOG_PATH/log_${ip}.txt"
  {
    echo "==== $(date '+%F %T') -> $ip ===="
    echo "Payload: $payload"
    curl -sS -X POST "http://$ip:${RUNNER_PORT}/run" \
      -H "Authorization: Bearer $TOKEN" \
      -H "Content-Type: application/json" \
      -d "$payload"
    echo -e "\n---- curl exit code: $? ----"
  } >> "$log_file" 2>&1 &
}

for ip in "${HOSTS[@]}"; do
  echo "==> Dispatch run request to ${ip} ..."
  send_request "${ip}"
done

echo "All requests dispatched (running in background). Logs: $LOG_PATH/log_<ip>.txt"