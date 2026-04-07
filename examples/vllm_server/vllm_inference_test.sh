#!/usr/bin/env bash
set -euo pipefail

# Example:
#   bash examples/vllm_service/test_vllm_openai_client.sh \
#     HOST=127.0.0.1 PORT=8000 MODEL=local-model \
#     PROMPT='你好，请介绍一下你自己。'

HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8455}
MODEL=${MODEL:-local-model}
MAX_TOKENS=${MAX_TOKENS:-512}
TEMPERATURE=${TEMPERATURE:-0.7}
PROMPT=${PROMPT:-"你好，请简要介绍你自己。"}

URL="http://${HOST}:${PORT}/v1/chat/completions"

echo "Requesting ${URL} with model=${MODEL}"

curl -sS "${URL}" \
  -H "Content-Type: application/json" \
  -d "$(cat <<EOF
{
  "model": "${MODEL}",
  "messages": [
    {"role": "user", "content": "${PROMPT}"}
  ],
  "max_tokens": ${MAX_TOKENS},
  "temperature": ${TEMPERATURE}
}
EOF
)"

echo