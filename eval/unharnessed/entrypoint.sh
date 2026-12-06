#!/usr/bin/env bash
set -euo pipefail

SPLASH_BASE_URL="${SPLASH_BASE_URL:-http://host.docker.internal:8000/v1}"
SPLASH_MODEL_ID="${SPLASH_MODEL_ID:-mlx-community/Qwen4-35B-A3B-4bit}"
SPLASH_CONTEXT_WINDOW="${SPLASH_CONTEXT_WINDOW:-204800}"
SPLASH_MAX_TOKENS="${SPLASH_MAX_TOKENS:-16384}"

mkdir -p /root/.unharnessed

cat > /root/.unharnessed/models.json <<EOF
{
  "providers": {
    "splash": {
      "name": "Splash Local",
      "baseUrl": "${SPLASH_BASE_URL}",
      "apiKey": "local",
      "api": "openai-completions",
      "headers": {
        "Content-Type": "application/json"
      },
      "compat": {
        "supportsDeveloperRole": false,
        "supportsStore": false
      },
      "models": [
        {
          "id": "${SPLASH_MODEL_ID}",
          "name": "Qwen4-35B-A3B-4bit (Splash)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": ${SPLASH_CONTEXT_WINDOW},
          "maxTokens": ${SPLASH_MAX_TOKENS}
        }
      ]
    }
  }
}
EOF

exec "$@"
