#!/usr/bin/env bash
set -euo pipefail

mkdir -p \
  /workspace/models \
  /workspace/models/cache/huggingface \
  /workspace/models/cache/torch \
  /workspace/models/cache/xdg \
  /workspace/models/ollama \
  /workspace/work \
  /workspace/assets/voice_bank

if [ -n "${PUBLIC_KEY:-}" ]; then
  mkdir -p /root/.ssh
  chmod 700 /root/.ssh
  touch /root/.ssh/authorized_keys
  if ! grep -qxF "${PUBLIC_KEY}" /root/.ssh/authorized_keys 2>/dev/null; then
    printf '%s\n' "${PUBLIC_KEY}" >> /root/.ssh/authorized_keys
  fi
  chmod 600 /root/.ssh/authorized_keys
fi

if [ "${START_SSH:-true}" = "true" ] && command -v sshd >/dev/null 2>&1; then
  mkdir -p /run/sshd
  ssh-keygen -A >/dev/null 2>&1 || true
  /usr/sbin/sshd || true
fi

if [ "${START_OLLAMA:-true}" = "true" ] && command -v ollama >/dev/null 2>&1; then
  ollama serve >/workspace/work/ollama.log 2>&1 &
  for _ in $(seq 1 15); do
    if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
fi

if [ "$#" -gt 0 ]; then
  exec "$@"
else
  exec cine-pipeline ui --host 0.0.0.0 --port 8000
fi
