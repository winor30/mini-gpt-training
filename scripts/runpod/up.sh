#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STATE_DIR="${ROOT_DIR}/.runpod"
REMOTE_DIR="${REMOTE_DIR:-/workspace/mini-gpt-training}"
LOG_PATH="${LOG_PATH:-${STATE_DIR}/runpod.log}"
TARBALL="${STATE_DIR}/mini-gpt-training.tar.gz"
RUNPOD_SSH_KEY_PATH="${RUNPOD_SSH_KEY_PATH:-${STATE_DIR}/runpod_mini_gpt_ed25519}"
RUNPOD_GPU_ID="${RUNPOD_GPU_ID:-NVIDIA A100-SXM4-80GB}"
RUNPOD_H100_GPU_ID="${RUNPOD_H100_GPU_ID:-NVIDIA H100 80GB HBM3}"
RUNPOD_TEMPLATE_ID="${RUNPOD_TEMPLATE_ID:-runpod-torch-v240}"
RUNPOD_CONTAINER_DISK_GB="${RUNPOD_CONTAINER_DISK_GB:-80}"
RUNPOD_VOLUME_GB="${RUNPOD_VOLUME_GB:-0}"
RUNPOD_TERMINATE_AFTER="${RUNPOD_TERMINATE_AFTER:-30m}"
KEEP_POD="${KEEP_POD:-0}"
MINI_GPT_LOCAL_TRAIN_BIN="${MINI_GPT_LOCAL_TRAIN_BIN:-}"
REMOTE_TRAIN_BIN="${REMOTE_TRAIN_BIN:-data/train.bin}"
BENCHMARK_CASE="${BENCHMARK_CASE:-1024:2:1}"
BENCHMARK_CASES="${BENCHMARK_CASES:-${BENCHMARK_CASE}}"
STEPS="${STEPS:-100}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1000}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
POD_ID=""

mkdir -p "${STATE_DIR}"

cleanup() {
  if [[ -n "${POD_ID}" ]]; then
    if [[ "${KEEP_POD}" == "1" ]]; then
      runpodctl pod stop "${POD_ID}" || true
    else
      runpodctl pod delete "${POD_ID}" || true
    fi
  fi
}
trap cleanup EXIT INT TERM

duration_to_seconds() {
  case "$1" in
    *h) printf '%s\n' "$((${1%h} * 3600))" ;;
    *m) printf '%s\n' "$((${1%m} * 60))" ;;
    *s) printf '%s\n' "${1%s}" ;;
    *) printf '%s\n' "$1" ;;
  esac
}

terminate_after_iso() {
  "${PYTHON_BIN}" - "$(duration_to_seconds "${RUNPOD_TERMINATE_AFTER}")" <<'PY'
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import sys

print((datetime.now(timezone.utc) + timedelta(seconds=int(sys.argv[1]))).strftime("%Y-%m-%dT%H:%M:%SZ"))
PY
}

ensure_ssh_key() {
  if [[ ! -f "${RUNPOD_SSH_KEY_PATH}" ]]; then
    ssh-keygen -t ed25519 -N "" -f "${RUNPOD_SSH_KEY_PATH}" -C "mini-gpt-training-runpod" >/dev/null
  fi
  local public_key
  public_key="$(cat "${RUNPOD_SSH_KEY_PATH}.pub")"
  if ! runpodctl ssh list-keys | grep -F "${public_key}" >/dev/null 2>&1; then
    runpodctl ssh add-key --key-file "${RUNPOD_SSH_KEY_PATH}.pub" >/dev/null
  fi
}

public_key_env_json() {
  "${PYTHON_BIN}" - "${RUNPOD_SSH_KEY_PATH}.pub" <<'PY'
from __future__ import annotations

import json
import sys

print(json.dumps({"PUBLIC_KEY": open(sys.argv[1], encoding="utf-8").read().strip()}))
PY
}

create_pod() {
  local output
  output="$(
    runpodctl pod create \
      --gpu-id "${RUNPOD_GPU_ID}" \
      --template-id "${RUNPOD_TEMPLATE_ID}" \
      --container-disk-in-gb "${RUNPOD_CONTAINER_DISK_GB}" \
      --volume-in-gb "${RUNPOD_VOLUME_GB}" \
      --env "$(public_key_env_json)" \
      --terminate-after "$(terminate_after_iso)"
  )"
  printf '%s\n' "${output}"
  POD_ID="$("${PYTHON_BIN}" -c 'import json,sys; print(json.load(sys.stdin)["id"])' <<<"${output}")"
  printf '%s\n' "${POD_ID}" > "${STATE_DIR}/pod-id"
}

resolve_ssh_command() {
  runpodctl ssh info "${POD_ID}" 2>/dev/null | "${PYTHON_BIN}" -c '
from __future__ import annotations

import json
import sys

def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from strings(child)

try:
    payload = json.load(sys.stdin)
except json.JSONDecodeError:
    raise SystemExit(0)

for candidate in strings(payload):
    if candidate.startswith("ssh "):
        print(candidate)
        break
'
}

wait_for_ssh() {
  for _ in $(seq 1 60); do
    local ssh_command
    ssh_command="$(resolve_ssh_command)"
    if [[ -n "${ssh_command}" ]]; then
      ssh_command="${ssh_command/ssh /ssh -i ${RUNPOD_SSH_KEY_PATH} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null }"
      if ${ssh_command} true >/dev/null 2>&1; then
        return
      fi
    fi
    sleep 5
  done
  printf 'timed out waiting for pod ssh: %s\n' "${POD_ID}" >&2
  exit 1
}

pod_ssh() {
  local ssh_command
  ssh_command="$(resolve_ssh_command)"
  if [[ -z "${ssh_command}" ]]; then
    printf 'could not resolve ssh command for pod %s\n' "${POD_ID}" >&2
    exit 1
  fi
  ssh_command="${ssh_command/ssh /ssh -i ${RUNPOD_SSH_KEY_PATH} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null }"
  ${ssh_command} "$@"
}

benchmark_case_args() {
  local IFS=,
  for benchmark_case in ${BENCHMARK_CASES}; do
    printf ' --case %q' "${benchmark_case}"
  done
}

git -C "${ROOT_DIR}" archive --format=tar.gz --output="${TARBALL}" HEAD

if [[ -n "${MINI_GPT_LOCAL_TRAIN_BIN}" && ! -f "${MINI_GPT_LOCAL_TRAIN_BIN}" ]]; then
  printf 'MINI_GPT_LOCAL_TRAIN_BIN does not exist: %s\n' "${MINI_GPT_LOCAL_TRAIN_BIN}" >&2
  exit 1
fi

ensure_ssh_key
create_pod
wait_for_ssh

pod_ssh "mkdir -p '${REMOTE_DIR}' && cat > /workspace/mini-gpt-training.tar.gz && tar -xzf /workspace/mini-gpt-training.tar.gz -C '${REMOTE_DIR}'" < "${TARBALL}"

if [[ -n "${MINI_GPT_LOCAL_TRAIN_BIN}" ]]; then
  pod_ssh "mkdir -p '${REMOTE_DIR}/$(dirname "${REMOTE_TRAIN_BIN}")' && cat > '${REMOTE_DIR}/${REMOTE_TRAIN_BIN}'" < "${MINI_GPT_LOCAL_TRAIN_BIN}"
  local_dataset_dir="$(dirname "${MINI_GPT_LOCAL_TRAIN_BIN}")"
  remote_dataset_dir="${REMOTE_DIR}/$(dirname "${REMOTE_TRAIN_BIN}")"
  if [[ -f "${local_dataset_dir}/meta.json" ]]; then
    pod_ssh "cat > '${remote_dataset_dir}/meta.json'" < "${local_dataset_dir}/meta.json"
  fi
  if [[ -f "${local_dataset_dir}/tokenizer.json" ]]; then
    pod_ssh "cat > '${remote_dataset_dir}/tokenizer.json'" < "${local_dataset_dir}/tokenizer.json"
  fi
fi

pod_ssh "
  cd '${REMOTE_DIR}'
  command -v uv >/dev/null 2>&1 || python -m pip install uv
  uv sync
  uv run mini-gpt-benchmark \
    --train-bin '${REMOTE_TRAIN_BIN}' \
    $(benchmark_case_args) \
    --steps '${STEPS}' \
    --max-grad-norm '${MAX_GRAD_NORM}' \
    --mixed-precision bf16
" | tee "${LOG_PATH}"

echo "A100 default: ${RUNPOD_GPU_ID}"
echo "H100 option: ${RUNPOD_H100_GPU_ID}"
