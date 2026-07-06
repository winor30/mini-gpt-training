#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STATE_DIR="${ROOT_DIR}/.runpod"
REMOTE_DIR="${REMOTE_DIR:-/workspace/mini-gpt-training}"
VOLUME_MOUNT_PATH="${VOLUME_MOUNT_PATH:-/workspace}"
DATA_DIR="${DATA_DIR:-${VOLUME_MOUNT_PATH}/data/fineweb-edu-gpt2}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${VOLUME_MOUNT_PATH}/checkpoints/gpt2-small}"
LOG_PATH="${LOG_PATH:-${STATE_DIR}/runpod-train.log}"
TARBALL="${STATE_DIR}/mini-gpt-training.tar.gz"
RUNPOD_SSH_KEY_PATH="${RUNPOD_SSH_KEY_PATH:-${STATE_DIR}/runpod_mini_gpt_ed25519}"
RUNPOD_GPU_ID="${RUNPOD_GPU_ID:-NVIDIA A100-SXM4-80GB}"
RUNPOD_TEMPLATE_ID="${RUNPOD_TEMPLATE_ID:-runpod-torch-v240}"
RUNPOD_CONTAINER_DISK_GB="${RUNPOD_CONTAINER_DISK_GB:-80}"
RUNPOD_VOLUME_ID="${RUNPOD_VOLUME_ID:-}"
RUNPOD_VOLUME_GB="${RUNPOD_VOLUME_GB:-50}"
RUNPOD_VOLUME_NAME="${RUNPOD_VOLUME_NAME:-mini-gpt-training}"
RUNPOD_DATA_CENTER_ID="${RUNPOD_DATA_CENTER_ID:-}"
RUNPOD_TERMINATE_AFTER="${RUNPOD_TERMINATE_AFTER:-4h}"
KEEP_POD="${KEEP_POD:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

HF_DATASET="${HF_DATASET:-HuggingFaceFW/fineweb-edu}"
HF_CONFIG="${HF_CONFIG:-sample-10BT}"
HF_SPLIT="${HF_SPLIT:-train}"
HF_TEXT_COLUMN="${HF_TEXT_COLUMN:-text}"
TRAIN_TOKEN_COUNT="${TRAIN_TOKEN_COUNT:-2500000000}"
VAL_TOKEN_COUNT="${VAL_TOKEN_COUNT:-100000000}"
SEQ_LEN="${SEQ_LEN:-1024}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-16}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-32}"
STEPS="${STEPS:-300}"
LEARNING_RATE="${LEARNING_RATE:-0.0006}"
MIN_LEARNING_RATE="${MIN_LEARNING_RATE:-0.00006}"
WARMUP_STEPS="${WARMUP_STEPS:-200}"
LR_DECAY_STEPS="${LR_DECAY_STEPS:-${STEPS}}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1000}"
CHECKPOINT_INTERVAL_STEPS="${CHECKPOINT_INTERVAL_STEPS:-50}"
CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST:-3}"
EVAL_INTERVAL_STEPS="${EVAL_INTERVAL_STEPS:-50}"
EVAL_ITERS="${EVAL_ITERS:-20}"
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

ensure_network_volume() {
  if [[ -n "${RUNPOD_VOLUME_ID}" ]]; then
    return
  fi
  if [[ -z "${RUNPOD_DATA_CENTER_ID}" ]]; then
    printf 'RUNPOD_DATA_CENTER_ID is required when RUNPOD_VOLUME_ID is not set\n' >&2
    exit 1
  fi
  local output
  output="$(
    runpodctl network-volume create \
      --data-center-id "${RUNPOD_DATA_CENTER_ID}" \
      --name "${RUNPOD_VOLUME_NAME}" \
      --size "${RUNPOD_VOLUME_GB}"
  )"
  printf '%s\n' "${output}"
  RUNPOD_VOLUME_ID="$("${PYTHON_BIN}" -c 'import json,sys; print(json.load(sys.stdin)["id"])' <<<"${output}")"
  printf '%s\n' "${RUNPOD_VOLUME_ID}" > "${STATE_DIR}/network-volume-id"
}

create_pod() {
  local output
  output="$(
    runpodctl pod create \
      --gpu-id "${RUNPOD_GPU_ID}" \
      --template-id "${RUNPOD_TEMPLATE_ID}" \
      --container-disk-in-gb "${RUNPOD_CONTAINER_DISK_GB}" \
      --network-volume-id "${RUNPOD_VOLUME_ID}" \
      --volume-mount-path "${VOLUME_MOUNT_PATH}" \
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

git -C "${ROOT_DIR}" archive --format=tar.gz --output="${TARBALL}" HEAD
ensure_ssh_key
ensure_network_volume
create_pod
wait_for_ssh

pod_ssh "mkdir -p '${REMOTE_DIR}' && cat > /workspace/mini-gpt-training.tar.gz && tar -xzf /workspace/mini-gpt-training.tar.gz -C '${REMOTE_DIR}'" < "${TARBALL}"

pod_ssh "
  cd '${REMOTE_DIR}'
  command -v uv >/dev/null 2>&1 || python -m pip install uv
  uv sync --extra hf
  if [[ ! -f '${DATA_DIR}/train.bin' || ! -f '${DATA_DIR}/val.bin' ]]; then
    uv run mini-gpt-prepare-hf-dataset \
      --dataset '${HF_DATASET}' \
      --config '${HF_CONFIG}' \
      --split '${HF_SPLIT}' \
      --text-column '${HF_TEXT_COLUMN}' \
      --output-dir '${DATA_DIR}' \
      --encoding gpt2 \
      --train-token-count '${TRAIN_TOKEN_COUNT}' \
      --val-token-count '${VAL_TOKEN_COUNT}'
  fi
  uv run mini-gpt-train \
    --train-bin '${DATA_DIR}/train.bin' \
    --val-bin '${DATA_DIR}/val.bin' \
    --checkpoint-dir '${CHECKPOINT_DIR}' \
    --steps '${STEPS}' \
    --seq-len '${SEQ_LEN}' \
    --micro-batch-size '${MICRO_BATCH_SIZE}' \
    --grad-accum-steps '${GRAD_ACCUM_STEPS}' \
    --learning-rate '${LEARNING_RATE}' \
    --min-learning-rate '${MIN_LEARNING_RATE}' \
    --warmup-steps '${WARMUP_STEPS}' \
    --lr-decay-steps '${LR_DECAY_STEPS}' \
    --max-grad-norm '${MAX_GRAD_NORM}' \
    --mixed-precision bf16 \
    --checkpoint-interval-steps '${CHECKPOINT_INTERVAL_STEPS}' \
    --checkpoint-keep-last '${CHECKPOINT_KEEP_LAST}' \
    --eval-interval-steps '${EVAL_INTERVAL_STEPS}' \
    --eval-iters '${EVAL_ITERS}' \
    --resume
" | tee "${LOG_PATH}"
