#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${TRACEWAM_PYTHON:-python}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

NPROC_PER_NODE="${1:?Usage: bash scripts/train_zero1.sh <nproc_per_node> [hydra_overrides...]}"
shift

EXTRA_ARGS=("$@")
NUM_MACHINES="${NNODES:-1}"
MACHINE_RANK="${NODE_RANK:-0}"
MAIN_PROCESS_IP="${MASTER_ADDR:-127.0.0.1}"
MAIN_PROCESS_PORT="${MASTER_PORT:-29500}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-scripts/accelerate_configs/accelerate_zero1_ds.yaml}"

is_integer() {
  [[ "${1}" =~ ^[0-9]+$ ]]
}

if ! is_integer "${NUM_MACHINES}" || ! is_integer "${MACHINE_RANK}"; then
  echo "Error: NUM_MACHINES (${NUM_MACHINES}) and MACHINE_RANK (${MACHINE_RANK}) must be integers." >&2
  exit 1
fi

TASK_BASENAME="train"
for ((i = 0; i < ${#EXTRA_ARGS[@]}; i++)); do
  arg="${EXTRA_ARGS[$i]}"
  case "${arg}" in
    task=*)
      cfg="${arg#task=}"
      TASK_BASENAME="${cfg%.yaml}"
      ;;
  esac
done

if [[ -z "${RUN_ID:-}" ]]; then
  if (( NUM_MACHINES <= 1 )); then
    RUN_ID="$(date +%Y-%m-%d_%H-%M-%S)"
  else
    RUN_ID_SYNC_TIMEOUT="${RUN_ID_SYNC_TIMEOUT:-180}"
    RUN_ID_SYNC_PORT="${RUN_ID_SYNC_PORT:-$((MAIN_PROCESS_PORT + 11))}"

    export RUN_ID_SYNC_HOST="${MAIN_PROCESS_IP}"
    export RUN_ID_SYNC_PORT
    export RUN_ID_SYNC_TIMEOUT
    export RUN_ID_SYNC_MACHINE_RANK="${MACHINE_RANK}"
    export RUN_ID_SYNC_NUM_MACHINES="${NUM_MACHINES}"
    export RUN_ID_SYNC_TASK_BASENAME="${TASK_BASENAME}"

    RUN_ID="$(
      "${PYTHON_BIN}" - <<'PY'
import datetime
import os
from datetime import timedelta
import torch.distributed as dist

store = dist.TCPStore(
    host_name=os.environ["RUN_ID_SYNC_HOST"],
    port=int(os.environ["RUN_ID_SYNC_PORT"]),
    world_size=int(os.environ["RUN_ID_SYNC_NUM_MACHINES"]),
    is_master=(int(os.environ["RUN_ID_SYNC_MACHINE_RANK"]) == 0),
    timeout=timedelta(seconds=int(os.environ["RUN_ID_SYNC_TIMEOUT"])),
)
key = f"run_id::{os.environ.get('RUN_ID_SYNC_TASK_BASENAME', 'train')}"
if int(os.environ["RUN_ID_SYNC_MACHINE_RANK"]) == 0:
    store.set(key, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
print(store.get(key).decode("utf-8"))
PY
    )"
  fi
fi

echo "[launch] nproc_per_node=${NPROC_PER_NODE} num_machines=${NUM_MACHINES} machine_rank=${MACHINE_RANK} run_id=${RUN_ID}"

LAUNCH_ARGS=(
  --config_file "${ACCELERATE_CONFIG}"
  --num_processes "$((NPROC_PER_NODE * NUM_MACHINES))"
  --num_machines "${NUM_MACHINES}"
  --machine_rank "${MACHINE_RANK}"
  --main_process_ip "${MAIN_PROCESS_IP}"
  --main_process_port "${MAIN_PROCESS_PORT}"
)

"${PYTHON_BIN}" -m accelerate.commands.launch \
  "${LAUNCH_ARGS[@]}" \
  scripts/train.py \
  "output_dir=./runs/${TASK_BASENAME}/${RUN_ID}" \
  "wandb.name=${TASK_BASENAME}" \
  "${EXTRA_ARGS[@]}"
