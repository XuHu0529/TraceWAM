#!/usr/bin/env bash
# Decoupled resident TraceWAM model servers and dynamically scheduled RoboCasa-GR1 simulators.
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "${REPO_ROOT}"

RUN_DIR=${RUN_DIR:?Set RUN_DIR to the training run directory containing config.yaml}
CHECKPOINT=${CHECKPOINT:?Set CHECKPOINT to the model checkpoint file (step_XXXXXX.pt)}
OUTPUT_ROOT=${OUTPUT_ROOT:?Set OUTPUT_ROOT to a dedicated evaluation output directory}
TRAINING_MANIFEST=${RUN_DIR}/gr1_data/manifest.json
DATA_ROOT=${DATA_ROOT:-"${REPO_ROOT}/data/robocasa_gr1"}
TRACEWAM_PYTHON=${TRACEWAM_PYTHON:-python}
ROBOCASA_PYTHON=${ROBOCASA_PYTHON:-python}

MODEL_GPU_IDS=${MODEL_GPU_IDS:-0,1,2,3}
SIM_GPU_IDS=${SIM_GPU_IDS:-4,5,6,7}
ALLOW_GPU_OVERLAP=${ALLOW_GPU_OVERLAP:-0}
SIM_JOBS_PER_GPU=${SIM_JOBS_PER_GPU:-8}
MODEL_SERVER_JOB_CAPACITY=${MODEL_SERVER_JOB_CAPACITY:-100}
ENVS_PER_MODEL_SERVER=${ENVS_PER_MODEL_SERVER:-1}
DYNAMIC_BATCH_MAX_SIZE=${DYNAMIC_BATCH_MAX_SIZE:-16}
DYNAMIC_BATCH_WAIT_MS=${DYNAMIC_BATCH_WAIT_MS:-5}
POLICY_SERVER_HOST=${POLICY_SERVER_HOST:-127.0.0.1}
POLICY_SERVER_PORTS=${POLICY_SERVER_PORTS:-}
PORT_BASE=${PORT_BASE:-8790}
INFERENCE_SEED=${INFERENCE_SEED:-42}
RUNTIME_ROOT=${RUNTIME_ROOT:-"${REPO_ROOT}/.runtime/gr1_evaluation"}
TRIALS=${TRIALS:-50}
SEED_START=${SEED_START:-10000}
MAX_STEPS=${MAX_STEPS:-1000}
REPLAN_STEPS=${REPLAN_STEPS:-12}
DENOISE_STEPS=${DENOISE_STEPS:-10}
MAX_EPISODE_RETRIES=${MAX_EPISODE_RETRIES:-2}
EVAL_SUITE=${EVAL_SUITE:-id}

parse_gpu_list() {
    local raw=$1 label=$2
    local -n destination=$3
    [[ ${raw} =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "Invalid ${label}: ${raw}" >&2; exit 2; }
    IFS=, read -r -a destination <<< "${raw}"
    local -A found=()
    local device
    for device in "${destination[@]}"; do
        [[ -z ${found[$device]:-} ]] || { echo "Duplicate GPU in ${label}: ${device}" >&2; exit 2; }
        found[$device]=1
    done
}

[[ ${ALLOW_GPU_OVERLAP} == 0 || ${ALLOW_GPU_OVERLAP} == 1 ]] || { echo 'ALLOW_GPU_OVERLAP must be 0 or 1' >&2; exit 2; }
model_devices=()
sim_devices=()
parse_gpu_list "${MODEL_GPU_IDS}" MODEL_GPU_IDS model_devices
parse_gpu_list "${SIM_GPU_IDS}" SIM_GPU_IDS sim_devices
if (( ALLOW_GPU_OVERLAP == 0 )); then
    declare -A model_set=()
    for device in "${model_devices[@]}"; do model_set[$device]=1; done
    for device in "${sim_devices[@]}"; do
        [[ -z ${model_set[$device]:-} ]] || { echo "GPU ${device} is in both model and simulator pools" >&2; exit 2; }
    done
fi

TOTAL_SIM_WORKERS=$(( ${#sim_devices[@]} * SIM_JOBS_PER_GPU * ENVS_PER_MODEL_SERVER ))
TOTAL_MODEL_CAPACITY=$(( ${#model_devices[@]} * MODEL_SERVER_JOB_CAPACITY ))
(( TOTAL_SIM_WORKERS <= TOTAL_MODEL_CAPACITY )) || {
    echo "Simulator workers ${TOTAL_SIM_WORKERS} exceed model capacity ${TOTAL_MODEL_CAPACITY}" >&2; exit 2;
}

policy_ports=()
if [[ -n ${POLICY_SERVER_PORTS} ]]; then
    IFS=, read -r -a policy_ports <<< "${POLICY_SERVER_PORTS}"
    (( ${#policy_ports[@]} == ${#model_devices[@]} )) || {
        echo 'POLICY_SERVER_PORTS must provide one port per model GPU' >&2; exit 2;
    }
else
    for index in "${!model_devices[@]}"; do policy_ports+=("$((PORT_BASE + index))"); done
fi

TASKS=()
if [[ -n ${GR1_TASKS:-} ]]; then
    EVAL_SUITE=custom
    IFS=, read -r -a TASKS <<< "${GR1_TASKS}"
else
    case "${EVAL_SUITE}" in
        id)
            EXPECTED_TASKS=24
            if [[ ! -f ${TRAINING_MANIFEST} ]]; then TRAINING_MANIFEST=${DATA_ROOT}/manifest.json; fi
            [[ -f ${TRAINING_MANIFEST} ]] || { echo "Missing GR1 manifest: ${TRAINING_MANIFEST}" >&2; exit 2; }
            while IFS= read -r line; do TASKS+=("${line}"); done < <(
                sed -n 's|^[[:space:]]*"gr1_unified\.\([A-Za-z0-9_]*\)": {$|\1|p' "${TRAINING_MANIFEST}"
            )
            ;;
        ood_object_appearance) EXPECTED_TASKS=18 ;;
        ood_container_combination) EXPECTED_TASKS=14 ;;
        ood_object_type) EXPECTED_TASKS=32 ;;
        *) echo "Invalid EVAL_SUITE: ${EVAL_SUITE}" >&2; exit 2 ;;
    esac
    if [[ ${EVAL_SUITE} != id ]]; then
        TASK_CATALOG=${REPO_ROOT}/configs/eval/robocasa_gr1/${EVAL_SUITE}.txt
        [[ -f ${TASK_CATALOG} ]] || { echo "Missing GR1 task catalog: ${TASK_CATALOG}" >&2; exit 2; }
        while IFS= read -r line; do
            [[ -n ${line} && ${line} != \#* ]] && TASKS+=("${line}")
        done < "${TASK_CATALOG}"
    fi
fi

print_plan() {
    printf 'RoboCasa-GR1 evaluation: %s model GPUs, %s sim GPUs, %s sim workers\n' \
        "${#model_devices[@]}" "${#sim_devices[@]}" "${TOTAL_SIM_WORKERS}"
    printf 'Suite: %s | Tasks: %s | Trials/task: %s | Total episodes: %s\n' \
        "${EVAL_SUITE}" "${#TASKS[@]}" "${TRIALS}" "$(( ${#TASKS[@]} * TRIALS ))"
    printf 'Checkpoint: %s\nOutput: %s\n' "${CHECKPOINT}" "${OUTPUT_ROOT}"
}
if [[ ${1:-} == --dry-run ]]; then print_plan; exit 0; fi
[[ $# == 0 && -f ${RUN_DIR}/config.yaml && -f ${CHECKPOINT} ]] || { echo 'Missing run/checkpoint or unknown arguments' >&2; exit 2; }

mkdir -p "${OUTPUT_ROOT}" "${RUNTIME_ROOT}"
exec 9>"${OUTPUT_ROOT}/.evaluation.lock"
flock -n 9 || { echo 'Evaluation already running in this output root' >&2; exit 2; }

RUN_ID=$(date +%Y%m%d_%H%M%S)_$$
RUN_RUNTIME=${RUNTIME_ROOT}/${RUN_ID}
RUN_LOG_ROOT=${OUTPUT_ROOT}/logs/${RUN_ID}
SCHEDULER_ROOT=${RUN_RUNTIME}/scheduler
mkdir -p "${RUN_LOG_ROOT}"
server_pids=()
worker_pids=()

cleanup() {
    local pid attempt any_alive
    for pid in "${worker_pids[@]:-}" "${server_pids[@]:-}"; do
        [[ -n ${pid} ]] && kill -TERM -- "-${pid}" 2>/dev/null || true
    done
    for ((attempt=0; attempt<50; attempt++)); do
        any_alive=0
        for pid in "${worker_pids[@]:-}" "${server_pids[@]:-}"; do
            if [[ -n ${pid} ]] && kill -0 "${pid}" 2>/dev/null; then any_alive=1; break; fi
        done
        (( any_alive == 0 )) && break
        sleep 0.2
    done
    for pid in "${worker_pids[@]:-}" "${server_pids[@]:-}"; do
        if [[ -n ${pid} ]] && kill -0 "${pid}" 2>/dev/null; then
            kill -KILL -- "-${pid}" 2>/dev/null || true
        fi
        [[ -n ${pid} ]] && wait "${pid}" 2>/dev/null || true
    done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

print_plan
for index in "${!model_devices[@]}"; do
    env "TRACEWAM_PYTHON=${TRACEWAM_PYTHON}" "DATA_ROOT=${DATA_ROOT}" \
        "RUN_DIR=${RUN_DIR}" "CHECKPOINT=${CHECKPOINT}" "GPU_ID=${model_devices[$index]}" \
        "PORT=${policy_ports[$index]}" "POLICY_SERVER_HOST=${POLICY_SERVER_HOST}" \
        "SERVER_RUNTIME=${RUN_RUNTIME}/server_${index}" "SERVER_LOG_DIR=${RUN_LOG_ROOT}/server_${index}" \
        "DENOISE_STEPS=${DENOISE_STEPS}" "INFERENCE_SEED=${INFERENCE_SEED}" \
        "DYNAMIC_BATCH_MAX_SIZE=${DYNAMIC_BATCH_MAX_SIZE}" \
        "DYNAMIC_BATCH_WAIT_MS=${DYNAMIC_BATCH_WAIT_MS}" \
        setsid bash scripts/eval/robocasa_gr1/server.sh &
    server_pids+=("$!")
done

for index in "${!server_pids[@]}"; do
    for ((attempt=0; attempt<600; attempt++)); do
        kill -0 "${server_pids[$index]}" 2>/dev/null || {
            echo "Policy server failed: ${RUN_LOG_ROOT}/server_${index}/policy.log" >&2; exit 1;
        }
        if curl --fail --silent --max-time 2 \
            "http://${POLICY_SERVER_HOST}:${policy_ports[$index]}/health" >/dev/null; then break; fi
        sleep 3
    done
    (( attempt < 600 )) || { echo "Policy server ${index} startup timeout" >&2; exit 1; }
done

worker_id=0
for sim_gpu in "${sim_devices[@]}"; do
    for ((job_slot=0; job_slot<SIM_JOBS_PER_GPU; job_slot++)); do
        for ((env_slot=0; env_slot<ENVS_PER_MODEL_SERVER; env_slot++)); do
            endpoint_index=$((worker_id % ${#model_devices[@]}))
            env "ROBOCASA_PYTHON=${ROBOCASA_PYTHON}" "OUTPUT_ROOT=${OUTPUT_ROOT}" "GPU_ID=${sim_gpu}" \
                "SHARD_INDEX=${worker_id}" "NUM_SHARDS=${TOTAL_SIM_WORKERS}" \
                "PORT=${policy_ports[$endpoint_index]}" "POLICY_SERVER_HOST=${POLICY_SERVER_HOST}" \
                "WORKER_RUNTIME=${RUN_RUNTIME}/worker_${worker_id}_gpu${sim_gpu}" \
                "WORKER_LOG_DIR=${RUN_LOG_ROOT}/worker_${worker_id}_gpu${sim_gpu}" \
                "SCHEDULER_ROOT=${SCHEDULER_ROOT}" "MAX_EPISODE_RETRIES=${MAX_EPISODE_RETRIES}" \
                "TRIALS=${TRIALS}" "SEED_START=${SEED_START}" "MAX_STEPS=${MAX_STEPS}" \
                "REPLAN_STEPS=${REPLAN_STEPS}" "EVAL_SUITE=${EVAL_SUITE}" \
                setsid bash scripts/eval/robocasa_gr1/worker.sh "${TASKS[@]}" &
            worker_pids+=("$!")
            worker_id=$((worker_id + 1))
        done
    done
done

failed=0
for pid in "${worker_pids[@]}"; do wait "${pid}" || failed=1; done
if ! env PYTHONDONTWRITEBYTECODE=1 "${TRACEWAM_PYTHON}" scripts/eval/robocasa_gr1/aggregate.py \
    --root "${OUTPUT_ROOT}" --tasks "${TASKS[@]}" --trials "${TRIALS}" \
    --seed-start "${SEED_START}" --eval-suite "${EVAL_SUITE}"; then
    echo "Evaluation incomplete; logs: ${RUN_LOG_ROOT}" >&2
    exit 1
fi
if (( failed != 0 )); then
    echo 'Some simulator workers exited early; remaining workers completed the full matrix.' >&2
fi
