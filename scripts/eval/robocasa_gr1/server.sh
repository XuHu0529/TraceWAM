#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "${REPO_ROOT}"

TRACEWAM_PYTHON=${TRACEWAM_PYTHON:-python}
mkdir -p "${SERVER_RUNTIME}"
SERVER_LOG_DIR=${SERVER_LOG_DIR:-${SERVER_RUNTIME}}
mkdir -p "${SERVER_LOG_DIR}"

export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="${GPU_ID}"
export XDG_CACHE_HOME="${SERVER_RUNTIME}/xdg" HF_HOME="${SERVER_RUNTIME}/hf"
export NUMBA_CACHE_DIR="${SERVER_RUNTIME}/numba" TRITON_CACHE_DIR="${SERVER_RUNTIME}/triton"
export MPLCONFIGDIR="${SERVER_RUNTIME}/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

EXTRA_ARGS=()
if [[ -n ${DATA_ROOT:-} ]]; then
    EXTRA_ARGS+=(--data-root "${DATA_ROOT}")
fi

exec "${TRACEWAM_PYTHON}" scripts/eval/robocasa_gr1/policy_server.py \
    --run-dir "${RUN_DIR}" --checkpoint "${CHECKPOINT}" \
    --host "${POLICY_SERVER_HOST}" --port "${PORT}" \
    --num-inference-steps "${DENOISE_STEPS}" --inference-seed "${INFERENCE_SEED}" \
    --dynamic-batch-max-size "${DYNAMIC_BATCH_MAX_SIZE}" \
    --dynamic-batch-wait-ms "${DYNAMIC_BATCH_WAIT_MS}" \
    "${EXTRA_ARGS[@]}" \
    > "${SERVER_LOG_DIR}/policy.log" 2>&1
