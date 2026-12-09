#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "${REPO_ROOT}"

ROBOCASA_PYTHON=${ROBOCASA_PYTHON:-python}
mkdir -p "${WORKER_RUNTIME}"
WORKER_LOG_DIR=${WORKER_LOG_DIR:-${WORKER_RUNTIME}}
mkdir -p "${WORKER_LOG_DIR}" "${WORKER_RUNTIME}/mjcf"

export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="${GPU_ID}"
export ROBOCASA_MJCF_TMPDIR="${WORKER_RUNTIME}/mjcf"
export XDG_CACHE_HOME="${WORKER_RUNTIME}/xdg"
export NUMBA_CACHE_DIR="${WORKER_RUNTIME}/numba" TRITON_CACHE_DIR="${WORKER_RUNTIME}/triton"
export MPLCONFIGDIR="${WORKER_RUNTIME}/matplotlib" MESA_SHADER_CACHE_DIR="${WORKER_RUNTIME}/mesa"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export MUJOCO_EGL_DEVICE_ID="${GPU_ID}"
if [[ -z ${__EGL_VENDOR_LIBRARY_FILENAMES:-} && ! -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json && -f "${REPO_ROOT}/configs/eval/nvidia_egl_vendor.json" ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="${REPO_ROOT}/configs/eval/nvidia_egl_vendor.json"
fi
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

"${ROBOCASA_PYTHON}" scripts/eval/robocasa_gr1/evaluate.py \
    --host "${POLICY_SERVER_HOST}" --port "${PORT}" \
    --trials "${TRIALS}" --seed-start "${SEED_START}" \
    --max-steps "${MAX_STEPS}" --replan-steps "${REPLAN_STEPS}" --save-video \
    --eval-suite "${EVAL_SUITE}" \
    --output-root "${OUTPUT_ROOT}" --dynamic --worker-id "${SHARD_INDEX}" --num-workers "${NUM_SHARDS}" \
    --scheduler-root "${SCHEDULER_ROOT}" --max-episode-retries "${MAX_EPISODE_RETRIES}" \
    --tasks "$@" > "${WORKER_LOG_DIR}/simulator.log" 2>&1
