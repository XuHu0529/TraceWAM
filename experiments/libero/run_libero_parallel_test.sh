#!/usr/bin/env bash
# Dynamic multi-GPU parallel LIBERO evaluation launcher for TraceWAM.

run_libero_eval() {
    local task_list_file=$1
    echo "task_file: $task_list_file"

    require_non_empty() {
        local var_name="$1"
        local var_val="${!var_name}"
        if [ -z "$var_val" ]; then
            echo "Error: required variable $var_name is not set"
            exit 1
        fi
    }

    ROOT_DIR=${ROOT_DIR:-"$(pwd)"}
    export ROOT_DIR
    LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-"$ROOT_DIR/.libero"}
    export LIBERO_CONFIG_PATH
    case ":${PYTHONPATH:-}:" in
        *":$ROOT_DIR/src:"*) ;;
        *) PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}" ;;
    esac
    if [ -d "$ROOT_DIR/third_party/LIBERO" ]; then
        case ":${PYTHONPATH:-}:" in
            *":$ROOT_DIR/third_party/LIBERO:"*) ;;
            *) PYTHONPATH="$ROOT_DIR/third_party/LIBERO${PYTHONPATH:+:$PYTHONPATH}" ;;
        esac
    fi
    export PYTHONPATH
    MUJOCO_GL=${MUJOCO_GL:-egl}
    PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
    export MUJOCO_GL PYOPENGL_PLATFORM

    RUN_ID=${RUN_ID:-"eval_$(date +%Y%m%d_%H%M%S)"}
    export RUN_ID
    EVAL_RESULTS_ROOT=${TRACEWAM_EVAL_RESULTS_ROOT:-"$ROOT_DIR/evaluate_results"}
    OUTPUT_DIR=${OUTPUT_DIR:-"$EVAL_RESULTS_ROOT/libero/$RUN_ID"}
    export OUTPUT_DIR
    SESSION_NAME="tracewam_libero_eval"
    EXP_NAME=${EXP_NAME:-""}
    export EXP_NAME
    PYTHON_EXEC=${PYTHON_EXEC:-python}
    export PYTHON_EXEC

    tmux_is_usable() {
        command -v tmux >/dev/null 2>&1 || return 1
        local probe_session="tracewam_probe_$$"
        tmux new-session -d -s "$probe_session" >/dev/null 2>&1 || return 1
        tmux kill-session -t "$probe_session" >/dev/null 2>&1 || true
        return 0
    }

    if tmux_is_usable; then
        USE_TMUX=1
    else
        USE_TMUX=0
    fi

    mkdir -p "$OUTPUT_DIR"
    echo "Evaluation results will be saved to: $OUTPUT_DIR"

    copied_task_list_file="$OUTPUT_DIR/$(basename "$task_list_file")"
    if [ "$(readlink -f "$task_list_file")" != "$(readlink -f "$copied_task_list_file")" ]; then
        cp "$task_list_file" "$OUTPUT_DIR/"
    fi
    task_list_file="$copied_task_list_file"

    if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
        require_non_empty "NUM_GPUS"
        AVAILABLE_GPUS=$(seq 0 $((NUM_GPUS-1)) | tr '\n' ',' | sed 's/,$//')
    else
        AVAILABLE_GPUS=$CUDA_VISIBLE_DEVICES
        NUM_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
    fi
    export NUM_GPUS
    IFS=',' read -r -a GPU_ARRAY <<< "$AVAILABLE_GPUS"

    require_non_empty "MAX_TASKS_PER_GPU"
    require_non_empty "NUM_TRIALS"
    TMUX_GRID_ROWS=${TMUX_GRID_ROWS:-1}
    TMUX_GRID_COLS=${TMUX_GRID_COLS:-$((MAX_TASKS_PER_GPU + 1))}
    GRID_ROWS=$TMUX_GRID_ROWS
    GRID_COLS=$TMUX_GRID_COLS
    MAX_PANES=$((GRID_ROWS * GRID_COLS - 1))

    GPU_LOAD_FILE="$OUTPUT_DIR/gpu_load.txt"
    TASK_GPU_MAP_FILE="$OUTPUT_DIR/task_gpu_map.txt"
    TASK_STATUS_DIR="$OUTPUT_DIR/task_status"
    TASK_LOG_DIR="$OUTPUT_DIR/task_logs"
    FAILED_TASKS_FILE="$OUTPUT_DIR/failed_tasks.txt"
    mkdir -p "$TASK_STATUS_DIR" "$TASK_LOG_DIR"
    : > "$FAILED_TASKS_FILE"

    init_gpu_load_tracking() {
        > "$GPU_LOAD_FILE"
        > "$TASK_GPU_MAP_FILE"
        for gpu in "${GPU_ARRAY[@]}"; do
            echo "$gpu:0" >> "$GPU_LOAD_FILE"
        done
    }

    get_gpu_load() {
        local gpu_id=$1
        local load
        load=$(grep "^$gpu_id:" "$GPU_LOAD_FILE" | cut -d: -f2)
        echo "${load:-0}"
    }

    update_gpu_load() {
        local gpu_id=$1
        local new_load=$2
        local temp_file="$GPU_LOAD_FILE.tmp"
        if [ -f "$GPU_LOAD_FILE" ]; then
            grep -v "^${gpu_id}:" "$GPU_LOAD_FILE" > "$temp_file" 2>/dev/null || true
        else
            > "$temp_file"
        fi
        echo "${gpu_id}:${new_load}" >> "$temp_file"
        mv "$temp_file" "$GPU_LOAD_FILE"
    }

    increment_gpu_load() {
        local gpu_id=$1
        local new_load=$(( $(get_gpu_load "$gpu_id") + 1 ))
        update_gpu_load "$gpu_id" "$new_load"
        echo "$new_load"
    }

    decrement_gpu_load() {
        local gpu_id=$1
        local new_load=$(( $(get_gpu_load "$gpu_id") - 1 ))
        [ "$new_load" -lt 0 ] && new_load=0
        update_gpu_load "$gpu_id" "$new_load"
        echo "$new_load"
    }

    find_least_loaded_gpu() {
        local min_load=999999
        local best_gpu=""
        for gpu in "${GPU_ARRAY[@]}"; do
            local load
            load=$(get_gpu_load "$gpu")
            if [ "$load" -lt "$min_load" ] && [ "$load" -lt "$MAX_TASKS_PER_GPU" ]; then
                min_load=$load
                best_gpu=$gpu
            fi
        done
        echo "$best_gpu"
    }

    record_task_gpu_mapping() { echo "$1,$2:$3" >> "$TASK_GPU_MAP_FILE"; }
    get_task_gpu() { grep "^$1,$2:" "$TASK_GPU_MAP_FILE" | cut -d: -f2; }

    append_unique_pending_task() {
        local task_key="$1,$2"
        if [ ! -f "$PENDING_TASKS_FILE" ] || ! grep -qxF "$task_key" "$PENDING_TASKS_FILE"; then
            echo "$task_key" >> "$PENDING_TASKS_FILE"
        fi
    }

    mark_task_failed() {
        echo "$(date '+%Y-%m-%d %H:%M:%S'),$1,$2,gpu=$3,rc=$4,log=$5" >> "$FAILED_TASKS_FILE"
    }

    CKPT=${CKPT:-""}
    CONFIG=${CONFIG:-""}
    require_non_empty "CKPT"
    require_non_empty "CONFIG"
    CONFIG="${CONFIG#configs/}"
    CONFIG="${CONFIG#task/}"
    CONFIG="${CONFIG%.yaml}"
    export CKPT CONFIG

    init_gpu_load_tracking

    if [ "$USE_TMUX" -eq 1 ]; then
        if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
            tmux kill-session -t "$SESSION_NAME"
        fi
        tmux new-session -d -s "$SESSION_NAME"
    fi

    create_grid_layout() {
        [ "$USE_TMUX" -eq 1 ] || return 0
        local window=$1
        if [ "$window" -gt 0 ]; then
            if ! tmux list-windows -t "$SESSION_NAME" | grep -q "^$window:"; then
                tmux new-window -t "$SESSION_NAME:$window"
            fi
        fi
        local pane_count
        pane_count=$(tmux list-panes -t "$SESSION_NAME:$window" | wc -l)
        for ((i=pane_count; i<GRID_ROWS*GRID_COLS-1; i++)); do
            tmux split-window -t "$SESSION_NAME:$window"
            tmux select-layout -t "$SESSION_NAME:$window" tiled
        done
    }

    [ "$USE_TMUX" -eq 1 ] && create_grid_layout 0
    NEXT_PANE_INDEX=0

    ensure_pane_exists() {
        [ "$USE_TMUX" -eq 1 ] || return 0
        local window_id=$1 pane_id=$2
        if [ "$window_id" -gt 0 ]; then
            if ! tmux list-windows -t "$SESSION_NAME" | grep -q "^$window_id:" 2>/dev/null; then
                tmux new-window -t "$SESSION_NAME:$window_id" 2>/dev/null
                create_grid_layout "$window_id"
            fi
        fi
        if [ "$pane_id" -eq 0 ] && [ "$window_id" -gt 0 ]; then
            create_grid_layout "$window_id"
        fi
    }

    launch_task_background() {
        local suite=$1 task_id=$2 gpu_id=$3
        local status_file="$TASK_STATUS_DIR/${suite}_task${task_id}.status"
        local result_file="$OUTPUT_DIR/$suite/gpu${gpu_id}_task${task_id}_results.json"
        local log_file="$TASK_LOG_DIR/${suite}_task${task_id}_gpu${gpu_id}.log"
        local runtime_dir="$OUTPUT_DIR/runtime/tasks/${suite}_task${task_id}_gpu${gpu_id}"
        rm -f "$status_file"
        mkdir -p "$runtime_dir/pycache" "$runtime_dir/matplotlib" "$runtime_dir/numba" "$runtime_dir/triton" "$runtime_dir/tmp"
        (
            cd "$ROOT_DIR" || exit 1
            export EXP_NAME PYTHONPATH LIBERO_CONFIG_PATH MUJOCO_GL PYOPENGL_PLATFORM
            export PYTHONPYCACHEPREFIX="$runtime_dir/pycache" MPLCONFIGDIR="$runtime_dir/matplotlib"
            export NUMBA_CACHE_DIR="$runtime_dir/numba" TRITON_CACHE_DIR="$runtime_dir/triton" TMPDIR="$runtime_dir/tmp"
            CUDA_VISIBLE_DEVICES=$gpu_id MUJOCO_EGL_DEVICE_ID=$gpu_id "$PYTHON_EXEC" experiments/libero/eval_libero_single.py \
                task="$CONFIG" ckpt="$CKPT" \
                EVALUATION.task_suite_name="$suite" EVALUATION.task_id="$task_id" gpu_id="$gpu_id" \
                EVALUATION.num_trials="$NUM_TRIALS" EVALUATION.output_dir="$OUTPUT_DIR" ${EXTRA_ARGS:-} > "$log_file" 2>&1
            rc=$?
            if [ $rc -eq 0 ] && [ -f "$result_file" ]; then
                echo "SUCCESS|$gpu_id|$rc|$(date +%s)|$log_file" > "$status_file"
            else
                echo "FAILED|$gpu_id|$rc|$(date +%s)|$log_file" > "$status_file"
            fi
        ) &
    }

    launch_task_on_pane() {
        local suite=$1 task_id=$2 gpu_id=$3 pane_info=$4
        local status_file="$TASK_STATUS_DIR/${suite}_task${task_id}.status"
        local result_file="$OUTPUT_DIR/$suite/gpu${gpu_id}_task${task_id}_results.json"
        local log_file="$TASK_LOG_DIR/${suite}_task${task_id}_gpu${gpu_id}.log"
        local runtime_dir="$OUTPUT_DIR/runtime/tasks/${suite}_task${task_id}_gpu${gpu_id}"
        rm -f "$status_file"
        mkdir -p "$runtime_dir/pycache" "$runtime_dir/matplotlib" "$runtime_dir/numba" "$runtime_dir/triton" "$runtime_dir/tmp"
        tmux select-pane -t "$SESSION_NAME:$pane_info" 2>/dev/null
        tmux send-keys -t "$SESSION_NAME:$pane_info" "cd '$ROOT_DIR' && export EXP_NAME='$EXP_NAME' PYTHONPATH='$PYTHONPATH' LIBERO_CONFIG_PATH='$LIBERO_CONFIG_PATH' MUJOCO_GL='$MUJOCO_GL' PYOPENGL_PLATFORM='$PYOPENGL_PLATFORM' PYTHONPYCACHEPREFIX='$runtime_dir/pycache' MPLCONFIGDIR='$runtime_dir/matplotlib' NUMBA_CACHE_DIR='$runtime_dir/numba' TRITON_CACHE_DIR='$runtime_dir/triton' TMPDIR='$runtime_dir/tmp' && CUDA_VISIBLE_DEVICES=$gpu_id MUJOCO_EGL_DEVICE_ID=$gpu_id '$PYTHON_EXEC' experiments/libero/eval_libero_single.py task=$CONFIG ckpt=$CKPT EVALUATION.task_suite_name=$suite EVALUATION.task_id=$task_id gpu_id=$gpu_id EVALUATION.num_trials=$NUM_TRIALS EVALUATION.output_dir=$OUTPUT_DIR ${EXTRA_ARGS:-} > '$log_file' 2>&1; rc=\$?; if [ \$rc -eq 0 ] && [ -f '$result_file' ]; then echo \"SUCCESS|$gpu_id|\$rc|\$(date +%s)|$log_file\" > '$status_file'; else echo \"FAILED|$gpu_id|\$rc|\$(date +%s)|$log_file\" > '$status_file'; fi" C-m 2>/dev/null
    }

    launch_task() {
        local suite=$1 task_id=$2 gpu_id=$3 pane_info=$4
        record_task_gpu_mapping "$suite" "$task_id" "$gpu_id"
        local new_load
        new_load=$(increment_gpu_load "$gpu_id")
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Assigned $suite task_id=$task_id -> GPU$gpu_id (load: $new_load/$MAX_TASKS_PER_GPU)"
        if [ "$USE_TMUX" -eq 1 ]; then
            launch_task_on_pane "$suite" "$task_id" "$gpu_id" "$pane_info"
        else
            launch_task_background "$suite" "$task_id" "$gpu_id"
        fi
    }

    cleanup_completed_tasks() {
        CLEANED_COUNT=0
        NEW_FAILURE_COUNT=0
        [ -s "$TASK_GPU_MAP_FILE" ] || return 0
        local temp_map="$TASK_GPU_MAP_FILE.cleanup"
        > "$temp_map"
        while IFS=: read -r task_info gpu_id; do
            [ -z "$task_info" ] && continue
            local suite task_id
            suite=$(echo "$task_info" | cut -d, -f1)
            task_id=$(echo "$task_info" | cut -d, -f2)
            local status_file="$TASK_STATUS_DIR/${suite}_task${task_id}.status"
            if ls "$OUTPUT_DIR/$suite"/gpu*_task"${task_id}"_results.json 1>/dev/null 2>&1; then
                decrement_gpu_load "$gpu_id" >/dev/null
                rm -f "$status_file"
                ((CLEANED_COUNT++))
                continue
            fi
            if [ -f "$status_file" ]; then
                IFS='|' read -r status _ status_rc _ status_log < "$status_file"
                if [ "$status" = "FAILED" ]; then
                    decrement_gpu_load "$gpu_id" >/dev/null
                    mark_task_failed "$suite" "$task_id" "$gpu_id" "${status_rc:-unknown}" "${status_log:-unknown}"
                    ((NEW_FAILURE_COUNT++))
                    rm -f "$status_file"
                    continue
                fi
                if [ "$status" = "SUCCESS" ]; then
                    decrement_gpu_load "$gpu_id" >/dev/null
                    rm -f "$status_file"
                    ((CLEANED_COUNT++))
                    continue
                fi
            fi
            echo "$task_info:$gpu_id" >> "$temp_map"
        done < "$TASK_GPU_MAP_FILE"
        mv "$temp_map" "$TASK_GPU_MAP_FILE"
    }

    PENDING_TASKS_FILE="$OUTPUT_DIR/pending_tasks.txt"
    cp "$task_list_file" "$PENDING_TASKS_FILE"
    local total_tasks monitoring_interval max_launch_per_round
    total_tasks=$(wc -l < "$task_list_file")
    monitoring_interval=${MONITORING_INTERVAL:-10}
    max_launch_per_round=${MAX_LAUNCH_PER_ROUND:-$MAX_TASKS_PER_GPU}

    while true; do
        cleanup_completed_tasks
        if [ "$NEW_FAILURE_COUNT" -gt 0 ]; then
            echo "Detected failed subtasks; see $FAILED_TASKS_FILE"
            cat "$FAILED_TASKS_FILE"
            return 2
        fi

        total_completed=$(find "$OUTPUT_DIR" -type f -name "gpu*_task*_results.json" | wc -l)
        if [ "$total_completed" -eq "$total_tasks" ]; then
            echo "All $total_tasks LIBERO tasks completed!"
            break
        fi

        launched_this_round=0
        temp_pending="$PENDING_TASKS_FILE.processing"
        cp "$PENDING_TASKS_FILE" "$temp_pending" 2>/dev/null || continue
        > "$PENDING_TASKS_FILE"

        while IFS=, read -r suite task_id; do
            [ -z "$suite" ] && continue
            if ls "$OUTPUT_DIR/$suite"/gpu*_task"${task_id}"_results.json 1>/dev/null 2>&1; then
                continue
            fi
            if [ -n "$(get_task_gpu "$suite" "$task_id")" ]; then
                continue
            fi
            gpu_id=$(find_least_loaded_gpu)
            if [ -n "$gpu_id" ]; then
                window_id=$((NEXT_PANE_INDEX / MAX_PANES))
                pane_id=$((NEXT_PANE_INDEX % MAX_PANES))
                ensure_pane_exists "$window_id" "$pane_id"
                NEXT_PANE_INDEX=$((NEXT_PANE_INDEX + 1))
                launch_task "$suite" "$task_id" "$gpu_id" "$window_id.$pane_id"
                ((launched_this_round++))
                if [ "$launched_this_round" -ge "$max_launch_per_round" ]; then
                    while IFS=, read -r rem_suite rem_id; do
                        [ -n "$rem_suite" ] && append_unique_pending_task "$rem_suite" "$rem_id"
                    done
                    break
                fi
            else
                append_unique_pending_task "$suite" "$task_id"
            fi
        done < "$temp_pending"
        rm -f "$temp_pending"
        sleep "$monitoring_interval"
    done

    rm -f "$PENDING_TASKS_FILE" "$PENDING_TASKS_FILE.processing"
    "$PYTHON_EXEC" experiments/libero/summarize_results.py --output_dir="$OUTPUT_DIR"
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    if [ $# -lt 1 ]; then
        echo "Usage: $0 <task_file>"
        exit 1
    fi
    run_libero_eval "$1"
    exit $?
fi
