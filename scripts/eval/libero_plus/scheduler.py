#!/usr/bin/env python
"""Dynamically assign LIBERO-plus tasks to ENV slots and model endpoints."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[2]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_worker import RESULT_FORMAT, task_result_path  # noqa: E402
from protocol import PROTOCOL  # noqa: E402


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_tasks(path: Path) -> list[tuple[str, int]]:
    tasks: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        fields = [field.strip() for field in raw.split(",")]
        if len(fields) != 2:
            raise ValueError(f"Invalid task line {line_number}: {raw!r}")
        task = (fields[0], int(fields[1]))
        if task in seen:
            raise ValueError(f"Duplicate task line {line_number}: {raw!r}")
        seen.add(task)
        tasks.append(task)
    if not tasks:
        raise ValueError(f"Task file is empty: {path}")
    return tasks


def completed_result(
    output_dir: Path,
    task: tuple[str, int],
    *,
    contract_sha256: str,
    num_trials: int,
) -> bool:
    suite, task_id = task
    path = task_result_path(output_dir, suite, task_id)
    if not path.is_file():
        return False
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "format": RESULT_FORMAT,
        "protocol": PROTOCOL,
        "contract_sha256": contract_sha256,
        "task_suite": suite,
        "task_id": task_id,
        "total_episodes": num_trials,
    }
    mismatch = {k: (v, payload.get(k)) for k, v in expected.items() if payload.get(k) != v}
    if mismatch:
        raise ValueError(f"Existing task result contract mismatch at {path}: {mismatch}")
    completed_trials = int(payload.get("completed_trials", -1))
    if completed_trials < 0 or completed_trials > num_trials:
        raise ValueError(
            f"Invalid completed_trials at {path}: {completed_trials}/{num_trials}"
        )
    return completed_trials == num_trials


@dataclass(frozen=True)
class EnvSlot:
    slot_id: str
    gpu_id: str


@dataclass
class RunningTask:
    task: tuple[str, int]
    attempt: int
    slot: EnvSlot
    endpoint: str
    process: subprocess.Popen
    log_handle: Any
    log_path: Path


def _worker_environment(base: dict[str, str], slot: EnvSlot, output_dir: Path) -> dict[str, str]:
    env = dict(base)
    env["CUDA_VISIBLE_DEVICES"] = slot.gpu_id
    env["MUJOCO_EGL_DEVICE_ID"] = slot.gpu_id
    cache_root = output_dir / "runtime" / "decoupled" / "env" / slot.slot_id
    for key, leaf in (
        ("TMPDIR", "tmp"),
        ("PYTHONPYCACHEPREFIX", "pycache"),
        ("TRITON_CACHE_DIR", "triton"),
        ("MPLCONFIGDIR", "matplotlib"),
        ("NUMBA_CACHE_DIR", "numba"),
    ):
        path = cache_root / leaf
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    return env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-file", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--env-gpu", action="append", required=True)
    parser.add_argument("--envs-per-gpu", type=int, default=1)
    parser.add_argument("--model-endpoint", action="append", required=True)
    parser.add_argument("--jobs-per-model-server", type=int, default=1)
    parser.add_argument("--max-task-retries", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.envs_per_gpu <= 0 or args.jobs_per_model_server <= 0:
        raise ValueError("envs-per-gpu and jobs-per-model-server must be positive")
    if args.max_task_retries < 0:
        raise ValueError("max-task-retries must be non-negative")
    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    if contract.get("contract_sha256") != args.contract_sha256:
        raise ValueError("Evaluation contract SHA256 mismatch")
    num_trials = int(contract["num_trials"])
    output_dir = args.output_dir.resolve()
    tasks = read_tasks(args.task_file.resolve())

    completed: list[tuple[str, int]] = []
    pending = deque()
    for task in tasks:
        if completed_result(
            output_dir,
            task,
            contract_sha256=args.contract_sha256,
            num_trials=num_trials,
        ):
            completed.append(task)
        else:
            pending.append(task)

    slots = [
        EnvSlot(slot_id=f"gpu{gpu_id}_env{index}", gpu_id=str(gpu_id))
        for gpu_id in args.env_gpu
        for index in range(args.envs_per_gpu)
    ]
    free_slots = list(slots)
    endpoint_usage: Counter[str] = Counter()
    attempts: Counter[tuple[str, int]] = Counter()
    permanent_failures: list[dict[str, Any]] = []
    running: list[RunningTask] = []
    runtime_root = output_dir / "runtime" / "decoupled" / "scheduler"
    log_root = runtime_root / "task_logs"
    log_root.mkdir(parents=True, exist_ok=True)
    status_path = runtime_root / "scheduler_status.json"

    def available_endpoint() -> str | None:
        for endpoint in args.model_endpoint:
            if endpoint_usage[endpoint] < args.jobs_per_model_server:
                return endpoint
        return None

    def write_status(state: str) -> None:
        _atomic_json(
            status_path,
            {
                "format": "tracewam-libero-plus-decoupled-scheduler-v1",
                "state": state,
                "protocol": PROTOCOL,
                "contract_sha256": args.contract_sha256,
                "tasks": len(tasks),
                "completed": len(completed),
                "pending": len(pending),
                "running": [
                    {
                        "suite": item.task[0],
                        "task_id": item.task[1],
                        "attempt": item.attempt,
                        "slot_id": item.slot.slot_id,
                        "endpoint": item.endpoint,
                        "pid": item.process.pid,
                        "log": str(item.log_path),
                    }
                    for item in running
                ],
                "permanent_failures": permanent_failures,
            },
        )

    try:
        write_status("running")
        while pending or running:
            while pending and free_slots:
                endpoint = available_endpoint()
                if endpoint is None:
                    break
                task = pending.popleft()
                slot = free_slots.pop(0)
                attempts[task] += 1
                attempt = attempts[task]
                suite, task_id = task
                log_path = log_root / f"{suite}_task{task_id}_attempt{attempt}.log"
                log_handle = log_path.open("w", encoding="utf-8")
                command = [
                    sys.executable,
                    str(SCRIPT_DIR / "env_worker.py"),
                    "--contract",
                    str(args.contract.resolve()),
                    "--contract-sha256",
                    args.contract_sha256,
                    "--suite",
                    suite,
                    "--task-id",
                    str(task_id),
                    "--endpoint",
                    endpoint,
                    "--slot-id",
                    slot.slot_id,
                ]
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    env=_worker_environment(dict(os.environ), slot, output_dir),
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                )
                endpoint_usage[endpoint] += 1
                running.append(
                    RunningTask(
                        task=task,
                        attempt=attempt,
                        slot=slot,
                        endpoint=endpoint,
                        process=process,
                        log_handle=log_handle,
                        log_path=log_path,
                    )
                )
                write_status("running")

            made_progress = False
            for item in list(running):
                returncode = item.process.poll()
                if returncode is None:
                    continue
                made_progress = True
                running.remove(item)
                item.log_handle.close()
                free_slots.append(item.slot)
                free_slots.sort(key=lambda slot: slot.slot_id)
                endpoint_usage[item.endpoint] -= 1
                valid = False
                if returncode == 0:
                    valid = completed_result(
                        output_dir,
                        item.task,
                        contract_sha256=args.contract_sha256,
                        num_trials=num_trials,
                    )
                if returncode == 0 and valid:
                    completed.append(item.task)
                elif item.attempt <= args.max_task_retries:
                    pending.append(item.task)
                else:
                    permanent_failures.append(
                        {
                            "suite": item.task[0],
                            "task_id": item.task[1],
                            "attempts": item.attempt,
                            "returncode": returncode,
                            "log": str(item.log_path),
                        }
                    )
                write_status("running")
            if not made_progress:
                time.sleep(0.2)
    except KeyboardInterrupt:
        for item in running:
            if item.process.poll() is None:
                item.process.terminate()
        for item in running:
            item.process.wait(timeout=30)
            item.log_handle.close()
        write_status("interrupted")
        raise

    state = "complete" if not permanent_failures else "complete_with_failures"
    write_status(state)
    if permanent_failures:
        raise RuntimeError(
            f"{len(permanent_failures)} tasks failed after retries; see {status_path}"
        )
    print(f"Decoupled evaluation complete: {len(completed)}/{len(tasks)} tasks", flush=True)


if __name__ == "__main__":
    main()
