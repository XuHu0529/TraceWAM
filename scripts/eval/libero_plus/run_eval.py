#!/usr/bin/env python
"""Launch resident TraceWAM model servers and a dynamic LIBERO-plus ENV pool."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[2]
SRC = ROOT / "src"
for path in (SCRIPT_DIR, SRC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from protocol import PROTOCOL, contract_sha256  # noqa: E402
from runtime import DEFAULT_DATASETS_DIR, configure_subprocess_environment  # noqa: E402
from task_list import (  # noqa: E402
    DEFAULT_CLASSIFICATION,
    DEFAULT_SUITES,
    load_classification,
    select_tasks,
    write_task_list,
)
from tracewam.utils.config_resolvers import register_default_resolvers  # noqa: E402

register_default_resolvers()

TASK_DESCRIPTION_PROTOCOL = "libero_plus_semantic_v1"
DEFAULT_TASK_FILE = (
    ROOT / "third_party" / "LIBERO-plus" / "task_configs" / "all_except_sensor_noise.txt"
)
BLOCKED_OVERRIDE_KEYS = {
    "task",
    "ckpt",
    "gpu_id",
    "EVALUATION.task_suite_name",
    "EVALUATION.task_id",
    "EVALUATION.num_trials",
    "EVALUATION.output_dir",
    "EVALUATION.dataset_stats_path",
    "EVALUATION.task_description_protocol",
}


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _validate_overrides(overrides: list[str]) -> None:
    for override in overrides:
        key = override.split("=", 1)[0].lstrip("+~")
        if key in BLOCKED_OVERRIDE_KEYS or key.startswith("MULTIRUN."):
            raise ValueError(f"Override {override!r} is managed by this launcher")


def _parse_gpu_list(value: str | None) -> list[str]:
    if value is None:
        return []
    result = [item.strip() for item in value.split(",") if item.strip()]
    if len(result) != len(set(result)):
        raise ValueError(f"GPU list contains duplicates: {value}")
    return result


def _default_gpu_split() -> tuple[list[str], list[str]]:
    visible = _parse_gpu_list(os.environ.get("CUDA_VISIBLE_DEVICES"))
    if not visible:
        raise ValueError("Pass --model-gpus and --env-gpus, or set CUDA_VISIBLE_DEVICES")
    if len(visible) == 1:
        return visible, visible
    return visible[:1], visible[1:]


def _validate_task_file(path: Path) -> None:
    records = [raw for raw in path.read_text(encoding="utf-8").splitlines() if raw.strip()]
    if not records:
        raise ValueError(f"Task file is empty: {path}")
    for line_number, raw in enumerate(records, 1):
        fields = raw.split(",")
        if len(fields) != 2:
            raise ValueError(f"Invalid task line {line_number}: {raw!r}")
        int(fields[1])


def _snapshot(source: Path, destination: Path) -> Path:
    contents = source.read_text(encoding="utf-8")
    if destination.is_file():
        if destination.read_text(encoding="utf-8") != contents:
            raise ValueError(
                f"Task snapshot mismatch at {destination}; use a new output directory"
            )
        return destination
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    temporary.write_text(contents, encoding="utf-8")
    os.replace(temporary, destination)
    return destination


def _compose_eval_config(
    task_name: str,
    checkpoint: Path,
    dataset_stats: Path,
    output_dir: Path,
    num_trials: int,
    overrides: list[str],
):
    hydra_overrides = [
        f"task={task_name}",
        f"ckpt={checkpoint}",
        "gpu_id=0",
        f"EVALUATION.output_dir={output_dir}",
        f"EVALUATION.num_trials={num_trials}",
        f"EVALUATION.dataset_stats_path={dataset_stats}",
        f"+EVALUATION.task_description_protocol={TASK_DESCRIPTION_PROTOCOL}",
        *overrides,
    ]
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return compose(config_name="sim_libero.yaml", overrides=hydra_overrides)


def _write_contract(
    path: Path,
    *,
    cfg: Any,
    task_name: str,
    checkpoint: Path,
    dataset_stats: Path,
    output_dir: Path,
    overrides: list[str],
    request_timeout_s: float,
    request_retries: int,
    save_rollout_video: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "format": "tracewam-libero-plus-decoupled-contract-v1",
        "protocol": PROTOCOL,
        "task_description_protocol": TASK_DESCRIPTION_PROTOCOL,
        "task_name": task_name,
        "checkpoint": str(checkpoint),
        "checkpoint_size": checkpoint.stat().st_size,
        "dataset_stats": str(dataset_stats),
        "dataset_stats_size": dataset_stats.stat().st_size,
        "output_dir": str(output_dir),
        "num_trials": int(cfg.EVALUATION.num_trials),
        "seed": None if cfg.get("seed") is None else int(cfg.seed),
        "num_steps_wait": int(cfg.EVALUATION.get("num_steps_wait", 10)),
        "replan_steps": int(cfg.EVALUATION.get("replan_steps", 8)),
        "skip_get_obs_within_replan": bool(cfg.EVALUATION.get("skip_get_obs_within_replan", False)),
        "binarize_gripper": bool(cfg.EVALUATION.get("binarize_gripper", False)),
        "num_inference_steps": int(
            cfg.EVALUATION.get("num_inference_steps", cfg.eval_num_inference_steps)
        ),
        "request_timeout_s": float(request_timeout_s),
        "request_retries": int(request_retries),
        "save_rollout_video": bool(save_rollout_video),
        "hydra_overrides": list(overrides),
    }
    payload["contract_sha256"] = contract_sha256(payload)
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise ValueError(
                f"Evaluation contract mismatch at {path}; use a new output directory"
            )
        return existing
    _atomic_json(path, payload)
    return payload


def _server_environment(base: dict[str, str], gpu: str, output_dir: Path) -> dict[str, str]:
    env = dict(base)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    cache_root = output_dir / "runtime" / "decoupled" / "model" / f"gpu{gpu}"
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


def _wait_for_server(endpoint: str, process: subprocess.Popen, *, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        returncode = process.poll()
        if returncode is not None:
            raise RuntimeError(
                f"Model server {endpoint} exited during startup with code {returncode}"
            )
        try:
            with urllib.request.urlopen(f"{endpoint}/health", timeout=2) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if payload.get("ok") and payload.get("protocol") == PROTOCOL:
                return
        except (OSError, urllib.error.URLError, json.JSONDecodeError):
            time.sleep(1)
    raise TimeoutError(f"Timed out waiting for model server: {endpoint}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-name", default="libero_tracewam")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-file", type=Path)
    parser.add_argument("--classification", type=Path, default=DEFAULT_CLASSIFICATION)
    parser.add_argument("--suite", action="append", dest="suites")
    parser.add_argument("--category", action="append", dest="categories")
    parser.add_argument("--difficulty", action="append", type=int, dest="difficulties")
    parser.add_argument("--task-index", action="append", type=int, dest="task_indices")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-trials", type=int, default=1)
    parser.add_argument("--model-gpus", help="Comma-separated physical GPU IDs")
    parser.add_argument("--env-gpus", help="Comma-separated physical GPU IDs")
    parser.add_argument("--envs-per-gpu", type=int, default=1)
    parser.add_argument("--jobs-per-model-server", type=int, default=2)
    parser.add_argument("--batch-max-size", type=int, default=4)
    parser.add_argument("--batch-wait-ms", type=float, default=10.0)
    parser.add_argument("--model-host", default="127.0.0.1")
    parser.add_argument("--model-port-base", type=int, default=19300)
    parser.add_argument("--server-startup-timeout-s", type=float, default=900.0)
    parser.add_argument("--request-timeout-s", type=float, default=180.0)
    parser.add_argument("--request-retries", type=int, default=2)
    parser.add_argument("--max-task-retries", type=int, default=2)
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--no-rollout-video", action="store_true")
    parser.add_argument("--create-only", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args, overrides = parser.parse_known_args()
    unsupported = [value for value in overrides if value.startswith("--")]
    if unsupported:
        parser.error(f"unrecognized arguments: {' '.join(unsupported)}")
    _validate_overrides(overrides)
    if args.num_trials <= 0:
        raise ValueError("num-trials must be positive")
    if args.envs_per_gpu <= 0 or args.jobs_per_model_server <= 0:
        raise ValueError("envs-per-gpu and jobs-per-model-server must be positive")
    if args.batch_max_size <= 0 or args.batch_wait_ms < 0:
        raise ValueError("batch-max-size must be positive and batch-wait-ms non-negative")

    checkpoint = args.ckpt.expanduser().resolve()
    dataset_stats = args.dataset_stats.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if not dataset_stats.is_file():
        raise FileNotFoundError(f"Dataset stats not found: {dataset_stats}")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    inline_selection = any(
        (args.suites, args.categories, args.difficulties, args.task_indices, args.limit is not None)
    )
    if args.task_file:
        if inline_selection:
            raise ValueError("--task-file cannot be combined with inline task selectors")
        source_task_file = args.task_file.expanduser().resolve()
        _validate_task_file(source_task_file)
    elif inline_selection:
        records = select_tasks(
            load_classification(args.classification),
            suites=args.suites or DEFAULT_SUITES,
            categories=args.categories,
            difficulties=args.difficulties,
            task_indices=args.task_indices,
            limit=args.limit,
        )
        source_task_file = write_task_list(output_dir / "tasks.txt", records)
    else:
        source_task_file = DEFAULT_TASK_FILE.resolve()
        _validate_task_file(source_task_file)
    task_file = _snapshot(source_task_file, output_dir / "tasks.txt")

    cfg = _compose_eval_config(
        args.task_name, checkpoint, dataset_stats, output_dir, args.num_trials, overrides
    )
    if bool(cfg.EVALUATION.get("use_action_ensembler", False)):
        raise ValueError("Set EVALUATION.use_action_ensembler=false for decoupled evaluation.")
    contract = _write_contract(
        output_dir / "decoupled_evaluation_contract.json",
        cfg=cfg,
        task_name=args.task_name,
        checkpoint=checkpoint,
        dataset_stats=dataset_stats,
        output_dir=output_dir,
        overrides=overrides,
        request_timeout_s=args.request_timeout_s,
        request_retries=args.request_retries,
        save_rollout_video=not args.no_rollout_video,
    )
    if args.create_only:
        print(f"Created decoupled task plan: {task_file}")
        print(f"Contract SHA256: {contract['contract_sha256']}")
        return

    model_gpus = _parse_gpu_list(args.model_gpus)
    env_gpus = _parse_gpu_list(args.env_gpus)
    if not model_gpus or not env_gpus:
        default_model_gpus, default_env_gpus = _default_gpu_split()
        model_gpus = model_gpus or default_model_gpus
        env_gpus = env_gpus or default_env_gpus

    config_dir = (
        args.config_dir.expanduser().resolve()
        if args.config_dir
        else output_dir / "runtime" / "libero-plus" / "config"
    )
    base_env = configure_subprocess_environment(
        os.environ,
        config_dir=config_dir,
        datasets_dir=args.datasets_dir,
        require_assets=True,
        require_dependencies=True,
    )
    model_log_root = output_dir / "runtime" / "decoupled" / "model_logs"
    model_log_root.mkdir(parents=True, exist_ok=True)
    servers: list[tuple[subprocess.Popen, Any, Path, str]] = []
    endpoints: list[str] = []
    try:
        for index, gpu in enumerate(model_gpus):
            port = args.model_port_base + index
            endpoint = f"http://{args.model_host}:{port}"
            log_path = model_log_root / f"gpu{gpu}_port{port}.log"
            log_handle = log_path.open("w", encoding="utf-8")
            command = [
                sys.executable,
                str(SCRIPT_DIR / "model_server.py"),
                "--task-name",
                args.task_name,
                "--ckpt",
                str(checkpoint),
                "--dataset-stats",
                str(dataset_stats),
                "--host",
                args.model_host,
                "--port",
                str(port),
                "--batch-max-size",
                str(args.batch_max_size),
                "--batch-wait-ms",
                str(args.batch_wait_ms),
                *overrides,
            ]
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=_server_environment(base_env, gpu, output_dir),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            servers.append((process, log_handle, log_path, endpoint))
            endpoints.append(endpoint)
        for process, _, log_path, endpoint in servers:
            try:
                _wait_for_server(endpoint, process, timeout_s=args.server_startup_timeout_s)
            except Exception as exc:
                raise RuntimeError(f"Model server startup failed; see {log_path}") from exc

        scheduler_command = [
            sys.executable,
            str(SCRIPT_DIR / "scheduler.py"),
            "--task-file",
            str(task_file),
            "--contract",
            str(output_dir / "decoupled_evaluation_contract.json"),
            "--contract-sha256",
            contract["contract_sha256"],
            "--output-dir",
            str(output_dir),
            "--envs-per-gpu",
            str(args.envs_per_gpu),
            "--jobs-per-model-server",
            str(args.jobs_per_model_server),
            "--max-task-retries",
            str(args.max_task_retries),
        ]
        for gpu in env_gpus:
            scheduler_command.extend(["--env-gpu", gpu])
        for endpoint in endpoints:
            scheduler_command.extend(["--model-endpoint", endpoint])
        subprocess.run(scheduler_command, cwd=ROOT, env=base_env, check=True)
        subprocess.run(
            [
                sys.executable,
                str(SCRIPT_DIR / "summarize.py"),
                "--output-dir",
                str(output_dir),
                "--classification",
                str(args.classification.resolve()),
                "--task-file",
                str(task_file),
            ],
            cwd=ROOT,
            env=base_env,
            check=True,
        )
    finally:
        for process, _, _, _ in servers:
            if process.poll() is None:
                process.terminate()
        for process, log_handle, _, _ in servers:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            log_handle.close()


if __name__ == "__main__":
    main()
