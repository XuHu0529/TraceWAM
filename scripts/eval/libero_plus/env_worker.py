#!/usr/bin/env python
"""Evaluate one LIBERO-plus task against a remote TraceWAM model server."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[2]
SRC = ROOT / "src"
for path in (SCRIPT_DIR, SRC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from policy_client import PolicyClient  # noqa: E402
from protocol import PROTOCOL  # noqa: E402


RESULT_FORMAT = "tracewam-libero-plus-decoupled-task-result-v1"
EPISODE_FORMAT = "tracewam-libero-plus-decoupled-episode-result-v1"
MAX_STEPS = {
    "libero_spatial": 400,
    "libero_object": 400,
    "libero_goal": 400,
    "libero_10": 700,
    "libero_90": 700,
}


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def task_result_path(output_dir: Path, suite: str, task_id: int) -> Path:
    return output_dir / suite / f"decoupled_task{task_id}_results.json"


def episode_result_path(
    output_dir: Path, suite: str, task_id: int, trial_idx: int
) -> Path:
    return (
        output_dir
        / suite
        / "decoupled_episode_results"
        / f"task_{task_id:04d}"
        / f"trial_{trial_idx:04d}.json"
    )


def _existing_episode(
    path: Path,
    *,
    contract_sha256: str,
    suite: str,
    task_id: int,
    trial_idx: int,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "format": EPISODE_FORMAT,
        "protocol": PROTOCOL,
        "contract_sha256": contract_sha256,
        "task_suite": suite,
        "task_id": task_id,
        "trial_idx": trial_idx,
    }
    mismatch = {k: (v, payload.get(k)) for k, v in expected.items() if payload.get(k) != v}
    if mismatch:
        raise ValueError(f"Existing episode result contract mismatch at {path}: {mismatch}")
    if not isinstance(payload.get("success"), bool):
        raise ValueError(f"Existing episode result has invalid success field: {path}")
    return payload


def _write_task_result(
    *,
    output_dir: Path,
    suite: str,
    task_id: int,
    num_trials: int,
    task_description: str,
    contract_sha256: str,
    endpoint: str,
    slot_id: str,
    episode_records: list[dict[str, Any]],
    started_at: float,
) -> dict[str, Any]:
    successes = [int(r["trial_idx"]) for r in episode_records if bool(r["success"])]
    failures = [int(r["trial_idx"]) for r in episode_records if not bool(r["success"])]
    batch_sizes = [
        int(bs) for r in episode_records for bs in r.get("model_batch_sizes", [])
    ]
    result = {
        "format": RESULT_FORMAT,
        "protocol": PROTOCOL,
        "contract_sha256": contract_sha256,
        "task_suite": suite,
        "task_id": task_id,
        "task_description": task_description,
        "total_episodes": num_trials,
        "completed_trials": len(episode_records),
        "successes": len(successes),
        "success_episodes": successes,
        "failure_episodes": failures,
        "model_requests": len(batch_sizes),
        "mean_model_batch_size": float(np.mean(batch_sizes)) if batch_sizes else None,
        "max_model_batch_size": max(batch_sizes) if batch_sizes else None,
        "endpoint": endpoint,
        "last_slot_id": slot_id,
        "duration": time.time() - started_at,
    }
    _atomic_json(task_result_path(output_dir, suite, task_id), result)
    return result


def _run_episode(
    *,
    env: Any,
    initial_state: Any,
    client: PolicyClient,
    contract: dict[str, Any],
    suite: str,
    task_id: int,
    trial_idx: int,
    task_description: str,
) -> dict[str, Any]:
    from experiments.libero.libero_utils import (
        get_libero_dummy_action,
        get_libero_image,
        save_rollout_video,
    )

    num_steps_wait = int(contract["num_steps_wait"])
    replan_steps = int(contract["replan_steps"])
    skip_obs = bool(contract["skip_get_obs_within_replan"])
    max_steps = MAX_STEPS[suite]
    session_id = f"{suite}:task{task_id}:trial{trial_idx}"
    replay_images: list[dict[str, np.ndarray]] = []
    pending_actions: list[list[float]] = []
    batch_sizes: list[int] = []
    replan_idx = -1
    started_at = time.time()

    env.reset()
    obs = env.set_init_state(initial_state)
    t = 0
    done = False
    while t < max_steps + num_steps_wait:
        if t < num_steps_wait:
            obs, _, done, _ = env.step(get_libero_dummy_action())
            t += 1
            continue

        if not pending_actions:
            replan_idx += 1
            request_id = f"{session_id}:replan{replan_idx}"
            action_chunk, batch_size = client.infer(
                request_id=request_id,
                session_id=session_id,
                suite=suite,
                task_id=task_id,
                trial_idx=trial_idx,
                replan_idx=replan_idx,
                instruction=task_description,
                observation=obs,
            )
            pending_actions = action_chunk[:replan_steps].tolist()
            if not pending_actions:
                raise ValueError(f"Model returned no executable action for {request_id}")
            replay_images.append(get_libero_image(obs))
            batch_sizes.append(batch_size)
        elif not skip_obs:
            replay_images.append(get_libero_image(obs))

        obs, _, done, _ = env.step(pending_actions.pop(0))
        if done:
            break
        t += 1

    rollout_video = ""
    if bool(contract.get("save_rollout_video", True)):
        rollout_dir = Path(contract["output_dir"]) / suite / "decoupled_videos"
        rollout_dir.mkdir(parents=True, exist_ok=True)
        rollout_video = str(
            Path(
                save_rollout_video(
                    rollout_dir,
                    replay_images,
                    f"task{task_id}_trial{trial_idx}",
                    success=bool(done),
                    task_description=task_description,
                )
            ).resolve()
        )
    return {
        "success": bool(done),
        "rollout_video": rollout_video,
        "replans": replan_idx + 1,
        "model_batch_sizes": batch_sizes,
        "mean_model_batch_size": float(np.mean(batch_sizes)) if batch_sizes else None,
        "duration": time.time() - started_at,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--slot-id", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    if contract.get("contract_sha256") != args.contract_sha256:
        raise ValueError("Evaluation contract SHA256 does not match scheduler")
    suite = str(args.suite)
    task_id = int(args.task_id)
    if suite not in MAX_STEPS:
        raise ValueError(f"Unknown LIBERO suite: {suite}")

    from experiments.libero.libero_utils import LIBERO_ENV_RESOLUTION, get_libero_env
    from libero.libero import benchmark
    from tracewam.utils.pytorch_utils import set_global_seed

    seed = contract.get("seed")
    if seed is not None:
        set_global_seed(int(seed), get_worker_init_fn=False)
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[suite]()
    task = task_suite.get_task(task_id)
    initial_states = list(task_suite.get_task_init_states(task_id))
    num_trials = int(contract["num_trials"])
    if not initial_states:
        raise ValueError(f"No initial states for {suite} task {task_id}")
    while len(initial_states) < num_trials:
        initial_states.extend(initial_states[: num_trials - len(initial_states)])

    env, task_description = get_libero_env(
        task,
        LIBERO_ENV_RESOLUTION,
        seed,
        task_description_protocol=contract["task_description_protocol"],
    )
    output_dir = Path(contract["output_dir"])
    client = PolicyClient(
        args.endpoint,
        timeout_s=float(contract["request_timeout_s"]),
        retries=int(contract["request_retries"]),
    )
    started_at = time.time()
    episode_records: list[dict[str, Any]] = []
    try:
        for trial_idx in range(num_trials):
            result_path = episode_result_path(output_dir, suite, task_id, trial_idx)
            existing = _existing_episode(
                result_path,
                contract_sha256=args.contract_sha256,
                suite=suite,
                task_id=task_id,
                trial_idx=trial_idx,
            )
            if existing is not None:
                episode_records.append(existing)
                continue
            episode = _run_episode(
                env=env,
                initial_state=initial_states[trial_idx],
                client=client,
                contract=contract,
                suite=suite,
                task_id=task_id,
                trial_idx=trial_idx,
                task_description=task_description,
            )
            record = {
                "format": EPISODE_FORMAT,
                "protocol": PROTOCOL,
                "contract_sha256": args.contract_sha256,
                "task_suite": suite,
                "task_id": task_id,
                "trial_idx": trial_idx,
                "task_description": task_description,
                "task_description_protocol": contract["task_description_protocol"],
                "endpoint": args.endpoint,
                "slot_id": args.slot_id,
                **episode,
            }
            _atomic_json(result_path, record)
            episode_records.append(record)
            _write_task_result(
                output_dir=output_dir,
                suite=suite,
                task_id=task_id,
                num_trials=num_trials,
                task_description=task_description,
                contract_sha256=args.contract_sha256,
                endpoint=args.endpoint,
                slot_id=args.slot_id,
                episode_records=episode_records,
                started_at=started_at,
            )
    finally:
        env.close()

    result = _write_task_result(
        output_dir=output_dir,
        suite=suite,
        task_id=task_id,
        num_trials=num_trials,
        task_description=task_description,
        contract_sha256=args.contract_sha256,
        endpoint=args.endpoint,
        slot_id=args.slot_id,
        episode_records=episode_records,
        started_at=started_at,
    )
    print(f"{suite},{task_id}: {result['successes']}/{num_trials} successes", flush=True)


if __name__ == "__main__":
    main()
