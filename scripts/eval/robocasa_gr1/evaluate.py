"""Seeded RoboCasa-GR1 tabletop closed-loop evaluation worker."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import re
import sys
import time
import traceback
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[2]
ROBOSUITE_ROOT = Path(
    os.environ.get("GR1_ROBOSUITE_ROOT", str(ROOT / "third_party/robosuite-1.5.1"))
)
for path in (
    SCRIPT_DIR,
    ROOT / "third_party/robocasa-gr1-tabletop-tasks",
    ROBOSUITE_ROOT,
    ROOT / "src",
    ROOT,
):
    if path.exists() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
from tracewam.datasets.robocasa_gr1.contracts import (  # noqa: E402
    IMAGE_CONTRACT,
    action_dict,
    state_from_basic,
)
from transport import PolicyClient  # noqa: E402
from utils import CleanVideoWriter, atomic_write_json, process_rgb_model  # noqa: E402


def make_env(task: str, seed: int):
    from robocasa.utils.gym_utils.gymnasium_basic import RoboCasaEnv

    np.random.seed(seed)
    random.seed(seed)
    return RoboCasaEnv(
        env_name=task,
        robots_name="GR1ArmsAndWaistFourierHands",
        enable_render=True,
        camera_widths=1280,
        camera_heights=800,
        seed=seed,
    )


def observation(obs: dict) -> dict:
    return dict(
        rgb=process_rgb_model(obs["egoview_image"]),
        state=state_from_basic(obs),
        prompt=obs["language"],
    )


def build_jobs(tasks: list[str], trials: int, seed_start: int) -> list[tuple[str, int]]:
    return [(task, seed_start + trial) for trial in range(trials) for task in tasks]


def episode_identity(task: str, seed: int, args, policy: dict) -> dict:
    return dict(
        task=task,
        seed=seed,
        max_steps=args.max_steps,
        replan_steps=args.replan_steps,
        policy_id=policy["policy_id"],
        image_contract=IMAGE_CONTRACT,
        save_video=args.save_video,
        seed_protocol="fresh_env_global_and_generator_seed_v1",
        robosuite_version="1.5.1",
    )


def episode_paths(args, task: str, seed: int) -> dict[str, Path]:
    task_root = args.output_root / task
    stem = f"seed_{seed:06d}"
    return dict(
        json=task_root / "json" / f"{stem}.json",
        trace=task_root / "traces" / f"{stem}.npz",
        video=task_root / "videos" / f"{stem}.mp4",
    )


def completed_episode(args, task: str, seed: int, policy: dict) -> dict | None:
    identity = episode_identity(task, seed, args, policy)
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = episode_paths(args, task, seed)["json"]
    if not output.exists():
        return None
    previous = json.loads(output.read_text())
    if previous.get("fingerprint") != fingerprint:
        raise ValueError(
            f"Existing episode uses a different policy/protocol: {output}; select another output root"
        )
    return previous if previous.get("status") == "complete" else None


def try_job_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def attempt_file(scheduler_root: Path, task: str, seed: int) -> Path:
    return scheduler_root / "attempts" / task / f"seed_{seed:06d}.json"


def attempt_count(path: Path) -> int:
    return int(json.loads(path.read_text())["attempts"]) if path.exists() else 0


def run_episode(env, task: str, seed: int, args, client, policy: dict, worker_id=None, attempt=None):
    identity = episode_identity(task, seed, args, policy)
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    paths = episode_paths(args, task, seed)
    output = paths["json"]
    previous = completed_episode(args, task, seed, policy)
    if previous is not None:
        return previous

    writer = None
    record = dict(
        **identity,
        fingerprint=fingerprint,
        status="error",
        policy=policy,
        evaluation_kind="environment_smoke" if args.smoke else "policy_closed_loop",
        evaluation_suite=args.eval_suite,
    )
    if worker_id is not None:
        record["scheduler_worker_id"] = worker_id
    if attempt is not None:
        record["scheduler_attempt"] = attempt

    try:
        obs, _ = env.reset(seed=seed)
        current = observation(obs)
        if not current["prompt"].strip():
            raise ValueError("Environment returned empty language")
        if args.save_video:
            writer = CleanVideoWriter(paths["video"])
            writer.append(current["rgb"])
        success, steps, actions, states = False, 0, [], []
        while steps < args.max_steps:
            if args.smoke:
                hold = current["state"].copy()
                hold[7:13] = hold[20:26] = 0
                chunk = np.repeat(hold[None], 32, axis=0)
            else:
                response = client.infer(dict(**current, request_id=f"{task}:{seed}:{steps}"))
                if response["policy_id"] != policy["policy_id"]:
                    raise ValueError("Policy changed during rollout")
                chunk = np.asarray(response["actions"])
            if chunk.shape != (32, 29) or not np.isfinite(chunk).all():
                raise ValueError("Expected a finite 32x29 action chunk")
            for action in chunk[: min(args.replan_steps, args.max_steps - steps)]:
                states.append(current["state"])
                actions.append(action)
                obs, _, done, truncated, info = env.step(
                    env.key_converter.unmap_action(action_dict(action))
                )
                current = observation(obs)
                steps += 1
                if writer:
                    writer.append(current["rgb"])
                success = bool(info.get("success", False))
                if success or done or truncated:
                    break
            if success or done or truncated:
                break

        if writer:
            writer.close(publish=True)
            writer = None
        paths["trace"].parent.mkdir(parents=True, exist_ok=True)
        trace = paths["trace"]
        temporary = trace.with_name(trace.name + f".{os.getpid()}.tmp")
        with temporary.open("wb") as f:
            np.savez_compressed(
                f,
                action=np.asarray(actions, dtype=np.float32),
                state=np.asarray(states, dtype=np.float32),
            )
        os.replace(temporary, trace)
        model_hw = policy.get("image_size_hw", [256, 320])
        record.update(
            status="complete",
            success=success,
            steps=steps,
            instruction=current["prompt"],
            raw_image_shape=[800, 1280, 3],
            annotation_image_shape=[256, 320, 3],
            model_image_shape=[int(model_hw[0]), int(model_hw[1]), 3],
            trajectory=str(trace),
        )
        if args.save_video:
            record["video"] = str(paths["video"])
    except Exception:
        record["error"] = traceback.format_exc()
    finally:
        if writer:
            writer.close(publish=False)
    atomic_write_json(output, record)
    return record


def record_setup_error(task: str, seed: int, args, policy: dict, worker_id, attempt):
    identity = episode_identity(task, seed, args, policy)
    record = dict(
        **identity,
        fingerprint=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
        status="error",
        policy=policy,
        evaluation_kind="environment_smoke" if args.smoke else "policy_closed_loop",
        evaluation_suite=args.eval_suite,
        scheduler_worker_id=worker_id,
        scheduler_attempt=attempt,
        error=traceback.format_exc(),
    )
    atomic_write_json(episode_paths(args, task, seed)["json"], record)
    return record


def run_static(args, client, policy: dict):
    jobs = build_jobs(args.tasks, args.trials, args.seed_start)[args.shard_index :: args.num_shards]
    records, env = [], None
    try:
        for task, seed in jobs:
            if env:
                env.close()
                env = None
            env = make_env(task, seed)
            row = run_episode(env, task, seed, args, client, policy)
            records.append(row)
            print(
                f"{task}/{seed}: {row['status']} steps={row.get('steps')} success={row.get('success')}",
                flush=True,
            )
            if row["status"] != "complete":
                print(row["error"], flush=True)
    finally:
        if env:
            env.close()
    complete = len(records) == len(jobs) and all(r["status"] == "complete" for r in records)
    return records, complete, f"summary_shard_{args.shard_index:03d}.json"


def run_dynamic(args, client, policy: dict):
    """Claim episode files under flock so idle GPU workers take the next available job."""
    jobs = build_jobs(args.tasks, args.trials, args.seed_start)
    scheduler_root = args.scheduler_root.resolve()
    scheduler_root.mkdir(parents=True, exist_ok=True)
    maximum_attempts = args.max_episode_retries + 1
    cursor = args.worker_id % len(jobs)
    claimed, completed_here, failed_here = 0, 0, 0

    while True:
        if client is not None:
            live_policy = client.health(timeout=5.0)
            if live_policy.get("policy_id") != policy["policy_id"]:
                raise RuntimeError("Policy server is unavailable or changed identity")
        incomplete = 0
        busy = False
        claim = None
        for offset in range(len(jobs)):
            index = (cursor + offset) % len(jobs)
            task, seed = jobs[index]
            if completed_episode(args, task, seed, policy) is not None:
                continue
            incomplete += 1
            lock = try_job_lock(scheduler_root / "locks" / task / f"seed_{seed:06d}.lock")
            if lock is None:
                busy = True
                continue
            if completed_episode(args, task, seed, policy) is not None:
                lock.close()
                continue
            attempts_path = attempt_file(scheduler_root, task, seed)
            attempts = attempt_count(attempts_path)
            if attempts >= maximum_attempts:
                lock.close()
                continue
            claim = (index, task, seed, lock, attempts_path, attempts + 1)
            break

        if claim is None:
            if incomplete == 0:
                break
            if busy:
                time.sleep(args.scheduler_poll_seconds)
                continue
            print(f"No retry budget remains for {incomplete} incomplete episodes", flush=True)
            break

        index, task, seed, lock, attempts_path, attempt = claim
        cursor = (index + 1) % len(jobs)
        claimed += 1
        atomic_write_json(
            attempts_path,
            dict(attempts=attempt, worker_id=args.worker_id, task=task, seed=seed),
        )
        env = None
        try:
            try:
                env = make_env(task, seed)
                row = run_episode(
                    env, task, seed, args, client, policy, worker_id=args.worker_id, attempt=attempt
                )
            except Exception:
                row = record_setup_error(task, seed, args, policy, args.worker_id, attempt)
            print(
                f"{task}/{seed}: {row['status']} attempt={attempt}/{maximum_attempts} "
                f"steps={row.get('steps')} success={row.get('success')}",
                flush=True,
            )
            if row["status"] == "complete":
                completed_here += 1
            else:
                failed_here += 1
                print(row["error"], flush=True)
        finally:
            if env:
                try:
                    env.close()
                except Exception:
                    traceback.print_exc()
            lock.close()

    complete_records = [
        row for task, seed in jobs if (row := completed_episode(args, task, seed, policy)) is not None
    ]
    complete = len(complete_records) == len(jobs)
    counters = dict(
        claimed=claimed,
        completed_here=completed_here,
        failed_attempts_here=failed_here,
        expected_total=len(jobs),
        complete_total=len(complete_records),
    )
    return complete_records, complete, f"summary_worker_{args.worker_id:03d}.json", counters


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", default=["PnPBottleToCabinetClose"])
    p.add_argument(
        "--eval-suite",
        default="id",
        choices=[
            "id",
            "ood_object_appearance",
            "ood_container_combination",
            "ood_object_type",
            "custom",
        ],
    )
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=10000)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--replan-steps", type=int, default=12)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8790)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--scheduler-root", type=Path)
    p.add_argument("--max-episode-retries", type=int, default=2)
    p.add_argument("--scheduler-poll-seconds", type=float, default=2.0)
    p.add_argument("--save-video", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if not (
        0 <= args.shard_index < args.num_shards
        and 0 < args.replan_steps <= 32
        and args.trials > 0
        and args.max_steps > 0
    ):
        p.error("Invalid rollout/shard settings")
    if args.dynamic and (
        args.scheduler_root is None or not 0 <= args.worker_id < args.num_workers
    ):
        p.error("Dynamic scheduling requires a scheduler root and a valid worker id")
    if any(re.fullmatch(r"[A-Za-z0-9_]+", task) is None for task in args.tasks):
        p.error("Task names must contain only letters, digits, and underscores")

    client = None if args.smoke else PolicyClient(args.host, args.port)
    policy = dict(policy_id="hold_pose_smoke_v1") if args.smoke else client.wait_until_ready(1800)
    if not args.smoke and policy.get("image_contract") != IMAGE_CONTRACT:
        raise ValueError("Policy image contract differs from the simulator")

    counters = {}
    if args.dynamic:
        records, complete, summary_name, counters = run_dynamic(args, client, policy)
    else:
        records, complete, summary_name = run_static(args, client, policy)

    summary = dict(
        status="complete" if complete else "incomplete",
        episodes=len(records),
        evaluation_suite=args.eval_suite,
        policy=policy,
        evaluation_kind="environment_smoke" if args.smoke else "policy_closed_loop",
        scheduler="dynamic_flock_v1" if args.dynamic else "static_shard_v1",
        **counters,
    )
    if complete and records and not args.smoke:
        summary["success_rate"] = sum(r["success"] for r in records) / len(records)
    atomic_write_json(args.output_root / summary_name, summary)
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
