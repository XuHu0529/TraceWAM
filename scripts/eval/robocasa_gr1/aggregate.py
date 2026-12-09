"""Aggregate completed RoboCasa-GR1 task/seed evaluation matrices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def episode_json_path(root: Path, task: str, seed: int) -> Path:
    canonical = root / task / "json" / f"seed_{seed:06d}.json"
    legacy = root / task / f"seed_{seed:06d}.json"
    return canonical if canonical.is_file() or not legacy.is_file() else legacy


def aggregate(
    root: Path,
    tasks: list[str],
    trials: int,
    seed_start: int,
    evaluation_suite: str = "id",
) -> dict:
    rows = []
    for task in tasks:
        for seed in range(seed_start, seed_start + trials):
            path = episode_json_path(root, task, seed)
            if not path.is_file():
                raise ValueError(f"Missing episode: {path}; evaluation is incomplete")
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("status") != "complete" or row.get("evaluation_kind") != "policy_closed_loop":
                raise ValueError(f"Not a completed policy rollout: {path}")
            if row["task"] != task or row["seed"] != seed:
                raise ValueError(f"Wrong episode identity: {path}")
            recorded_suite = row.get("evaluation_suite")
            if recorded_suite is not None and recorded_suite != evaluation_suite:
                raise ValueError(f"Wrong evaluation suite in {path}: {recorded_suite}")
            if evaluation_suite.startswith("ood_") and recorded_suite is None:
                raise ValueError(f"Missing OOD evaluation suite identity: {path}")
            rows.append(row)

    contracts = {
        (
            r["policy_id"],
            r["max_steps"],
            r["replan_steps"],
            r["image_contract"],
            r["seed_protocol"],
            r["robosuite_version"],
        )
        for r in rows
    }
    if len(contracts) != 1:
        raise ValueError("Cannot aggregate mixed policies or evaluation protocols")

    successes = {
        task: sum(bool(r["success"]) for r in rows if r["task"] == task) for task in tasks
    }
    scores = {task: successes[task] / trials for task in tasks}
    total_successes = sum(successes.values())
    return dict(
        status="complete",
        evaluation_suite=evaluation_suite,
        episodes=len(rows),
        trials_per_task=trials,
        seed_start=seed_start,
        policy=rows[0]["policy"],
        per_task={
            task: dict(successes=successes[task], episodes=trials, success_rate=scores[task])
            for task in tasks
        },
        per_task_success_rate=scores,
        total_successes=total_successes,
        overall_success_rate=total_successes / len(rows),
        macro_success_rate=sum(scores.values()) / len(scores),
        artifact_layout=dict(
            json="<task>/json/seed_XXXXXX.json",
            traces="<task>/traces/seed_XXXXXX.npz",
            videos="<task>/videos/seed_XXXXXX.mp4",
        ),
    )


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--trials", type=int, required=True)
    p.add_argument("--seed-start", type=int, default=10000)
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
    a = p.parse_args()
    result = aggregate(a.root, a.tasks, a.trials, a.seed_start, a.eval_suite)
    atomic_json(a.root / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
