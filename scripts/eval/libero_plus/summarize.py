#!/usr/bin/env python
"""Summarize completed decoupled LIBERO-plus task results."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from task_list import DEFAULT_CLASSIFICATION, load_classification  # noqa: E402


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _expected(path: Path | None) -> set[tuple[str, int]] | None:
    if path is None:
        return None
    return {
        (suite.strip(), int(task_id))
        for raw in path.read_text(encoding="utf-8").splitlines()
        if raw.strip()
        for suite, task_id in [raw.split(",", 1)]
    }


def summarize(
    output_dir: Path,
    *,
    classification_path: Path = DEFAULT_CLASSIFICATION,
    task_file: Path | None = None,
) -> dict:
    output_dir = output_dir.resolve()
    classification = load_classification(classification_path)
    lookup = {
        (suite, int(record["id"]) - 1): record
        for suite, records in classification.items()
        for record in records
    }
    expected = _expected(task_file.resolve() if task_file else None)
    completed: set[tuple[str, int]] = set()
    groups: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"tasks": 0, "trials": 0, "successes": 0}
    )
    for path in sorted(output_dir.glob("*/decoupled_task*_results.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        key = (str(payload["task_suite"]), int(payload["task_id"]))
        if expected is not None and key not in expected:
            continue
        if key in completed:
            raise ValueError(f"Duplicate decoupled result for {key}: {path}")
        if int(payload.get("completed_trials", -1)) != int(payload["total_episodes"]):
            continue
        record = lookup[key]
        completed.add(key)
        dimensions = [
            ("overall", "overall"),
            ("suite", key[0]),
            ("category", str(record["category"])),
            (
                "difficulty",
                "unknown"
                if record.get("difficulty_level") is None
                else str(record["difficulty_level"]),
            ),
            ("suite_category", f"{key[0]} / {record['category']}"),
        ]
        for dimension in dimensions:
            aggregate = groups[dimension]
            aggregate["tasks"] += 1
            aggregate["trials"] += int(payload["total_episodes"])
            aggregate["successes"] += int(payload["successes"])

    rows = [
        {
            "group_type": group_type,
            "group": group_name,
            **stats,
            "success_rate": stats["successes"] / stats["trials"] if stats["trials"] else None,
        }
        for (group_type, group_name), stats in sorted(groups.items())
    ]
    missing = sorted((expected or set()) - completed)
    result = {
        "format": "tracewam-libero-plus-decoupled-summary-v1",
        "indexing": "zero-based",
        "output_dir": str(output_dir),
        "expected_tasks": len(expected) if expected is not None else None,
        "completed_tasks": len(completed),
        "missing_tasks": [
            {"suite": suite, "task_index": task_id} for suite, task_id in missing
        ],
        "groups": rows,
    }
    _atomic_json(output_dir / "libero_plus_decoupled_summary.json", result)
    csv_path = output_dir / "libero_plus_decoupled_summary.csv"
    temporary = csv_path.with_name(f".{csv_path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["group_type", "group", "tasks", "trials", "successes", "success_rate"],
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, csv_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--classification", type=Path, default=DEFAULT_CLASSIFICATION)
    parser.add_argument("--task-file", type=Path)
    args = parser.parse_args()
    result = summarize(
        args.output_dir,
        classification_path=args.classification,
        task_file=args.task_file,
    )
    print(
        f"LIBERO-plus summary: {result['completed_tasks']} completed, "
        f"{len(result['missing_tasks'])} missing"
    )


if __name__ == "__main__":
    main()
