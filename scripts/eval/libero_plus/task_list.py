"""Create zero-based LIBERO-plus task lists from task_classification.json."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

from runtime import LIBERO_PLUS_BENCHMARK_ROOT


DEFAULT_CLASSIFICATION = (
    LIBERO_PLUS_BENCHMARK_ROOT / "benchmark" / "task_classification.json"
)
DEFAULT_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def _normalized_label(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def load_classification(path: str | os.PathLike[str]) -> dict[str, list[dict]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a suite mapping in {path}")
    return payload


def select_tasks(
    classification: dict[str, list[dict]],
    *,
    suites: Sequence[str] = DEFAULT_SUITES,
    categories: Iterable[str] | None = None,
    difficulties: Iterable[int] | None = None,
    task_indices: Iterable[int] | None = None,
    limit: int | None = None,
) -> list[dict]:
    requested_categories = {_normalized_label(value) for value in (categories or [])}
    requested_difficulties = {int(value) for value in (difficulties or [])}
    requested_indices = {int(value) for value in (task_indices or [])}
    if any(index < 0 for index in requested_indices):
        raise ValueError("LIBERO-plus task indices are zero-based and must be non-negative")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")

    unknown_suites = [suite for suite in suites if suite not in classification]
    if unknown_suites:
        raise KeyError(f"Unknown LIBERO-plus suites: {unknown_suites}")

    available_categories = {
        _normalized_label(str(record["category"]))
        for records in classification.values()
        for record in records
    }
    unknown_categories = requested_categories - available_categories
    if unknown_categories:
        raise KeyError(
            "Unknown LIBERO-plus categories: " + ", ".join(sorted(unknown_categories))
        )

    selected = []
    for suite in suites:
        for position, record in enumerate(classification[suite]):
            one_based_id = int(record["id"])
            task_index = one_based_id - 1
            raw_difficulty = record.get("difficulty_level")
            difficulty = int(raw_difficulty) if raw_difficulty is not None else None
            if task_index != position:
                raise ValueError(
                    f"Non-contiguous classification IDs in {suite}: "
                    f"record {position} has id={one_based_id}"
                )
            if requested_categories and _normalized_label(
                str(record["category"])
            ) not in requested_categories:
                continue
            if requested_difficulties and difficulty not in requested_difficulties:
                continue
            if requested_indices and task_index not in requested_indices:
                continue
            selected.append(
                {
                    "suite": suite,
                    "task_index": task_index,
                    "classification_id": one_based_id,
                    "name": str(record["name"]),
                    "category": str(record["category"]),
                    "difficulty_level": difficulty,
                }
            )
            if limit is not None and len(selected) >= limit:
                return selected
    return selected


def _atomic_write(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(contents, encoding="utf-8")
    os.replace(temporary, path)


def write_task_list(path: str | os.PathLike[str], records: Sequence[dict]) -> Path:
    if not records:
        raise ValueError("LIBERO-plus task selection is empty")
    path = Path(path).resolve()
    task_contents = "".join(
        f"{record['suite']},{record['task_index']}\n" for record in records
    )
    _atomic_write(path, task_contents)

    metadata = {
        "format": "tracewam-libero-plus-task-list-v1",
        "indexing": "zero-based",
        "total_tasks": len(records),
        "suite_counts": dict(Counter(record["suite"] for record in records)),
        "category_counts": dict(Counter(record["category"] for record in records)),
        "difficulty_counts": {
            key: value
            for key, value in sorted(
                Counter(
                    "unknown"
                    if record["difficulty_level"] is None
                    else str(record["difficulty_level"])
                    for record in records
                ).items()
            )
        },
        "tasks": list(records),
    }
    metadata_path = path.with_name(f"{path.name}.metadata.json")
    _atomic_write(metadata_path, json.dumps(metadata, indent=2) + "\n")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classification", type=Path, default=DEFAULT_CLASSIFICATION)
    parser.add_argument("--suite", action="append", dest="suites")
    parser.add_argument("--category", action="append", dest="categories")
    parser.add_argument("--difficulty", action="append", type=int, dest="difficulties")
    parser.add_argument("--task-index", action="append", type=int, dest="task_indices")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--list-categories", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    classification = load_classification(args.classification)
    if args.list_categories:
        categories = sorted(
            {
                str(record["category"])
                for records in classification.values()
                for record in records
            }
        )
        print("\n".join(categories))
        return
    records = select_tasks(
        classification,
        suites=args.suites or DEFAULT_SUITES,
        categories=args.categories,
        difficulties=args.difficulties,
        task_indices=args.task_indices,
        limit=args.limit,
    )
    output = write_task_list(args.output, records)
    print(f"Wrote {len(records)} zero-based LIBERO-plus tasks to {output}")


if __name__ == "__main__":
    main()
