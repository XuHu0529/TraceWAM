"""Strict semantic prompt resolution for LIBERO-plus evaluation."""

from __future__ import annotations

import ast
import functools
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SEMANTIC_PROTOCOL = "libero_plus_semantic_v1"
PLUS_VARIANT = "libero-plus"
STANDARD_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
CANONICAL_TASK_MAP = (
    ROOT
    / "third_party"
    / "LIBERO"
    / "libero"
    / "libero"
    / "benchmark"
    / "libero_suite_task_map.py"
)


def _literal_suite_map(path: Path) -> dict[str, list[str]]:
    """Read the original 40-task map without importing either libero package."""
    if not path.is_file():
        raise FileNotFoundError(f"Canonical LIBERO task map not found: {path}")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            continue
        if not isinstance(value, dict) or not all(suite in value for suite in STANDARD_SUITES):
            continue
        result = {suite: [str(item) for item in value[suite]] for suite in STANDARD_SUITES}
        if any(len(result[suite]) != 10 for suite in STANDARD_SUITES):
            raise ValueError(
                f"Canonical LIBERO map must contain 10 tasks per suite: {path}"
            )
        return result
    raise ValueError(f"Could not locate canonical suite mapping in {path}")


@functools.lru_cache(maxsize=1)
def canonical_task_map() -> dict[str, list[str]]:
    return _literal_suite_map(CANONICAL_TASK_MAP)


def canonical_task_name(suite: str, perturbed_name: str) -> str:
    """Map one non-language Plus task to exactly one original LIBERO task."""
    if suite not in STANDARD_SUITES:
        raise ValueError(f"Unsupported LIBERO-plus suite for semantic prompt: {suite!r}")
    matches = [
        name
        for name in canonical_task_map()[suite]
        if perturbed_name == name or perturbed_name.startswith(name + "_")
    ]
    if len(matches) != 1:
        raise ValueError(
            "LIBERO-plus task must map to exactly one canonical instruction: "
            f"suite={suite!r}, name={perturbed_name!r}, matches={matches!r}"
        )
    return matches[0]


def semantic_task_description(task: Any) -> str:
    """Return BDDL language augmentation or a canonical 40-task description."""
    name = str(task.name).strip()
    suite = str(task.problem_folder).strip()
    if not name:
        raise ValueError("LIBERO-plus task name is empty")
    if "_language_" in name:
        description = str(task.language).strip()
        if not description:
            raise ValueError(
                f"LIBERO-plus language task has an empty BDDL instruction: {suite}/{name}"
            )
        return description

    description = canonical_task_name(suite, name).replace("_", " ").strip()
    canonical_descriptions = {
        item.replace("_", " ") for item in canonical_task_map()[suite]
    }
    if not description or description not in canonical_descriptions:
        raise ValueError(
            f"Resolved LIBERO-plus description is not canonical: {suite}/{name} -> {description!r}"
        )
    return description


def resolve_task_description(
    task: Any,
    *,
    protocol: str | None,
    active_variant: str | None,
) -> str:
    """Resolve the evaluator prompt and fail closed for Plus protocol drift."""
    if active_variant != PLUS_VARIANT:
        if protocol == SEMANTIC_PROTOCOL:
            raise ValueError(
                f"{SEMANTIC_PROTOCOL} requires the isolated LIBERO-plus runtime; "
                f"active_variant={active_variant!r}"
            )
        return str(task.language).strip()

    if protocol != SEMANTIC_PROTOCOL:
        raise ValueError(
            "LIBERO-plus evaluation requires the semantic prompt protocol: "
            f"expected={SEMANTIC_PROTOCOL!r}, actual={protocol!r}"
        )
    return semantic_task_description(task)
