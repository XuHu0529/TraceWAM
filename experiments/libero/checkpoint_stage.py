"""Restore staged TraceWAM checkpoints to their closed-loop inference stage."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def _checkpoint_step_from_path(checkpoint_path: str | Path) -> int | None:
    for component in reversed(Path(checkpoint_path).parts):
        match = re.search(r"(?:^|_)step_(\d+)(?:\D|$)", component)
        if match is not None:
            return int(match.group(1))
        match = re.fullmatch(r"step_(\d+)(?:\.pt)?", component)
        if match is not None:
            return int(match.group(1))
    return None


def activate_checkpoint_inference_stage(
    model: Any,
    checkpoint_path: str | Path,
) -> int | None:
    """Activate Action for a post-warmup weights checkpoint.

    A warmup-capable model must expose its saved step in checkpoint metadata or
    in a ``step_XXXXXX`` filename. Closed-loop evaluation rejects checkpoints
    whose restored stage still omits the Action expert.
    """
    set_step = getattr(model, "set_training_global_step", None)
    if not callable(set_step):
        return None

    checkpoint_step = getattr(model, "_loaded_checkpoint_step", None)
    if checkpoint_step is None:
        checkpoint_step = _checkpoint_step_from_path(checkpoint_path)
    if checkpoint_step is None:
        raise ValueError(
            "Warmup checkpoint does not expose its training step. Save the "
            "`step` metadata or use a step_XXXXXX.pt filename."
        )

    checkpoint_step = int(checkpoint_step)
    set_step(checkpoint_step)
    active_experts = tuple(getattr(model, "active_experts", ()))
    if "action" not in active_experts:
        warmup_steps = int(getattr(model, "action_warmup_steps", 0))
        raise ValueError(
            "Checkpoint is still in the Video+Motion warmup stage and cannot "
            "run closed-loop actions: "
            f"step={checkpoint_step}, warmup_steps={warmup_steps}."
        )
    return checkpoint_step
