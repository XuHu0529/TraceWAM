"""Hydra task name helpers for RoboCasa-GR1 Trace-WAM experiments."""

REGIME_TASK_NAMES = {
    "full": "robocasa_gr1_full_tracewam",
    "few": "robocasa_gr1_fewshot_tracewam",
}


def task_name(regime: str) -> str:
    if regime not in REGIME_TASK_NAMES:
        raise ValueError(f"Unsupported GR1 regime: {regime!r}. Expected 'full' or 'few'.")
    return REGIME_TASK_NAMES[regime]
