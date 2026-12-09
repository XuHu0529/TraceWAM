"""Lazy dataset exports so lightweight simulator envs can import pure-NumPy contracts."""

from __future__ import annotations

__all__ = [
    "DEFAULT_PROMPT",
    "GR1Dataset",
    "RobotVideoDataset",
    "RobotVideoGridMotionDataset",
]


def __getattr__(name: str):
    if name in {"DEFAULT_PROMPT", "RobotVideoDataset"}:
        from .lerobot import robot_video_dataset

        return getattr(robot_video_dataset, name)
    if name == "RobotVideoGridMotionDataset":
        from .lerobot.robot_video_grid_motion_dataset import RobotVideoGridMotionDataset

        return RobotVideoGridMotionDataset
    if name == "GR1Dataset":
        from .robocasa_gr1.dataset import GR1Dataset

        return GR1Dataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
