"""Lazy exports for RoboCasa-GR1 dataset and pure-NumPy contracts."""

from __future__ import annotations

__all__ = ["GR1Dataset"]


def __getattr__(name: str):
    if name == "GR1Dataset":
        from .dataset import GR1Dataset

        return GR1Dataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
