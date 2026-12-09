"""Process-local import guard automatically loaded by LIBERO-plus workers."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path


def _activate_libero_plus() -> None:
    configured_root = os.environ.get("TRACEWAM_LIBERO_PLUS_ROOT")
    if not configured_root:
        return

    plus_root = Path(configured_root).resolve()
    namespace_root = plus_root / "libero"
    if not namespace_root.is_dir():
        raise RuntimeError(f"Invalid TRACEWAM_LIBERO_PLUS_ROOT: {plus_root}")

    plus_text = str(plus_root)
    sys.path[:] = [entry for entry in sys.path if entry != plus_text]
    sys.path.insert(0, plus_text)

    namespace = importlib.import_module("libero")
    namespace.__path__ = [str(namespace_root)]
    core = importlib.import_module("libero.libero")
    core_path = Path(core.__file__).resolve()
    expected_root = (namespace_root / "libero").resolve()
    if core_path != expected_root and expected_root not in core_path.parents:
        raise RuntimeError(
            "LIBERO-plus isolation failed: libero.libero resolved to "
            f"{core_path}, expected a module under {expected_root}"
        )
    os.environ["TRACEWAM_ACTIVE_LIBERO_SOURCE"] = str(core_path)


_activate_libero_plus()
