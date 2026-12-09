"""Bootstrap helpers for non-interactive LIBERO evaluation entrypoints."""

import os
import sys
from pathlib import Path


def _format_yaml_path(key: str, value: Path) -> str:
    return f"{key}: {value}\n"


def setup_libero_paths(root_dir: Path) -> Path:
    """Configure LIBERO imports and config before importing libero.libero."""
    root_dir = Path(root_dir).resolve()
    libero_third_party = root_dir / "third_party" / "LIBERO"
    benchmark_root = libero_third_party / "libero" / "libero"

    if libero_third_party.is_dir() and str(libero_third_party) not in sys.path:
        sys.path.insert(0, str(libero_third_party))

    pythonpath_entries = [
        p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p
    ]
    if libero_third_party.is_dir() and str(libero_third_party) not in pythonpath_entries:
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [str(libero_third_party), *pythonpath_entries]
        )

    config_dir = os.environ.get("LIBERO_CONFIG_PATH")
    if config_dir is None or config_dir.strip() == "":
        config_path = root_dir / ".libero"
        os.environ["LIBERO_CONFIG_PATH"] = str(config_path)
    else:
        config_path = Path(os.path.expandvars(os.path.expanduser(config_dir)))
        os.environ["LIBERO_CONFIG_PATH"] = str(config_path)

    config_path.mkdir(parents=True, exist_ok=True)
    config_file = config_path / "config.yaml"
    if not config_file.exists() and benchmark_root.is_dir():
        config_file.write_text(
            "".join(
                [
                    _format_yaml_path("assets", benchmark_root / "assets"),
                    _format_yaml_path("bddl_files", benchmark_root / "bddl_files"),
                    _format_yaml_path("benchmark_root", benchmark_root),
                    _format_yaml_path(
                        "datasets", libero_third_party / "libero" / "datasets"
                    ),
                    _format_yaml_path("init_states", benchmark_root / "init_files"),
                ]
            ),
            encoding="utf-8",
        )

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    nvidia_egl_icd = root_dir / "configs" / "eval" / "nvidia_egl_vendor.json"
    if (
        "__EGL_VENDOR_LIBRARY_FILENAMES" not in os.environ
        and nvidia_egl_icd.is_file()
        and not Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json").exists()
    ):
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(nvidia_egl_icd)

    return libero_third_party
