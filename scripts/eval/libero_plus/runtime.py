"""Runtime isolation helpers for LIBERO-plus zero-shot evaluation.

LIBERO and LIBERO-plus share the ``libero`` Python namespace. TraceWAM keeps
the standard LIBERO install untouched and selects LIBERO-plus only in
evaluation subprocesses through ``PYTHONPATH`` and ``sitecustomize.py``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Mapping, MutableMapping


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parents[2]
LIBERO_PLUS_ROOT = ROOT_DIR / "third_party" / "LIBERO-plus"
LIBERO_ORIGINAL_ROOT = ROOT_DIR / "third_party" / "LIBERO"
LIBERO_PLUS_BENCHMARK_ROOT = LIBERO_PLUS_ROOT / "libero" / "libero"
DEFAULT_ASSETS_DIR = LIBERO_PLUS_BENCHMARK_ROOT / "assets"
DEFAULT_CONFIG_DIR = (
    Path(os.environ.get("TRACEWAM_RUNTIME_ROOT", str(ROOT_DIR / ".cache" / "tracewam")))
    / "libero-plus"
    / "config"
)
DEFAULT_DATASETS_DIR = ROOT_DIR / "data"


def _resolved(path: str | os.PathLike[str]) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(path)))).resolve()


def _absolute_without_resolving_symlinks(path: str | os.PathLike[str]) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(str(path))))
    if not expanded.is_absolute():
        expanded = Path.cwd() / expanded
    return expanded.absolute()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def validate_source_tree(
    *,
    require_assets: bool,
    assets_dir: str | os.PathLike[str] = DEFAULT_ASSETS_DIR,
) -> None:
    required = [
        LIBERO_PLUS_ROOT / "setup.py",
        LIBERO_PLUS_BENCHMARK_ROOT / "__init__.py",
        LIBERO_PLUS_BENCHMARK_ROOT / "benchmark" / "task_classification.json",
        LIBERO_PLUS_BENCHMARK_ROOT / "bddl_files",
        LIBERO_PLUS_BENCHMARK_ROOT / "init_files",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        rendered = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"LIBERO-plus source tree is incomplete:\n{rendered}")

    if require_assets:
        assets = _absolute_without_resolving_symlinks(assets_dir)
        required_assets = [assets, assets / "scenes", assets / "new_objects"]
        missing_assets = [path for path in required_assets if not path.exists()]
        if missing_assets:
            rendered = "\n".join(f"- {path}" for path in missing_assets)
            raise FileNotFoundError(
                "LIBERO-plus assets are not ready. Download assets.zip from the "
                "LIBERO-plus dataset and set LIBERO_PLUS_ASSETS_ROOT or place it at "
                f"{DEFAULT_ASSETS_DIR}. Missing:\n{rendered}"
            )


def missing_python_modules() -> list[tuple[str, str]]:
    requirements = [("skimage", "scikit-image")]
    return [
        (module, package)
        for module, package in requirements
        if importlib.util.find_spec(module) is None
    ]


def runtime_dependency_issues() -> list[str]:
    missing = missing_python_modules()
    if not missing:
        return []
    details = ", ".join(f"{module} ({package})" for module, package in missing)
    packages = " ".join(package for _, package in missing)
    return [
        f"Missing Python dependencies: {details}. Install with: "
        f"{sys.executable} -m pip install {packages}"
    ]


def write_libero_plus_config(
    config_dir: str | os.PathLike[str],
    *,
    datasets_dir: str | os.PathLike[str] = DEFAULT_DATASETS_DIR,
    assets_dir: str | os.PathLike[str] = DEFAULT_ASSETS_DIR,
) -> Path:
    """Write an isolated LIBERO config pointing only at LIBERO-plus data."""
    config_dir = _resolved(config_dir)
    datasets_dir = _resolved(datasets_dir)
    assets_dir = _absolute_without_resolving_symlinks(assets_dir)
    datasets_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "assets": assets_dir,
        "bddl_files": LIBERO_PLUS_BENCHMARK_ROOT / "bddl_files",
        "benchmark_root": LIBERO_PLUS_BENCHMARK_ROOT,
        "datasets": datasets_dir,
        "init_states": LIBERO_PLUS_BENCHMARK_ROOT / "init_files",
    }
    contents = "".join(f"{key}: {value}\n" for key, value in paths.items())
    config_file = config_dir / "config.yaml"
    _atomic_write_text(config_file, contents)
    return config_file


def _deduplicated_pythonpath(existing: str) -> list[str]:
    controlled = {
        str(SCRIPT_DIR),
        str(LIBERO_PLUS_ROOT),
        str(LIBERO_ORIGINAL_ROOT),
        str(ROOT_DIR / "src"),
    }
    entries = []
    for raw in existing.split(os.pathsep):
        if not raw:
            continue
        try:
            normalized = str(_resolved(raw))
        except OSError:
            normalized = raw
        if normalized not in controlled and normalized not in entries:
            entries.append(normalized)
    return entries


def configure_subprocess_environment(
    base: Mapping[str, str] | None = None,
    *,
    config_dir: str | os.PathLike[str] = DEFAULT_CONFIG_DIR,
    datasets_dir: str | os.PathLike[str] = DEFAULT_DATASETS_DIR,
    require_assets: bool = True,
    require_dependencies: bool = True,
) -> dict[str, str]:
    """Return an environment that selects LIBERO-plus without installing it."""
    env: MutableMapping[str, str] = dict(os.environ if base is None else base)
    assets_dir = _absolute_without_resolving_symlinks(
        env.get("LIBERO_PLUS_ASSETS_ROOT", str(DEFAULT_ASSETS_DIR))
    )
    issues = []
    try:
        validate_source_tree(require_assets=require_assets, assets_dir=assets_dir)
    except FileNotFoundError as exc:
        issues.append(str(exc))
    if require_dependencies:
        issues.extend(runtime_dependency_issues())
    if issues:
        raise RuntimeError(
            "LIBERO-plus runtime preflight failed:\n\n" + "\n\n".join(issues)
        )

    config_file = write_libero_plus_config(
        config_dir,
        datasets_dir=datasets_dir,
        assets_dir=assets_dir,
    )
    remaining = _deduplicated_pythonpath(env.get("PYTHONPATH", ""))
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(SCRIPT_DIR),
            str(LIBERO_PLUS_ROOT),
            str(ROOT_DIR / "src"),
            str(LIBERO_ORIGINAL_ROOT),
            *remaining,
        ]
    )
    env["LIBERO_CONFIG_PATH"] = str(config_file.parent)
    env["LIBERO_PLUS_ASSETS_ROOT"] = str(assets_dir)
    env["TRACEWAM_LIBERO_PLUS_ROOT"] = str(LIBERO_PLUS_ROOT)
    env["TRACEWAM_LIBERO_ORIGINAL_ROOT"] = str(LIBERO_ORIGINAL_ROOT)
    env["TRACEWAM_LIBERO_PLUS_CONFIG"] = str(config_file)
    env["TRACEWAM_ACTIVE_LIBERO_VARIANT"] = "libero-plus"
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("PYOPENGL_PLATFORM", "egl")
    env.setdefault("NUMBA_DISABLE_JIT", "1")
    nvidia_egl_icd = ROOT_DIR / "configs" / "eval" / "nvidia_egl_vendor.json"
    if (
        "__EGL_VENDOR_LIBRARY_FILENAMES" not in env
        and nvidia_egl_icd.is_file()
        and not Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json").exists()
    ):
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(nvidia_egl_icd)
    return dict(env)
