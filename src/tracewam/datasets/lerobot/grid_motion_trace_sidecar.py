from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch


SIMULATOR_GRID_MOTION_FORMATS = frozenset(
    {
        "tracewam-simulator-fixed-grid-motion-v1",
        "fastwam-simulator-fixed-grid-motion-v1",
    }
)
TRACEFORGE_GRID_MOTION_FORMATS = frozenset(
    {
        "tracewam-traceforge-dense-future-v1",
        "fastwam-traceforge-dense-future-v1",
    }
)
DEFAULT_QUERY_CONTRACT = "per-query-frame-uniform-grid-current-observation"


class GridMotionTraceSidecar:
    """Load fixed-grid 3D motion annotations paired with a LeRobot dataset."""

    def __init__(
        self,
        dataset_root: str | os.PathLike,
        trace_root: str | os.PathLike | None = None,
        required: bool = True,
        grid_size: tuple[int, int] = (20, 20),
        horizon: int = 33,
        depth_scale: float = 1.0,
        min_valid_future_steps: int = 10,
        grid_position_tolerance_px: float = 1.0e-4,
        static_uv_threshold_px: float = 1.0,
        static_depth_threshold: float = 0.01,
        clean_static_targets: bool = True,
        expected_format: str = "tracewam-simulator-fixed-grid-motion-v1",
        expected_query_contract: str = DEFAULT_QUERY_CONTRACT,
    ):
        self.dataset_root = Path(dataset_root)
        self.trace_root = Path(trace_root) if trace_root is not None else self.dataset_root
        self.required = bool(required)
        self.grid_height, self.grid_width = (int(value) for value in grid_size)
        self.query_count = self.grid_height * self.grid_width
        self.horizon = int(horizon)
        self.depth_scale = float(depth_scale)
        self.min_valid_future_steps = int(min_valid_future_steps)
        self.grid_position_tolerance_px = float(grid_position_tolerance_px)
        self.static_uv_threshold_px = float(static_uv_threshold_px)
        self.static_depth_threshold = float(static_depth_threshold)
        self.clean_static_targets = bool(clean_static_targets)
        self.expected_format = str(expected_format)
        self.expected_query_contract = str(expected_query_contract)

        if self.expected_format in SIMULATOR_GRID_MOTION_FORMATS:
            self._accepted_formats = SIMULATOR_GRID_MOTION_FORMATS
        elif self.expected_format in TRACEFORGE_GRID_MOTION_FORMATS:
            self._accepted_formats = TRACEFORGE_GRID_MOTION_FORMATS
        else:
            self._accepted_formats = frozenset({self.expected_format})

        if self.grid_height <= 0 or self.grid_width <= 0:
            raise ValueError(f"`grid_size` must be positive, got {grid_size}.")
        if self.horizon <= 1:
            raise ValueError("`horizon` must include an anchor and at least one future step.")
        if not 1 <= self.min_valid_future_steps <= self.horizon - 1:
            raise ValueError(
                "`min_valid_future_steps` must be within the future horizon, got "
                f"{self.min_valid_future_steps}."
            )
        if self.depth_scale <= 0:
            raise ValueError("`depth_scale` must be positive.")
        if self.grid_position_tolerance_px < 0:
            raise ValueError("`grid_position_tolerance_px` must be non-negative.")
        if self.static_uv_threshold_px < 0 or self.static_depth_threshold < 0:
            raise ValueError("Static thresholds must be non-negative.")

    def _episode_path(self, episode_index: int) -> Path:
        chunk = int(episode_index) // 1000
        return self.trace_root / f"traces/chunk-{chunk:03d}/episode_{episode_index:06d}.npz"

    def _empty(self) -> dict[str, torch.Tensor]:
        q = self.query_count
        return {
            "motion_target": torch.zeros((q, self.horizon, 3), dtype=torch.float32),
            "motion_valid": torch.zeros((q, self.horizon), dtype=torch.bool),
            "motion_anchor_uvd": torch.zeros((q, 3), dtype=torch.float32),
            "motion_entity_type": torch.zeros((q,), dtype=torch.long),
            "motion_query_padding_mask": torch.ones((q,), dtype=torch.bool),
            "motion_static_mask": torch.zeros((q,), dtype=torch.bool),
            "motion_trace_available": torch.tensor(False, dtype=torch.bool),
        }

    @staticmethod
    def _scalar(data, key: str, path: Path):
        if key not in data:
            raise ValueError(f"{path}: missing `{key}`.")
        value = np.asarray(data[key])
        if value.size != 1:
            raise ValueError(f"{path}: `{key}` must be scalar, got {value.shape}.")
        return value.reshape(-1)[0]

    @staticmethod
    def _normalize_uvd(
        uvd: np.ndarray, image_height: int, image_width: int, depth_scale: float
    ) -> np.ndarray:
        out = np.asarray(uvd, dtype=np.float32).copy()
        out[..., 0] = 2.0 * out[..., 0] / float(image_width - 1) - 1.0
        out[..., 1] = 2.0 * out[..., 1] / float(image_height - 1) - 1.0
        out[..., 2] = out[..., 2] / depth_scale
        return out

    def _validate_grid(
        self,
        query_uv: np.ndarray,
        path: Path,
        *,
        image_height: int,
        image_width: int,
    ) -> None:
        if query_uv.shape != (self.query_count, 2):
            raise ValueError(
                f"{path}: expected {self.grid_height}x{self.grid_width} grid "
                f"({self.query_count} points), got {query_uv.shape}."
            )
        if image_height <= 1 or image_width <= 1:
            raise ValueError(
                f"{path}: image dimensions must exceed one, got {image_height}x{image_width}."
            )
        if not np.isfinite(query_uv).all():
            raise ValueError(f"{path}: fixed-grid query_uv must be finite.")

        grid = query_uv.reshape(self.grid_height, self.grid_width, 2)
        expected_x = np.linspace(
            0.0, float(image_width - 1), self.grid_width, dtype=np.float32
        )
        expected_y = np.linspace(
            0.0, float(image_height - 1), self.grid_height, dtype=np.float32
        )
        expected_xx, expected_yy = np.meshgrid(expected_x, expected_y)
        expected = np.stack([expected_xx, expected_yy], axis=-1)
        max_error = float(np.max(np.abs(grid - expected)))
        if max_error > self.grid_position_tolerance_px:
            raise ValueError(
                f"{path}: query_uv is not the expected row-major "
                f"{self.grid_height}x{self.grid_width} canonical grid within "
                f"{self.grid_position_tolerance_px:g}px tolerance; "
                f"maximum coordinate error is {max_error:.4f}px."
            )

    def load(self, episode_index: int, frame_index: int) -> dict[str, torch.Tensor]:
        path = self._episode_path(int(episode_index))
        if not path.exists():
            if self.required:
                raise FileNotFoundError(f"Missing grid motion sidecar: {path}")
            return self._empty()

        with np.load(path, allow_pickle=False) as data:
            actual_format = str(self._scalar(data, "format", path))
            query_contract = str(self._scalar(data, "query_contract", path))
            if actual_format not in self._accepted_formats:
                raise ValueError(
                    f"{path}: expected format in {sorted(self._accepted_formats)}, "
                    f"got {actual_format!r}."
                )
            if query_contract != self.expected_query_contract:
                raise ValueError(
                    f"{path}: expected query contract {self.expected_query_contract!r}, "
                    f"got {query_contract!r}."
                )
            future_uvd_all = np.asarray(data["future_uvd"], dtype=np.float32)
            future_valid_all = np.asarray(data["future_valid"], dtype=bool)
            query_uv_all = np.asarray(data["query_uv"], dtype=np.float32)
            source_rows = np.asarray(
                data["query_frame_source_raw_index"], dtype=np.int64
            )
            image_width = int(self._scalar(data, "image_width", path))
            image_height = int(self._scalar(data, "image_height", path))
            sampling_stride = int(self._scalar(data, "source_sampling_stride", path))

        if sampling_stride != 1:
            raise ValueError(
                f"{path}: training requires source_sampling_stride=1, got {sampling_stride}."
            )
        if future_uvd_all.shape != (len(source_rows), self.query_count, self.horizon, 3):
            raise ValueError(
                f"{path}: unexpected future_uvd shape {future_uvd_all.shape}; expected "
                f"[{len(source_rows)},{self.query_count},{self.horizon},3]."
            )
        if future_valid_all.shape != future_uvd_all.shape[:-1]:
            raise ValueError(f"{path}: future_valid does not align with future_uvd.")
        if query_uv_all.shape != (len(source_rows), self.query_count, 2):
            raise ValueError(f"{path}: query_uv shape does not align with future_uvd.")

        matches = np.flatnonzero(source_rows == int(frame_index))
        if matches.size != 1:
            if self.required:
                raise IndexError(
                    f"{path}: expected exactly one query row for source frame {frame_index}, "
                    f"found {matches.size}."
                )
            return self._empty()
        row = int(matches[0])
        query_uv = query_uv_all[row]
        self._validate_grid(
            query_uv, path, image_height=image_height, image_width=image_width
        )

        future_uvd_px = future_uvd_all[row].copy()
        valid = future_valid_all[row].copy()
        valid &= np.isfinite(future_uvd_px).all(axis=-1)

        anchor_px = future_uvd_px[:, 0].copy()
        anchor_px[:, :2] = query_uv
        valid &= np.isfinite(anchor_px).all(axis=-1)[:, None]

        target_px = future_uvd_px - anchor_px[:, None]
        future_valid = valid[:, 1:]
        usable = future_valid.sum(axis=-1) >= self.min_valid_future_steps

        uv_magnitude = np.linalg.norm(target_px[:, 1:, :2], axis=-1)
        depth_magnitude = np.abs(target_px[:, 1:, 2])
        max_uv = np.max(np.where(future_valid, uv_magnitude, 0.0), axis=-1)
        max_depth = np.max(np.where(future_valid, depth_magnitude, 0.0), axis=-1)
        static = (
            usable
            & (max_uv <= self.static_uv_threshold_px)
            & (max_depth <= self.static_depth_threshold)
        )
        if self.clean_static_targets:
            target_px[static] = 0.0

        target = self._normalize_uvd(
            target_px,
            image_height=image_height,
            image_width=image_width,
            depth_scale=self.depth_scale,
        )
        # Displacements are scaled only (no -1 offset).
        target[..., 0] += 1.0
        target[..., 1] += 1.0
        anchor = self._normalize_uvd(
            anchor_px,
            image_height=image_height,
            image_width=image_width,
            depth_scale=self.depth_scale,
        )
        valid[:, 0] = False
        valid &= usable[:, None]
        target = np.where(valid[..., None], target, 0.0)
        anchor = np.where(np.isfinite(anchor), anchor, 0.0)

        out = self._empty()
        out["motion_target"] = torch.from_numpy(target).to(torch.float32)
        out["motion_valid"] = torch.from_numpy(valid).to(torch.bool)
        out["motion_anchor_uvd"] = torch.from_numpy(anchor).to(torch.float32)
        out["motion_query_padding_mask"] = torch.zeros(
            (self.query_count,), dtype=torch.bool
        )
        out["motion_static_mask"] = torch.from_numpy(static).to(torch.bool)
        out["motion_trace_available"] = torch.tensor(True, dtype=torch.bool)
        return out
