from __future__ import annotations

from .grid_motion_trace_sidecar import GridMotionTraceSidecar
from .robot_video_dataset import RobotVideoDataset


class RobotVideoGridMotionDataset(RobotVideoDataset):
    """RobotVideoDataset paired with dense per-frame fixed-grid 3D motion traces."""

    def __init__(
        self,
        *args,
        motion_trace_root: str | list[str] | None = None,
        motion_trace_required: bool = True,
        motion_grid_size: list[int] | tuple[int, int] = (20, 20),
        motion_trace_horizon: int = 33,
        motion_trace_depth_scale: float = 1.0,
        motion_trace_min_valid_future_steps: int = 10,
        motion_grid_position_tolerance_px: float = 1.0e-4,
        motion_static_uv_threshold_px: float = 1.0,
        motion_static_depth_threshold: float = 0.01,
        motion_clean_static_targets: bool = True,
        motion_trace_expected_format: str = "tracewam-simulator-fixed-grid-motion-v1",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if motion_trace_root is None:
            raise ValueError(
                "`motion_trace_root` is required for fixed-grid motion training."
            )
        roots = self._expand_per_dataset(
            motion_trace_root,
            len(self.lerobot_dataset.dataset_dirs),
            "motion_trace_root",
        )
        grid_size = tuple(int(value) for value in motion_grid_size)
        if len(grid_size) != 2:
            raise ValueError(f"`motion_grid_size` must be [H,W], got {motion_grid_size}.")
        self.motion_trace_sidecars = [
            GridMotionTraceSidecar(
                dataset_root=dataset_root,
                trace_root=root,
                required=motion_trace_required,
                grid_size=grid_size,
                horizon=motion_trace_horizon,
                depth_scale=motion_trace_depth_scale,
                min_valid_future_steps=motion_trace_min_valid_future_steps,
                grid_position_tolerance_px=motion_grid_position_tolerance_px,
                static_uv_threshold_px=motion_static_uv_threshold_px,
                static_depth_threshold=motion_static_depth_threshold,
                clean_static_targets=motion_clean_static_targets,
                expected_format=motion_trace_expected_format,
            )
            for dataset_root, root in zip(
                self.lerobot_dataset.dataset_dirs,
                roots,
                strict=True,
            )
        ]

    def _add_optional_sidecars(self, data, sample):
        dataset_index = self._scalar_int(sample.get("dataset_index", 0), "dataset_index")
        episode_index = self._scalar_int(sample["episode_index"], "episode_index")
        frame_index = self._scalar_int(sample["frame_index"], "frame_index")
        data.update(
            self.motion_trace_sidecars[dataset_index].load(
                episode_index=episode_index,
                frame_index=frame_index,
            )
        )
        return data
