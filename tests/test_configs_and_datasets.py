"""Tests for Hydra config composition, LIBERO motion sidecars, and RoboCasa-GR1 contracts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from experiments.libero.checkpoint_stage import activate_checkpoint_inference_stage
from tracewam.datasets.lerobot.grid_motion_trace_sidecar import (
    DEFAULT_QUERY_CONTRACT,
    GridMotionTraceSidecar,
)
from tracewam.datasets.robocasa_gr1.contracts import (
    ANNOTATION_SIZE,
    action_dict,
    model_video_tensor,
    motion_window,
    split_episodes,
    state_from_basic,
)
from tracewam.utils.config_resolvers import register_default_resolvers

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


@pytest.mark.parametrize(
    "config_name,task_name",
    [
        ("train", "libero_tracewam"),
        ("train", "robocasa_gr1_fewshot_tracewam"),
        ("train", "robocasa_gr1_full_tracewam"),
        ("sim_libero", "libero_tracewam"),
    ],
)
def test_hydra_config_composition(config_name: str, task_name: str):
    register_default_resolvers()
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name=config_name, overrides=[f"task={task_name}"])
    assert cfg.model._target_ == "tracewam.runtime.create_tracewam"
    assert int(cfg.model.action_warmup_steps) == 2000
    assert int(cfg.model.motion_dit_config.bspline_num_control_points) == 10
    assert int(cfg.model.motion_dit_config.grid_height) == 20
    assert int(cfg.model.motion_dit_config.grid_width) == 20
    assert float(cfg.model.loss.motion_moving_weight) == pytest.approx(0.65)
    assert float(cfg.model.loss.lambda_motion_static) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "format_tag",
    [
        "tracewam-simulator-fixed-grid-motion-v1",
        "fastwam-simulator-fixed-grid-motion-v1",
    ],
)
def test_grid_motion_trace_sidecar_loading(tmp_path: Path, format_tag: str):
    num_frames, horizon, grid_h, grid_w = 4, 33, 20, 20
    q = grid_h * grid_w
    img_h, img_w = 256, 256
    ep_path = tmp_path / "traces" / "chunk-000" / "episode_000000.npz"
    ep_path.parent.mkdir(parents=True, exist_ok=True)

    gx = np.linspace(0.0, float(img_w - 1), grid_w, dtype=np.float32)
    gy = np.linspace(0.0, float(img_h - 1), grid_h, dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)
    grid_uv = np.stack([xx, yy], axis=-1).reshape(q, 2)
    query_uv = np.broadcast_to(grid_uv[None], (num_frames, q, 2)).copy()

    future_uvd = np.zeros((num_frames, q, horizon, 3), dtype=np.float32)
    future_uvd[..., :2] = query_uv[:, :, None, :]
    future_uvd[..., 2] = 1.0
    # Make first 50 queries move significantly in u (>1 px)
    future_uvd[:, :50, 1:, 0] += np.linspace(1.0, 20.0, horizon - 1, dtype=np.float32)[None, None, :]
    future_valid = np.ones((num_frames, q, horizon), dtype=bool)

    np.savez_compressed(
        ep_path,
        format=np.asarray(format_tag),
        query_contract=np.asarray(DEFAULT_QUERY_CONTRACT),
        future_uvd=future_uvd,
        future_valid=future_valid,
        query_uv=query_uv,
        query_frame_source_raw_index=np.arange(num_frames, dtype=np.int64),
        image_width=np.asarray(img_w),
        image_height=np.asarray(img_h),
        source_sampling_stride=np.asarray(1),
    )

    sidecar = GridMotionTraceSidecar(tmp_path, grid_size=(grid_h, grid_w), horizon=horizon)
    sample = sidecar.load(0, 2)
    assert sample["motion_anchor_uvd"].shape == (q, 3)
    assert sample["motion_target"].shape == (q, horizon, 3)
    assert sample["motion_valid"].shape == (q, horizon)
    assert int(sample["motion_static_mask"].sum()) == q - 50
    assert bool(sample["motion_trace_available"].item()) is True


def test_robocasa_gr1_contracts():
    obs = {
        "robot0_left": np.arange(7, dtype=np.float32),
        "robot0_left_gripper": np.arange(6, dtype=np.float32),
        "robot0_right": np.arange(7, dtype=np.float32),
        "robot0_right_gripper": np.arange(6, dtype=np.float32),
        "robot0_torso": np.arange(3, dtype=np.float32),
    }
    state = state_from_basic(obs)
    assert state.shape == (29,)
    act = action_dict(state)
    assert set(act.keys()) == {
        "action.left_arm",
        "action.left_hand",
        "action.right_arm",
        "action.right_hand",
        "action.waist",
    }

    frames = torch.randint(0, 255, (9, 3, ANNOTATION_SIZE[0], ANNOTATION_SIZE[1]), dtype=torch.uint8)
    assert model_video_tensor(frames, (256, 320)).shape == (9, 3, 256, 320)
    assert model_video_tensor(frames, (224, 224), image_transform="letterbox").shape == (9, 3, 224, 224)

    grid_uv = np.stack(
        np.meshgrid(np.linspace(0, 319, 20), np.linspace(0, 255, 20)), axis=-1
    ).reshape(400, 2).astype(np.float32)
    uvd = np.zeros((1, 400, 33, 3), dtype=np.float32)
    uvd[0, :, :, :2] = grid_uv[:, None, :]
    uvd[0, :, :, 2] = 1.0
    uvd[0, :20, 1:, 0] += np.linspace(1.0, 25.0, 32, dtype=np.float32)[None, :]
    trace = {
        "query_uv": grid_uv[None],
        "future_uvd_query": uvd,
        "future_uvd_query_valid": np.ones((1, 400, 33), dtype=bool),
        "future_frame_index": np.arange(33, dtype=np.int64)[None],
        "anchor_valid": np.ones((1, 400), dtype=bool),
    }
    win = motion_window(trace, 0)
    assert win["motion_anchor_uvd"].shape == (400, 3)
    assert win["motion_target"].shape == (400, 33, 3)
    assert win["motion_valid"].shape == (400, 33)
    assert int(win["motion_static_mask"].sum()) == 380

    splits = split_episodes("PnPBottleToCabinetClose", list(range(100)), seed=42)
    assert len(splits["val"]) == 1
    assert len(splits["full"]) == 99
    assert len(splits["few"]) == 9


def test_checkpoint_stage_activation_guard():
    class FakeModel:
        def __init__(self, step: int | None):
            self._loaded_checkpoint_step = step
            self.action_warmup_steps = 2000
            self.active_experts = ("video", "motion")

        def set_training_global_step(self, step: int):
            self.active_experts = (
                ("video", "motion")
                if step < self.action_warmup_steps
                else ("video", "motion", "action")
            )

    with pytest.raises(ValueError, match="warmup stage"):
        activate_checkpoint_inference_stage(FakeModel(1500), "step_001500.pt")

    model_post = FakeModel(2000)
    step = activate_checkpoint_inference_stage(model_post, "step_002000.pt")
    assert step == 2000
    assert model_post.active_experts == ("video", "motion", "action")
