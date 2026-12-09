"""Shared RoboCasa-GR1 training/evaluation geometry and control conventions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT = "tracewam-gr1-query-camera-motion-v3"
ACCEPTED_FORMATS = frozenset(
    {
        "tracewam-gr1-query-camera-motion-v3",
        "fastwam-gr1-query-camera-motion-v3",
    }
)
ACCEPTED_MANIFEST_SCHEMAS = frozenset(
    {
        "tracewam-gr1-training-v1",
        "fastwam-gr1-training-v1",
    }
)
IMAGE_CONTRACT = "native1280x800_resize384x256_crop_x32_352_no_pad_opencv_linear"
VIDEO_KEY = "observation.images.ego_view"
ACTIVE = list(range(13)) + list(range(22, 35)) + list(range(41, 44))
PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
ANNOTATION_SIZE = (256, 320)  # H, W stored in LeRobot and used for motion GT.
MODEL_SIZE = ANNOTATION_SIZE
IMAGE_TRANSFORMS = ("stretch", "letterbox")
PARTS = (
    ("left_arm", 7),
    ("left_hand", 6),
    ("right_arm", 7),
    ("right_hand", 6),
    ("waist", 3),
)


def jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def split_episodes(task, episode_ids, seed=42):
    ids = sorted(int(i) for i in episode_ids)
    if len(ids) < 3 or len(set(ids)) != len(ids):
        raise ValueError("Each task needs at least three unique episodes")
    order = sorted(
        ids, key=lambda i: hashlib.sha256(f"{seed}:{task}:{i}".encode()).digest()
    )
    nval = max(1, len(ids) // 100)
    training = order[nval:]
    return {
        "val": sorted(order[:nval]),
        "full": sorted(training),
        "few": sorted(training[: max(1, len(training) // 10)]),
    }


def _letterbox_geometry(model_size):
    model_height, model_width = (int(v) for v in model_size)
    source_height, source_width = ANNOTATION_SIZE
    scale = min(model_height / source_height, model_width / source_width)
    resized_height = max(1, round(source_height * scale))
    resized_width = max(1, round(source_width * scale))
    top = (model_height - resized_height) // 2
    left = (model_width - resized_width) // 2
    scale_y = (resized_height - 1) / (source_height - 1) if resized_height > 1 else 0.0
    scale_x = (resized_width - 1) / (source_width - 1) if resized_width > 1 else 0.0
    return (resized_height, resized_width), (top, left), (scale_y, scale_x)


def model_video_tensor(video, model_size=MODEL_SIZE, image_transform="stretch"):
    """Validate canonical replay RGB and optionally resize it for model input."""
    import torch.nn.functional as F

    if tuple(video.shape[-2:]) != ANNOTATION_SIZE:
        raise ValueError(f"Expected replay RGB 320x256, got {tuple(video.shape)}")
    model_size = tuple(int(v) for v in model_size)
    if len(model_size) != 2 or min(model_size) <= 0 or any(v % 32 for v in model_size):
        raise ValueError(
            f"GR1 model image size must be positive multiples of 32, got {model_size}"
        )
    if image_transform not in IMAGE_TRANSFORMS:
        raise ValueError(f"Unknown GR1 image transform: {image_transform}")
    if model_size == ANNOTATION_SIZE:
        if image_transform != "stretch":
            raise ValueError(
                "GR1 letterbox is only supported for a resized model input"
            )
        return video
    if video.ndim != 4:
        raise ValueError(f"Expected [T,C,H,W] replay RGB, got {tuple(video.shape)}")
    if image_transform == "letterbox":
        resized_size, (top, left), _ = _letterbox_geometry(model_size)
        resized = F.interpolate(
            video.float(),
            size=resized_size,
            mode="bilinear",
            align_corners=True,
            antialias=True,
        )
        bottom = model_size[0] - resized_size[0] - top
        right = model_size[1] - resized_size[1] - left
        return F.pad(resized, (left, right, top, bottom), value=0)
    return F.interpolate(
        video.float(),
        size=model_size,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )


def action_dict(action):
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (29,) or not np.isfinite(action).all():
        raise ValueError(f"Expected finite 29D controller action, got {action.shape}")
    result, start = {}, 0
    for name, size in PARTS:
        result["action." + name] = action[start : start + size].copy()
        start += size
    return result


def state_from_basic(obs):
    keys = (
        "robot0_left",
        "robot0_left_gripper",
        "robot0_right",
        "robot0_right_gripper",
        "robot0_torso",
    )
    state = np.concatenate([np.asarray(obs[k]).reshape(-1) for k in keys]).astype(
        np.float32
    )
    if state.shape != (29,) or not np.isfinite(state).all():
        raise ValueError(f"Invalid GR1 state: {state.shape}")
    return state


def motion_numpy_window(trace, frame, model_size=MODEL_SIZE, image_transform="stretch"):
    """Build the NumPy 3D motion target consumed by GR1 Trace-WAM training."""
    uv = np.asarray(trace["query_uv"][frame], dtype=np.float32)
    expected = np.stack(
        np.meshgrid(np.linspace(0, 319, 20), np.linspace(0, 255, 20)), -1
    ).reshape(400, 2)
    if uv.shape != (400, 2) or not np.allclose(uv, expected, atol=1e-4, rtol=0):
        raise ValueError("Motion queries are not the canonical 20x20 fixed grid")
    uvd = np.asarray(trace["future_uvd_query"][frame], dtype=np.float32)
    valid = np.asarray(trace["future_uvd_query_valid"][frame], dtype=bool).copy()
    if uvd.shape != (400, 33, 3) or valid.shape != (400, 33):
        raise ValueError("Wrong GR1 motion horizon or query shape")
    valid &= np.isfinite(uvd).all(-1)
    valid &= np.asarray(trace["future_frame_index"][frame])[None, :] >= 0
    valid &= valid[:, :1] & np.asarray(trace["anchor_valid"][frame], dtype=bool)[:, None]
    delta = uvd - uvd[:, :1]
    valid[:, 0] = False
    usable = valid.sum(-1) >= 10
    valid &= usable[:, None]
    static = usable & (
        np.where(valid, np.linalg.norm(delta[..., :2], axis=-1), 0).max(-1) <= 1.0
    )
    static &= np.where(valid, np.abs(delta[..., 2]), 0).max(-1) <= 0.01
    model_size = tuple(int(v) for v in model_size)
    if image_transform not in IMAGE_TRANSFORMS:
        raise ValueError(f"Unknown GR1 image transform: {image_transform}")
    if image_transform == "letterbox":
        _, (top, left), (scale_y, scale_x) = _letterbox_geometry(model_size)
        uv = uv * np.array([scale_x, scale_y], dtype=np.float32)
        uv += np.array([left, top], dtype=np.float32)
        delta[..., :2] *= np.array([scale_x, scale_y], dtype=np.float32)
        norm_width, norm_height = model_size[1] - 1, model_size[0] - 1
    else:
        norm_width, norm_height = ANNOTATION_SIZE[1] - 1, ANNOTATION_SIZE[0] - 1
    anchor = np.concatenate((uv, uvd[:, 0, 2:3]), -1)
    anchor[:, :2] = anchor[:, :2] * np.array([2 / norm_width, 2 / norm_height]) - 1
    anchor[:, 2] = np.nan_to_num(anchor[:, 2], nan=0, posinf=0, neginf=0)
    anchor[~np.asarray(trace["anchor_valid"][frame], dtype=bool), 2] = 0
    delta[..., :2] *= np.array([2 / norm_width, 2 / norm_height])
    delta[~valid] = 0
    delta[static] = 0
    return {
        "motion_target": delta.copy(),
        "motion_valid": valid,
        "motion_anchor_uvd": anchor,
        "motion_static_mask": static,
    }


def motion_window(trace, frame, model_size=MODEL_SIZE, image_transform="stretch"):
    """Current-camera UVD deltas for RoboCasa-GR1."""
    import torch

    arrays = motion_numpy_window(trace, frame, model_size, image_transform)
    return {
        "motion_target": torch.from_numpy(arrays["motion_target"]),
        "motion_valid": torch.from_numpy(arrays["motion_valid"]),
        "motion_anchor_uvd": torch.from_numpy(arrays["motion_anchor_uvd"]),
        "motion_static_mask": torch.from_numpy(arrays["motion_static_mask"]),
        "motion_entity_type": torch.zeros(400, dtype=torch.long),
        "motion_query_padding_mask": torch.zeros(400, dtype=torch.bool),
        "motion_trace_available": torch.tensor(True),
    }
