"""TraceWAM action-only batch backend for the decoupled LIBERO-plus model server."""

from __future__ import annotations

import inspect
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import DictConfig
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
for path in (SRC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.libero.checkpoint_stage import activate_checkpoint_inference_stage  # noqa: E402
from experiments.libero.libero_plus_prompt import SEMANTIC_PROTOCOL  # noqa: E402
from tracewam.datasets.lerobot.processors.tracewam_processor import TraceWAMProcessor  # noqa: E402
from tracewam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT  # noqa: E402
from tracewam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json  # noqa: E402
from tracewam.utils.config_resolvers import register_default_resolvers  # noqa: E402

register_default_resolvers()
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    key = str(mixed_precision).strip().lower()
    if key == "no":
        return torch.float32
    if key == "fp16":
        return torch.float16
    if key == "bf16":
        return torch.bfloat16
    raise ValueError(
        f"Unsupported mixed_precision: {mixed_precision}. Expected one of: ['no', 'fp16', 'bf16']."
    )


def _resolve_eval_device(cfg: DictConfig) -> str:
    configured = cfg.EVALUATION.get("device")
    if configured is not None:
        return str(configured)
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_dataset_stats_path(cfg: DictConfig) -> Path:
    candidates: list[Path] = []
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    if explicit is not None:
        candidates.append(Path(os.path.expanduser(os.path.expandvars(str(explicit)))))
    checkpoint = Path(os.path.expanduser(os.path.expandvars(str(cfg.ckpt))))
    for parent in list(checkpoint.parents)[:4]:
        candidates.append(parent / "dataset_stats.json")

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(
        "Failed to locate dataset_stats.json. Pass EVALUATION.dataset_stats_path=/path/to/dataset_stats.json."
    )


def load_evaluation_runtime(cfg: DictConfig) -> dict[str, Any]:
    """Load model and processor without importing simulator packages."""
    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None")
    model_device = _resolve_eval_device(cfg)
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
    model.load_checkpoint(str(cfg.ckpt))
    logging.info("Loaded checkpoint via model.load_checkpoint: %s", cfg.ckpt)
    checkpoint_stage = activate_checkpoint_inference_stage(model, str(cfg.ckpt))
    if checkpoint_stage is not None:
        logging.info(
            "Activated staged checkpoint at step %d: active_experts=%s",
            checkpoint_stage,
            list(model.active_experts),
        )
    model = model.to(model_device).eval()

    dataset_stats_path = _resolve_dataset_stats_path(cfg)
    dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
    processor: TraceWAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(dataset_stats)

    configured_horizon = cfg.EVALUATION.get("action_horizon", None)
    action_horizon = (
        int(cfg.data.train.num_frames) - 1
        if configured_horizon is None
        else int(configured_horizon)
    )
    if action_horizon <= 0:
        raise ValueError(f"EVALUATION.action_horizon must be positive, got {action_horizon}")
    video_size = cfg.data.train.get("video_size", [224, 448])
    if len(video_size) != 2:
        raise ValueError(f"data.train.video_size must be [H,W], got {video_size}")
    return {
        "model": model,
        "processor": processor,
        "action_horizon": action_horizon,
        "input_h": int(video_size[0]),
        "input_w": int(video_size[1]),
        "model_device": model_device,
        "dataset_stats_path": str(dataset_stats_path),
    }


def _center_crop_resize(image: np.ndarray, *, width: int, height: int) -> np.ndarray:
    pil_image = Image.fromarray(image)
    source_width, source_height = pil_image.size
    scale = max(width / source_width, height / source_height)
    resized = pil_image.resize(
        (round(source_width * scale), round(source_height * scale)),
        resample=Image.BILINEAR,
    )
    resized_width, resized_height = resized.size
    left = max((resized_width - width) // 2, 0)
    top = max((resized_height - height) // 2, 0)
    return np.asarray(resized.crop((left, top, left + width, top + height)), dtype=np.uint8)


def _get_libero_images(obs: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        "image": np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
        "wrist_image": np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
    }


def _quat_to_axis_angle(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64)
    scalar = float(np.clip(quaternion[3], -1.0, 1.0))
    denominator = math.sqrt(max(1.0 - scalar * scalar, 0.0))
    if math.isclose(denominator, 0.0):
        return np.zeros(3, dtype=np.float64)
    return quaternion[:3] * (2.0 * math.acos(scalar) / denominator)


def _extract_sim_state(obs: dict[str, Any]) -> np.ndarray:
    return np.concatenate(
        (
            obs["robot0_eef_pos"],
            _quat_to_axis_angle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32)


def _normalize_proprio(proprio: np.ndarray, processor: TraceWAMProcessor) -> torch.Tensor:
    state_meta = processor.shape_meta["state"]
    if len(state_meta) != 1:
        raise ValueError("Expected one merged state key in shape_meta['state']")
    state_key = state_meta[0]["key"]
    state_batch = {"state": {state_key: torch.as_tensor(proprio, dtype=torch.float32).unsqueeze(0)}}
    state_batch = processor.action_state_transform(state_batch)
    state_batch = processor.normalizer.forward(state_batch)
    return state_batch["state"][state_key]


def _obs_to_model_input(
    obs: dict[str, Any],
    cfg: DictConfig,
    processor: TraceWAMProcessor,
    width: int,
    height: int,
    device: str,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    images = _get_libero_images(obs)
    image_meta = processor.shape_meta["images"]
    camera_count = int(processor.num_output_cameras)
    if len(image_meta) < camera_count:
        raise ValueError(
            f"shape_meta.images has {len(image_meta)} entries for num_output_cameras={camera_count}"
        )

    def dimensions(meta: dict[str, Any], camera_index: int) -> tuple[int, int]:
        shape = meta["shape"]
        if len(shape) != 3:
            raise ValueError(f"shape_meta.images[{camera_index}].shape must be [C,H,W], got {shape}")
        return int(shape[1]), int(shape[2])

    concatenation = cfg.data.train.get("concat_multi_camera", "horizontal")
    primary_height, primary_width = dimensions(image_meta[0], 0)
    primary = _center_crop_resize(images["image"], width=primary_width, height=primary_height)
    if camera_count == 1:
        rgb = primary
    elif camera_count == 2:
        wrist_height, wrist_width = dimensions(image_meta[1], 1)
        wrist = _center_crop_resize(images["wrist_image"], width=wrist_width, height=wrist_height)
        if concatenation == "horizontal":
            rgb = np.concatenate([primary, wrist], axis=1)
        elif concatenation == "vertical":
            rgb = np.concatenate([primary, wrist], axis=0)
        else:
            raise ValueError(f"Invalid concat_multi_camera: {concatenation}")
    else:
        raise ValueError(f"Only one or two output cameras are supported, got {camera_count}")

    if rgb.shape[:2] != (height, width):
        raise ValueError(
            f"Input image size mismatch after resize/concat: got {rgb.shape[:2]}, expected {(height, width)}"
        )
    image_tensor = (
        torch.as_tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
    )
    image_tensor = image_tensor * (2.0 / 255.0) - 1.0
    proprio = _normalize_proprio(_extract_sim_state(obs), processor)
    return image_tensor, proprio


def _denormalize_action(action: torch.Tensor, processor: TraceWAMProcessor) -> np.ndarray:
    if action.ndim == 2:
        action = action.unsqueeze(0)
    if action.ndim != 3:
        raise ValueError(f"Expected action [B,T,D], got {tuple(action.shape)}")
    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError("Expected one merged action key in shape_meta['action']")
    action_key = action_meta[0]["key"]
    normalizer = processor.normalizer.normalizers["action"][action_key]
    return normalizer.backward(action.float().cpu()).numpy()


def _get_num_video_frames(cfg: DictConfig) -> int:
    return (int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1


def compose_server_config(
    *,
    task_name: str,
    checkpoint: Path,
    dataset_stats: Path,
    overrides: Sequence[str],
):
    hydra_overrides = [
        f"task={task_name}",
        f"ckpt={checkpoint.resolve()}",
        "gpu_id=0",
        f"EVALUATION.dataset_stats_path={dataset_stats.resolve()}",
        f"+EVALUATION.task_description_protocol={SEMANTIC_PROTOCOL}",
        *overrides,
    ]
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return compose(config_name="sim_libero.yaml", overrides=hydra_overrides)


def validate_action_only_config(cfg: Any) -> None:
    if bool(cfg.EVALUATION.get("use_action_ensembler", False)):
        raise ValueError(
            "Decoupled LIBERO-plus supports action-only inference without action ensembling; "
            "set EVALUATION.use_action_ensembler=false."
        )
    actual_protocol = cfg.EVALUATION.get("task_description_protocol", None)
    if actual_protocol != SEMANTIC_PROTOCOL:
        raise ValueError(
            f"Expected task-description protocol {SEMANTIC_PROTOCOL!r}, got {actual_protocol!r}"
        )


class TraceWAMBatchBackend:
    """Loads one TraceWAM model and evaluates independent ENV sessions in one forward."""

    def __init__(self, cfg: Any) -> None:
        validate_action_only_config(cfg)
        self.cfg = cfg
        self.runtime = load_evaluation_runtime(cfg)
        self.model = self.runtime["model"]
        self.processor = self.runtime["processor"]
        self.total_batches = 0
        self.total_requests = 0

    def infer_batch(self, requests: Sequence[dict[str, Any]]) -> list[np.ndarray]:
        requests = list(requests)
        if not requests:
            raise ValueError("Cannot infer an empty batch")

        model_inputs = [
            _obs_to_model_input(
                request["observation"],
                cfg=self.cfg,
                processor=self.processor,
                width=int(self.runtime["input_w"]),
                height=int(self.runtime["input_h"]),
                device=str(self.runtime["model_device"]),
                dtype=self.model.torch_dtype,
            )
            for request in requests
        ]
        images = torch.cat([item[0] for item in model_inputs], dim=0)
        proprio = torch.cat([item[1] for item in model_inputs], dim=0)
        prompts = [DEFAULT_PROMPT.format(task=request["instruction"]) for request in requests]

        num_inference_steps_cfg = self.cfg.EVALUATION.get("num_inference_steps", None)
        num_inference_steps = (
            int(self.cfg.get("eval_num_inference_steps", 10))
            if num_inference_steps_cfg is None
            else int(num_inference_steps_cfg)
        )
        infer_kwargs: dict[str, Any] = {
            "prompt": prompts[0] if len(prompts) == 1 else prompts,
            "input_image": images,
            "action_horizon": int(self.runtime["action_horizon"]),
            "negative_prompt": str(self.cfg.EVALUATION.get("negative_prompt", "")),
            "text_cfg_scale": float(self.cfg.EVALUATION.get("text_cfg_scale", 1.0)),
            "num_inference_steps": num_inference_steps,
            "proprio": proprio,
            "sigma_shift": (
                None
                if self.cfg.EVALUATION.get("sigma_shift") is None
                else float(self.cfg.EVALUATION.get("sigma_shift"))
            ),
            "seed": None if self.cfg.get("seed") is None else int(self.cfg.seed),
            "rand_device": str(self.cfg.EVALUATION.get("rand_device", "cpu")),
            "tiled": bool(self.cfg.EVALUATION.get("tiled", False)),
        }
        infer_action_params = inspect.signature(self.model.infer_action).parameters
        if "num_video_frames" in infer_action_params:
            infer_kwargs["num_video_frames"] = _get_num_video_frames(self.cfg)

        with torch.no_grad():
            prediction = self.model.infer_action(**infer_kwargs)
        action_tensor = torch.as_tensor(prediction["action"])
        if action_tensor.ndim == 2 and len(requests) == 1:
            action_tensor = action_tensor.unsqueeze(0)
        if action_tensor.ndim != 3 or action_tensor.shape[0] != len(requests):
            raise ValueError(
                f"Batched model action must be [B,T,D], got {tuple(action_tensor.shape)} for B={len(requests)}"
            )
        actions = _denormalize_action(action_tensor, self.processor)
        actions[..., -1] = actions[..., -1] * 2 - 1
        actions[..., -1] = actions[..., -1] * -1.0
        if bool(self.cfg.EVALUATION.get("binarize_gripper", False)):
            actions[..., -1] = np.sign(actions[..., -1])

        self.total_batches += 1
        self.total_requests += len(requests)
        return [np.asarray(action, dtype=np.float32) for action in actions]
