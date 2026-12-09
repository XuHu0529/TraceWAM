"""Single-task closed-loop LIBERO evaluator for TraceWAM."""

from __future__ import annotations

import inspect
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

project_root = Path(__file__).resolve().parents[2]
script_dir = Path(__file__).resolve().parent
src_root = project_root / "src"
for path in (script_dir, src_root, project_root):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from libero_bootstrap import setup_libero_paths  # noqa: E402

setup_libero_paths(project_root)

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from accelerate import PartialState  # noqa: E402
from hydra.utils import instantiate  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from action_ensembler import ActionEnsembler  # noqa: E402
from experiments.libero.checkpoint_stage import activate_checkpoint_inference_stage  # noqa: E402
from experiments.libero.libero_utils import (  # noqa: E402
    LIBERO_ENV_RESOLUTION,
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    invert_gripper_action,
    quat2axisangle,
    save_rollout_video,
)
from libero.libero import benchmark  # noqa: E402
from tracewam.datasets.lerobot.processors.tracewam_processor import TraceWAMProcessor  # noqa: E402
from tracewam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT  # noqa: E402
from tracewam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json  # noqa: E402
from tracewam.utils.config_resolvers import register_default_resolvers  # noqa: E402
from tracewam.utils.pytorch_utils import set_global_seed  # noqa: E402

register_default_resolvers()
os.environ["TOKENIZERS_PARALLELISM"] = "false"


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, cls=NumpyEncoder) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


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
    eval_device = cfg.EVALUATION.get("device")
    if eval_device is not None:
        return str(eval_device)
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_dataset_stats_path(cfg: DictConfig) -> Path:
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(os.path.expanduser(os.path.expandvars(str(explicit)))))

    ckpt = Path(os.path.expanduser(os.path.expandvars(str(cfg.ckpt))))
    for parent in list(ckpt.parents)[:4]:
        candidates.append(parent / "dataset_stats.json")

    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.exists():
            return resolved

    raise FileNotFoundError(
        "Failed to locate dataset_stats.json. Pass EVALUATION.dataset_stats_path=/path/to/dataset_stats.json."
    )


def _center_crop_resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    pil_image = Image.fromarray(image)
    src_w, src_h = pil_image.size
    scale = max(width / src_w, height / src_h)
    resized = pil_image.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
    rw, rh = resized.size
    left = max((rw - width) // 2, 0)
    top = max((rh - height) // 2, 0)
    cropped = resized.crop((left, top, left + width, top + height))
    return np.asarray(cropped, dtype=np.uint8)


def _extract_sim_state(obs: dict) -> np.ndarray:
    return np.concatenate(
        (
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32)


def _normalize_proprio(proprio: np.ndarray, processor: TraceWAMProcessor) -> torch.Tensor:
    state_meta = processor.shape_meta["state"]
    if len(state_meta) != 1:
        raise ValueError("LIBERO eval expects a single merged state key in shape_meta['state'].")
    state_key = state_meta[0]["key"]
    state_batch = {"state": {state_key: torch.as_tensor(proprio, dtype=torch.float32).unsqueeze(0)}}
    state_batch = processor.action_state_transform(state_batch)
    state_batch = processor.normalizer.forward(state_batch)
    return state_batch["state"][state_key]


def _obs_to_model_input(
    obs: dict,
    cfg: DictConfig,
    processor: TraceWAMProcessor,
    width: int,
    height: int,
    device: str,
    dtype: torch.dtype,
):
    imgs = get_libero_image(obs)
    image_meta = processor.shape_meta["images"]
    num_cameras = int(processor.num_output_cameras)
    if len(image_meta) < num_cameras:
        raise ValueError(
            f"shape_meta.images has {len(image_meta)} entries, but num_output_cameras={num_cameras}."
        )

    def _meta_to_hw(meta: dict, camera_idx: int) -> tuple[int, int]:
        shape = meta["shape"]
        if len(shape) != 3:
            raise ValueError(f"shape_meta.images[{camera_idx}].shape must be [C,H,W], got {shape}")
        return int(shape[1]), int(shape[2])

    concatenation = cfg.data.train.get("concat_multi_camera", "horizontal")
    if num_cameras == 1:
        primary_h, primary_w = _meta_to_hw(image_meta[0], 0)
        rgb = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
    elif num_cameras == 2:
        primary_h, primary_w = _meta_to_hw(image_meta[0], 0)
        wrist_h, wrist_w = _meta_to_hw(image_meta[1], 1)
        primary = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
        wrist = _center_crop_resize(imgs["wrist_image"], width=wrist_w, height=wrist_h)
        if concatenation == "horizontal":
            rgb = np.concatenate([primary, wrist], axis=1)
        elif concatenation == "vertical":
            rgb = np.concatenate([primary, wrist], axis=0)
        else:
            raise ValueError(f"Invalid concat_multi_camera: {concatenation}")
    else:
        raise ValueError(f"LIBERO eval supports 1 or 2 output cameras, got {num_cameras}.")

    actual_h, actual_w = int(rgb.shape[0]), int(rgb.shape[1])
    if (actual_h, actual_w) != (int(height), int(width)):
        raise ValueError(
            f"Input image size mismatch: got ({actual_h}, {actual_w}), expected ({height}, {width})."
        )

    x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
    x = x * (2.0 / 255.0) - 1.0
    proprio = _normalize_proprio(_extract_sim_state(obs), processor)
    return x, proprio, imgs


def _denormalize_action(action: torch.Tensor, processor: TraceWAMProcessor) -> np.ndarray:
    if action.ndim == 2:
        action = action.unsqueeze(0)
    if action.ndim != 3:
        raise ValueError(f"Expected action tensor [B, T, D], got {tuple(action.shape)}")
    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError("LIBERO eval expects a single merged action key in shape_meta['action'].")
    action_key = action_meta[0]["key"]
    normalizer = processor.normalizer.normalizers["action"][action_key]
    return normalizer.backward(action.to(dtype=torch.float32, device="cpu")).numpy()


def _get_num_video_frames(cfg: DictConfig) -> int:
    return (int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1


def _predict_action_chunk(
    obs: dict,
    task_description: str,
    model: torch.nn.Module,
    processor: TraceWAMProcessor,
    cfg: DictConfig,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
) -> tuple[np.ndarray, dict]:
    num_inference_steps_cfg = cfg.EVALUATION.get("num_inference_steps", None)
    num_inference_steps = (
        int(cfg.get("eval_num_inference_steps", 10))
        if num_inference_steps_cfg is None
        else int(num_inference_steps_cfg)
    )
    prompt = DEFAULT_PROMPT.format(task=task_description)

    image, proprio, imgs = _obs_to_model_input(
        obs,
        cfg=cfg,
        processor=processor,
        width=input_w,
        height=input_h,
        device=model_device,
        dtype=model.torch_dtype,
    )

    infer_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "input_image": image,
        "action_horizon": action_horizon,
        "negative_prompt": str(cfg.EVALUATION.get("negative_prompt", "")),
        "text_cfg_scale": float(cfg.EVALUATION.get("text_cfg_scale", 1.0)),
        "num_inference_steps": num_inference_steps,
        "proprio": proprio,
        "sigma_shift": (
            None
            if cfg.EVALUATION.get("sigma_shift") is None
            else float(cfg.EVALUATION.get("sigma_shift"))
        ),
        "seed": None if cfg.get("seed") is None else int(cfg.seed),
        "rand_device": str(cfg.EVALUATION.get("rand_device", "cpu")),
        "tiled": bool(cfg.EVALUATION.get("tiled", False)),
    }
    infer_action_params = inspect.signature(model.infer_action).parameters
    if "num_video_frames" in infer_action_params:
        infer_kwargs["num_video_frames"] = _get_num_video_frames(cfg)

    with torch.no_grad():
        pred = model.infer_action(**infer_kwargs)

    action = _denormalize_action(pred["action"], processor)[0]  # [T, D]
    # Convert dataloader gripper convention [0=close, 1=open] back to LIBERO [-1=open, +1=close].
    action[..., -1] = action[..., -1] * 2 - 1
    action = invert_gripper_action(action)
    if bool(cfg.EVALUATION.get("binarize_gripper", False)):
        action[..., -1] = np.sign(action[..., -1])
    return action, imgs


def _get_max_steps(task_suite_name: str) -> int:
    suite_steps = {
        "libero_spatial": 400,
        "libero_object": 400,
        "libero_goal": 400,
        "libero_10": 700,
        "libero_90": 700,
    }
    if task_suite_name not in suite_steps:
        raise ValueError(f"Unknown task suite: {task_suite_name}")
    return suite_steps[task_suite_name]


def run_single_episode(
    env,
    initial_state,
    task_description: str,
    model: torch.nn.Module,
    processor: TraceWAMProcessor,
    cfg: DictConfig,
    episode_idx: int,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
) -> tuple[bool, list]:
    max_steps = _get_max_steps(cfg.EVALUATION.task_suite_name)
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 8))
    num_steps_wait = int(cfg.EVALUATION.get("num_steps_wait", 10))
    use_action_ensembler = bool(cfg.EVALUATION.get("use_action_ensembler", False))
    skip_get_obs_within_replan = bool(cfg.EVALUATION.get("skip_get_obs_within_replan", False))

    env.reset()
    obs = env.set_init_state(initial_state)
    ensembler = ActionEnsembler() if use_action_ensembler else None

    replay_images = []
    pending_actions: list[list[float]] = []

    t = 0
    done = False
    pbar = tqdm(total=max_steps + num_steps_wait, desc=f"Episode {episode_idx + 1}")
    while t < max_steps + num_steps_wait:
        pbar.update(1)
        if t < num_steps_wait:
            obs, _, done, _ = env.step(get_libero_dummy_action())
            t += 1
            continue

        if len(pending_actions) == 0:
            action_chunk, imgs = _predict_action_chunk(
                obs=obs,
                task_description=task_description,
                model=model,
                processor=processor,
                cfg=cfg,
                action_horizon=action_horizon,
                input_w=input_w,
                input_h=input_h,
                model_device=model_device,
            )
            if ensembler is not None:
                ensembler.add_actions(action_chunk, t)
                pending_actions = [ensembler.get_action(ts).tolist() for ts in range(t, t + replan_steps)]
            else:
                pending_actions = action_chunk[:replan_steps].tolist()
            replay_images.append(imgs.copy())
        elif not skip_get_obs_within_replan:
            replay_images.append(get_libero_image(obs).copy())

        obs, _, done, _ = env.step(pending_actions.pop(0))
        if done:
            break
        t += 1
    pbar.close()
    return bool(done), replay_images


def run_single_task(
    task,
    initial_states,
    model: torch.nn.Module,
    processor: TraceWAMProcessor,
    cfg: DictConfig,
    video_dir: Path,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
) -> dict:
    env, task_description = get_libero_env(
        task,
        LIBERO_ENV_RESOLUTION,
        cfg.get("seed"),
        task_description_protocol=cfg.EVALUATION.get("task_description_protocol", None),
    )
    results = {
        "successes": 0,
        "failure_episodes": [],
        "success_episodes": [],
        "task_description": task_description,
        "skip_get_obs_within_replan": bool(cfg.EVALUATION.get("skip_get_obs_within_replan", False)),
    }
    task_suite_dir = video_dir.parent
    task_id = int(cfg.EVALUATION.task_id)
    episode_result_dir = task_suite_dir / "episode_results" / f"task_{task_id:02d}"

    for trial_idx in range(int(cfg.EVALUATION.num_trials)):
        success, replay_images = run_single_episode(
            env=env,
            initial_state=initial_states[trial_idx],
            task_description=task_description,
            model=model,
            processor=processor,
            cfg=cfg,
            episode_idx=trial_idx,
            action_horizon=action_horizon,
            input_w=input_w,
            input_h=input_h,
            model_device=model_device,
        )
        if success:
            results["successes"] += 1
            results["success_episodes"].append(trial_idx)
        else:
            results["failure_episodes"].append(trial_idx)

        rollout_path = save_rollout_video(
            video_dir,
            replay_images,
            f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
            success=success,
            task_description=task_description,
        )
        episode_record = {
            "format": "tracewam-libero-episode-result-v1",
            "task_suite": str(cfg.EVALUATION.task_suite_name),
            "task_id": task_id,
            "trial_idx": trial_idx,
            "success": bool(success),
            "skip_get_obs_within_replan": bool(cfg.EVALUATION.get("skip_get_obs_within_replan", False)),
            "task_description": task_description,
            "task_description_protocol": cfg.EVALUATION.get("task_description_protocol", None),
            "rollout_video": str(Path(rollout_path).resolve()),
        }
        _atomic_write_json(episode_result_dir / f"trial_{trial_idx:04d}.json", episode_record)

    env.close()
    return results


def load_evaluation_runtime(cfg: DictConfig) -> dict[str, Any]:
    """Load the policy and processor once for a resident GPU worker."""
    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")
    model_device = _resolve_eval_device(cfg)
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
    model.load_checkpoint(str(cfg.ckpt))
    logging.info("Loaded checkpoint via model.load_checkpoint: %s", cfg.ckpt)
    checkpoint_stage = activate_checkpoint_inference_stage(model, str(cfg.ckpt))
    if checkpoint_stage is not None:
        logging.info(
            "Activated staged checkpoint for closed-loop inference at step %d: active_experts=%s",
            checkpoint_stage,
            list(model.active_experts),
        )
    model = model.to(model_device).eval()

    dataset_stats_path = _resolve_dataset_stats_path(cfg)
    dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
    processor: TraceWAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(dataset_stats)
    logging.info("Using dataset stats: %s", dataset_stats_path)

    action_horizon_cfg = cfg.EVALUATION.get("action_horizon", None)
    action_horizon = (
        int(cfg.data.train.num_frames) - 1
        if action_horizon_cfg is None
        else int(action_horizon_cfg)
    )
    if action_horizon <= 0:
        raise ValueError(f"EVALUATION.action_horizon must be positive, got {action_horizon}")
    video_size = cfg.data.train.get("video_size", [224, 448])
    if len(video_size) != 2:
        raise ValueError(f"data.train.video_size must be [H, W], got {video_size}")
    return {
        "model": model,
        "processor": processor,
        "action_horizon": action_horizon,
        "input_h": int(video_size[0]),
        "input_w": int(video_size[1]),
        "model_device": model_device,
        "dataset_stats_path": str(dataset_stats_path),
    }


def evaluate_loaded_task(
    cfg: DictConfig,
    runtime: dict[str, Any],
    *,
    benchmark_dict: dict[str, Any] | None = None,
    suite_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one configured LIBERO task without reloading model weights."""
    start_time = time.time()
    suite_name = str(cfg.EVALUATION.task_suite_name)
    task_id = int(cfg.EVALUATION.task_id)
    local_log_dir = Path(cfg.EVALUATION.output_dir)
    local_log_dir.mkdir(parents=True, exist_ok=True)
    video_dir = local_log_dir / suite_name / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    benchmark_dict = benchmark.get_benchmark_dict() if benchmark_dict is None else benchmark_dict
    if suite_cache is not None and suite_name in suite_cache:
        task_suite = suite_cache[suite_name]
    else:
        task_suite = benchmark_dict[suite_name]()
        if suite_cache is not None:
            suite_cache[suite_name] = task_suite

    task = task_suite.get_task(task_id)
    initial_states = list(task_suite.get_task_init_states(task_id))
    requested_trials = int(cfg.EVALUATION.num_trials)
    while len(initial_states) < requested_trials:
        initial_states.extend(initial_states[: requested_trials - len(initial_states)])

    results: dict[str, Any] = {
        "task_suite": suite_name,
        "task_id": task_id,
        "task_description": None,
        "successes": 0,
        "total_episodes": requested_trials,
        "gpu_id": int(cfg.gpu_id),
        "success_episodes": [],
        "failure_episodes": [],
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration": 0,
        "task_description_protocol": cfg.EVALUATION.get("task_description_protocol", None),
    }
    task_results = run_single_task(
        task=task,
        initial_states=initial_states,
        model=runtime["model"],
        processor=runtime["processor"],
        cfg=cfg,
        video_dir=video_dir,
        action_horizon=int(runtime["action_horizon"]),
        input_w=int(runtime["input_w"]),
        input_h=int(runtime["input_h"]),
        model_device=str(runtime["model_device"]),
    )
    results.update(task_results)
    results["duration"] = time.time() - start_time
    output_file = local_log_dir / suite_name / f"gpu{cfg.gpu_id}_task{task_id}_results.json"
    _atomic_write_json(output_file, results)
    return results


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def eval_single_process(cfg: DictConfig):
    partial_state = PartialState()
    partial_state.config = cfg

    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)

    env_num = int(cfg.EVALUATION.get("env_num", 1))
    if env_num != 1:
        raise ValueError(
            "Only env_num=1 is supported in eval_libero_single.py. "
            "Use run_libero_manager.py for multi-GPU task parallelism."
        )

    logging.info("Running LIBERO evaluation with env_num=1")
    runtime = load_evaluation_runtime(cfg)
    results = evaluate_loaded_task(cfg, runtime)

    print(
        f"Task {cfg.EVALUATION.task_id} completed: "
        f"{results['successes']}/{cfg.EVALUATION.num_trials} successes"
    )
    print(f"Time taken: {results['duration']:.2f} seconds")
    return results


if __name__ == "__main__":
    eval_single_process()
