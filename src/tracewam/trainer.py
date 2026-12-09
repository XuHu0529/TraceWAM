from __future__ import annotations

import json
import os
import re
import time
from math import ceil
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from omegaconf import DictConfig
from PIL import Image
from torch.optim.lr_scheduler import (
    ConstantLR,
    CosineAnnealingLR,
    LambdaLR,
    LinearLR,
    SequentialLR,
)
from torch.utils.data import DataLoader

from .utils.fs import ensure_dir
from .utils.logging_config import get_logger
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import ResumableEpochSampler
from .utils.video_io import save_mp4
from .utils.video_metrics import pil_frames_to_video_tensor, video_psnr, video_ssim

logger = get_logger(__name__)


class TraceWAMTrainer:
    """Distributed trainer for Trace-WAM (Video+Motion warmup -> Tri-MoT joint)."""

    _TRAIN_MODULE_ATTRS = {
        "video": "video_expert",
        "motion": "motion_expert",
        "action": "action_expert",
        "proprio": "proprio_encoder",
    }

    def __init__(self, model, train_dataset, val_dataset=None, *, cfg: DictConfig):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)
        max_steps = cfg.max_steps
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.num_epochs = int(cfg.num_epochs) if self.max_steps is None else None
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.eval_every = int(cfg.eval_every)
        self.eval_num_inference_steps = int(cfg.eval_num_inference_steps)
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)
        self.resume = cfg.resume
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed_precision: {cfg.mixed_precision}. "
                "Expected one of: ['no', 'fp16', 'bf16']."
            )
        self.wandb_enabled = bool(cfg.wandb.enabled)

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
        )

        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        deepspeed_enabled = deepspeed_plugin is not None
        zero_stage = "disabled"
        if deepspeed_enabled:
            zero_stage = deepspeed_plugin.deepspeed_config.get(
                "zero_optimization", {}
            ).get("stage", "unknown")

        logger.info(
            "Accelerate training: distributed_type=%s zero_stage=%s world_size=%d "
            "process_index=%d mixed_precision=%s grad_accum=%d grad_clip=%.4f",
            self.accelerator.distributed_type,
            zero_stage,
            self.accelerator.num_processes,
            self.accelerator.process_index,
            self.mixed_precision,
            self.gradient_accumulation_steps,
            self.max_grad_norm,
        )
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        if bool(cfg.get("check_dataset_length_across_ranks", True)):
            self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")
            if self.val_dataset is not None:
                self._assert_dataset_length_consistent(self.val_dataset, "val_dataset")

        self.train_module_names = self._resolve_train_module_names(
            self.model, cfg.get("train_modules")
        )
        self.module_learning_rates = self._resolve_module_learning_rates(
            cfg.get("module_learning_rates"), self.train_module_names
        )
        self._apply_dit_only_train_mode(self.model, self.train_module_names)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError(
                "No trainable parameters remain after applying `train_modules`."
            )
        trainable_numel = sum(p.numel() for p in trainable_params)
        total_numel = sum(p.numel() for p in self.model.parameters())
        logger.info(
            "Trainable modules: %s; trainable_params=%d (%.3fB) / total_params=%d (%.3fB)",
            "dit+proprio"
            if self.train_module_names is None
            else ",".join(self.train_module_names),
            trainable_numel,
            trainable_numel / 1e9,
            total_numel,
            total_numel / 1e9,
        )
        optimizer_params = self._build_optimizer_param_groups(
            self.model,
            trainable_params,
            self.train_module_names,
            self.module_learning_rates,
            self.learning_rate,
        )
        self.optimizer = torch.optim.AdamW(
            optimizer_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )

        self.train_loader = self._build_loader(
            self.train_dataset, worker_init_fn=worker_init_fn
        )
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        warmup_steps = int(total_train_steps * 0.05)
        self.scheduler = self._build_scheduler(
            scheduler_type=cfg.lr_scheduler_type,
            total_train_steps=total_train_steps,
            warmup_steps=warmup_steps,
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        self.state_dir = os.path.join(self.checkpoint_root, "state")
        self.eval_dir = os.path.join(self.output_dir, "eval")

        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)
        ensure_dir(self.eval_dir)

        self.model, self.optimizer, self.train_loader, self.scheduler = (
            self.accelerator.prepare(
                self.model, self.optimizer, self.train_loader, self.scheduler
            )
        )
        self.optimizer.zero_grad(set_to_none=True)
        self.wandb_run = None
        self._init_wandb()
        self._resume_or_load_checkpoint()
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        self._training_step_hook = getattr(
            unwrapped_model, "set_training_global_step", None
        )
        if self._training_step_hook is not None:
            self._training_step_hook(self.global_step)

        val_size = (
            len(self.val_dataset)
            if self.val_dataset is not None
            else len(self.train_dataset)
        )
        logger.info("Train/val dataset size: %d/%d", len(self.train_dataset), val_size)

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        try:
            import wandb
        except ImportError as e:
            raise ImportError(
                "wandb logging is enabled (`wandb.enabled=true`) but wandb is not installed."
            ) from e
        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.workspace,
            project=self.cfg.wandb.project,
            name=self.cfg.wandb.name,
            group=None
            if self.cfg.wandb.group in (None, "null", "")
            else str(self.cfg.wandb.group),
            mode=self.cfg.wandb.mode,
            dir=self.output_dir,
            id=None
            if self.cfg.wandb.get("id") in (None, "null", "")
            else str(self.cfg.wandb.id),
            resume=None
            if self.cfg.wandb.get("resume") in (None, "null", "")
            else str(self.cfg.wandb.resume),
        )

    def _wandb_log(self, payload: dict):
        if self.wandb_run is not None:
            self.wandb_run.log(payload, step=self.global_step)

    def _finish_wandb(self):
        if self.wandb_run is not None:
            self.wandb_run.finish()
            self.wandb_run = None

    def _build_loader(self, dataset, worker_init_fn=None):
        self.train_sampler = ResumableEpochSampler(
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn,
        )

    def _assert_dataset_length_consistent(self, dataset, dataset_name: str):
        local_length = len(dataset)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            local_tensor = torch.tensor(
                [local_length], device=self.accelerator.device, dtype=torch.int64
            )
            gathered = [
                torch.empty_like(local_tensor)
                for _ in range(torch.distributed.get_world_size())
            ]
            torch.distributed.all_gather(gathered, local_tensor)
            lengths = [int(v.item()) for v in gathered]
        else:
            lengths = [local_length]
        if len(set(lengths)) != 1:
            self.accelerator.wait_for_everyone()
            raise RuntimeError(
                f"{dataset_name} length mismatch across ranks: {lengths}"
            )

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(int(self.max_steps), 1)
        num_processes = max(int(self.accelerator.num_processes), 1)
        global_batch_size = max(self.batch_size * num_processes, 1)
        micro_steps_per_epoch = max(ceil(len(self.train_dataset) / global_batch_size), 1)
        opt_steps_per_epoch = max(
            ceil(micro_steps_per_epoch / self.gradient_accumulation_steps), 1
        )
        return max(opt_steps_per_epoch * self.num_epochs, 1)

    def _build_scheduler(self, scheduler_type, total_train_steps: int, warmup_steps: int = 0):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)
        remaining_steps = max(total_train_steps - warmup_steps, 1)

        if scheduler_type == "cosine":
            if self.module_learning_rates:
                def cosine_multiplier(step):
                    progress = min(max(float(step) / remaining_steps, 0.0), 1.0)
                    return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * progress))

                main_scheduler = LambdaLR(
                    self.optimizer,
                    lr_lambda=[cosine_multiplier] * len(self.optimizer.param_groups),
                )
            else:
                main_scheduler = CosineAnnealingLR(
                    self.optimizer,
                    T_max=remaining_steps,
                    eta_min=self.learning_rate * 0.01,
                )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(
                self.optimizer, factor=1.0, total_iters=remaining_steps
            )
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type: {scheduler_type}. "
                "Expected 'cosine' or 'constant'."
            )

        if warmup_steps <= 0:
            return main_scheduler
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0 / warmup_steps,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )

    def _estimate_eta(self):
        elapsed = max(time.perf_counter() - self.run_start_time, 1e-6)
        done_steps = max(self.global_step - self.run_start_step, 1)
        steps_per_sec = done_steps / elapsed
        remaining_steps = max(self.max_steps - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def _resume_or_load_checkpoint(self):
        if not self.resume:
            return
        resume_path = Path(str(self.resume))
        if resume_path.is_dir():
            logger.info("Resuming full training state from directory: %s", self.resume)
            self.load_training_state(str(resume_path))
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {self.resume}")
        logger.info("Loading weight checkpoint only: %s", self.resume)
        self.accelerator.unwrap_model(self.model).load_checkpoint(
            str(resume_path), optimizer=None
        )

    def _set_dit_only_train_mode(self):
        model = self.accelerator.unwrap_model(self.model)
        self._apply_dit_only_train_mode(model, self.train_module_names)

    @classmethod
    def _resolve_train_module_names(cls, model, train_modules_cfg):
        if train_modules_cfg is None:
            return None
        configured = {str(k): bool(v) for k, v in train_modules_cfg.items()}
        unknown = sorted(set(configured) - set(cls._TRAIN_MODULE_ATTRS))
        if unknown:
            raise ValueError(
                f"Unknown `train_modules` keys: {unknown}. "
                f"Supported: {sorted(cls._TRAIN_MODULE_ATTRS)}."
            )
        selected = []
        for name, enabled in configured.items():
            if not enabled:
                continue
            attr = cls._TRAIN_MODULE_ATTRS[name]
            if getattr(model, attr, None) is None:
                raise ValueError(
                    f"`train_modules.{name}=true`, but model has no `{attr}` module."
                )
            selected.append(name)
        if not selected:
            raise ValueError("`train_modules` must enable at least one module.")
        return tuple(selected)

    @classmethod
    def _resolve_module_learning_rates(cls, module_learning_rates_cfg, train_module_names):
        if module_learning_rates_cfg is None:
            return {}
        configured = {
            str(k): v for k, v in module_learning_rates_cfg.items() if v is not None
        }
        if not configured:
            return {}
        unknown = sorted(set(configured) - set(cls._TRAIN_MODULE_ATTRS))
        if unknown:
            raise ValueError(f"Unknown `module_learning_rates` keys: {unknown}.")
        if train_module_names is None:
            raise ValueError(
                "`module_learning_rates` requires an explicit `train_modules` mapping."
            )
        inactive = sorted(set(configured) - set(train_module_names))
        if inactive:
            raise ValueError(
                f"`module_learning_rates` references disabled modules: {inactive}."
            )
        resolved = {}
        for name, value in configured.items():
            lr = float(value)
            if not np.isfinite(lr) or lr <= 0:
                raise ValueError(
                    f"`module_learning_rates.{name}` must be finite and positive."
                )
            resolved[name] = lr
        return resolved

    @classmethod
    def _build_optimizer_param_groups(
        cls,
        model,
        trainable_params,
        train_module_names,
        module_learning_rates,
        default_learning_rate,
    ):
        if not module_learning_rates:
            return trainable_params
        trainable_by_id = {id(p): p for p in trainable_params}
        assigned = set()
        groups = []
        for name in train_module_names:
            module = getattr(model, cls._TRAIN_MODULE_ATTRS[name])
            params = []
            for param in module.parameters():
                pid = id(param)
                if pid in trainable_by_id and pid not in assigned:
                    params.append(param)
                    assigned.add(pid)
            if params:
                groups.append(
                    {
                        "params": params,
                        "lr": float(module_learning_rates.get(name, default_learning_rate)),
                        "group_name": name,
                    }
                )
        remaining = [p for p in trainable_params if id(p) not in assigned]
        if remaining:
            groups.append(
                {
                    "params": remaining,
                    "lr": float(default_learning_rate),
                    "group_name": "default",
                }
            )
        groups.sort(key=lambda g: (-float(g["lr"]), g["group_name"]))
        return groups

    @classmethod
    def _apply_dit_only_train_mode(cls, model, train_module_names=None):
        model.eval()
        model.requires_grad_(False)
        if train_module_names is None:
            model.dit.train()
            model.dit.requires_grad_(True)
            proprio_encoder = getattr(model, "proprio_encoder", None)
            if proprio_encoder is not None:
                proprio_encoder.train()
                proprio_encoder.requires_grad_(True)
            return
        dit = getattr(model, "dit", None)
        if dit is not None:
            dit.training = True
        for name in train_module_names:
            module = getattr(model, cls._TRAIN_MODULE_ATTRS[name])
            module.train()
            module.requires_grad_(True)

    @staticmethod
    def _to_batched_eval_sample(sample):
        video = sample["video"]
        if video.ndim == 4:
            video = video.unsqueeze(0)
        prompt = sample["prompt"]
        if isinstance(prompt, str):
            prompt = [prompt]
        elif isinstance(prompt, tuple):
            prompt = list(prompt)

        action = sample.get("action")
        action_horizon = None
        if action is not None:
            if action.ndim == 2:
                action = action.unsqueeze(0)
            action_horizon = int(action.shape[1])

        proprio = sample.get("proprio")
        if proprio is not None and proprio.ndim == 2:
            proprio = proprio.unsqueeze(0)

        context = sample.get("context")
        context_mask = sample.get("context_mask")
        if context is not None and context.ndim == 2:
            context = context.unsqueeze(0)
        if context_mask is not None and context_mask.ndim == 1:
            context_mask = context_mask.unsqueeze(0)

        result = {
            "video": video,
            "prompt": prompt,
            "action": action,
            "proprio": proprio,
            "context": context,
            "context_mask": context_mask,
            "action_horizon": action_horizon,
        }
        expected_ndims = {
            "motion_target": 4,
            "motion_valid": 3,
            "motion_anchor_uvd": 3,
            "motion_entity_type": 2,
            "motion_query_padding_mask": 2,
            "motion_static_mask": 2,
            "action_is_pad": 2,
            "image_is_pad": 2,
        }
        for key, expected_ndim in expected_ndims.items():
            if key not in sample:
                continue
            value = sample[key]
            if not isinstance(value, torch.Tensor):
                value = torch.as_tensor(value)
            if value.ndim == expected_ndim - 1:
                value = value.unsqueeze(0)
            result[key] = value
        return result

    @torch.no_grad()
    def evaluate(self):
        if self.val_dataset is None:
            return None

        model = self.accelerator.unwrap_model(self.model)
        was_dit_training = model.dit.training
        model.eval()

        rng = torch.Generator(device="cpu").manual_seed(
            self.global_step + self.accelerator.process_index
        )
        eval_index = torch.randint(0, len(self.val_dataset), (1,), generator=rng).item()
        sample = self._to_batched_eval_sample(self.val_dataset[eval_index])

        with self.accelerator.autocast():
            val_loss, _ = model.training_loss(sample)
            val_loss = val_loss.float().item()

        video0 = sample["video"][0]
        action = sample["action"][0] if sample.get("action") is not None else None
        proprio = (
            sample["proprio"][0, 0] if sample.get("proprio") is not None else None
        )
        input_image = video0[:, 0].unsqueeze(0)
        _, num_frames, _, _ = video0.shape

        pred = {}
        active_experts = tuple(getattr(model, "active_experts", ()))
        if active_experts == ("video", "motion", "action"):
            infer_kwargs = {
                "input_image": input_image,
                "num_video_frames": num_frames,
                "action_horizon": sample["action_horizon"],
                "proprio": proprio,
                "num_inference_steps": self.eval_num_inference_steps,
                "seed": 42,
                "tiled": False,
                "return_motion": True,
                "motion_query_count": int(sample["motion_anchor_uvd"].shape[1]),
                "motion_anchor_uvd": sample["motion_anchor_uvd"][0],
                "motion_entity_type": sample["motion_entity_type"][0],
                "motion_query_padding_mask": sample["motion_query_padding_mask"][0],
            }
            if sample["context"] is not None:
                infer_kwargs["prompt"] = None
                infer_kwargs["context"] = sample["context"][0]
                infer_kwargs["context_mask"] = sample["context_mask"][0]
            else:
                infer_kwargs["prompt"] = sample["prompt"][0]
            pred = model.infer_action(**infer_kwargs)

        pred_action = pred.get("action")
        pred_motion = pred.get("motion")

        motion_l1 = None
        motion_l2 = None
        if pred_motion is not None:
            motion_target = sample["motion_target"][0].detach().cpu().float()
            motion_valid = sample["motion_valid"][0].detach().cpu().bool()
            motion_padding = sample["motion_query_padding_mask"][0].detach().cpu().bool()
            pred_motion = pred_motion.detach().cpu().float()
            valid = (
                motion_valid
                & (~motion_padding).unsqueeze(-1)
                & torch.isfinite(motion_target).all(dim=-1)
                & torch.isfinite(pred_motion).all(dim=-1)
            )
            if valid.any():
                diff = (pred_motion - torch.nan_to_num(motion_target))[valid]
                motion_l1 = diff.abs().mean().item()
                motion_l2 = diff.pow(2).mean().item()

        action_l1 = None
        action_l2 = None
        if action is not None and pred_action is not None:
            processor = getattr(self.val_dataset, "processor", None)
            if processor is None:
                lerobot_dataset = getattr(self.val_dataset, "lerobot_dataset", None)
                processor = getattr(lerobot_dataset, "processor", None)
            if processor is not None and sample.get("proprio") is not None:
                denorm = {}
                proprio_cpu = sample["proprio"].detach().cpu().float()
                action_meta = processor.shape_meta["action"]
                state_meta = processor.shape_meta["state"]
                for name, raw in (("pred", pred_action), ("gt", action)):
                    btd = raw.unsqueeze(0) if raw.ndim == 2 else raw
                    batch = {"action": btd.detach().cpu().float(), "state": proprio_cpu}
                    batch = processor.action_state_merger.backward(batch)
                    batch = processor.normalizer.backward(batch)
                    merged = processor.action_state_merger.forward(
                        {
                            "action": {
                                m["key"]: batch["action"][m["key"]].squeeze(0)
                                for m in action_meta
                            },
                            "state": {
                                m["key"]: batch["state"][m["key"]].squeeze(0)
                                for m in state_meta
                            },
                        }
                    )
                    denorm[name] = merged["action"].unsqueeze(0)
                diff = denorm["pred"] - denorm["gt"]
                action_l1 = diff.abs().mean().item()
                action_l2 = diff.pow(2).mean().item()

        gt_video_tensor = (
            (video0.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5
        ).contiguous()
        gt_video_batch = video0.unsqueeze(0).to(
            device=model.device, dtype=model.torch_dtype
        )
        vae_latents = model._encode_video_latents(gt_video_batch, tiled=False)
        vae_recon_video = model._decode_latents(vae_latents, tiled=False)
        vae_video_tensor = pil_frames_to_video_tensor(vae_recon_video)
        psnr_decode_vs_gt = video_psnr(pred=vae_video_tensor, target=gt_video_tensor)
        ssim_decode_vs_gt = video_ssim(pred=vae_video_tensor, target=gt_video_tensor)

        stitched_video = torch.cat([vae_video_tensor, gt_video_tensor], dim=2).contiguous()
        stitched_frames = [
            Image.fromarray(
                (stitched_video[:, t].permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).astype(
                    np.uint8
                )
            )
            for t in range(stitched_video.shape[1])
        ]
        video_path = os.path.join(
            self.eval_dir,
            f"step_{self.global_step:06d}_rank_{self.accelerator.process_index:03d}.mp4",
        )
        save_mp4(stitched_frames, video_path, fps=8)

        local_metrics = torch.tensor(
            [
                float(val_loss),
                float(psnr_decode_vs_gt),
                float(ssim_decode_vs_gt),
                float(action_l2) if action_l2 is not None else -1.0,
                float(action_l1) if action_l1 is not None else -1.0,
                float(motion_l2) if motion_l2 is not None else -1.0,
                float(motion_l1) if motion_l1 is not None else -1.0,
            ],
            device=self.accelerator.device,
            dtype=torch.float32,
        ).unsqueeze(0)
        gathered = self.accelerator.gather_for_metrics(local_metrics)

        if was_dit_training:
            self._set_dit_only_train_mode()

        result = {
            "val_loss": float(gathered[:, 0].mean().item()),
            "psnr_dg": float(gathered[:, 1].mean().item()),
            "ssim_dg": float(gathered[:, 2].mean().item()),
            "video_path": video_path,
        }
        if (gathered[:, 3] >= 0).any():
            result["action_l2"] = float(gathered[gathered[:, 3] >= 0, 3].mean().item())
        if (gathered[:, 4] >= 0).any():
            result["action_l1"] = float(gathered[gathered[:, 4] >= 0, 4].mean().item())
        if (gathered[:, 5] >= 0).any():
            result["motion_l2"] = float(gathered[gathered[:, 5] >= 0, 5].mean().item())
        if (gathered[:, 6] >= 0).any():
            result["motion_l1"] = float(gathered[gathered[:, 6] >= 0, 6].mean().item())
        return result

    def _save_weights_checkpoint(self, step_tag: str):
        model = self.accelerator.unwrap_model(self.model)
        ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        model.save_checkpoint(ckpt_path, optimizer=None, step=self.global_step)
        return ckpt_path

    def _save_trainer_state(self, state_path: str):
        state_file = os.path.join(state_path, "trainer_state.json")
        payload = {
            "global_step": int(self.global_step),
            "epoch": int(self.epoch),
            "batch_in_epoch": int(self.batch_in_epoch),
        }
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)

    def save_checkpoint(self):
        step_tag = f"step_{self.global_step:06d}"
        self.accelerator.wait_for_everyone()
        ckpt_path = None
        if self.accelerator.is_main_process:
            ckpt_path = self._save_weights_checkpoint(step_tag=step_tag)
        self.accelerator.wait_for_everyone()

        state_path = os.path.join(self.state_dir, step_tag)
        ensure_dir(state_path)
        self.accelerator.save_state(output_dir=state_path)
        if self.accelerator.is_main_process:
            self._save_trainer_state(state_path)
        self.accelerator.wait_for_everyone()
        return {"weights_path": ckpt_path, "state_path": state_path}

    def load_training_state(self, state_dir: str):
        self.accelerator.load_state(input_dir=state_dir)
        state_file = Path(state_dir) / "trainer_state.json"
        if state_file.exists():
            payload = json.loads(state_file.read_text(encoding="utf-8"))
            self.global_step = int(payload["global_step"])
            if "epoch" in payload and "batch_in_epoch" in payload:
                self.epoch = int(payload["epoch"])
                self.batch_in_epoch = int(payload["batch_in_epoch"])
                self.train_sampler.set_epoch_offset(self.epoch)
                self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
            else:
                self.epoch = 0
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
            self.accelerator.wait_for_everyone()
            return

        match = re.search(r"step[_-](\d+)$", str(state_dir).rstrip("/"))
        self.global_step = int(match.group(1)) if match else 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.train_sampler.clear_resume_batch_offset()
        self.accelerator.wait_for_everyone()

    def train(self):
        self._set_dit_only_train_mode()
        logger.info("Starting Trace-WAM training with max_steps=%d.", self.max_steps)
        data_iter = iter(self.train_loader)
        self.run_start_step = self.global_step
        self.run_start_time = time.perf_counter()

        while self.global_step < self.max_steps:
            try:
                sample = next(data_iter)
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_loader)
                continue

            with self.accelerator.accumulate(self.model):
                with self.accelerator.autocast():
                    loss, loss_dict = self.model(sample)
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    grad_norm = self.accelerator.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                    self.optimizer.step()
                    if not self.accelerator.optimizer_step_was_skipped:
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    if self._training_step_hook is not None:
                        self._training_step_hook(self.global_step)

                    global_loss = float(
                        self.accelerator.gather(loss.detach().float().reshape(1))
                        .mean()
                        .item()
                    )
                    global_loss_metrics = {}
                    for key, value in loss_dict.items():
                        t = torch.tensor(
                            float(value), device=loss.device, dtype=torch.float32
                        ).reshape(1)
                        global_loss_metrics[key] = float(
                            self.accelerator.gather(t).mean().item()
                        )
                    grad_norm_t = (
                        grad_norm.detach().to(device=loss.device, dtype=torch.float32)
                        if torch.is_tensor(grad_norm)
                        else torch.tensor(
                            float(grad_norm), device=loss.device, dtype=torch.float32
                        )
                    )
                    global_grad_norm = float(
                        self.accelerator.gather(grad_norm_t).mean().item()
                    )
                    current_lr = float(self.optimizer.param_groups[0]["lr"])

                    if (
                        self.log_every > 0
                        and self.global_step % self.log_every == 0
                        and self.accelerator.is_main_process
                    ):
                        eta_str, steps_per_sec = self._estimate_eta()
                        details = " ".join(
                            f"{k}={v:.4f}"
                            for k, v in sorted(global_loss_metrics.items())
                        )
                        logger.info(
                            "[train] epoch=%d step=%d/%d loss=%.4f %s lr=%.2e "
                            "speed=%.2f step/s eta=%s",
                            self.epoch,
                            self.global_step,
                            self.max_steps,
                            global_loss,
                            details,
                            current_lr,
                            steps_per_sec,
                            eta_str,
                        )
                        wandb_payload = {
                            "train/loss": global_loss,
                            "train/grad_norm": global_grad_norm,
                            "train/lr": current_lr,
                            "performance/steps_per_sec": steps_per_sec,
                            **{f"train/{k}": v for k, v in global_loss_metrics.items()},
                        }
                        self._wandb_log(wandb_payload)

                    if (
                        self.eval_every > 0
                        and self.val_dataset is not None
                        and self.global_step % self.eval_every == 0
                    ):
                        metrics = self.evaluate()
                        self.accelerator.wait_for_everyone()
                        if metrics is not None and self.accelerator.is_main_process:
                            logger.info(
                                "[eval] step=%d val_loss=%.4f vae_psnr=%.4f vae_ssim=%.4f%s%s",
                                self.global_step,
                                metrics["val_loss"],
                                metrics["psnr_dg"],
                                metrics["ssim_dg"],
                                f" action_l1={metrics['action_l1']:.4f}"
                                if "action_l1" in metrics
                                else "",
                                f" motion_l1={metrics['motion_l1']:.4f}"
                                if "motion_l1" in metrics
                                else "",
                            )
                            self._wandb_log(
                                {
                                    f"eval/{k}": v
                                    for k, v in metrics.items()
                                    if k != "video_path"
                                }
                            )

                    if self.save_every > 0 and self.global_step % self.save_every == 0:
                        saved = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "Saved checkpoint at step=%d: %s",
                                self.global_step,
                                saved["weights_path"],
                            )

                    if self.global_step >= self.max_steps:
                        break

        if self.save_every <= 0 or self.global_step % self.save_every != 0:
            saved = self.save_checkpoint()
            if self.accelerator.is_main_process:
                logger.info(
                    "Saved final checkpoint at step=%d: %s",
                    self.global_step,
                    saved["weights_path"],
                )
        self._finish_wandb()
