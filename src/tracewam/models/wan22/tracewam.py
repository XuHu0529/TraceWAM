from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from tracewam.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .helpers.loader import load_wan22_ti2v_5b_components
from .mot import MoT
from .motion_dit import GridPatchMotionDiT
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

logger = get_logger(__name__)


class TraceWAM(nn.Module):
    """Trace-WAM: Tri-MoT World Action Model with Auxiliary 3D Motion Prediction.

    Three Transformer experts jointly learn future video prediction, future 3D
    B-spline motion prediction, and action generation:
      - Current video tokens attend only to current video tokens.
      - Future video tokens attend to current and future video tokens.
      - Motion tokens attend to current video and motion tokens.
      - Action tokens attend to current video and action tokens.

    During training, future 3D motion supervision shapes the shared current-frame
    visual representation via backpropagation through the Video Expert. At
    inference, future video and motion prediction are skipped by default: a
    single current-frame visual pass caches per-layer K/V, followed by iterative
    action denoising. Passing ``return_motion=True`` additionally denoises and
    decodes future 3D motion trajectories for evaluation or visualization.
    """

    action_inference_skips_future_video = True
    checkpoint_variant = "tracewam_v1"
    COMPATIBLE_CHECKPOINT_VARIANTS = frozenset(
        {"tracewam_v1", "current_only_motion_auxiliary_joint_v1"}
    )

    def __init__(
        self,
        video_expert,
        motion_expert: GridPatchMotionDiT,
        action_expert: ActionDiT,
        mot: MoT,
        vae,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        motion_train_shift: float = 5.0,
        motion_infer_shift: float = 5.0,
        motion_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_motion: float = 1.0,
        loss_lambda_motion_static: float = 1.0,
        motion_moving_loss_weight: float = 0.65,
        loss_lambda_action: float = 1.0,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.motion_expert = motion_expert
        self.action_expert = action_expert
        self.mot = mot
        # Trainer compatibility alias for the trainable Transformer container.
        self.dit = self.mot
        self.active_experts: tuple[str, ...] = tuple(self.mot.expert_order)

        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError(
                    "`text_dim` is required when `text_encoder` is not loaded."
                )
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(
                torch_dtype
            )
        else:
            self.proprio_encoder = None

        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_train_shift,
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_infer_shift,
        )
        self.train_motion_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=motion_num_train_timesteps,
            shift=motion_train_shift,
        )
        self.infer_motion_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=motion_num_train_timesteps,
            shift=motion_infer_shift,
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )

        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_motion = float(loss_lambda_motion)
        self.loss_lambda_motion_static = float(loss_lambda_motion_static)
        self.motion_moving_loss_weight = float(motion_moving_loss_weight)
        self.loss_lambda_action = float(loss_lambda_action)

        if self.loss_lambda_motion_static < 0:
            raise ValueError("`loss_lambda_motion_static` must be non-negative.")
        if not 0.0 <= self.motion_moving_loss_weight <= 1.0:
            raise ValueError("`motion_moving_loss_weight` must be within [0, 1].")

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self._full_active_experts: tuple[str, ...] = ("video", "motion", "action")
        self.action_warmup_steps: int = 0
        self._training_global_step: int | None = None
        self._loaded_checkpoint_step: int | None = None

        self.to(self.device)

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 128,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        motion_dit_config: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        motion_dit_pretrained_path: str | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = False,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        motion_train_shift: float = 5.0,
        motion_infer_shift: float = 5.0,
        motion_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_motion: float = 1.0,
        loss_lambda_motion_static: float = 1.0,
        motion_moving_loss_weight: float = 0.65,
        loss_lambda_action: float = 1.0,
        action_warmup_steps: int = 2000,
    ) -> "TraceWAM":
        if video_dit_config is None:
            raise ValueError("`video_dit_config` is required.")
        if motion_dit_config is None:
            raise ValueError("`motion_dit_config` is required.")
        if action_dit_config is None:
            raise ValueError("`action_dit_config` is required.")

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )

        video_expert = components.dit
        motion_expert = GridPatchMotionDiT.from_pretrained(
            motion_dit_config=motion_dit_config,
            motion_dit_pretrained_path=motion_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )

        for name, expert in (("motion", motion_expert), ("action", action_expert)):
            if int(expert.num_heads) != int(video_expert.num_heads):
                raise ValueError(f"{name} expert `num_heads` must match video expert.")
            if int(expert.attn_head_dim) != int(video_expert.attn_head_dim):
                raise ValueError(
                    f"{name} expert `attn_head_dim` must match video expert."
                )
            if int(len(expert.blocks)) != int(len(video_expert.blocks)):
                raise ValueError(f"{name} expert `num_layers` must match video expert.")

        mot = MoT(
            mixtures={
                "video": video_expert,
                "motion": motion_expert,
                "action": action_expert,
            },
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )

        model = cls(
            video_expert=video_expert,
            motion_expert=motion_expert,
            action_expert=action_expert,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            motion_train_shift=motion_train_shift,
            motion_infer_shift=motion_infer_shift,
            motion_num_train_timesteps=motion_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_motion=loss_lambda_motion,
            loss_lambda_motion_static=loss_lambda_motion_static,
            motion_moving_loss_weight=motion_moving_loss_weight,
            loss_lambda_action=loss_lambda_action,
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "motion_dit": motion_dit_pretrained_path,
            "action_dit": action_dit_pretrained_path,
        }
        model.configure_action_warmup(action_warmup_steps)
        return model

    def configure_action_warmup(self, action_warmup_steps: int) -> None:
        steps = int(action_warmup_steps)
        if steps < 0:
            raise ValueError("`action_warmup_steps` must be non-negative.")
        self.action_warmup_steps = steps
        self._full_active_experts = tuple(self.mot.expert_order)
        self._training_global_step = None
        self.set_training_global_step(0)

    def set_training_global_step(self, global_step: int) -> bool:
        step = int(global_step)
        if step < 0:
            raise ValueError("`global_step` must be non-negative.")
        target = (
            ("video", "motion")
            if step < self.action_warmup_steps
            else self._full_active_experts
        )
        changed = target != self.active_experts
        self.active_experts = target
        self._training_global_step = step
        if changed:
            stage = "video_motion_warmup" if len(target) == 2 else "full_joint"
            logger.info(
                "Training stage switched at global_step=%d: stage=%s active_experts=%s",
                step,
                stage,
                list(target),
            )
        return changed

    def checkpoint_variant_metadata(self) -> dict[str, Any]:
        return {
            "variant": self.checkpoint_variant,
            "motion_video_context": "current_frame_only",
            "action_context": "current_video_only",
            "inference_video": "current_frame_prefill_only",
        }

    def validate_checkpoint_variant_metadata(
        self, metadata: dict[str, Any] | None
    ) -> None:
        if not isinstance(metadata, dict):
            raise ValueError(
                "Trace-WAM checkpoints require `model_variant_meta`; "
                "refusing to load an incompatible checkpoint."
            )
        actual = str(metadata.get("variant", ""))
        if actual not in self.COMPATIBLE_CHECKPOINT_VARIANTS:
            raise ValueError(
                "Trace-WAM checkpoint variant mismatch: "
                f"expected one of {sorted(self.COMPATIBLE_CHECKPOINT_VARIANTS)}, "
                f"got {actual!r}."
            )

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        return self

    @staticmethod
    def _check_resize_height_width(height: int, width: int, num_frames: int):
        if height % 16 != 0:
            height = (height + 15) // 16 * 16
        if width % 16 != 0:
            width = (width + 15) // 16 * 16
        if num_frames % 4 != 1:
            num_frames = (num_frames + 3) // 4 * 4 + 1
        return height, width, num_frames

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. "
                "Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        return prompt_emb.to(device=self.device), mask

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(
                f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}"
            )
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype)
        proprio_mask = torch.ones(
            (context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device
        )
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )

    @torch.no_grad()
    def _encode_video_latents(
        self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)
    ):
        return self.vae.encode(
            video_tensor,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )

    @torch.no_grad()
    def _encode_input_image_latents_tensor(
        self,
        input_image: torch.Tensor,
        tiled=False,
        tile_size=(30, 52),
        tile_stride=(15, 26),
    ):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[1] != 3:
            raise ValueError(
                "`input_image` must have shape [B,3,H,W] or [3,H,W], "
                f"got {tuple(input_image.shape)}"
            )
        images = [
            input_image.to(device=self.device)[i].unsqueeze(1)
            for i in range(input_image.shape[0])
        ]
        z = self.vae.encode(
            images,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        if isinstance(z, list):
            z = torch.stack(z, dim=0)
        return z

    def _decode_latents(
        self, latents, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)
    ):
        video_tensor = self.vae.decode(
            latents,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames

    def _build_attention_mask(
        self,
        *,
        video_seq_len: int,
        motion_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
        motion_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build the Trace-WAM Tri-MoT structured attention mask (Figure 3).

        Visibility matrix (rows: query, columns: key/value):
          - Current Video V_0 : [V_0]
          - Future Video V_f  : [V_0, V_f]
          - Motion M          : [V_0, M]
          - Action A          : [V_0, A]
        """
        video_end = video_seq_len
        motion_end = video_end + motion_seq_len
        total_seq_len = motion_end + action_seq_len
        mask = torch.zeros(
            (total_seq_len, total_seq_len), dtype=torch.bool, device=device
        )

        # Video -> Video (V_0 -> V_0; V_f -> V_0, V_f)
        mask[:video_end, :video_end] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )

        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)

        # Motion -> Current Video + Motion
        if motion_seq_len > 0:
            mask[video_end:motion_end, :first_frame_tokens] = True
            mask[video_end:motion_end, video_end:motion_end] = True

        # Action -> Current Video + Action (no Future Video, no Motion)
        if action_seq_len > 0:
            mask[motion_end:, :first_frame_tokens] = True
            mask[motion_end:, motion_end:] = True

        if motion_padding_mask is None or motion_seq_len <= 0:
            return mask

        if motion_padding_mask.ndim == 1:
            motion_padding_mask = motion_padding_mask.unsqueeze(0)
        if motion_padding_mask.ndim != 2 or motion_padding_mask.shape[1] != motion_seq_len:
            raise ValueError(
                f"`motion_padding_mask` must be [B,{motion_seq_len}], "
                f"got {tuple(motion_padding_mask.shape)}."
            )
        batch_size = int(motion_padding_mask.shape[0])
        batch_mask = (
            mask.unsqueeze(0)
            .unsqueeze(1)
            .expand(batch_size, 1, total_seq_len, total_seq_len)
            .clone()
        )
        motion_key_allowed = (
            ~motion_padding_mask.to(device=device, dtype=torch.bool)
        ).view(batch_size, 1, 1, motion_seq_len)
        batch_mask[:, :, :, video_end:motion_end] &= motion_key_allowed
        return batch_mask

    def build_inputs(
        self,
        sample,
        tiled: bool = False,
        require_action: bool = True,
    ) -> dict[str, Any]:
        video = sample["video"]
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError(
                "Trace-WAM training requires `sample['context']` and `sample['context_mask']`."
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio", None)
        if video.ndim != 5 or video.shape[1] != 3:
            raise ValueError(
                f"`sample['video']` must be 5D [B,3,T,H,W], got {tuple(video.shape)}"
            )

        batch_size, _, num_frames, height, width = video.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"Video spatial dims must be multiples of 16, got H={height}, W={width}"
            )
        if num_frames % 4 != 1 or num_frames <= 1:
            raise ValueError(
                f"Video T must satisfy T > 1 and T % 4 == 1, got T={num_frames}"
            )

        if require_action and "action" not in sample:
            raise ValueError("`sample['action']` is required for Trace-WAM training.")

        action = sample.get("action")
        action_horizon = None
        if action is not None:
            if action.ndim != 3:
                raise ValueError(
                    f"`sample['action']` must be 3D [B,T,D], got {tuple(action.shape)}"
                )
            action_horizon = int(action.shape[1])
            if action_horizon % (num_frames - 1) != 0:
                raise ValueError(
                    "`sample['action']` temporal dim must be divisible by "
                    f"video transitions ({num_frames - 1}), got {action_horizon}"
                )

        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_horizon is None:
                raise ValueError("`sample['action_is_pad']` requires `sample['action']`.")
            if action_is_pad.shape != (batch_size, action_horizon):
                raise ValueError(
                    f"`sample['action_is_pad']` shape mismatch: {tuple(action_is_pad.shape)}"
                )

        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None and image_is_pad.shape != (batch_size, num_frames):
            raise ValueError(
                f"`sample['image_is_pad']` shape mismatch: {tuple(image_is_pad.shape)}"
            )

        input_video = video.to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        input_latents = self._encode_video_latents(input_video, tiled=tiled)

        first_frame_latents = None
        fuse_flag = False
        if getattr(self.video_expert, "fuse_vae_embedding_in_latents", False):
            first_frame_latents = input_latents[:, :, 0:1]
            fuse_flag = True

        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                "`context/context_mask` must be [B,L,D]/[B,L], "
                f"got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        context = context.to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        context_mask = context_mask.to(
            device=self.device, dtype=torch.bool, non_blocking=True
        )
        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError(
                    "`sample['proprio']` is required when `proprio_dim` is enabled."
                )
            if proprio.ndim != 3 or proprio.shape[2] != self.proprio_dim:
                raise ValueError(
                    f"`sample['proprio']` must be [B,T,{self.proprio_dim}], "
                    f"got {tuple(proprio.shape)}"
                )
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio[:, 0, :].to(
                    device=self.device, dtype=self.torch_dtype
                ),
            )
        if action is not None:
            action = action.to(
                device=self.device, dtype=self.torch_dtype, non_blocking=True
            )
        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(
                device=self.device, dtype=torch.bool, non_blocking=True
            )
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(
                device=self.device, dtype=torch.bool, non_blocking=True
            )

        return {
            "context": context,
            "context_mask": context_mask,
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "fuse_vae_embedding_in_latents": fuse_flag,
            "action": action,
            "action_is_pad": action_is_pad,
            "image_is_pad": image_is_pad,
        }

    def _compute_video_loss_per_sample(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        video_loss_token = F.mse_loss(
            pred_video.float(), target_video.float(), reduction="none"
        ).mean(dim=(1, 3, 4))
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)

        temporal_factor = int(self.vae.temporal_downsample_factor)
        if image_is_pad.shape[1] < 1 or (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, factor={temporal_factor}."
            )
        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(
            image_is_pad.shape[0], -1, temporal_factor
        ).all(dim=2)
        video_is_pad = (
            torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
            if include_initial_video_step
            else latent_tail_is_pad
        )
        valid = (~video_is_pad).to(
            device=video_loss_token.device, dtype=video_loss_token.dtype
        )
        return (video_loss_token * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

    def _compute_motion_flow_losses(
        self,
        *,
        pred_motion: torch.Tensor,
        target_motion: torch.Tensor,
        motion_valid: torch.Tensor,
        timestep_motion: torch.Tensor,
        noisy_motion: torch.Tensor,
        motion_static_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute balanced moving/static FM loss L_M and static penalty L_zero."""
        motion_loss_token = F.mse_loss(
            pred_motion.float(), target_motion.float(), reduction="none"
        ).mean(dim=-1)
        motion_valid_f = motion_valid.to(
            device=motion_loss_token.device, dtype=motion_loss_token.dtype
        )
        static_mask = motion_static_mask.to(
            device=motion_loss_token.device, dtype=torch.bool
        )
        if static_mask.shape != motion_valid.shape[:2]:
            raise ValueError(
                f"`motion_static_mask` must be [B,Q], got {tuple(static_mask.shape)} "
                f"for valid {tuple(motion_valid.shape)}."
            )

        query_valid = motion_valid.any(dim=-1)
        static_query = query_valid & static_mask
        moving_query = query_valid & (~static_mask)
        per_query_loss = (motion_loss_token * motion_valid_f).sum(
            dim=-1
        ) / motion_valid_f.sum(dim=-1).clamp(min=1.0)

        def group_mean(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            mask_f = mask.to(dtype=per_query_loss.dtype)
            count = mask_f.sum(dim=1)
            value = (per_query_loss * mask_f).sum(dim=1) / count.clamp(min=1.0)
            return value, count > 0

        moving_loss, has_moving = group_mean(moving_query)
        static_loss, has_static = group_mean(static_query)
        alpha = self.motion_moving_loss_weight
        both = has_moving & has_static
        loss_per_sample = torch.where(
            both,
            alpha * moving_loss + (1.0 - alpha) * static_loss,
            torch.where(has_moving, moving_loss, static_loss),
        )
        weight = self.train_motion_scheduler.training_weight(timestep_motion).to(
            loss_per_sample.device, dtype=loss_per_sample.dtype
        )
        loss_motion = (loss_per_sample * weight).mean()

        # Static-motion zero-drift penalty in decoded trajectory space (Eq. 7)
        sigma = timestep_motion.float() / float(
            self.train_motion_scheduler.num_train_timesteps
        )
        sigma = sigma.view(-1, *([1] * (noisy_motion.ndim - 1)))
        pred_clean = noisy_motion.float() - sigma * pred_motion.float()
        decoded_clean = self.motion_expert.decode_flow_state(pred_clean)[:, :, 1:]
        static_error = F.smooth_l1_loss(
            decoded_clean.float(),
            torch.zeros_like(decoded_clean, dtype=torch.float32),
            reduction="none",
        ).mean(dim=(-1, -2))
        static_f = static_query.to(dtype=static_error.dtype)
        static_per_sample = (static_error * static_f).sum(dim=1) / static_f.sum(
            dim=1
        ).clamp(min=1.0)
        has_static_f = has_static.to(dtype=static_per_sample.dtype)
        loss_static = (static_per_sample * has_static_f).sum() / has_static_f.sum().clamp(
            min=1.0
        )
        return loss_motion, loss_static

    def training_loss(self, sample, tiled: bool = False):
        use_action = "action" in self.active_experts
        required = {
            "motion_target",
            "motion_valid",
            "motion_anchor_uvd",
            "motion_entity_type",
            "motion_query_padding_mask",
            "motion_static_mask",
        }
        missing = sorted(required - set(sample.keys()))
        if missing:
            raise ValueError(f"TraceWAM sample missing required keys: {missing}")

        inputs = self.build_inputs(sample, tiled=tiled, require_action=use_action)
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]

        # 1. Prepare Video branch
        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size, device=self.device, dtype=input_latents.dtype
        )
        latents = self.train_video_scheduler.add_noise(
            input_latents, noise_video, timestep_video
        )
        target_video = self.train_video_scheduler.training_target(
            input_latents, noise_video, timestep_video
        )
        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=action if use_action else None,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )

        # 2. Prepare Motion branch (cubic B-spline control points)
        motion_target = sample["motion_target"].to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        motion_valid = sample["motion_valid"].to(
            device=self.device, dtype=torch.bool, non_blocking=True
        )
        motion_anchor_uvd = sample["motion_anchor_uvd"].to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        motion_entity_type = sample["motion_entity_type"].to(
            device=self.device, dtype=torch.long, non_blocking=True
        )
        motion_static_mask = sample["motion_static_mask"].to(
            device=self.device, dtype=torch.bool, non_blocking=True
        )
        motion_padding = sample["motion_query_padding_mask"].to(
            device=self.device, dtype=torch.bool, non_blocking=True
        )
        motion_valid = (
            motion_valid
            & (~motion_padding).unsqueeze(-1)
            & torch.isfinite(motion_target).all(dim=-1)
        )
        motion_target = torch.where(
            motion_valid.unsqueeze(-1),
            motion_target,
            torch.zeros_like(motion_target),
        )
        motion_target, motion_valid = self.motion_expert.prepare_flow_target(
            motion_target, motion_valid
        )
        motion_anchor_uvd = torch.nan_to_num(motion_anchor_uvd)

        noise_motion = torch.randn_like(motion_target)
        timestep_motion = self.train_motion_scheduler.sample_training_t(
            batch_size=batch_size, device=self.device, dtype=motion_target.dtype
        )
        noisy_motion = self.train_motion_scheduler.add_noise(
            motion_target, noise_motion, timestep_motion
        ).masked_fill(~motion_valid.unsqueeze(-1), 0.0)
        target_motion = self.train_motion_scheduler.training_target(
            motion_target, noise_motion, timestep_motion
        )
        motion_pre = self.motion_expert.pre_dit(
            motion_tokens=noisy_motion,
            timestep=timestep_motion,
            context=context,
            context_mask=context_mask,
            anchor_uvd=motion_anchor_uvd,
            entity_type=motion_entity_type,
        )

        # 3. Prepare Action branch (skipped during Video+Motion warmup)
        action_pre = None
        if use_action:
            noise_action = torch.randn_like(action)
            timestep_action = self.train_action_scheduler.sample_training_t(
                batch_size=batch_size, device=self.device, dtype=action.dtype
            )
            noisy_action = self.train_action_scheduler.add_noise(
                action, noise_action, timestep_action
            )
            target_action = self.train_action_scheduler.training_target(
                action, noise_action, timestep_action
            )
            action_pre = self.action_expert.pre_dit(
                action_tokens=noisy_action,
                timestep=timestep_action,
                context=context,
                context_mask=context_mask,
            )

        # 4. Tri-MoT forward with structured attention mask
        expanded_motion_padding = self.motion_expert.expand_query_padding_mask(
            motion_padding
        )
        attention_mask = self._build_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            motion_seq_len=motion_pre["tokens"].shape[1],
            action_seq_len=(0 if action_pre is None else action_pre["tokens"].shape[1]),
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
            motion_padding_mask=expanded_motion_padding,
        )
        pre_all = {"video": video_pre, "motion": motion_pre}
        if action_pre is not None:
            pre_all["action"] = action_pre
        mot_kwargs = {
            "embeds_all": {name: pre["tokens"] for name, pre in pre_all.items()},
            "attention_mask": attention_mask,
            "freqs_all": {name: pre["freqs"] for name, pre in pre_all.items()},
            "context_all": {
                name: {"context": pre["context"], "mask": pre["context_mask"]}
                for name, pre in pre_all.items()
            },
            "t_mod_all": {name: pre["t_mod"] for name, pre in pre_all.items()},
        }
        if tuple(self.mot.expert_order) == self.active_experts:
            tokens_out = self.mot(**mot_kwargs)
        else:
            tokens_out = self.mot.forward_subset(self.active_experts, **mot_kwargs)

        # 5. Compute losses (Eq. 5-8)
        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]
        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial_video_step,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        pred_motion = self.motion_expert.post_dit(tokens_out["motion"], motion_pre)
        loss_motion, loss_motion_static = self._compute_motion_flow_losses(
            pred_motion=pred_motion,
            target_motion=target_motion,
            motion_valid=motion_valid,
            timestep_motion=timestep_motion,
            noisy_motion=noisy_motion,
            motion_static_mask=motion_static_mask,
        )

        loss_action = loss_video.new_zeros(())
        if use_action:
            pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
            action_loss_token = F.mse_loss(
                pred_action.float(), target_action.float(), reduction="none"
            ).mean(dim=2)
            if action_is_pad is not None:
                valid = (~action_is_pad).to(
                    device=action_loss_token.device, dtype=action_loss_token.dtype
                )
                action_loss_per_sample = (action_loss_token * valid).sum(
                    dim=1
                ) / valid.sum(dim=1).clamp(min=1.0)
            else:
                action_loss_per_sample = action_loss_token.mean(dim=1)
            action_weight = self.train_action_scheduler.training_weight(
                timestep_action
            ).to(action_loss_per_sample.device, dtype=action_loss_per_sample.dtype)
            loss_action = (action_loss_per_sample * action_weight).mean()

        loss_total = (
            self.loss_lambda_video * loss_video
            + self.loss_lambda_motion * loss_motion
            + self.loss_lambda_motion_static * loss_motion_static
            + (self.loss_lambda_action * loss_action if use_action else 0.0)
        )
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_motion": self.loss_lambda_motion * float(loss_motion.detach().item()),
            "loss_motion_static": self.loss_lambda_motion_static
            * float(loss_motion_static.detach().item()),
            "loss_action": (
                self.loss_lambda_action * float(loss_action.detach().item())
                if use_action
                else 0.0
            ),
        }
        return loss_total, loss_dict

    @torch.no_grad()
    def infer_joint(self, *args, **kwargs):
        del args, kwargs
        raise RuntimeError(
            "Trace-WAM does not generate future video at inference. "
            "Use `infer_action` (with `return_motion=True` if predicted 3D motion is needed)."
        )

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[Union[str, Sequence[str]]],
        input_image: torch.Tensor,
        action_horizon: int,
        num_video_frames: Optional[int] = None,
        action: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 10,
        motion_num_inference_steps: Optional[int] = None,
        motion_query_count: Optional[int] = None,
        motion_anchor_uvd: Optional[torch.Tensor] = None,
        motion_entity_type: Optional[torch.Tensor] = None,
        motion_query_padding_mask: Optional[torch.Tensor] = None,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        return_aux: bool = False,
        return_motion: bool = False,
    ) -> dict[str, Any]:
        """Current-observation policy inference with cached Video K/V.

        By default (``return_motion=False``), only the current-frame Video Expert
        prefill and Action Expert denoising run — no future-video or motion
        prediction is executed. Set ``return_motion=True`` to additionally
        denoise and return predicted 3D B-spline motion trajectories.
        """
        del action, negative_prompt, text_cfg_scale
        if self.active_experts != ("video", "motion", "action"):
            raise RuntimeError(
                "`TraceWAM.infer_action` requires active_experts=[video,motion,action]."
            )
        self.eval()
        if (
            str(getattr(self.video_expert, "video_attention_mask_mode", ""))
            != "first_frame_causal"
        ):
            raise ValueError(
                "Trace-WAM inference requires `video_attention_mask_mode='first_frame_causal'`."
            )
        if num_video_frames is None:
            num_video_frames = 9
        num_video_frames = int(num_video_frames)
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[1] != 3:
            raise ValueError(
                "`input_image` must have shape [B,3,H,W] or [3,H,W], "
                f"got {tuple(input_image.shape)}."
            )
        batch_size = int(input_image.shape[0])
        if int(num_inference_steps) <= 0:
            raise ValueError("`num_inference_steps` must be positive.")

        want_motion = bool(return_aux or return_motion)
        if motion_num_inference_steps is not None and int(
            motion_num_inference_steps
        ) != int(num_inference_steps):
            raise ValueError(
                "`motion_num_inference_steps` must match `num_inference_steps` when set."
            )

        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(
            height, width, num_video_frames
        )
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                "`input_image` dimensions must be multiples of 16, "
                f"got HxW=({height},{width})."
            )
        if checked_t != num_video_frames:
            raise ValueError(
                f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}."
            )

        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None`.")
            if proprio.ndim == 1 and batch_size == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim != 2 or proprio.shape[0] != batch_size:
                raise ValueError(
                    "`proprio` must be [D] for B=1 or [B,D], "
                    f"got {tuple(proprio.shape)}."
                )
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(
                    f"`proprio` last dim must be {self.proprio_dim}, "
                    f"got {proprio.shape[1]}."
                )
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError(
                "Either `prompt` or both `context/context_mask` are required."
            )
        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError(
                    "`context` and `context_mask` must be provided together."
                )
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    "`context/context_mask` must be [B,L,D]/[B,L], "
                    f"got {tuple(context.shape)} and {tuple(context_mask.shape)}."
                )
            context = context.to(
                device=self.device, dtype=self.torch_dtype, non_blocking=True
            )
            context_mask = context_mask.to(
                device=self.device, dtype=torch.bool, non_blocking=True
            )
        if context.shape[0] != batch_size or context_mask.shape[0] != batch_size:
            raise ValueError("Text-context batch size must match `input_image`.")
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        # Sample action noise first so action predictions are bit-identical
        # regardless of whether optional motion decoding is enabled.
        action_shape = (
            batch_size,
            int(action_horizon),
            self.action_expert.action_dim,
        )
        motion_query_count = (
            int(self.motion_expert.query_count)
            if motion_query_count is None
            else int(motion_query_count)
        )
        motion_shape = (
            batch_size,
            motion_query_count,
            self.motion_expert.flow_horizon,
            self.motion_expert.motion_dim,
        )

        latents_motion = None
        if seed is None:
            latents_action = torch.randn(
                action_shape, device=rand_device, dtype=torch.float32
            )
            if want_motion:
                latents_motion = torch.randn(
                    motion_shape, device=rand_device, dtype=torch.float32
                )
        else:
            action_samples = []
            motion_samples = []
            for _ in range(batch_size):
                generator = torch.Generator(device=rand_device).manual_seed(seed)
                action_samples.append(
                    torch.randn(
                        (1, *action_shape[1:]),
                        generator=generator,
                        device=rand_device,
                        dtype=torch.float32,
                    )
                )
                if want_motion:
                    motion_samples.append(
                        torch.randn(
                            (1, *motion_shape[1:]),
                            generator=generator,
                            device=rand_device,
                            dtype=torch.float32,
                        )
                    )
            latents_action = torch.cat(action_samples, dim=0)
            if want_motion:
                latents_motion = torch.cat(motion_samples, dim=0)

        latents_action = latents_action.to(
            device=self.device, dtype=self.torch_dtype
        )
        if latents_motion is not None:
            latents_motion = latents_motion.to(
                device=self.device, dtype=self.torch_dtype
            )

        # Single current-frame visual forward pass + per-layer KV cache prefill
        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(
            input_image=input_image, tiled=tiled
        )
        fuse_flag = bool(
            getattr(self.video_expert, "fuse_vae_embedding_in_latents", False)
        )
        timestep_video = torch.zeros(
            (batch_size,), device=self.device, dtype=first_frame_latents.dtype
        )
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])
        video_tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
        if video_seq_len != video_tokens_per_frame:
            raise RuntimeError(
                "Current-observation prefill must contain exactly one Video latent frame."
            )
        video_attention_mask = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=video_pre["tokens"].device,
        )
        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=video_attention_mask,
        )

        action_schedule = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )

        if not want_motion:
            # Fast deployment path: Action-only denoising with cached Video K/V
            action_mask = self._build_attention_mask(
                video_seq_len=video_seq_len,
                motion_seq_len=0,
                action_seq_len=int(action_horizon),
                video_tokens_per_frame=video_tokens_per_frame,
                device=video_pre["tokens"].device,
            )
            for step_t_action, step_delta_action in zip(*action_schedule):
                timestep_action = (
                    step_t_action.reshape(1)
                    .expand(batch_size)
                    .to(device=self.device, dtype=latents_action.dtype)
                )
                action_pre = self.action_expert.pre_dit(
                    action_tokens=latents_action,
                    timestep=timestep_action,
                    context=context,
                    context_mask=context_mask,
                )
                action_tokens = self.mot.forward_action_with_video_cache(
                    action_tokens=action_pre["tokens"],
                    action_freqs=action_pre["freqs"],
                    action_t_mod=action_pre["t_mod"],
                    action_context_payload={
                        "context": action_pre["context"],
                        "mask": action_pre["context_mask"],
                    },
                    video_kv_cache=video_kv_cache,
                    attention_mask=action_mask,
                    video_seq_len=video_seq_len,
                )
                pred_action = self.action_expert.post_dit(action_tokens, action_pre)
                latents_action = self.infer_action_scheduler.step(
                    pred_action, step_delta_action, latents_action
                )
            action_out = latents_action.detach().to(device="cpu", dtype=torch.float32)
            return {
                "action": action_out[0] if batch_size == 1 else action_out,
                "future_video_denoising_skipped": True,
            }

        # Diagnostic path: also denoise and decode 3D B-spline motion trajectories
        query_inputs = (
            motion_anchor_uvd,
            motion_entity_type,
            motion_query_padding_mask,
        )
        if all(value is None for value in query_inputs):
            (
                motion_anchor_uvd,
                motion_entity_type,
                motion_query_padding_mask,
            ) = self.motion_expert.build_inference_queries(
                batch_size=batch_size,
                device=self.device,
                dtype=self.torch_dtype,
            )
        elif any(value is None for value in query_inputs):
            raise ValueError(
                "Provide either all or none of motion_anchor_uvd, "
                "motion_entity_type, and motion_query_padding_mask."
            )
        if motion_anchor_uvd.ndim == 2:
            motion_anchor_uvd = motion_anchor_uvd.unsqueeze(0)
        if motion_entity_type.ndim == 1:
            motion_entity_type = motion_entity_type.unsqueeze(0)
        if motion_query_padding_mask.ndim == 1:
            motion_query_padding_mask = motion_query_padding_mask.unsqueeze(0)
        motion_anchor_uvd = torch.nan_to_num(motion_anchor_uvd).to(
            device=self.device, dtype=latents_motion.dtype
        )
        motion_entity_type = motion_entity_type.to(
            device=self.device, dtype=torch.long
        )
        motion_query_padding_mask = motion_query_padding_mask.to(
            device=self.device, dtype=torch.bool
        )
        expanded_motion_padding = self.motion_expert.expand_query_padding_mask(
            motion_query_padding_mask
        )
        motion_schedule = self.infer_motion_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_motion.dtype,
            shift_override=sigma_shift,
        )
        attention_mask = None
        for (step_t_motion, step_delta_motion), (
            step_t_action,
            step_delta_action,
        ) in zip(zip(*motion_schedule), zip(*action_schedule)):
            timestep_motion = (
                step_t_motion.reshape(1)
                .expand(batch_size)
                .to(device=self.device, dtype=latents_motion.dtype)
            )
            timestep_action = (
                step_t_action.reshape(1)
                .expand(batch_size)
                .to(device=self.device, dtype=latents_action.dtype)
            )
            motion_pre = self.motion_expert.pre_dit(
                motion_tokens=latents_motion,
                timestep=timestep_motion,
                context=context,
                context_mask=context_mask,
                anchor_uvd=motion_anchor_uvd,
                entity_type=motion_entity_type,
            )
            action_pre = self.action_expert.pre_dit(
                action_tokens=latents_action,
                timestep=timestep_action,
                context=context,
                context_mask=context_mask,
            )
            if attention_mask is None:
                attention_mask = self._build_attention_mask(
                    video_seq_len=video_seq_len,
                    motion_seq_len=int(motion_pre["tokens"].shape[1]),
                    action_seq_len=int(action_pre["tokens"].shape[1]),
                    video_tokens_per_frame=video_tokens_per_frame,
                    device=video_pre["tokens"].device,
                    motion_padding_mask=expanded_motion_padding,
                )
            tokens_out = self.mot.forward_motion_action_with_video_cache(
                motion_tokens=motion_pre["tokens"],
                motion_freqs=motion_pre["freqs"],
                motion_t_mod=motion_pre["t_mod"],
                motion_context_payload={
                    "context": motion_pre["context"],
                    "mask": motion_pre["context_mask"],
                },
                action_tokens=action_pre["tokens"],
                action_freqs=action_pre["freqs"],
                action_t_mod=action_pre["t_mod"],
                action_context_payload={
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
            )
            pred_motion = self.motion_expert.post_dit(tokens_out["motion"], motion_pre)
            pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
            latents_motion = self.infer_motion_scheduler.step(
                pred_motion, step_delta_motion, latents_motion
            )
            latents_action = self.infer_action_scheduler.step(
                pred_action, step_delta_action, latents_action
            )

        action_out = latents_action.detach().to(device="cpu", dtype=torch.float32)
        motion_out = (
            self.motion_expert.decode_flow_state(latents_motion)
            .detach()
            .to(device="cpu", dtype=torch.float32)
        )
        return {
            "action": action_out[0] if batch_size == 1 else action_out,
            "motion": motion_out[0] if batch_size == 1 else motion_out,
            "future_video_denoising_skipped": True,
        }

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "active_experts": list(self.mot.expert_order),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
            "motion_expert_type": self.motion_expert.motion_expert_type,
            "motion_expert_meta": self.motion_expert.checkpoint_metadata(),
            "model_variant_meta": self.checkpoint_variant_metadata(),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location="cpu")
        loaded_step = payload.get("step")
        self._loaded_checkpoint_step = (
            None if loaded_step is None else int(loaded_step)
        )
        self.validate_checkpoint_variant_metadata(payload.get("model_variant_meta"))

        checkpoint_type = str(payload.get("motion_expert_type", ""))
        if checkpoint_type != self.motion_expert.motion_expert_type:
            raise ValueError(
                "Motion checkpoint type mismatch: checkpoint has "
                f"{checkpoint_type!r}, model expects "
                f"{self.motion_expert.motion_expert_type!r}."
            )
        checkpoint_meta = payload.get("motion_expert_meta")
        if not isinstance(checkpoint_meta, dict):
            raise ValueError("Trace-WAM checkpoint is missing `motion_expert_meta`.")
        self.motion_expert.validate_checkpoint_metadata(checkpoint_meta)

        if "mot" not in payload or not isinstance(payload["mot"], dict):
            raise ValueError(f"Checkpoint missing `mot` state dict: {path}")
        incompatible = self.mot.load_state_dict(payload["mot"], strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            logger.warning(
                "Loaded checkpoint with non-exact keys: missing=%d, unexpected=%d.",
                len(incompatible.missing_keys),
                len(incompatible.unexpected_keys),
            )
        if self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(
                    payload["proprio_encoder"], strict=True
                )
            else:
                logger.warning(
                    "Checkpoint has no `proprio_encoder` weights; keeping current parameters."
                )
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
