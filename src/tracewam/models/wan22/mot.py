from __future__ import annotations

import os
from typing import Dict, Optional

import torch
import torch.nn as nn

from tracewam.utils.logging_config import get_logger

from .wan_video_dit import flash_attention, modulate, rope_apply

logger = get_logger(__name__)


class MoT(nn.Module):
    """Three-branch Mixture-of-Transformers (Tri-MoT) with shared mixed attention."""

    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        mot_checkpoint_mixed_attn: bool = False,
    ):
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if "video" not in mixtures:
            raise ValueError("`mixtures` must include the 'video' expert.")

        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        self.mot_checkpoint_mixed_attn = mot_checkpoint_mixed_attn
        if mot_checkpoint_mixed_attn:
            logger.info(
                "Using gradient checkpointing for mixture attention."
            )

        first_expert = self.mixtures[self.expert_order[0]]
        self.num_layers = len(first_expert.blocks)
        self.num_heads = first_expert.num_heads
        self.attn_head_dim = first_expert.attn_head_dim

        for name in self.expert_order[1:]:
            expert = self.mixtures[name]
            if len(expert.blocks) != self.num_layers:
                raise ValueError(
                    "All experts must have same number of layers; "
                    f"got {self.num_layers} and {len(expert.blocks)}"
                )
            if expert.num_heads != self.num_heads:
                raise ValueError(
                    "All experts must have same num_heads; "
                    f"got {self.num_heads} and {expert.num_heads}"
                )
            if expert.attn_head_dim != self.attn_head_dim:
                raise ValueError(
                    "All experts must have same attn_head_dim; "
                    f"got {self.attn_head_dim} and {expert.attn_head_dim}"
                )

        logger.info(
            "Initialized Tri-MoT with experts: %s, num_layers=%d",
            self.expert_order,
            self.num_layers,
        )
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(
                "  Expert '%s': num_params=%.2f B",
                name,
                sum(p.numel() for p in expert.parameters()) / 1e9,
            )

    @staticmethod
    def _debug_assert_finite(tensor: torch.Tensor, label: str) -> None:
        if os.environ.get("TRACEWAM_DEBUG_FINITE", "0") != "1":
            return
        if not torch.isfinite(tensor).all():
            finite = torch.isfinite(tensor)
            finite_values = tensor[finite]
            value_range = "no finite values"
            if finite_values.numel() > 0:
                value_range = (
                    f"finite_min={finite_values.min().item():.6g} "
                    f"finite_max={finite_values.max().item():.6g}"
                )
            raise FloatingPointError(
                f"Non-finite tensor at {label}: shape={tuple(tensor.shape)} "
                f"dtype={tensor.dtype} {value_range}"
            )

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            base_mod + t_mod
        ).chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = attention_mask.to(device=q_cat.device)

        def _forward(
            q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            return flash_attention(
                q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=attn_mask
            )

        if self.mot_checkpoint_mixed_attn and self.training:
            return torch.utils.checkpoint.checkpoint(
                _forward,
                q_cat,
                k_cat,
                v_cat,
                use_reentrant=False,
            )
        return _forward(q_cat, k_cat, v_cat)

    @staticmethod
    def _apply_expert_post_block(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))

        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                x = x + block.cross_attn(
                    block.norm3(x), context, ctx_mask=context_mask
                )

        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        x = block.gate(x, gate_mlp, block.ffn(mlp_input))
        return x

    def _build_expert_attention_io(
        self,
        expert,
        block,
        x: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self._split_modulation(block, t_mod)
        )
        self._debug_assert_finite(x, "expert block input")
        self._debug_assert_finite(t_mod, "expert timestep modulation")
        normed_x = block.norm1(x)
        attn_input = modulate(normed_x, shift_msa, scale_msa)

        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)

        q = rope_apply(q, freqs, block.num_heads)
        k = rope_apply(k, freqs, block.num_heads)

        use_gradient_checkpointing = bool(
            getattr(expert, "use_gradient_checkpointing", False)
        )
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
        )

    def _apply_post_with_optional_checkpoint(
        self,
        block,
        residual_x: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        use_gradient_checkpointing: bool,
        mixed_slice: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        def _post_fn(
            _mixed_slice: torch.Tensor,
            _x: torch.Tensor,
            _gate_msa: torch.Tensor,
            _shift_mlp: torch.Tensor,
            _scale_mlp: torch.Tensor,
            _gate_mlp: torch.Tensor,
            _block=block,
            _context_payload=context_payload,
        ) -> torch.Tensor:
            return self._apply_expert_post_block(
                block=_block,
                residual_x=_x,
                mixed_attn_out=_mixed_slice,
                gate_msa=_gate_msa,
                shift_mlp=_shift_mlp,
                scale_mlp=_scale_mlp,
                gate_mlp=_gate_mlp,
                context_payload=_context_payload,
            )

        if use_gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                _post_fn,
                mixed_slice,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_reentrant=False,
            )
        return _post_fn(
            mixed_slice,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        )

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Run current-frame Video Expert once and cache per-layer K/V."""
        if "video" not in self.mixtures:
            raise ValueError("MoT requires `video` expert for `prefill_video_cache`.")
        if video_attention_mask.ndim != 2 or (
            video_attention_mask.shape[0] != video_attention_mask.shape[1]
        ):
            raise ValueError(
                "`video_attention_mask` must be square 2D [S,S], got "
                f"{tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_tokens.shape[1]:
            raise ValueError(
                "`video_attention_mask` seq length mismatch: "
                f"mask={video_attention_mask.shape[0]} vs tokens={video_tokens.shape[1]}"
            )

        expert = self.mixtures["video"]
        x = video_tokens
        kv_cache: list[dict[str, torch.Tensor]] = []
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            (
                q,
                k,
                v,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=video_freqs,
                t_mod=video_t_mod,
            )
            mixed = self._mixed_attention(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=video_attention_mask,
            )
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=video_context_payload,
            )
            kv_cache.append({"k": k, "v": v})
        return kv_cache

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        """Denoise Action tokens using cached current-frame Video K/V."""
        if "action" not in self.mixtures:
            raise ValueError(
                "MoT requires `action` expert for `forward_action_with_video_cache`."
            )
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_layers} layers, "
                f"got {len(video_kv_cache)}."
            )
        if attention_mask.ndim != 2 or (
            attention_mask.shape[0] != attention_mask.shape[1]
        ):
            raise ValueError(
                f"`attention_mask` must be square 2D [S,S], got {tuple(attention_mask.shape)}"
            )

        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = int(video_seq_len) + action_seq_len
        if attention_mask.shape[0] != total_seq_len:
            raise ValueError(
                "`attention_mask` seq length mismatch: "
                f"mask={attention_mask.shape[0]} vs expected_total={total_seq_len}"
            )
        action_attention_mask = attention_mask[
            video_seq_len:total_seq_len, :total_seq_len
        ]

        expert = self.mixtures["action"]
        x = action_tokens
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )
            layer_cache = video_kv_cache[layer_idx]
            k_video = layer_cache["k"]
            v_video = layer_cache["v"]
            if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, "
                    f"expected {video_seq_len}."
                )

            k_cat = torch.cat([k_video, k_action], dim=1)
            v_cat = torch.cat([v_video, v_action], dim=1)
            mixed = self._mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=action_attention_mask,
            )
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=action_context_payload,
            )
        return x

    def forward_motion_action_with_video_cache(
        self,
        *,
        motion_tokens: torch.Tensor,
        motion_freqs: torch.Tensor,
        motion_t_mod: torch.Tensor,
        motion_context_payload: Optional[dict],
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> dict[str, torch.Tensor]:
        """Denoise Motion and Action against cached current-Video K/V (diagnostics)."""
        required = {"video", "motion", "action"}
        missing = sorted(required - set(self.mixtures))
        if missing:
            raise ValueError(
                "Cached Motion/Action inference requires video, motion, and "
                f"action experts; missing {missing}."
            )
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_layers} layers, "
                f"got {len(video_kv_cache)}."
            )
        if attention_mask.ndim not in (2, 4) or (
            attention_mask.shape[-2] != attention_mask.shape[-1]
        ):
            raise ValueError(
                "`attention_mask` must be square 2D or 4D, got "
                f"{tuple(attention_mask.shape)}."
            )

        motion_seq_len = int(motion_tokens.shape[1])
        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = int(video_seq_len) + motion_seq_len + action_seq_len
        if attention_mask.shape[-1] != total_seq_len:
            raise ValueError(
                "Cached Motion/Action mask length mismatch: "
                f"mask={attention_mask.shape[-1]} vs expected={total_seq_len}."
            )
        query_attention_mask = attention_mask[
            ..., video_seq_len:total_seq_len, :total_seq_len
        ]

        tokens = {"motion": motion_tokens, "action": action_tokens}
        freqs = {"motion": motion_freqs, "action": action_freqs}
        t_mod = {"motion": motion_t_mod, "action": action_t_mod}
        contexts = {
            "motion": motion_context_payload,
            "action": action_context_payload,
        }

        for layer_idx in range(self.num_layers):
            q_chunks = []
            k_chunks = []
            v_chunks = []
            cached = {}
            for name in ("motion", "action"):
                expert = self.mixtures[name]
                block = expert.blocks[layer_idx]
                (
                    q,
                    k,
                    v,
                    residual_x,
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                    use_gradient_checkpointing,
                ) = self._build_expert_attention_io(
                    expert=expert,
                    block=block,
                    x=tokens[name],
                    freqs=freqs[name],
                    t_mod=t_mod[name],
                )
                q_chunks.append(q)
                k_chunks.append(k)
                v_chunks.append(v)
                cached[name] = {
                    "block": block,
                    "residual_x": residual_x,
                    "gate_msa": gate_msa,
                    "shift_mlp": shift_mlp,
                    "scale_mlp": scale_mlp,
                    "gate_mlp": gate_mlp,
                    "use_gradient_checkpointing": use_gradient_checkpointing,
                }

            layer_video_cache = video_kv_cache[layer_idx]
            k_video = layer_video_cache["k"]
            v_video = layer_video_cache["v"]
            if (
                int(k_video.shape[1]) != int(video_seq_len)
                or int(v_video.shape[1]) != int(video_seq_len)
            ):
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` sequence length must be "
                    f"{video_seq_len}."
                )

            mixed = self._mixed_attention(
                q_cat=torch.cat(q_chunks, dim=1),
                k_cat=torch.cat([k_video, *k_chunks], dim=1),
                v_cat=torch.cat([v_video, *v_chunks], dim=1),
                attention_mask=query_attention_mask,
            )
            offset = 0
            for name, seq_len in (
                ("motion", motion_seq_len),
                ("action", action_seq_len),
            ):
                state = cached[name]
                tokens[name] = self._apply_post_with_optional_checkpoint(
                    block=state["block"],
                    residual_x=state["residual_x"],
                    gate_msa=state["gate_msa"],
                    shift_mlp=state["shift_mlp"],
                    scale_mlp=state["scale_mlp"],
                    gate_mlp=state["gate_mlp"],
                    use_gradient_checkpointing=state["use_gradient_checkpointing"],
                    mixed_slice=mixed[:, offset : offset + seq_len],
                    context_payload=contexts[name],
                )
                offset += seq_len
        return tokens

    def forward_subset(
        self,
        expert_order,
        *,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
    ):
        """Run an ordered prefix of experts (e.g. Video+Motion during warmup)."""
        subset = tuple(str(name) for name in expert_order)
        configured = tuple(self.expert_order)
        if not subset or subset != configured[: len(subset)]:
            raise ValueError(
                "`expert_order` must be a non-empty ordered prefix of the "
                f"configured experts {configured}, got {subset}."
            )
        if tuple(embeds_all) != subset:
            raise ValueError(
                f"Subset embeds must follow expert order {subset}, "
                f"got {tuple(embeds_all)}."
            )

        original_order = self.expert_order
        self.expert_order = list(subset)
        try:
            return self.forward(
                embeds_all=embeds_all,
                attention_mask=attention_mask,
                freqs_all=freqs_all,
                context_all=context_all,
                t_mod_all=t_mod_all,
            )
        finally:
            self.expert_order = original_order

    def forward(
        self,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
    ):
        missing = [k for k in self.expert_order if k not in embeds_all]
        if missing:
            raise ValueError(f"Missing expert tokens for {missing}")
        missing = [k for k in self.expert_order if k not in freqs_all]
        if missing:
            raise ValueError(f"Missing expert freqs for {missing}")
        missing = [k for k in self.expert_order if k not in t_mod_all]
        if missing:
            raise ValueError(f"Missing expert t_mod for {missing}")

        if attention_mask.ndim not in (2, 4) or (
            attention_mask.shape[-2] != attention_mask.shape[-1]
        ):
            raise ValueError(
                "`attention_mask` must be square 2D or 4D, got "
                f"{tuple(attention_mask.shape)}"
            )

        tokens_all = {k: v for k, v in embeds_all.items()}

        for layer_idx in range(self.num_layers):
            q_chunks = []
            k_chunks = []
            v_chunks = []
            cached = {}
            seq_lens = []

            for name in self.expert_order:
                expert = self.mixtures[name]
                block = expert.blocks[layer_idx]
                x = tokens_all[name]
                freqs = freqs_all[name]
                t_mod = t_mod_all[name]

                (
                    q,
                    k,
                    v,
                    residual_x,
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                    use_gradient_checkpointing,
                ) = self._build_expert_attention_io(
                    expert=expert,
                    block=block,
                    x=x,
                    freqs=freqs,
                    t_mod=t_mod,
                )

                self._debug_assert_finite(q, f"layer={layer_idx} expert={name} q")
                self._debug_assert_finite(k, f"layer={layer_idx} expert={name} k")
                self._debug_assert_finite(v, f"layer={layer_idx} expert={name} v")

                q_chunks.append(q)
                k_chunks.append(k)
                v_chunks.append(v)
                seq_lens.append(x.shape[1])
                cached[name] = {
                    "block": block,
                    "residual_x": residual_x,
                    "gate_msa": gate_msa,
                    "shift_mlp": shift_mlp,
                    "scale_mlp": scale_mlp,
                    "gate_mlp": gate_mlp,
                    "use_gradient_checkpointing": use_gradient_checkpointing,
                }

            q_cat = torch.cat(q_chunks, dim=1)
            k_cat = torch.cat(k_chunks, dim=1)
            v_cat = torch.cat(v_chunks, dim=1)

            total_seq = q_cat.shape[1]
            if (
                attention_mask.shape[-2] != total_seq
                or attention_mask.shape[-1] != total_seq
            ):
                raise ValueError(
                    "Attention mask seq length mismatch: "
                    f"mask={tuple(attention_mask.shape)} vs tokens={total_seq}"
                )

            mixed = self._mixed_attention(
                q_cat=q_cat,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=attention_mask,
            )
            self._debug_assert_finite(mixed, f"layer={layer_idx} mixed_attention")

            start = 0
            for name, seq_len in zip(self.expert_order, seq_lens):
                end = start + seq_len
                mixed_slice = mixed[:, start:end, :]
                cached_expert = cached[name]
                block = cached_expert["block"]
                context_payload = context_all.get(name)

                updated_tokens = self._apply_post_with_optional_checkpoint(
                    block=block,
                    residual_x=cached_expert["residual_x"],
                    gate_msa=cached_expert["gate_msa"],
                    shift_mlp=cached_expert["shift_mlp"],
                    scale_mlp=cached_expert["scale_mlp"],
                    gate_mlp=cached_expert["gate_mlp"],
                    use_gradient_checkpointing=cached_expert[
                        "use_gradient_checkpointing"
                    ],
                    mixed_slice=mixed_slice,
                    context_payload=context_payload,
                )
                self._debug_assert_finite(
                    updated_tokens,
                    f"layer={layer_idx} expert={name} updated_tokens",
                )

                tokens_all[name] = updated_tokens
                start = end

        return tokens_all
