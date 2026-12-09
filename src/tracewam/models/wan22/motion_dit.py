from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from tracewam.utils.logging_config import get_logger

from .wan_video_dit import (
    DiTBlock,
    precompute_freqs_cis,
    sinusoidal_embedding_1d,
)

logger = get_logger(__name__)


def build_bspline_basis(
    num_control_points: int,
    horizon: int,
    *,
    include_anchor: bool,
    knot_style: str = "piecewise_bezier",
    degree: int = 3,
) -> torch.Tensor:
    """Build a clamped cubic B-spline basis without a SciPy dependency.

    ``piecewise_bezier`` uses multiplicity-three internal knots (connecting cubic
    Bezier segments with C0 continuity), while ``uniform`` uses uniform knots.
    """
    knot_style = str(knot_style)
    if knot_style not in {"piecewise_bezier", "uniform"}:
        raise ValueError(
            "`knot_style` must be 'piecewise_bezier' or 'uniform', "
            f"got {knot_style!r}."
        )
    if num_control_points <= degree:
        raise ValueError("B-spline control point count must exceed its degree.")
    if horizon <= 0:
        raise ValueError("B-spline horizon must be positive.")
    if knot_style == "piecewise_bezier":
        if degree != 3 or (num_control_points - 1) % degree != 0:
            raise ValueError(
                "Piecewise-Bezier knots require cubic splines with control point count "
                f"`3 * segments + 1`, got degree={degree}, "
                f"num_control_points={num_control_points}."
            )
        segment_count = (num_control_points - 1) // degree
        interior = (
            torch.arange(1, segment_count, dtype=torch.float64).repeat_interleave(
                degree
            )
            / segment_count
        )
    else:
        interior_count = num_control_points - degree - 1
        interior = (
            torch.linspace(0.0, 1.0, interior_count + 2, dtype=torch.float64)[1:-1]
            if interior_count
            else torch.empty(0, dtype=torch.float64)
        )
    knots = torch.cat(
        [
            torch.zeros(degree + 1, dtype=torch.float64),
            interior,
            torch.ones(degree + 1, dtype=torch.float64),
        ]
    )
    start = 0 if include_anchor else 1
    times = torch.arange(start, horizon + 1, dtype=torch.float64) / horizon
    basis = ((times[:, None] >= knots[:-1]) & (times[:, None] < knots[1:])).to(
        torch.float64
    )
    for current_degree in range(1, degree + 1):
        next_basis = torch.zeros(
            (times.numel(), len(knots) - current_degree - 1),
            dtype=torch.float64,
        )
        for index in range(next_basis.shape[1]):
            left_den = knots[index + current_degree] - knots[index]
            right_den = knots[index + current_degree + 1] - knots[index + 1]
            if left_den > 0:
                next_basis[:, index] += ((times - knots[index]) / left_den) * basis[
                    :, index
                ]
            if right_den > 0:
                next_basis[:, index] += (
                    (knots[index + current_degree + 1] - times) / right_den
                ) * basis[:, index + 1]
        basis = next_basis
    basis = basis[:, :num_control_points]
    basis[times == 1.0] = 0.0
    basis[times == 1.0, -1] = 1.0
    return basis.to(torch.float32)


def fourier_features_2d(uv: torch.Tensor, num_freqs: int) -> torch.Tensor:
    """Log-spaced 2D Fourier features for normalized coordinates in [-1, 1]."""
    freqs = (
        2.0 ** torch.arange(num_freqs, device=uv.device, dtype=uv.dtype)
    ) * math.pi
    projected = uv[..., None] * freqs
    return torch.cat([projected.sin(), projected.cos()], dim=-1).flatten(-2)


class GridPatchMotionDiT(nn.Module):
    """Fixed-grid 3D B-spline Motion Expert with spatial patch embedding.

    Represents a uniform H_g x W_g grid of anchor trajectories (each parameterized
    by K cubic B-spline control points in (du, dv, dd) displacement space),
    embeds non-overlapping p x p spatial patches into motion tokens, and outputs
    per-anchor control-point velocities.
    """

    motion_expert_type = "fixed_grid_patch"
    motion_representation = "bspline"
    anchor_condition_mode = "fourier_uv"

    GRID_BACKBONE_SKIP_PREFIXES = (
        "motion_delta_scale",
        "_bspline_render_basis",
        "bspline_regularizer",
        "grid_patch_embed.",
        "patch_position_encoder.",
        "grid_patch_head.",
    )
    GRID_META_KEYS = (
        "hidden_dim",
        "ffn_dim",
        "num_layers",
        "num_heads",
        "attn_head_dim",
        "text_dim",
        "freq_dim",
        "eps",
    )

    def __init__(
        self,
        hidden_dim: int,
        trace_horizon: int,
        motion_dim: int,
        ffn_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        num_heads: int,
        attn_head_dim: int,
        num_layers: int,
        grid_height: int = 20,
        grid_width: int = 20,
        spatial_patch_size: int = 2,
        motion_delta_scale: tuple[float, ...] | list[float] | None = None,
        anchor_uv_num_freqs: int = 8,
        bspline_num_control_points: int = 10,
        bspline_regularization: float = 0.2,
        bspline_regularization_order: int = 1,
        bspline_control_clip: float | None = 1.5,
        bspline_knot_style: str = "piecewise_bezier",
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.trace_horizon = int(trace_horizon)
        self.motion_dim = int(motion_dim)
        self.ffn_dim = int(ffn_dim)
        self.text_dim = int(text_dim)
        self.freq_dim = int(freq_dim)
        self.num_heads = int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.grid_height = int(grid_height)
        self.grid_width = int(grid_width)
        self.spatial_patch_size = int(spatial_patch_size)
        self.anchor_uv_num_freqs = int(anchor_uv_num_freqs)
        self.bspline_num_control_points = int(bspline_num_control_points)
        self.bspline_regularization = float(bspline_regularization)
        self.bspline_regularization_order = int(bspline_regularization_order)
        self.bspline_control_clip = (
            None if bspline_control_clip is None else float(bspline_control_clip)
        )
        self.bspline_knot_style = str(bspline_knot_style)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)

        if self.trace_horizon <= 1 or self.motion_dim <= 0:
            raise ValueError("Grid motion horizon and channel count must be positive.")
        if self.grid_height <= 0 or self.grid_width <= 0:
            raise ValueError("Grid dimensions must be positive.")
        if self.spatial_patch_size <= 0:
            raise ValueError("`spatial_patch_size` must be positive.")
        if (
            self.grid_height % self.spatial_patch_size
            or self.grid_width % self.spatial_patch_size
        ):
            raise ValueError(
                "Grid dimensions must be divisible by `spatial_patch_size`, got "
                f"{self.grid_height}x{self.grid_width} and {self.spatial_patch_size}."
            )
        if self.attn_head_dim <= 0 or self.attn_head_dim % 2:
            raise ValueError("`attn_head_dim` must be positive and even.")
        if self.anchor_uv_num_freqs <= 0:
            raise ValueError("`anchor_uv_num_freqs` must be positive.")
        if self.bspline_regularization < 0:
            raise ValueError("`bspline_regularization` must be non-negative.")
        if self.bspline_regularization_order not in {1, 2}:
            raise ValueError("`bspline_regularization_order` must be 1 or 2.")

        if motion_delta_scale is None:
            motion_delta_scale = [1.0] * self.motion_dim
        delta_scale = torch.as_tensor(motion_delta_scale, dtype=torch.float32)
        if (
            delta_scale.shape != (self.motion_dim,)
            or not torch.isfinite(delta_scale).all()
            or not (delta_scale > 0).all()
        ):
            raise ValueError(
                "`motion_delta_scale` must contain one finite positive value per channel."
            )
        self.register_buffer("motion_delta_scale", delta_scale, persistent=True)

        basis = build_bspline_basis(
            self.bspline_num_control_points,
            self.trace_horizon - 1,
            include_anchor=True,
            knot_style=self.bspline_knot_style,
        )
        # Keep an FP32 CPU master outside Module buffers so model.to(bfloat16)
        # never quantizes the basis used by the least-squares spline solve.
        self._bspline_fit_basis_fp32 = basis
        self.register_buffer("_bspline_render_basis", basis.clone(), persistent=False)
        order = self.bspline_regularization_order
        regularizer = torch.zeros(
            self.bspline_num_control_points - order,
            self.bspline_num_control_points,
        )
        stencil = (
            torch.tensor([-1.0, 1.0])
            if order == 1
            else torch.tensor([1.0, -2.0, 1.0])
        )
        for row in range(regularizer.shape[0]):
            regularizer[row, row : row + order + 1] = stencil
        self.register_buffer("bspline_regularizer", regularizer, persistent=False)

        control_channels = self.bspline_num_control_points * self.motion_dim
        patch_area = self.spatial_patch_size**2
        self.grid_patch_embed = nn.Conv2d(
            control_channels,
            self.hidden_dim,
            kernel_size=self.spatial_patch_size,
            stride=self.spatial_patch_size,
        )
        self.patch_position_encoder = nn.Sequential(
            nn.Linear(4 * self.anchor_uv_num_freqs, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        nn.init.zeros_(self.patch_position_encoder[-1].weight)
        nn.init.zeros_(self.patch_position_encoder[-1].bias)
        self.text_embedding = nn.Sequential(
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(self.freq_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim * 6),
        )
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden_dim=self.hidden_dim,
                    attn_head_dim=self.attn_head_dim,
                    num_heads=self.num_heads,
                    ffn_dim=self.ffn_dim,
                    eps=eps,
                )
                for _ in range(int(num_layers))
            ]
        )
        self.grid_patch_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim, eps=eps),
            nn.Linear(self.hidden_dim, patch_area * control_channels),
        )
        self.freqs = precompute_freqs_cis(self.attn_head_dim, end=1024)

    @property
    def query_count(self) -> int:
        return self.grid_height * self.grid_width

    @property
    def patch_grid_height(self) -> int:
        return self.grid_height // self.spatial_patch_size

    @property
    def patch_grid_width(self) -> int:
        return self.grid_width // self.spatial_patch_size

    @property
    def patch_token_count(self) -> int:
        return self.patch_grid_height * self.patch_grid_width

    @property
    def flow_horizon(self) -> int:
        return self.bspline_num_control_points

    @property
    def future_horizon(self) -> int:
        return self.trace_horizon - 1

    def checkpoint_metadata(self) -> dict[str, int | str]:
        return {
            "motion_expert_type": self.motion_expert_type,
            "grid_height": self.grid_height,
            "grid_width": self.grid_width,
            "spatial_patch_size": self.spatial_patch_size,
            "bspline_num_control_points": self.bspline_num_control_points,
            "trace_horizon": self.trace_horizon,
            "motion_dim": self.motion_dim,
        }

    def validate_checkpoint_metadata(self, metadata: dict[str, Any]) -> None:
        expected = self.checkpoint_metadata()
        for key, value in expected.items():
            got = metadata.get(key)
            if got != value:
                raise ValueError(
                    f"Grid Motion checkpoint metadata mismatch for {key}: "
                    f"expected {value!r}, got {got!r}."
                )

    @classmethod
    def backbone_key_set(cls, keys) -> set[str]:
        return {
            key
            for key in keys
            if not any(
                key.startswith(prefix) for prefix in cls.GRID_BACKBONE_SKIP_PREFIXES
            )
        }

    @classmethod
    def from_pretrained(
        cls,
        motion_dit_config: dict[str, Any],
        motion_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> "GridPatchMotionDiT":
        model = cls(**motion_dit_config).to(device=device, dtype=torch_dtype)
        if skip_dit_load_from_pretrain or not motion_dit_pretrained_path:
            logger.info("GridPatchMotionDiT initialized without pretrained backbone.")
            return model
        path = Path(motion_dit_pretrained_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[4] / path
        if not path.is_file():
            raise FileNotFoundError(
                f"Grid Motion backbone checkpoint does not exist: {path}"
            )
        payload = torch.load(str(path), map_location="cpu")
        if not isinstance(payload, dict) or not isinstance(payload.get("meta"), dict):
            raise ValueError(f"Invalid backbone checkpoint payload: {path}")
        meta = payload["meta"]
        for key in cls.GRID_META_KEYS:
            expected = motion_dit_config[key]
            got = meta.get(key)
            if got is None or (
                abs(float(got) - float(expected)) > 1e-12
                if key == "eps"
                else int(got) != int(expected)
            ):
                raise ValueError(
                    f"Grid Motion backbone meta mismatch for {key}: "
                    f"expected {expected}, got {got}."
                )
        backbone = payload.get("backbone_state_dict")
        if not isinstance(backbone, dict):
            raise ValueError(f"`backbone_state_dict` missing in {path}.")
        state = model.state_dict()
        expected_keys = cls.backbone_key_set(state)
        if set(backbone) != expected_keys:
            missing = sorted(expected_keys - set(backbone))
            unexpected = sorted(set(backbone) - expected_keys)
            raise ValueError(
                "Grid Motion backbone key mismatch: "
                f"missing={missing[:10]}, unexpected={unexpected[:10]}."
            )
        merged = dict(state)
        for key in expected_keys:
            value = backbone[key]
            if tuple(value.shape) != tuple(merged[key].shape):
                raise ValueError(
                    f"Grid Motion backbone shape mismatch for {key}: "
                    f"expected {tuple(merged[key].shape)}, got {tuple(value.shape)}."
                )
            merged[key] = value.to(device=merged[key].device, dtype=merged[key].dtype)
        model.load_state_dict(merged, strict=True)
        logger.info(
            "Loaded GridPatchMotionDiT backbone from %s (keys=%d).",
            path,
            len(expected_keys),
        )
        return model

    def normalize_motion(self, motion: torch.Tensor) -> torch.Tensor:
        return motion / self.motion_delta_scale.to(
            device=motion.device, dtype=motion.dtype
        )

    def denormalize_motion(self, motion: torch.Tensor) -> torch.Tensor:
        return motion * self.motion_delta_scale.to(
            device=motion.device, dtype=motion.dtype
        )

    def prepare_flow_target(
        self, motion: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fit cubic B-spline control points C_q from scaled displacements."""
        if motion.ndim != 4 or motion.shape[1:] != (
            self.query_count,
            self.trace_horizon,
            self.motion_dim,
        ):
            raise ValueError(
                "Grid motion target must be "
                f"[B,{self.query_count},{self.trace_horizon},{self.motion_dim}], "
                f"got {tuple(motion.shape)}."
            )
        scaled = self.normalize_motion(motion).clone()
        fit_valid = valid.clone()
        fit_valid[:, :, 0] = True
        scaled[:, :, 0] = 0
        with torch.amp.autocast(device_type=scaled.device.type, enabled=False):
            basis = self._bspline_fit_basis_fp32.to(
                device=scaled.device, dtype=torch.float32
            )
            weights = fit_valid.to(torch.float32)
            lhs = torch.einsum("td,bqt,te->bqde", basis, weights, basis)
            reg = self.bspline_regularizer.to(
                device=scaled.device, dtype=torch.float32
            )
            lhs = lhs + (self.bspline_regularization**2) * (reg.T @ reg)[None, None]
            lhs = (
                lhs
                + 1e-6
                * torch.eye(
                    self.bspline_num_control_points,
                    device=scaled.device,
                    dtype=torch.float32,
                )[None, None]
            )
            rhs = torch.einsum("td,bqtc,bqt->bqdc", basis, scaled.float(), weights)
            controls = torch.linalg.solve(lhs, rhs)
        if self.bspline_control_clip is not None:
            controls = controls.clamp(
                -self.bspline_control_clip, self.bspline_control_clip
            )
        query_valid = valid[:, :, 1:].sum(dim=-1) >= self.bspline_num_control_points
        controls = controls.to(dtype=motion.dtype).masked_fill(
            ~query_valid[..., None, None], 0
        )
        return controls, query_valid[..., None].expand(
            -1, -1, self.bspline_num_control_points
        )

    def decode_flow_state(self, state: torch.Tensor) -> torch.Tensor:
        """Recover anchor-relative 3D displacement sequences from B-spline controls."""
        basis = self._bspline_render_basis.to(device=state.device, dtype=state.dtype)
        scaled_trace = torch.einsum("td,bqdc->bqtc", basis, state)
        scaled_trace[:, :, 0] = 0
        return self.denormalize_motion(scaled_trace)

    def build_inference_queries(
        self,
        *,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = torch.linspace(-1.0, 1.0, self.grid_width, device=device, dtype=dtype)
        v = torch.linspace(-1.0, 1.0, self.grid_height, device=device, dtype=dtype)
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        anchor = torch.stack([uu, vv, torch.zeros_like(uu)], dim=-1).reshape(
            1, self.query_count, 3
        )
        anchor = anchor.expand(int(batch_size), -1, -1).contiguous()
        entity = torch.zeros(
            (int(batch_size), self.query_count), device=device, dtype=torch.long
        )
        padding = torch.zeros(
            (int(batch_size), self.query_count), device=device, dtype=torch.bool
        )
        return anchor, entity, padding

    def expand_query_padding_mask(self, padding_mask: torch.Tensor) -> torch.Tensor:
        if padding_mask.ndim != 2 or padding_mask.shape[1] != self.query_count:
            raise ValueError(
                f"Grid padding mask must be [B,{self.query_count}], "
                f"got {tuple(padding_mask.shape)}."
            )
        p = self.spatial_patch_size
        mask = padding_mask.reshape(
            padding_mask.shape[0],
            self.patch_grid_height,
            p,
            self.patch_grid_width,
            p,
        )
        return mask.all(dim=(2, 4)).reshape(
            padding_mask.shape[0], self.patch_token_count
        )

    def _patch_center_uv(self, anchor_uvd: torch.Tensor) -> torch.Tensor:
        if (
            anchor_uvd.ndim != 3
            or anchor_uvd.shape[1] != self.query_count
            or anchor_uvd.shape[2] < 2
        ):
            raise ValueError(
                f"Grid anchors must be [B,{self.query_count},C], "
                f"got {tuple(anchor_uvd.shape)}."
            )
        p = self.spatial_patch_size
        uv = anchor_uvd[..., :2].reshape(
            anchor_uvd.shape[0],
            self.patch_grid_height,
            p,
            self.patch_grid_width,
            p,
            2,
        )
        return uv.mean(dim=(2, 4)).reshape(
            anchor_uvd.shape[0], self.patch_token_count, 2
        )

    def pre_dit(
        self,
        motion_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        anchor_uvd: Optional[torch.Tensor] = None,
        entity_type: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        del entity_type
        if motion_tokens.ndim != 4 or motion_tokens.shape[1:] != (
            self.query_count,
            self.flow_horizon,
            self.motion_dim,
        ):
            raise ValueError(
                "Grid flow state must be "
                f"[B,{self.query_count},{self.flow_horizon},{self.motion_dim}], "
                f"got {tuple(motion_tokens.shape)}."
            )
        batch_size = motion_tokens.shape[0]
        if timestep.ndim != 1 or timestep.shape[0] not in (1, batch_size):
            raise ValueError("Grid motion timestep must be [1] or [B].")
        if timestep.shape[0] == 1 and batch_size > 1:
            if self.training:
                raise ValueError("Training timestep length must match the batch size.")
            timestep = timestep.expand(batch_size)
        if context.ndim != 3 or context.shape[0] != batch_size:
            raise ValueError("Grid motion context must be [B,L,D].")
        if context_mask is None:
            context_mask = torch.ones(
                (batch_size, context.shape[1]), device=context.device, dtype=torch.bool
            )
        if anchor_uvd is None:
            anchor_uvd, _, _ = self.build_inference_queries(
                batch_size=batch_size,
                device=motion_tokens.device,
                dtype=motion_tokens.dtype,
            )
        if anchor_uvd.shape[:2] != (batch_size, self.query_count):
            raise ValueError(
                f"Grid anchor shape mismatch: expected [B,{self.query_count},C], "
                f"got {tuple(anchor_uvd.shape)}."
            )

        field = (
            motion_tokens.reshape(
                batch_size,
                self.grid_height,
                self.grid_width,
                self.flow_horizon * self.motion_dim,
            )
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        tokens = self.grid_patch_embed(field).flatten(2).transpose(1, 2).contiguous()
        patch_uv = self._patch_center_uv(anchor_uvd)
        tokens = tokens + self.patch_position_encoder(
            fourier_features_2d(patch_uv, self.anchor_uv_num_freqs)
        )
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.hidden_dim))
        context_emb = self.text_embedding(context)
        context_attn_mask = context_mask.unsqueeze(1).expand(
            -1, self.patch_token_count, -1
        )
        # Patch-center 2D Fourier features carry spatial geometry; pin RoPE to a
        # single position to avoid imposing a 1D wrap across grid rows.
        freqs = (
            self.freqs[:1]
            .view(1, 1, -1)
            .expand(self.patch_token_count, -1, -1)
            .to(tokens.device)
        )
        return {
            "tokens": tokens,
            "freqs": freqs,
            "t": t,
            "t_mod": t_mod,
            "context": context_emb,
            "context_mask": context_attn_mask,
            "anchor_uv": patch_uv,
            "meta": {"batch_size": batch_size},
        }

    def post_dit(self, tokens: torch.Tensor, pre_state: Dict[str, Any]) -> torch.Tensor:
        batch_size = int(pre_state["meta"]["batch_size"])
        if tokens.shape[:2] != (batch_size, self.patch_token_count):
            raise ValueError(
                f"Grid patch output must be [B,{self.patch_token_count},D], "
                f"got {tuple(tokens.shape)}."
            )
        p = self.spatial_patch_size
        flat = self.grid_patch_head(tokens).reshape(
            batch_size,
            self.patch_grid_height,
            self.patch_grid_width,
            p,
            p,
            self.flow_horizon,
            self.motion_dim,
        )
        field = (
            flat.permute(0, 1, 3, 2, 4, 5, 6)
            .contiguous()
            .reshape(
                batch_size,
                self.query_count,
                self.flow_horizon,
                self.motion_dim,
            )
        )
        return field
