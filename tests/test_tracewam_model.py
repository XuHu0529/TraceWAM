"""Unit tests verifying Trace-WAM core architecture, attention mask, losses, and inference."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from tracewam.models.wan22.action_dit import ActionDiT
from tracewam.models.wan22.mot import MoT
from tracewam.models.wan22.motion_dit import GridPatchMotionDiT, build_bspline_basis
from tracewam.models.wan22.tracewam import TraceWAM
from tracewam.models.wan22.wan_video_dit import WanVideoDiT


class DummyVAE(nn.Module):
    """Lightweight deterministic VAE stub matching WanVideoVAE's encode/decode API."""

    def __init__(self, z_dim: int = 8, spatial_down: int = 16, temporal_down: int = 4) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.spatial_down = spatial_down
        self.temporal_down = temporal_down

    def encode(self, videos, device=None, tiled=False, tile_size=None, tile_stride=None):
        outs = []
        for vid in videos:
            _, t, h, w = vid.shape
            t_lat = (t - 1) // self.temporal_down + 1
            h_lat = max(h // self.spatial_down, 2)
            w_lat = max(w // self.spatial_down, 2)
            pooled = nn.functional.adaptive_avg_pool3d(
                vid.float().unsqueeze(0), (t_lat, h_lat, w_lat)
            ).squeeze(0)
            rep = (self.z_dim + pooled.shape[0] - 1) // pooled.shape[0]
            lat = pooled.repeat(rep, 1, 1, 1)[: self.z_dim]
            outs.append(lat.to(device=device or vid.device, dtype=vid.dtype))
        return torch.stack(outs, dim=0)

    def decode(self, latents, device=None, tiled=False, tile_size=None, tile_stride=None):
        outs = []
        for lat in latents:
            _, t_lat, h_lat, w_lat = lat.shape
            t_out = (t_lat - 1) * self.temporal_down + 1
            rgb = lat[:3]
            up = nn.functional.interpolate(
                rgb.float().unsqueeze(0),
                size=(t_out, h_lat * self.spatial_down, w_lat * self.spatial_down),
                mode="trilinear",
                align_corners=False,
            ).squeeze(0)
            outs.append(up.to(device=device or lat.device, dtype=lat.dtype))
        return torch.stack(outs, dim=0)


class DummyTextEncoder(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.dim = dim
        self.proj = nn.Linear(8, dim)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, seq_len = ids.shape
        feats = torch.zeros(b, seq_len, 8, device=ids.device, dtype=self.proj.weight.dtype)
        feats[..., 0] = ids.to(feats.dtype) * 0.01
        return self.proj(feats)


class DummyTokenizer:
    def __call__(self, prompts, return_mask: bool = True, add_special_tokens: bool = True):
        if isinstance(prompts, str):
            prompts = [prompts]
        batch = []
        for p in prompts:
            vals = [(ord(ch) % 97) + 1 for ch in p[:8]]
            vals += [0] * (8 - len(vals))
            batch.append(vals)
        ids = torch.tensor(batch, dtype=torch.long)
        mask = (ids != 0).long()
        return ids, mask


def build_tiny_tracewam(
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    action_warmup_steps: int = 2,
    grid_h: int = 4,
    grid_w: int = 4,
    spatial_patch_size: int = 2,
    trace_horizon: int = 9,
    num_control_points: int = 4,
    action_dim: int = 7,
    proprio_dim: int = 8,
    text_dim: int = 64,
) -> TraceWAM:
    num_heads = 4
    attn_head_dim = 48  # divisible by 6 for 3D RoPE
    video_dim = num_heads * attn_head_dim  # 192
    expert_dim = 128

    video_expert = WanVideoDiT(
        hidden_dim=video_dim,
        in_dim=8,
        ffn_dim=256,
        out_dim=8,
        text_dim=text_dim,
        freq_dim=64,
        eps=1e-6,
        patch_size=(1, 2, 2),
        num_heads=num_heads,
        attn_head_dim=attn_head_dim,
        num_layers=2,
        has_image_input=False,
        has_image_pos_emb=False,
        seperated_timestep=True,
        require_vae_embedding=False,
        require_clip_embedding=False,
        fuse_vae_embedding_in_latents=True,
        video_attention_mask_mode="first_frame_causal",
    )
    motion_expert = GridPatchMotionDiT(
        hidden_dim=expert_dim,
        trace_horizon=trace_horizon,
        motion_dim=3,
        ffn_dim=256,
        text_dim=text_dim,
        freq_dim=64,
        eps=1e-6,
        num_heads=num_heads,
        attn_head_dim=attn_head_dim,
        num_layers=2,
        grid_height=grid_h,
        grid_width=grid_w,
        spatial_patch_size=spatial_patch_size,
        motion_delta_scale=(0.5, 0.5, 0.15),
        anchor_uv_num_freqs=4,
        bspline_num_control_points=num_control_points,
        bspline_regularization=0.2,
        bspline_regularization_order=1,
        bspline_control_clip=1.5,
    )
    action_expert = ActionDiT(
        hidden_dim=expert_dim,
        action_dim=action_dim,
        ffn_dim=256,
        text_dim=text_dim,
        freq_dim=64,
        eps=1e-6,
        num_heads=num_heads,
        attn_head_dim=attn_head_dim,
        num_layers=2,
    )
    mot = MoT(
        mixtures={
            "video": video_expert,
            "motion": motion_expert,
            "action": action_expert,
        },
    )
    vae = DummyVAE(z_dim=8, spatial_down=16, temporal_down=4)
    text_encoder = DummyTextEncoder(dim=text_dim)
    tokenizer = DummyTokenizer()

    model = TraceWAM(
        video_expert=video_expert,
        motion_expert=motion_expert,
        action_expert=action_expert,
        mot=mot,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        text_dim=text_dim,
        proprio_dim=proprio_dim,
        device=device,
        torch_dtype=dtype,
    )
    model.action_warmup_steps = action_warmup_steps
    model.to(device=device, dtype=dtype)
    return model


def make_synthetic_batch(
    *,
    batch_size: int = 2,
    num_frames: int = 5,
    height: int = 64,
    width: int = 64,
    grid_h: int = 4,
    grid_w: int = 4,
    trace_horizon: int = 9,
    action_horizon: int = 8,
    action_dim: int = 7,
    proprio_dim: int = 8,
    text_dim: int = 64,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(123)
    q = grid_h * grid_w
    video = torch.rand((batch_size, 3, num_frames, height, width), generator=g) * 2.0 - 1.0
    action = torch.randn((batch_size, action_horizon, action_dim), generator=g) * 0.2
    proprio = torch.randn((batch_size, num_frames, proprio_dim), generator=g) * 0.2
    context = torch.randn((batch_size, 8, text_dim), generator=g)
    context_mask = torch.ones((batch_size, 8), dtype=torch.bool)

    anchor = torch.rand((batch_size, q, 3), generator=g)
    steps = torch.linspace(0.0, 1.0, trace_horizon).view(1, 1, trace_horizon, 1)
    motion_target = torch.zeros((batch_size, q, trace_horizon, 3))
    motion_target[:, : q // 2, :, 0] = 0.2 * steps[:, :, :, 0]
    motion_target[:, : q // 2, :, 1] = -0.15 * steps[:, :, :, 0]
    motion_target[:, : q // 2, :, 2] = 0.05 * steps[:, :, :, 0]
    motion_valid = torch.ones((batch_size, q, trace_horizon), dtype=torch.bool)
    motion_valid[:, :, 0] = False
    motion_static_mask = torch.zeros((batch_size, q), dtype=torch.bool)
    motion_static_mask[:, q // 2 :] = True

    return {
        "video": video.to(device=device, dtype=dtype),
        "action": action.to(device=device, dtype=dtype),
        "proprio": proprio.to(device=device, dtype=dtype),
        "context": context.to(device=device, dtype=dtype),
        "context_mask": context_mask.to(device=device),
        "motion_target": motion_target.to(device=device, dtype=dtype),
        "motion_valid": motion_valid.to(device=device),
        "motion_anchor_uvd": anchor.to(device=device, dtype=dtype),
        "motion_entity_type": torch.zeros((batch_size, q), dtype=torch.long, device=device),
        "motion_query_padding_mask": torch.zeros((batch_size, q), dtype=torch.bool, device=device),
        "motion_static_mask": motion_static_mask.to(device=device),
    }


def test_structured_attention_mask_exact_blocks():
    model = build_tiny_tracewam()
    mask = model._build_attention_mask(
        video_seq_len=18,
        motion_seq_len=4,
        action_seq_len=8,
        video_tokens_per_frame=6,
        device=torch.device("cpu"),
    )
    assert mask.shape == (30, 30)
    v0 = slice(0, 6)
    vf = slice(6, 18)
    m = slice(18, 22)
    a = slice(22, 30)

    # Current video attends ONLY to current video.
    assert mask[v0, v0].all()
    assert not mask[v0, vf].any()
    assert not mask[v0, m].any()
    assert not mask[v0, a].any()

    # Future video attends to current + future video ONLY.
    assert mask[vf, v0].all()
    assert mask[vf, vf].all()
    assert not mask[vf, m].any()
    assert not mask[vf, a].any()

    # Motion attends to current video + motion ONLY (no future video, no action).
    assert mask[m, v0].all()
    assert not mask[m, vf].any()
    assert mask[m, m].all()
    assert not mask[m, a].any()

    # Action attends to current video + action ONLY (no future video, no motion).
    assert mask[a, v0].all()
    assert not mask[a, vf].any()
    assert not mask[a, m].any()
    assert mask[a, a].all()


def test_bspline_roundtrip_and_patchification():
    basis = build_bspline_basis(
        10, 32, include_anchor=True, knot_style="piecewise_bezier"
    )
    assert basis.shape == (33, 10)
    assert torch.allclose(basis.sum(dim=-1), torch.ones(33), atol=1e-5)

    motion_dit = GridPatchMotionDiT(
        hidden_dim=128,
        trace_horizon=33,
        motion_dim=3,
        ffn_dim=256,
        text_dim=64,
        freq_dim=64,
        eps=1e-6,
        num_heads=4,
        attn_head_dim=48,
        num_layers=1,
        grid_height=20,
        grid_width=20,
        spatial_patch_size=2,
        bspline_num_control_points=10,
        bspline_regularization=0.0,
        bspline_control_clip=5.0,
    )
    assert motion_dit.patch_token_count == 100

    # Smooth cubic displacement trajectory should reconstruct accurately.
    t = torch.linspace(0.0, 1.0, 33).view(1, 1, 33, 1)
    delta = torch.cat([0.15 * t, -0.1 * t**2, 0.04 * t], dim=-1).expand(1, 400, 33, 3).clone()
    valid = torch.ones(1, 400, 33, dtype=torch.bool)
    valid[:, :, 0] = False

    coeffs, coeff_valid = motion_dit.prepare_flow_target(delta, valid)
    assert coeffs.shape == (1, 400, 10, 3)
    assert coeff_valid.all()

    decoded = motion_dit.decode_flow_state(coeffs)
    assert decoded.shape == (1, 400, 33, 3)
    assert torch.allclose(decoded[:, :, 1:], delta[:, :, 1:], atol=1e-3)


def test_warmup_stage_and_gradient_isolation():
    model = build_tiny_tracewam(action_warmup_steps=5)
    batch = make_synthetic_batch()

    # Step 0 (< warmup): Video + Motion active, Action skipped.
    model.set_training_global_step(0)
    assert model.active_experts == ("video", "motion")
    model.zero_grad()
    loss_warm, warm_dict = model.training_loss(batch)
    assert warm_dict["loss_action"] == 0.0
    assert warm_dict["loss_video"] > 0.0
    assert warm_dict["loss_motion"] > 0.0
    loss_warm.backward()

    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.video_expert.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.motion_expert.parameters()
    )
    assert all(
        p.grad is None or p.grad.abs().sum() == 0
        for p in model.action_expert.parameters()
    )

    # Step 5 (>= warmup): All three experts active.
    model.set_training_global_step(5)
    assert model.active_experts == ("video", "motion", "action")

    # Action-only loss produces zero gradient on Motion expert.
    model.loss_lambda_video = 0.0
    model.loss_lambda_motion = 0.0
    model.loss_lambda_motion_static = 0.0
    model.loss_lambda_action = 1.0
    model.zero_grad()
    loss_act, _ = model.training_loss(batch)
    loss_act.backward()
    assert all(
        p.grad is None or p.grad.abs().sum() == 0
        for p in model.motion_expert.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.video_expert.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.action_expert.parameters()
    )

    # Motion-only loss updates Video expert & proprio encoder, zero gradient on Action expert.
    model.loss_lambda_video = 0.0
    model.loss_lambda_motion = 1.0
    model.loss_lambda_motion_static = 1.0
    model.loss_lambda_action = 0.0
    model.zero_grad()
    loss_mot, _ = model.training_loss(batch)
    loss_mot.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.video_expert.parameters()
    )
    assert model.proprio_encoder.weight.grad.abs().sum() > 0
    assert all(
        p.grad is None or p.grad.abs().sum() == 0
        for p in model.action_expert.parameters()
    )


def test_cached_inference_equivalence_and_infer_joint_rejected():
    model = build_tiny_tracewam(action_warmup_steps=2)
    model.set_training_global_step(2)
    model.eval()

    img = torch.rand(2, 3, 64, 64) * 2.0 - 1.0
    proprio = torch.randn(2, 8)
    prompts = ["pick up the mug", "place the mug on the plate"]

    with torch.no_grad():
        res_action_only = model.infer_action(
            prompt=prompts,
            input_image=img,
            proprio=proprio,
            action_horizon=8,
            num_inference_steps=3,
            seed=42,
            return_motion=False,
        )
        res_with_motion = model.infer_action(
            prompt=prompts,
            input_image=img,
            proprio=proprio,
            action_horizon=8,
            num_inference_steps=3,
            seed=42,
            return_motion=True,
        )

    assert "motion" not in res_action_only
    assert "motion" in res_with_motion
    assert res_action_only["action"].shape == (2, 8, 7)
    assert res_with_motion["motion"].shape == (2, 16, 9, 3)
    assert torch.allclose(
        res_action_only["action"], res_with_motion["action"], atol=1e-5, rtol=1e-5
    )

    with pytest.raises(RuntimeError, match="does not generate future video"):
        model.infer_joint()


def test_checkpoint_save_and_load_roundtrip(tmp_path: Path):
    model = build_tiny_tracewam(action_warmup_steps=2)
    model.set_training_global_step(10)
    ckpt_path = tmp_path / "step_000010.pt"
    model.save_checkpoint(str(ckpt_path), step=10)

    reloaded = build_tiny_tracewam(action_warmup_steps=2)
    reloaded.load_checkpoint(str(ckpt_path))
    assert reloaded._loaded_checkpoint_step == 10
    for p1, p2 in zip(model.mot.parameters(), reloaded.mot.parameters()):
        assert torch.equal(p1, p2)

    # Also verify legacy variant tag compatibility.
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    payload["model_variant_meta"]["variant"] = "current_only_motion_auxiliary_joint_v1"
    legacy_path = tmp_path / "legacy_step_000010.pt"
    torch.save(payload, str(legacy_path))
    reloaded_legacy = build_tiny_tracewam(action_warmup_steps=2)
    reloaded_legacy.load_checkpoint(str(legacy_path))
    assert reloaded_legacy._loaded_checkpoint_step == 10
