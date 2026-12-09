"""End-to-end CUDA bf16 smoke test for TraceWAM training, checkpointing, and cached inference."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from test_tracewam_model import build_tiny_tracewam, make_synthetic_batch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for GPU smoke test")
def test_gpu_bf16_train_save_reload_and_cached_infer(tmp_path: Path):
    device = "cuda:0"
    dtype = torch.bfloat16
    model = build_tiny_tracewam(
        device=device,
        dtype=dtype,
        action_warmup_steps=1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    batch = make_synthetic_batch(
        batch_size=2,
        num_frames=5,
        height=64,
        width=64,
        device=device,
        dtype=dtype,
    )

    # 1. Stage 1 (Video + Motion warmup at step 0) under Accelerate-like bf16 autocast
    model.train()
    model.set_training_global_step(0)
    optimizer.zero_grad()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss0, out0 = model.training_loss(batch)
    assert torch.isfinite(loss0)
    assert out0["loss_action"] == 0.0
    loss0.backward()
    optimizer.step()

    # 2. Stage 2 (Tri-MoT joint Video + Motion + Action at step 1) under bf16 autocast
    model.set_training_global_step(1)
    optimizer.zero_grad()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss1, out1 = model.training_loss(batch)
    assert torch.isfinite(loss1)
    assert out1["loss_video"] > 0.0
    assert out1["loss_motion"] > 0.0
    assert out1["loss_action"] > 0.0
    loss1.backward()
    optimizer.step()

    # 3. Checkpoint save & reload
    ckpt_path = tmp_path / "step_000001.pt"
    model.save_checkpoint(str(ckpt_path), step=1)

    reloaded = build_tiny_tracewam(
        device=device,
        dtype=dtype,
        action_warmup_steps=1,
    )
    reloaded.load_checkpoint(str(ckpt_path))
    reloaded.set_training_global_step(1)
    reloaded.eval()

    # 4. Cached inference for B=1 and B=2, comparing Action-only vs Motion+Action
    for bs in (1, 2):
        img = (torch.rand(bs, 3, 64, 64, device=device, dtype=dtype) * 2.0 - 1.0)
        proprio = torch.randn(bs, 8, device=device, dtype=dtype)
        prompt = "pick up the bowl" if bs == 1 else ["pick up the bowl", "close the drawer"]

        with torch.no_grad():
            res_fast = reloaded.infer_action(
                prompt=prompt,
                input_image=img,
                proprio=proprio,
                action_horizon=8,
                num_inference_steps=4,
                seed=7,
                return_motion=False,
            )
            res_full = reloaded.infer_action(
                prompt=prompt,
                input_image=img,
                proprio=proprio,
                action_horizon=8,
                num_inference_steps=4,
                seed=7,
                return_motion=True,
            )

        assert torch.isfinite(res_fast["action"]).all()
        assert torch.isfinite(res_full["motion"]).all()
        expected_shape = (8, 7) if bs == 1 else (bs, 8, 7)
        assert res_fast["action"].shape == expected_shape
        assert torch.allclose(res_fast["action"], res_full["action"], atol=2e-2, rtol=2e-2)
