"""Serve a trained TraceWAM RoboCasa-GR1 policy over HTTP with dynamic batching."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import inspect
import json
import re
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[2]
for path in (SCRIPT_DIR, ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from hydra.utils import instantiate  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from tracewam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json  # noqa: E402
from tracewam.datasets.robocasa_gr1.contracts import (  # noqa: E402
    IMAGE_CONTRACT,
    PROMPT,
    digest,
    model_video_tensor,
)
from tracewam.utils.config_resolvers import register_default_resolvers  # noqa: E402
from transport import PolicyRequestHandler  # noqa: E402

register_default_resolvers()


@dataclass
class _Pending:
    request: dict[str, Any]
    event: threading.Event
    result: dict[str, Any] | None = None
    error: BaseException | None = None


class DynamicBatcher:
    """Combine concurrent HTTP requests into a single batched TraceWAM forward pass."""

    def __init__(
        self,
        infer_batch: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
        max_size: int,
        wait_ms: float,
    ) -> None:
        if max_size <= 0 or wait_ms < 0:
            raise ValueError("Dynamic batch size must be positive and wait time non-negative")
        self.infer_batch = infer_batch
        self.max_size = int(max_size)
        self.wait_seconds = float(wait_ms) / 1000.0
        self.condition = threading.Condition()
        self.queue: list[_Pending] = []
        self.total_batches = 0
        self.total_requests = 0
        threading.Thread(target=self._serve, name="gr1-dynamic-batcher", daemon=True).start()

    def submit(self, request: dict[str, Any]) -> dict[str, Any]:
        pending = _Pending(request=request, event=threading.Event())
        with self.condition:
            self.queue.append(pending)
            self.condition.notify()
        pending.event.wait()
        if pending.error is not None:
            raise pending.error
        if pending.result is None:
            raise RuntimeError("Dynamic batcher returned no result")
        return pending.result

    def stats(self) -> dict[str, int | float]:
        with self.condition:
            return dict(
                batch_max_size=self.max_size,
                batch_wait_ms=self.wait_seconds * 1000,
                queued_requests=len(self.queue),
                total_batches=self.total_batches,
                total_requests=self.total_requests,
            )

    def _serve(self) -> None:
        while True:
            with self.condition:
                while not self.queue:
                    self.condition.wait()
                deadline = time.monotonic() + self.wait_seconds
                while len(self.queue) < self.max_size:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self.condition.wait(remaining)
                pending = self.queue[: self.max_size]
                del self.queue[: self.max_size]
            pending.sort(key=lambda item: str(item.request.get("request_id", "")))
            try:
                results = self.infer_batch([item.request for item in pending])
                if len(results) != len(pending):
                    raise ValueError("Batched model result count does not match request count")
                for item, result in zip(pending, results, strict=True):
                    item.result = result
            except BaseException as exc:
                for item in pending:
                    item.error = exc
            finally:
                with self.condition:
                    self.total_batches += 1
                    self.total_requests += len(pending)
                for item in pending:
                    item.event.set()


def validate_checkpoint_identity(run_dir, checkpoint):
    run_dir = Path(run_dir).resolve()
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if checkpoint.parent != run_dir / "checkpoints" / "weights":
        raise ValueError("GR1 checkpoint must belong to RUN_DIR/checkpoints/weights")
    match = re.fullmatch(r"step_(\d+)\.pt", checkpoint.name)
    if match is None:
        raise ValueError("GR1 checkpoint must be named step_XXXXXX.pt")
    return checkpoint, int(match.group(1))


class Policy:
    def __init__(self, args) -> None:
        run_dir = Path(args.run_dir).resolve()
        cfg = OmegaConf.load(run_dir / "config.yaml")
        target = str(cfg.data.train._target_)
        if not (
            target.startswith("tracewam.datasets.robocasa_gr1.")
            or target.startswith("fastwam.datasets.robocasa_gr1.")
        ):
            raise ValueError(f"Expected a saved RoboCasa-GR1 training configuration, got {target}")
        checkpoint, checkpoint_step = validate_checkpoint_identity(run_dir, args.checkpoint)

        run_bundle = (run_dir / "gr1_data").resolve()
        prepared_root = (
            run_bundle
            if (run_bundle / "manifest.json").is_file()
            else Path(args.data_root or cfg.gr1.prepared_root).resolve()
        )
        cfg.gr1.prepared_root = str(prepared_root)
        cfg.data.train.pretrained_norm_stats = str(
            Path(cfg.gr1.prepared_root) / f"stats_{cfg.gr1.regime}.json"
        )
        manifest = json.loads((Path(cfg.gr1.prepared_root) / "manifest.json").read_text())
        if manifest.get("image_contract") != IMAGE_CONTRACT:
            raise ValueError("Checkpoint data does not use the 320x256 image contract")
        if len(manifest.get("tasks", {})) != 24:
            raise ValueError("Production GR1 manifest must contain all 24 benchmark tasks")
        stats = Path(cfg.data.train.pretrained_norm_stats)
        if digest(stats) != manifest["stats_sha256"][cfg.gr1.regime]:
            raise ValueError("Run statistics differ from the frozen training split")
        if manifest["scope"] != "full_collection":
            raise ValueError("A smoke-only dataset is not a production policy")
        OmegaConf.resolve(cfg)

        self.model_image_size = (
            int(cfg.gr1.model_image_height),
            int(cfg.gr1.model_image_width),
        )
        if self.model_image_size not in {(256, 320), (224, 224)}:
            raise ValueError(f"Unsupported saved GR1 model image size: {self.model_image_size}")
        self.model_image_transform = str(cfg.gr1.get("model_image_transform", "stretch"))
        if self.model_image_transform not in {"stretch", "letterbox"}:
            raise ValueError(f"Unsupported saved GR1 image transform: {self.model_image_transform}")

        self.processor = instantiate(cfg.data.train.processor).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats)))
        self.device = args.device
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; a real policy cannot run here")
        self.dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32

        model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
        model_cfg.load_text_encoder = True
        model_cfg.skip_dit_load_from_pretrain = True
        model_cfg.action_dit_pretrained_path = None
        if "motion_dit_pretrained_path" in model_cfg:
            model_cfg.motion_dit_pretrained_path = None
        self.model = instantiate(model_cfg, model_dtype=self.dtype, device=self.device)
        self.model.load_checkpoint(str(checkpoint))

        loaded_step = getattr(self.model, "_loaded_checkpoint_step", None)
        if loaded_step != checkpoint_step:
            raise ValueError(
                f"Checkpoint payload step {loaded_step} differs from filename step {checkpoint_step}"
            )
        if hasattr(self.model, "set_training_global_step"):
            warmup = int(model_cfg.action_warmup_steps)
            if loaded_step < warmup:
                raise ValueError(
                    "Checkpoint has not completed Action warmup; it is not ready for evaluation"
                )
            self.model.set_training_global_step(loaded_step)
        self.model.eval()

        self.parameters = inspect.signature(self.model.infer_action).parameters
        self.steps = args.num_inference_steps
        self.inference_seed = args.inference_seed
        self.metadata = dict(
            status="ok",
            model_target=str(model_cfg._target_),
            regime=cfg.gr1.regime,
            checkpoint=str(checkpoint),
            checkpoint_size=checkpoint.stat().st_size,
            checkpoint_mtime_ns=checkpoint.stat().st_mtime_ns,
            checkpoint_step=checkpoint_step,
            config_sha256=digest(run_dir / "config.yaml"),
            stats_sha256=digest(stats),
            image_contract=IMAGE_CONTRACT,
            annotation_image_size_hw=[256, 320],
            image_size_hw=list(self.model_image_size),
            model_image_transform=self.model_image_transform,
            action_dim=29,
            action_horizon=32,
            num_video_frames=9,
            num_inference_steps=self.steps,
            inference_seed=self.inference_seed,
            dynamic_batch_max_size=args.dynamic_batch_max_size,
            dynamic_batch_wait_ms=args.dynamic_batch_wait_ms,
        )
        self.metadata["policy_id"] = hashlib.sha256(
            json.dumps(self.metadata, sort_keys=True).encode()
        ).hexdigest()
        self.batcher = DynamicBatcher(
            self.predict_batch, args.dynamic_batch_max_size, args.dynamic_batch_wait_ms
        )

    def health(self):
        return dict(self.metadata, **self.batcher.stats())

    def predict(self, request):
        return self.batcher.submit(request)

    @torch.no_grad()
    def predict_batch(self, requests):
        if not requests:
            raise ValueError("Cannot infer an empty GR1 batch")
        rgbs = [np.asarray(request["rgb"]) for request in requests]
        states = [np.asarray(request["state"], dtype=np.float32) for request in requests]
        if any(rgb.shape != (256, 320, 3) or rgb.dtype != np.uint8 for rgb in rgbs):
            raise ValueError("Expected 320x256 uint8 RGB")
        if any(state.shape != (29,) or not np.isfinite(state).all() for state in states):
            raise ValueError("Expected finite 29D state")

        rgb = np.stack(rgbs)
        state = np.stack(states)
        image = model_video_tensor(
            torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2),
            self.model_image_size,
            getattr(self, "model_image_transform", "stretch"),
        )
        image = image.to(device=self.device, dtype=self.dtype).mul(2 / 255).sub(1)
        norm = self.processor.normalizer.normalizers
        proprio = norm["state"]["default"].forward(torch.from_numpy(state.copy()))
        prompts = [PROMPT.format(task=str(request["prompt"])) for request in requests]
        kwargs = dict(
            prompt=prompts[0] if len(prompts) == 1 else prompts,
            input_image=image,
            proprio=proprio.to(device=self.device, dtype=self.dtype),
            action_horizon=32,
            num_video_frames=9,
            num_inference_steps=self.steps,
            text_cfg_scale=1.0,
            seed=self.inference_seed,
            rand_device="cpu",
            tiled=False,
        )
        prediction = self.model.infer_action(
            **{k: v for k, v in kwargs.items() if k in self.parameters}
        )
        actions = norm["action"]["default"].backward(prediction["action"].float().cpu()).numpy()
        if actions.shape == (32, 29) and len(requests) == 1:
            actions = actions[None]
        if actions.shape != (len(requests), 32, 29) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid policy action chunk: {actions.shape}")
        return [
            dict(actions=action.astype(np.float32), policy_id=self.metadata["policy_id"])
            for action in actions
        ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8790)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-inference-steps", type=int, default=10)
    p.add_argument("--inference-seed", type=int, default=42)
    p.add_argument("--dynamic-batch-max-size", type=int, default=16)
    p.add_argument("--dynamic-batch-wait-ms", type=float, default=5)
    args = p.parse_args()

    policy = Policy(args)
    server = ThreadingHTTPServer((args.host, args.port), PolicyRequestHandler)
    server.policy = policy
    print(json.dumps(server.policy.health(), indent=2), flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
