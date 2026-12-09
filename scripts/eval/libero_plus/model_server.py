#!/usr/bin/env python
"""Serve one resident TraceWAM model with cross-ENV dynamic batching."""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aiohttp import web

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from protocol import (  # noqa: E402
    CONTENT_TYPE,
    PROTOCOL,
    ProtocolError,
    make_infer_response,
    pack,
    unpack,
    validate_infer_request,
)


@dataclass
class _Pending:
    request: dict[str, Any]
    future: asyncio.Future


class DynamicBatcher:
    def __init__(self, backend: Any, *, max_size: int, wait_ms: float) -> None:
        if max_size <= 0 or wait_ms < 0:
            raise ValueError("max_size must be positive and wait_ms non-negative")
        self.backend = backend
        self.max_size = int(max_size)
        self.wait_s = float(wait_ms) / 1000.0
        self._queue: list[_Pending] = []
        self._lock = asyncio.Lock()
        self._drain_task: asyncio.Task | None = None

    async def submit(self, request: dict[str, Any]) -> tuple[Any, int]:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        async with self._lock:
            self._queue.append(_Pending(request=request, future=future))
            if self._drain_task is None or self._drain_task.done():
                self._drain_task = asyncio.create_task(self._drain())
        return await future

    async def _drain(self) -> None:
        while True:
            if self.wait_s:
                await asyncio.sleep(self.wait_s)
            async with self._lock:
                if not self._queue:
                    return
                pending = self._queue[: self.max_size]
                del self._queue[: self.max_size]
            pending.sort(key=lambda item: item.request["request_id"])
            try:
                actions = self.backend.infer_batch([item.request for item in pending])
                if len(actions) != len(pending):
                    raise ValueError(
                        f"Backend result count mismatch: {len(actions)} vs {len(pending)}"
                    )
                for item, action in zip(pending, actions, strict=True):
                    if not item.future.done():
                        item.future.set_result((action, len(pending)))
            except BaseException as exc:
                for item in pending:
                    if not item.future.done():
                        item.future.set_exception(exc)
            async with self._lock:
                if not self._queue:
                    return


def build_app(backend: Any, *, batch_max_size: int, batch_wait_ms: float) -> web.Application:
    batcher = DynamicBatcher(backend, max_size=batch_max_size, wait_ms=batch_wait_ms)

    async def health(_: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "protocol": PROTOCOL,
                "batch_max_size": batcher.max_size,
                "batch_wait_ms": batcher.wait_s * 1000.0,
                "total_batches": int(getattr(backend, "total_batches", 0)),
                "total_requests": int(getattr(backend, "total_requests", 0)),
            }
        )

    async def infer(http_request: web.Request) -> web.Response:
        request_id = "unknown"
        try:
            request = validate_infer_request(unpack(await http_request.read()))
            request_id = request["request_id"]
            action, batch_size = await batcher.submit(request)
            response = make_infer_response(request_id, action, batch_size=batch_size)
            return web.Response(body=pack(response), content_type=CONTENT_TYPE)
        except ProtocolError as exc:
            payload = {
                "protocol": PROTOCOL,
                "request_id": request_id,
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            return web.Response(body=pack(payload), status=400, content_type=CONTENT_TYPE)
        except Exception as exc:
            payload = {
                "protocol": PROTOCOL,
                "request_id": request_id,
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            return web.Response(body=pack(payload), status=500, content_type=CONTENT_TYPE)

    app = web.Application(client_max_size=16 * 1024**2)
    app.router.add_get("/health", health)
    app.router.add_post("/v1/infer", infer)
    return app


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--batch-max-size", type=int, default=4)
    parser.add_argument("--batch-wait-ms", type=float, default=10.0)
    args, overrides = parser.parse_known_args()
    unsupported = [value for value in overrides if value.startswith("--")]
    if unsupported:
        parser.error(f"unrecognized arguments: {' '.join(unsupported)}")
    return args, overrides


def main() -> None:
    from model_runtime import TraceWAMBatchBackend, compose_server_config

    args, overrides = parse_args()
    cfg = compose_server_config(
        task_name=args.task_name,
        checkpoint=args.ckpt,
        dataset_stats=args.dataset_stats,
        overrides=overrides,
    )
    backend = TraceWAMBatchBackend(cfg)
    app = build_app(
        backend,
        batch_max_size=args.batch_max_size,
        batch_wait_ms=args.batch_wait_ms,
    )
    web.run_app(app, host=args.host, port=args.port, print=print)


if __name__ == "__main__":
    main()
