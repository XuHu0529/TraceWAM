"""Lightweight NumPy-over-HTTP transport for RoboCasa-GR1 policy evaluation."""

from __future__ import annotations

import base64
import json
import logging
import time
import traceback
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from typing import Any

import numpy as np

LOGGER = logging.getLogger("tracewam.robocasa_gr1.server")
_NDARRAY_TAG = "__ndarray__"


def _encode(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return {
            _NDARRAY_TAG: base64.b64encode(array.tobytes()).decode("ascii"),
            "dtype": str(array.dtype),
            "shape": list(array.shape),
        }
    if isinstance(value, dict):
        return {str(key): _encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _decode(value: Any) -> Any:
    if isinstance(value, dict):
        if _NDARRAY_TAG in value:
            raw = base64.b64decode(value[_NDARRAY_TAG])
            return np.frombuffer(raw, dtype=np.dtype(value["dtype"])).reshape(value["shape"])
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return value


def pack(payload: dict[str, Any]) -> bytes:
    return json.dumps(_encode(payload), separators=(",", ":")).encode("utf-8")


def unpack(raw: bytes | str) -> dict[str, Any]:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    result = _decode(json.loads(raw))
    if not isinstance(result, dict):
        raise TypeError(f"Expected a JSON object, got {type(result).__name__}")
    return result


class PolicyRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving /health and /act endpoints for a resident policy."""

    def _respond(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = pack(payload)
        self.send_response(status.value)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path != "/health":
            self._respond({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        self._respond(self.server.policy.health())

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/act":
            self._respond({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > 16 * 1024 * 1024:
                raise ValueError(f"Invalid request size: {content_length}")
            request = unpack(self.rfile.read(content_length))
            self._respond(self.server.policy.predict(request))
        except Exception:  # noqa: BLE001
            error = traceback.format_exc()
            LOGGER.error("Policy request failed:\n%s", error)
            self._respond({"error": error}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def log_message(self, fmt: str, *args: Any) -> None:
        LOGGER.info("HTTP %s - %s", self.address_string(), fmt % args)


class PolicyClient:
    def __init__(self, host: str, port: int, timeout: float = 600.0) -> None:
        connect_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
        self.act_url = f"http://{connect_host}:{port}/act"
        self.health_url = f"http://{connect_host}:{port}/health"
        self.timeout = float(timeout)

    @staticmethod
    def _read(url: str, *, body: bytes | None, timeout: float) -> dict[str, Any]:
        request = urllib.request.Request(
            url,
            data=body,
            method="POST" if body is not None else "GET",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return unpack(response.read())

    def health(self, timeout: float = 5.0) -> dict[str, Any]:
        return self._read(self.health_url, body=None, timeout=timeout)

    def wait_until_ready(self, timeout: float, poll_interval: float = 5.0) -> dict[str, Any]:
        started = time.monotonic()
        deadline = started + float(timeout)
        last_message = started
        while True:
            try:
                result = self.health()
                if result.get("status") == "ok":
                    return result
            except (OSError, urllib.error.URLError, ValueError):
                pass
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError(f"Policy server did not become ready: {self.health_url}")
            if now - last_message >= 30.0:
                print(f"Still waiting for {self.health_url} ({now - started:.0f}s)", flush=True)
                last_message = now
            time.sleep(float(poll_interval))

    def infer(self, payload: dict[str, Any]) -> dict[str, Any]:
        result = self._read(self.act_url, body=pack(payload), timeout=self.timeout)
        if "error" in result:
            raise RuntimeError(f"Policy server error:\n{result['error']}")
        return result
