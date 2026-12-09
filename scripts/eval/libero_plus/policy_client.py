"""Synchronous action client used by one simulator process."""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from typing import Any, Mapping

import numpy as np

from protocol import CONTENT_TYPE, PROTOCOL, ProtocolError, pack, select_observation, unpack


class PolicyClient:
    def __init__(
        self,
        endpoint: str,
        *,
        timeout_s: float = 180.0,
        retries: int = 2,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.retries = int(retries)
        if self.timeout_s <= 0 or self.retries < 0:
            raise ValueError("timeout_s must be positive and retries non-negative")

    def infer(
        self,
        *,
        request_id: str,
        session_id: str,
        suite: str,
        task_id: int,
        trial_idx: int,
        replan_idx: int,
        instruction: str,
        observation: Mapping[str, Any],
    ) -> tuple[np.ndarray, int]:
        payload = {
            "protocol": PROTOCOL,
            "request_id": request_id,
            "session_id": session_id,
            "suite": suite,
            "task_id": int(task_id),
            "trial_idx": int(trial_idx),
            "replan_idx": int(replan_idx),
            "instruction": instruction,
            "observation": select_observation(observation),
        }
        body = pack(payload)
        request = urllib.request.Request(
            f"{self.endpoint}/v1/infer",
            data=body,
            method="POST",
            headers={"Content-Type": CONTENT_TYPE, "Accept": CONTENT_TYPE},
        )
        last_error: BaseException | None = None
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    reply = unpack(response.read())
                if reply.get("protocol") != PROTOCOL:
                    raise ProtocolError("Model server returned an incompatible protocol")
                if reply.get("request_id") != request_id:
                    raise ProtocolError("Model server response request_id mismatch")
                if not reply.get("ok", False):
                    raise RuntimeError(str(reply.get("error", "model inference failed")))
                action = np.asarray(reply["action"], dtype=np.float32)
                if action.ndim != 2 or action.shape[0] == 0:
                    raise ProtocolError(
                        f"Action response must be non-empty [T,D], got {action.shape}"
                    )
                return action, int(reply.get("batch_size", 1))
            except (OSError, urllib.error.HTTPError, ProtocolError, RuntimeError) as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(min(0.5 * (2**attempt), 2.0))
        raise RuntimeError(
            f"Inference request {request_id} failed after {self.retries + 1} attempts"
        ) from last_error
