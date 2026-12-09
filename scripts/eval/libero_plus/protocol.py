"""Versioned wire protocol shared by LIBERO-plus ENV and model processes."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import msgpack
import numpy as np


PROTOCOL = "tracewam-libero-plus-decoupled-v1"
CONTENT_TYPE = "application/x-msgpack"
OBSERVATION_KEYS = (
    "agentview_image",
    "robot0_eye_in_hand_image",
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
)


class ProtocolError(ValueError):
    """Raised when a peer sends an incompatible or malformed payload."""


def contract_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def select_observation(obs: Mapping[str, Any]) -> dict[str, np.ndarray]:
    missing = [key for key in OBSERVATION_KEYS if key not in obs]
    if missing:
        raise ProtocolError(f"LIBERO observation is missing keys: {missing}")
    return {key: np.ascontiguousarray(obs[key]) for key in OBSERVATION_KEYS}


def _default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("Object arrays are not supported by the wire protocol")
        return {
            "__ndarray__": True,
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "data": np.ascontiguousarray(value).tobytes(),
        }
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _object_hook(value: dict[str, Any]) -> Any:
    if value.get("__ndarray__") is not True:
        return value
    dtype = np.dtype(value["dtype"])
    shape = tuple(int(item) for item in value["shape"])
    array = np.frombuffer(value["data"], dtype=dtype)
    expected = int(np.prod(shape, dtype=np.int64))
    if array.size != expected:
        raise ProtocolError(
            f"Array payload size mismatch: expected {expected}, got {array.size}"
        )
    return array.reshape(shape).copy()


def pack(payload: Mapping[str, Any]) -> bytes:
    return msgpack.packb(dict(payload), default=_default, use_bin_type=True)


def unpack(payload: bytes) -> dict[str, Any]:
    value = msgpack.unpackb(
        payload,
        raw=False,
        object_hook=_object_hook,
        strict_map_key=False,
    )
    if not isinstance(value, dict):
        raise ProtocolError("Top-level payload must be a mapping")
    return value


def validate_infer_request(payload: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "protocol",
        "request_id",
        "session_id",
        "suite",
        "task_id",
        "trial_idx",
        "replan_idx",
        "instruction",
        "observation",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ProtocolError(f"Inference request is missing fields: {missing}")
    if payload["protocol"] != PROTOCOL:
        raise ProtocolError(
            f"Protocol mismatch: expected {PROTOCOL!r}, got {payload['protocol']!r}"
        )
    observation = payload["observation"]
    if not isinstance(observation, dict):
        raise ProtocolError("observation must be a mapping")
    select_observation(observation)
    normalized = dict(payload)
    normalized["request_id"] = str(payload["request_id"])
    normalized["session_id"] = str(payload["session_id"])
    normalized["suite"] = str(payload["suite"])
    normalized["task_id"] = int(payload["task_id"])
    normalized["trial_idx"] = int(payload["trial_idx"])
    normalized["replan_idx"] = int(payload["replan_idx"])
    normalized["instruction"] = str(payload["instruction"])
    normalized["observation"] = select_observation(observation)
    return normalized


def make_infer_response(
    request_id: str,
    action: np.ndarray,
    *,
    batch_size: int,
) -> dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "request_id": request_id,
        "ok": True,
        "action": np.asarray(action, dtype=np.float32),
        "batch_size": int(batch_size),
    }
