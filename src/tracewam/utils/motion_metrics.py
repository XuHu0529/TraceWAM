"""Trajectory metrics for anchor-relative LIBERO motion predictions.

The definitions follow the released mu0 evaluation code: ADE/FDE use
point-wise Euclidean distance, DTW is length-normalized, and discrete Frechet
uses the Eiter--Mannila recurrence.  TraceWAM's trace index zero is the current
anchor and is deliberately excluded from future-horizon metrics.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


METRIC_DIMS = {"uvz": (0, 1, 2), "uv": (0, 1), "depth": (2,)}


def _dtw(pred: np.ndarray, target: np.ndarray) -> float:
    n, m = len(pred), len(target)
    costs = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    costs[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            distance = np.linalg.norm(pred[i - 1] - target[j - 1])
            costs[i, j] = distance + min(
                costs[i - 1, j], costs[i, j - 1], costs[i - 1, j - 1]
            )
    return float(costs[n, m] / max(n, 1))


def _discrete_frechet(pred: np.ndarray, target: np.ndarray) -> float:
    n, m = len(pred), len(target)
    costs = np.empty((n, m), dtype=np.float64)
    for i in range(n):
        for j in range(m):
            distance = np.linalg.norm(pred[i] - target[j])
            if i == 0 and j == 0:
                previous = distance
            elif i == 0:
                previous = max(distance, costs[i, j - 1])
            elif j == 0:
                previous = max(distance, costs[i - 1, j])
            else:
                previous = max(
                    distance,
                    min(costs[i - 1, j], costs[i, j - 1], costs[i - 1, j - 1]),
                )
            costs[i, j] = previous
    return float(costs[-1, -1])


def evaluate_motion_trajectories(
    predicted_motion: np.ndarray,
    target_motion: np.ndarray,
    valid: np.ndarray,
    query_padding_mask: np.ndarray,
    *,
    horizons: Iterable[int] = (8, 16, 32),
    moving_uv_threshold: float | None = 1e-3,
) -> dict:
    """Evaluate replan trajectories with shapes ``[R,Q,T,3]``.

    ``target_motion`` and ``predicted_motion`` are anchor-relative normalized
    UVD. A query is included only when it is not padded and has at least one
    valid future point. When ``moving_uv_threshold`` is not ``None``, it must
    additionally exceed that maximum valid UV displacement; ``None`` matches
    mu0's standard all-valid-trajectory ADE/FDE protocol. Results retain sums
    and counts so episode JSONs can be merged exactly during resume and
    multi-task summarization.
    """
    pred = np.asarray(predicted_motion, dtype=np.float32)
    target = np.asarray(target_motion, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    padding = np.asarray(query_padding_mask, dtype=bool)
    if pred.shape != target.shape or pred.ndim != 4 or pred.shape[-1] != 3:
        raise ValueError(
            f"Expected aligned [R,Q,T,3] prediction/target, got {pred.shape}/{target.shape}."
        )
    if valid.shape != pred.shape[:-1] or padding.shape != pred.shape[:2]:
        raise ValueError(
            f"Mask mismatch for motion arrays: valid={valid.shape}, padding={padding.shape}."
        )

    finite = np.isfinite(pred).all(-1) & np.isfinite(target).all(-1)
    valid = valid & finite
    output = {
        "format": "tracewam-motion-metrics-v1",
        "moving_uv_threshold": (
            None
            if moving_uv_threshold is None
            else float(moving_uv_threshold)
        ),
        "horizons": {},
    }
    max_future = pred.shape[2] - 1
    for requested_horizon in horizons:
        horizon = min(int(requested_horizon), max_future)
        if horizon <= 0:
            continue
        time_slice = slice(1, horizon + 1)
        pred_h = pred[:, :, time_slice]
        target_h = target[:, :, time_slice]
        valid_h = valid[:, :, time_slice]
        uv_displacement = np.linalg.norm(target_h[..., :2], axis=-1)
        moving = np.max(np.where(valid_h, uv_displacement, 0.0), axis=-1)
        usable = (~padding) & valid_h.any(-1)
        if moving_uv_threshold is not None:
            usable &= moving > float(moving_uv_threshold)

        horizon_result = {}
        for dimension, indices in METRIC_DIMS.items():
            sums = {"ade": 0.0, "fde": 0.0, "dtw": 0.0, "frechet": 0.0}
            count = 0
            for replan_idx, query_idx in np.argwhere(usable):
                trajectory_valid = valid_h[replan_idx, query_idx]
                p = pred_h[replan_idx, query_idx][trajectory_valid][:, indices]
                g = target_h[replan_idx, query_idx][trajectory_valid][:, indices]
                distances = np.linalg.norm(p - g, axis=-1)
                sums["ade"] += float(distances.mean())
                sums["fde"] += float(distances[-1])
                sums["dtw"] += _dtw(p, g)
                sums["frechet"] += _discrete_frechet(p, g)
                count += 1
            horizon_result[dimension] = {
                name: {
                    "value": (float(total / count) if count else None),
                    "sum": float(total),
                    "count": int(count),
                }
                for name, total in sums.items()
            }
        output["horizons"][str(horizon)] = horizon_result
    return output


def merge_motion_metric_summaries(summaries: Iterable[dict]) -> dict | None:
    summaries = [summary for summary in summaries if summary]
    if not summaries:
        return None
    merged = {
        "format": "tracewam-motion-metrics-v1",
        "moving_uv_threshold": summaries[0].get("moving_uv_threshold"),
        "horizons": {},
    }
    for summary in summaries:
        if summary.get("format") != merged["format"]:
            raise ValueError(f"Unsupported motion metric format: {summary.get('format')!r}")
        if summary.get("moving_uv_threshold") != merged["moving_uv_threshold"]:
            raise ValueError("Cannot merge motion metrics with different moving thresholds.")
        for horizon, dimension_results in summary["horizons"].items():
            merged_horizon = merged["horizons"].setdefault(horizon, {})
            for dimension, metrics in dimension_results.items():
                merged_dimension = merged_horizon.setdefault(dimension, {})
                for name, metric in metrics.items():
                    accumulator = merged_dimension.setdefault(
                        name, {"value": None, "sum": 0.0, "count": 0}
                    )
                    accumulator["sum"] += float(metric["sum"])
                    accumulator["count"] += int(metric["count"])
    for dimension_results in merged["horizons"].values():
        for metrics in dimension_results.values():
            for metric in metrics.values():
                if metric["count"]:
                    metric["value"] = float(metric["sum"] / metric["count"])
    return merged
