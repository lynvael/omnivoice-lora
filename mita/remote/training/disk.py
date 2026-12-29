"""Disk forecast helpers for training precheck and the runtime disk guard (stdlib only)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

GB = 1_000_000_000
DISK_RESERVE_BYTES = 50 * GB
EVAL_FORECAST_BYTES = 6 * GB
DEFAULT_CHECKPOINT_ESTIMATE_BYTES = int(3.25 * GB)
DISK_POLL_SECONDS = 45.0


def disk_free_bytes(path: str | Path) -> int:
    target = str(path)
    statvfs = getattr(os, "statvfs", None)
    if statvfs is not None:
        stat = statvfs(target)
        return int(stat.f_bavail * (stat.f_frsize or stat.f_bsize))
    return int(shutil.disk_usage(target).free)


def experiment_forecast_bytes(
    expected_checkpoints: int,
    *,
    eval_bytes: int = EVAL_FORECAST_BYTES,
    checkpoint_bytes: int = DEFAULT_CHECKPOINT_ESTIMATE_BYTES,
) -> int:
    return max(0, int(expected_checkpoints)) * int(checkpoint_bytes) + int(eval_bytes)


def precheck_disk(
    free_bytes: int,
    expected_checkpoints: int,
    *,
    eval_bytes: int = EVAL_FORECAST_BYTES,
    reserve_bytes: int = DISK_RESERVE_BYTES,
) -> dict[str, Any]:
    forecast = experiment_forecast_bytes(expected_checkpoints, eval_bytes=eval_bytes)
    projected_free = free_bytes - forecast
    ok = free_bytes >= reserve_bytes and projected_free >= reserve_bytes
    reason = None
    if not ok:
        reason = (
            f"free {free_bytes / GB:.1f} GB, experiment forecast {forecast / GB:.1f} GB, "
            f"reserve {reserve_bytes / GB:.0f} GB, projected free {projected_free / GB:.1f} GB"
        )
    return {
        "ok": ok,
        "phase": "precheck",
        "free_bytes": int(free_bytes),
        "forecast_bytes": int(forecast),
        "reserve_bytes": int(reserve_bytes),
        "eval_bytes": int(eval_bytes),
        "projected_free_bytes": int(projected_free),
        "reason": reason,
    }


def disk_guard_decision(
    free_bytes: int,
    checkpoint_bytes: int,
    completed_count: int,
    expected_count: int,
    *,
    eval_bytes: int = EVAL_FORECAST_BYTES,
    reserve_bytes: int = DISK_RESERVE_BYTES,
    default_checkpoint_bytes: int = DEFAULT_CHECKPOINT_ESTIMATE_BYTES,
) -> dict[str, Any]:
    if completed_count > 0:
        avg = max(1, checkpoint_bytes) / completed_count
    else:
        avg = float(default_checkpoint_bytes)
    remaining = max(0, expected_count - completed_count)
    growth = remaining * avg + eval_bytes
    projected_free = free_bytes - growth
    reasons: list[str] = []
    if free_bytes < reserve_bytes:
        reasons.append(f"free {free_bytes / GB:.1f} GB below reserve {reserve_bytes / GB:.0f} GB")
    if projected_free < reserve_bytes:
        reasons.append(
            f"projected free {projected_free / GB:.1f} GB after remaining growth {growth / GB:.1f} GB "
            f"falls below reserve {reserve_bytes / GB:.0f} GB"
        )
    return {
        "ok": not reasons,
        "phase": "training",
        "free_bytes": int(free_bytes),
        "checkpoint_bytes": int(checkpoint_bytes),
        "completed": int(completed_count),
        "expected": int(expected_count),
        "avg_checkpoint_bytes": int(avg),
        "remaining_growth_bytes": int(growth),
        "projected_free_bytes": int(projected_free),
        "reserve_bytes": int(reserve_bytes),
        "eval_bytes": int(eval_bytes),
        "reason": "; ".join(reasons) if reasons else None,
    }
