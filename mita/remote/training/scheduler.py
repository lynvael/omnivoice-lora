"""Scheduler planning and LR-curve checks ported from the preflight module (stdlib only)."""

from __future__ import annotations

import math
from typing import Any


def cfg_get(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj[key]
    return getattr(obj, key)


def scheduler_plan(cfg: Any) -> dict[str, Any]:
    """Replicate ``OmniTrainer.create_optimizer_and_scheduler`` warmup/horizon arithmetic."""
    steps = int(cfg_get(cfg, "steps"))
    warmup_type = str(cfg_get(cfg, "warmup_type"))
    warmup_ratio = float(cfg_get(cfg, "warmup_ratio"))
    configured_warmup_steps = int(cfg_get(cfg, "warmup_steps"))
    declared_scheduler = str(cfg_get(cfg, "lr_scheduler_type"))
    if warmup_type == "ratio":
        warmup_steps = math.ceil(steps * warmup_ratio)
        warmup_source = "ceil(steps * warmup_ratio)"
    else:
        warmup_steps = configured_warmup_steps
        warmup_source = "warmup_steps (warmup_type != 'ratio')"
    actual_scheduler = "constant" if declared_scheduler == "constant" else "cosine"
    cosine_horizon = None if actual_scheduler == "constant" else steps
    problems: list[str] = []
    if steps <= 0:
        problems.append(f"steps must be positive, got {steps}")
    if warmup_steps < 0:
        problems.append(f"effective warmup steps must be non-negative, got {warmup_steps}")
    if warmup_steps > steps:
        problems.append(f"effective warmup steps {warmup_steps} exceed steps horizon {steps}")
    if declared_scheduler not in ("cosine", "constant"):
        problems.append(
            f"lr_scheduler_type {declared_scheduler!r} is not cosine/constant; "
            f"trainer would silently use {actual_scheduler!r}"
        )
    return {
        "ok": not problems,
        "problems": problems,
        "lr_scheduler_type": declared_scheduler,
        "actual_scheduler": actual_scheduler,
        "steps": steps,
        "cosine_horizon_steps": cosine_horizon,
        "warmup_type": warmup_type,
        "warmup_ratio": warmup_ratio,
        "warmup_ratio_source": warmup_source if warmup_type == "ratio" else None,
        "configured_warmup_steps": configured_warmup_steps,
        "warmup_steps_effective": warmup_steps,
    }


def scheduler_checkpoints(plan: dict[str, Any]) -> tuple[int, ...]:
    warmup = int(plan["warmup_steps_effective"])
    steps = int(plan["steps"])
    points = {1, steps, steps + 1}
    if warmup > 0:
        points.add(max(1, warmup // 2))
        points.add(warmup)
        points.add(warmup + 1)
    return tuple(sorted(p for p in points if p > 0))


def expected_scheduler_lr(base_lr: float, step: int, plan: dict[str, Any]) -> float:
    warmup = int(plan["warmup_steps_effective"])
    horizon = int(plan["steps"])
    scheduler_type = str(plan.get("actual_scheduler", "cosine"))
    if warmup > 0 and step < warmup:
        return base_lr * step / warmup
    if scheduler_type == "constant":
        return base_lr
    progress = (step - warmup) / max(1, horizon - warmup)
    return base_lr * max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def expected_scheduler_observation(base_lr: float, plan: dict[str, Any]) -> dict[str, Any]:
    points = scheduler_checkpoints(plan)
    lrs = {str(step): expected_scheduler_lr(base_lr, step, plan) for step in points}
    max_step = max(points)
    return {
        "initial_lr": expected_scheduler_lr(base_lr, 0, plan),
        "lrs_by_step": lrs,
        "steps_stepped": max_step,
        "last_epoch": max_step,
    }


def observe_scheduler(scheduler: Any, plan: dict[str, Any]) -> dict[str, Any]:
    points = scheduler_checkpoints(plan)
    max_step = max(points)
    point_set = set(points)
    lrs: dict[str, float] = {}
    initial = float(scheduler.get_last_lr()[0])
    for step in range(1, max_step + 1):
        scheduler.step()
        if step in point_set:
            lrs[str(step)] = float(scheduler.get_last_lr()[0])
    return {
        "initial_lr": initial,
        "lrs_by_step": lrs,
        "steps_stepped": max_step,
        "last_epoch": int(getattr(scheduler, "last_epoch", -1)),
    }
