"""Checkpoint validation and training-completion checks (stdlib only)."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REQUIRED_CHECKPOINT_FILES = ("adapter_config.json", "adapter_model.safetensors")
_STEP_LINE_RE = re.compile(r"(?:^|[\r\n])Step (\d+) \|")
_CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")


class CheckpointError(ValueError):
    """Invalid checkpoint parameters or training layout."""


def expected_checkpoint_steps(steps: int, save_steps: int) -> list[int]:
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        raise CheckpointError(f"steps must be positive, got {steps!r}")
    if not isinstance(save_steps, int) or isinstance(save_steps, bool) or save_steps <= 0:
        raise CheckpointError(f"save_steps must be positive, got {save_steps!r}")
    found = set(range(save_steps, steps + 1, save_steps))
    found.add(steps)
    return sorted(found)


def checkpoint_problem(ckpt_dir: str | os.PathLike[str]) -> str | None:
    """Return why a checkpoint directory is incomplete, or None when it is usable."""
    directory = Path(ckpt_dir)
    for name in REQUIRED_CHECKPOINT_FILES:
        path = directory / name
        if not path.is_file():
            return f"missing {name}"
        if path.stat().st_size <= 0:
            return f"empty {name}"
    try:
        doc = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"invalid adapter_config.json: {exc}"
    if not isinstance(doc, dict):
        return "adapter_config.json is not an object"
    return None


def discover_checkpoints(train_dir: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """List ``checkpoint-<step>`` directories with sizes and completeness, sorted by step."""
    directory = Path(train_dir)
    if not directory.is_dir():
        return []
    result: list[dict[str, Any]] = []
    for entry in directory.iterdir():
        match = _CHECKPOINT_RE.match(entry.name)
        if not match or not entry.is_dir() or entry.is_symlink():
            continue
        step = int(match.group(1))
        if step <= 0:
            continue
        files = 0
        total = 0
        latest_mtime = 0
        for dirpath, dirnames, filenames in os.walk(entry, followlinks=False):
            dirnames.sort()
            for name in filenames:
                path = Path(dirpath) / name
                try:
                    stat = path.stat()
                except OSError:
                    continue
                files += 1
                total += stat.st_size
                latest_mtime = max(latest_mtime, stat.st_mtime_ns)
        problem = checkpoint_problem(entry)
        result.append(
            {
                "step": step,
                "path": entry,
                "files": files,
                "bytes": total,
                "mtime_ns": latest_mtime,
                "complete": problem is None,
                "reason": problem,
            }
        )
    result.sort(key=lambda item: item["step"])
    return result


def tree_bytes(path: str | os.PathLike[str]) -> int:
    """Total size of all files below ``path`` (0 when missing)."""
    root = Path(path)
    if not root.is_dir():
        return 0
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        for name in filenames:
            try:
                total += (Path(dirpath) / name).stat().st_size
            except OSError:
                continue
    return total


def parse_train_log(text: str) -> dict[str, Any]:
    """Extract step evidence from trainer output (``Step <N> |`` lines)."""
    steps: list[int] = []
    for match in _STEP_LINE_RE.finditer(text or ""):
        try:
            steps.append(int(match.group(1)))
        except ValueError:
            continue
    return {
        "steps_logged": len(steps),
        "first_step": steps[0] if steps else None,
        "last_step": steps[-1] if steps else None,
        "max_step": max(steps) if steps else None,
    }


def verify_training_completion(
    train_dir: str | os.PathLike[str],
    *,
    steps: int,
    save_steps: int,
    logging_steps: int,
    log_text: str | None = None,
    log_path: str | os.PathLike[str] | None = None,
    exit_code: int = 0,
) -> dict[str, Any]:
    """Check exit code, expected checkpoints and log horizon after the trainer exited."""
    problems: list[str] = []
    if exit_code != 0:
        problems.append(f"trainer exit code {exit_code} != 0")
    expected = expected_checkpoint_steps(steps, save_steps)
    ckpts = discover_checkpoints(train_dir)
    by_step = {item["step"]: item for item in ckpts}
    for step in expected:
        item = by_step.get(step)
        if item is None:
            problems.append(f"expected checkpoint-{step} missing")
        elif not item["complete"]:
            problems.append(f"checkpoint-{step} incomplete: {item['reason']}")
    unexpected = [step for step in sorted(by_step) if step not in expected]
    if unexpected:
        problems.append(f"unexpected checkpoint steps present: {unexpected}")
    if log_text is None and log_path is not None:
        path = Path(log_path)
        try:
            log_text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        except OSError:
            log_text = ""
    log_info = parse_train_log(log_text or "")
    if not isinstance(logging_steps, int) or isinstance(logging_steps, bool) or logging_steps <= 0:
        problems.append(f"logging_steps must be positive, got {logging_steps!r}")
    elif steps >= logging_steps:
        expected_last = (steps // logging_steps) * logging_steps
        last = log_info["last_step"]
        if last is None:
            problems.append("no 'Step <N> |' lines found in trainer log")
        elif last != expected_last:
            problems.append(f"trainer log last step {last} != expected {expected_last}")
        max_step = log_info["max_step"]
        if max_step is not None and max_step > steps:
            problems.append(f"trainer log step {max_step} exceeds configured steps {steps}")
    return {
        "ok": not problems,
        "problems": problems,
        "exit_code": exit_code,
        "expected_steps": expected,
        "checkpoints": ckpts,
        "log": log_info,
    }


def checkpoint_summary(records: list[Mapping[str, Any]]) -> dict[str, int]:
    """Totals for a ``discover_checkpoints`` result."""
    complete = [item for item in records if item.get("complete")]
    return {
        "count": len(records),
        "complete": len(complete),
        "files": sum(int(item.get("files") or 0) for item in complete),
        "bytes": sum(int(item.get("bytes") or 0) for item in complete),
    }
