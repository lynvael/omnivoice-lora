"""Build the deterministic listening-review queue from clip results."""

from __future__ import annotations

import random
from typing import Any

from mita.audit.schema import REVIEW_CSV_COLUMNS, severity_priority

_QUEUE2_CODES = frozenset({
    "duplicate_exact_file",
    "duplicate_exact_pcm",
    "duplicate_near",
    "duplicate_text",
})


def clip_duration(clip: dict[str, Any]) -> float | None:
    for key in ("duration_actual_s", "duration_manifest_s"):
        value = clip.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return float(value)
    return None


def effective_wav_sha256(clip: dict[str, Any]) -> str:
    value = clip.get("wav_sha256") or clip.get("manifest_wav_sha256")
    return value if isinstance(value, str) else ""


def _context(duration: float | None, start_s: float, end_s: float, pad_s: float) -> tuple[float, float]:
    context_start = max(0.0, start_s - pad_s)
    context_end = end_s + pad_s
    if duration is not None and duration > 0:
        context_end = min(duration, context_end)
    if context_end < context_start:
        context_end = context_start
    return round(context_start, 6), round(context_end, 6)


def _row(
    clip: dict[str, Any],
    *,
    review_id: str,
    queue: int,
    priority: int,
    flag_ids: list[str],
    candidate_defect: str | None,
    start_s: float,
    end_s: float,
    reason: str,
    metric: str | None,
    value: float | int | None,
    unit: str | None,
    pad_s: float,
) -> dict[str, Any]:
    duration = clip_duration(clip)
    context_start, context_end = _context(duration, float(start_s), float(end_s), pad_s)
    return {
        "review_id": review_id,
        "clip_id": clip["clip_id"],
        "wav_sha256": effective_wav_sha256(clip),
        "source": clip.get("source"),
        "split": clip.get("split"),
        "pool": clip.get("pool"),
        "queue": queue,
        "priority": priority,
        "flag_ids": flag_ids,
        "candidate_defect": candidate_defect,
        "start_s": round(float(start_s), 6),
        "end_s": round(float(end_s), 6),
        "context_start_s": context_start,
        "context_end_s": context_end,
        "reason": reason,
        "metric": metric,
        "value": value,
        "unit": unit,
        "audio": clip.get("audio"),
        "text": clip.get("text"),
    }


def _numeric_magnitude(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return abs(float(value))
    return 0.0


def build_review_queue(clips: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    """Return review rows in queue order; keys match REVIEW_CSV_COLUMNS."""
    review_cfg = config["review"]
    pad_s = float(review_cfg["context_pad_s"])
    short_limit = float(review_cfg["short_original_s"])
    long_limit = float(review_cfg["long_duration_s"])
    control_per_source = int(review_cfg["control_per_source"])
    seed = int(review_cfg["seed"])
    rows: list[dict[str, Any]] = []

    # Queue 1: technical flags sorted by severity/expressiveness + technical errors.
    queue1: list[dict[str, Any]] = []
    for clip in clips:
        duration = clip_duration(clip) or 0.0
        technical_flags = [flag for flag in clip.get("flags", []) if flag.get("check") == "technical"]
        for flag in technical_flags:
            start_s = float(flag["start_s"])
            end_s = float(flag["end_s"])
            if duration > 0:
                start_s = min(max(0.0, start_s), duration)
                end_s = min(max(start_s, end_s), duration)
            queue1.append(_row(
                clip,
                review_id=f"r1:{flag['flag_id']}",
                queue=1,
                priority=severity_priority(flag["severity"]),
                flag_ids=[flag["flag_id"]],
                candidate_defect=flag.get("candidate_defect"),
                start_s=start_s,
                end_s=end_s,
                reason=flag.get("reason") or flag.get("code") or "technical flag",
                metric=flag.get("metric"),
                value=flag.get("value"),
                unit=flag.get("unit"),
                pad_s=pad_s,
            ))
        for error in clip.get("errors", []):
            if error.get("stage") != "technical":
                continue
            code = error.get("code", "technical_error")
            queue1.append(_row(
                clip,
                review_id=f"r1:{clip['clip_id']}:error:{code}",
                queue=1,
                priority=1,
                flag_ids=[],
                candidate_defect=None,
                start_s=0.0,
                end_s=duration,
                reason=f"{code}: {error.get('message', '')}".strip(),
                metric=None,
                value=None,
                unit=None,
                pad_s=pad_s,
            ))
    queue1.sort(key=lambda item: (
        item["priority"],
        -_numeric_magnitude(item["value"]),
        item["clip_id"],
        item["start_s"],
        item["review_id"],
    ))
    rows.extend(queue1)

    # Queue 2: text / duplicate-text / long / suspicious mismatches.
    queue2: list[dict[str, Any]] = []
    for clip in clips:
        duration = clip_duration(clip)
        added_clip_item = False
        for flag in clip.get("flags", []):
            check = flag.get("check")
            code = flag.get("code")
            if check == "text" or code in _QUEUE2_CODES:
                start_s = float(flag["start_s"])
                end_s = float(flag["end_s"])
                queue2.append(_row(
                    clip,
                    review_id=f"r2:{flag['flag_id']}",
                    queue=2,
                    priority=severity_priority(flag["severity"]),
                    flag_ids=[flag["flag_id"]],
                    candidate_defect=flag.get("candidate_defect"),
                    start_s=start_s,
                    end_s=end_s,
                    reason=flag.get("reason") or code or "text flag",
                    metric=flag.get("metric"),
                    value=flag.get("value"),
                    unit=flag.get("unit"),
                    pad_s=pad_s,
                ))
                added_clip_item = True
        if not added_clip_item and duration is not None and duration >= long_limit:
            queue2.append(_row(
                clip,
                review_id=f"r2:{clip['clip_id']}:long",
                queue=2,
                priority=3,
                flag_ids=[],
                candidate_defect=None,
                start_s=0.0,
                end_s=duration,
                reason=f"long utterance: {duration:.2f} s >= {long_limit:.2f} s",
                metric="duration_s",
                value=round(duration, 6),
                unit="s",
                pad_s=pad_s,
            ))
    queue2.sort(key=lambda item: (
        item["priority"],
        -_numeric_magnitude(item["value"]),
        item["clip_id"],
        item["start_s"],
        item["review_id"],
    ))
    rows.extend(queue2)

    # Queue 3: every short original (game) clip under the limit.
    queue3: list[dict[str, Any]] = []
    for clip in clips:
        if clip.get("source") != "game":
            continue
        duration = clip_duration(clip)
        if duration is None or duration >= short_limit:
            continue
        queue3.append(_row(
            clip,
            review_id=f"r3:{clip['clip_id']}:short",
            queue=3,
            priority=3,
            flag_ids=[],
            candidate_defect=None,
            start_s=0.0,
            end_s=duration,
            reason=f"short original clip: {duration:.3f} s < {short_limit:.3f} s",
            metric="duration_s",
            value=round(duration, 6),
            unit="s",
            pad_s=pad_s,
        ))
    queue3.sort(key=lambda item: (item["value"] if isinstance(item["value"], (int, float)) else 0.0,
                                  item["clip_id"]))
    rows.extend(queue3)

    # Queue 4: stratified control sample of clean clips (no flags, no errors, all checks ok).
    candidates_by_source: dict[str, list[str]] = {}
    clip_by_id = {clip["clip_id"]: clip for clip in clips}
    for clip in clips:
        if clip.get("flags"):
            continue
        if clip.get("errors"):
            continue
        checks = clip.get("checks") or {}
        if not checks or any(check.get("status") != "ok" for check in checks.values()):
            continue
        source = clip.get("source")
        if not isinstance(source, str):
            continue
        candidates_by_source.setdefault(source, []).append(clip["clip_id"])
    rng = random.Random(seed)
    selected: list[tuple[str, str]] = []
    for source in sorted(candidates_by_source):
        ids = sorted(candidates_by_source[source])
        k = min(control_per_source, len(ids))
        chosen = rng.sample(ids, k) if k > 0 else []
        for clip_id in sorted(chosen):
            selected.append((source, clip_id))
    queue4: list[dict[str, Any]] = []
    for source, clip_id in selected:
        clip = clip_by_id[clip_id]
        duration = clip_duration(clip) or 0.0
        queue4.append(_row(
            clip,
            review_id=f"r4:{clip_id}:control",
            queue=4,
            priority=4,
            flag_ids=[],
            candidate_defect=None,
            start_s=0.0,
            end_s=duration,
            reason=f"control sample: no flags, seed={seed}, source={source}",
            metric=None,
            value=None,
            unit=None,
            pad_s=pad_s,
        ))
    rows.extend(queue4)
    # Keep only the declared CSV columns, in order.
    return [{column: row.get(column) for column in REVIEW_CSV_COLUMNS} for row in rows]
