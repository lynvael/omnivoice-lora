"""Append-only decision journal with strict validation and revision checks."""

from __future__ import annotations

import json
import math
import os
import re
import threading
from pathlib import Path
from typing import Any

from mita.audit.schema import DEFECT_CODES, VERDICTS, is_sha256, strict_json_loads, utc_now

_EVENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
MAX_DEFECT_TIME_S = 86400.0


class DecisionError(Exception):
    """Base error for decision-journal operations."""

    code = "decision_error"


class DecisionValidationError(DecisionError):
    code = "invalid_decision"


class ClipNotFoundError(DecisionError):
    code = "clip_not_found"


class RevisionConflictError(DecisionError):
    code = "revision_conflict"

    def __init__(self, current_revision: int, latest: dict[str, Any] | None) -> None:
        super().__init__(f"expected revision does not match current revision {current_revision}")
        self.current_revision = current_revision
        self.latest = latest


class EventIdConflictError(DecisionError):
    code = "event_id_conflict"


class StaleHashError(DecisionError):
    code = "stale_hash"

    def __init__(self, field: str) -> None:
        super().__init__(f"{field} does not match the clip in this run")
        self.field = field


class JournalCorruptError(DecisionError):
    code = "journal_corrupt"

    def __init__(self, line_no: int, message: str) -> None:
        super().__init__(f"decisions journal line {line_no}: {message}")
        self.line_no = line_no


def _validate_defect_time(value: Any, index: int, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DecisionValidationError(
            f"defects[{index}].{name} must be a finite number in [0, {MAX_DEFECT_TIME_S:g}]"
        )
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DecisionValidationError(
            f"defects[{index}].{name} must be a finite number in [0, {MAX_DEFECT_TIME_S:g}]"
        ) from exc
    if not math.isfinite(number) or number < 0 or number > MAX_DEFECT_TIME_S:
        raise DecisionValidationError(
            f"defects[{index}].{name} must be a finite number in [0, {MAX_DEFECT_TIME_S:g}]"
        )
    return number


def _validate_defects(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise DecisionValidationError("defects must be a list")
    result: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise DecisionValidationError(f"defects[{index}] must be an object")
        code = item.get("code")
        if code not in DEFECT_CODES:
            raise DecisionValidationError(f"defects[{index}].code must be one of {', '.join(DEFECT_CODES)}")
        start = _validate_defect_time(item.get("start_s"), index, "start_s")
        end = _validate_defect_time(item.get("end_s"), index, "end_s")
        if end < start:
            raise DecisionValidationError(f"defects[{index}].end_s must be >= start_s")
        result.append({
            "code": code,
            "start_s": round(start, 6),
            "end_s": round(end, 6),
        })
    return result


def _validate_stored_event(event: Any, line_no: int) -> dict[str, Any]:
    if not isinstance(event, dict):
        raise JournalCorruptError(line_no, "event is not a JSON object")
    event_id = event.get("event_id")
    if not isinstance(event_id, str) or not _EVENT_ID_RE.fullmatch(event_id):
        raise JournalCorruptError(line_no, "invalid event_id")
    clip_id = event.get("clip_id")
    if not isinstance(clip_id, str) or not clip_id:
        raise JournalCorruptError(line_no, "invalid clip_id")
    revision = event.get("revision")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise JournalCorruptError(line_no, "invalid revision")
    if event.get("verdict") not in VERDICTS:
        raise JournalCorruptError(line_no, "invalid verdict")
    if not is_sha256(event.get("wav_sha256")):
        raise JournalCorruptError(line_no, "invalid wav_sha256")
    text_sha = event.get("text_sha256")
    if text_sha is not None and not is_sha256(text_sha):
        raise JournalCorruptError(line_no, "invalid text_sha256")
    if not isinstance(event.get("review_id"), str) or not event["review_id"].strip():
        raise JournalCorruptError(line_no, "invalid review_id")
    if not isinstance(event.get("comment"), str):
        raise JournalCorruptError(line_no, "invalid comment")
    if not isinstance(event.get("created_at"), str) or not event["created_at"]:
        raise JournalCorruptError(line_no, "invalid created_at")
    if not isinstance(event.get("reviewer"), str):
        raise JournalCorruptError(line_no, "invalid reviewer")
    supersedes = event.get("supersedes")
    if supersedes is not None and not isinstance(supersedes, str):
        raise JournalCorruptError(line_no, "invalid supersedes")
    try:
        defects = _validate_defects(event.get("defects"))
    except DecisionValidationError as exc:
        raise JournalCorruptError(line_no, str(exc)) from exc
    stored = dict(event)
    stored["defects"] = defects
    return stored


class DecisionJournal:
    """Single-writer append-only journal stored at ``decisions.jsonl``.

    The journal is re-read (and validated) on every operation; a corrupt line is
    reported and never repaired or truncated silently. Locking is in-process
    only (``threading.Lock``): the journal is designed for one local writer at a
    time, with no cross-process file lock.
    """

    def __init__(
        self,
        path: Path,
        clips: dict[str, dict[str, Any]],
        *,
        default_reviewer: str = "local",
        max_comment_chars: int = 4000,
    ) -> None:
        self.path = path
        self.clips = clips
        self.default_reviewer = default_reviewer
        self.max_comment_chars = int(max_comment_chars)
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []
        self._by_event_id: dict[str, dict[str, Any]] = {}
        self._by_clip: dict[str, list[dict[str, Any]]] = {}
        self._refresh_locked()

    # ------------------------------------------------------------------ #
    #  Loading / state
    # ------------------------------------------------------------------ #

    def _load_locked(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            content = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise JournalCorruptError(0, f"cannot read journal: {exc}") from exc
        if content == "":
            return []
        lines = content.splitlines()
        events: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        per_clip: dict[str, list[dict[str, Any]]] = {}
        for line_no, line in enumerate(lines, start=1):
            if not line.strip():
                raise JournalCorruptError(line_no, "blank line in append-only journal")
            try:
                raw = strict_json_loads(line)
            except ValueError as exc:
                raise JournalCorruptError(line_no, f"invalid JSON: {exc}") from exc
            event = _validate_stored_event(raw, line_no)
            event_id = event["event_id"]
            if event_id in seen_ids:
                raise JournalCorruptError(line_no, f"duplicate event_id {event_id!r}")
            seen_ids.add(event_id)
            clip_history = per_clip.setdefault(event["clip_id"], [])
            expected_revision = len(clip_history) + 1
            if event["revision"] != expected_revision:
                raise JournalCorruptError(
                    line_no,
                    f"revision {event['revision']} breaks sequence for clip {event['clip_id']!r} "
                    f"(expected {expected_revision})",
                )
            expected_supersedes = clip_history[-1]["event_id"] if clip_history else None
            if event.get("supersedes") != expected_supersedes:
                raise JournalCorruptError(line_no, "supersedes does not match previous event")
            clip_history.append(event)
            events.append(event)
        return events

    def _rebuild_indices_locked(self, events: list[dict[str, Any]]) -> None:
        self._events = events
        self._by_event_id = {event["event_id"]: event for event in events}
        self._by_clip = {}
        for event in events:
            self._by_clip.setdefault(event["clip_id"], []).append(event)

    def _refresh_locked(self) -> None:
        self._rebuild_indices_locked(self._load_locked())

    def refresh(self) -> None:
        with self._lock:
            self._refresh_locked()

    # ------------------------------------------------------------------ #
    #  Validation
    # ------------------------------------------------------------------ #

    def validate_payload(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise DecisionValidationError("request body must be a JSON object")
        event_id = payload.get("event_id")
        if not isinstance(event_id, str) or not _EVENT_ID_RE.fullmatch(event_id):
            raise DecisionValidationError("event_id must be 1..128 characters of [A-Za-z0-9._:-]")
        review_id = payload.get("review_id")
        if not isinstance(review_id, str) or not review_id.strip() or len(review_id) > 256:
            raise DecisionValidationError("review_id must be a non-empty string (<=256 chars)")
        clip_id = payload.get("clip_id")
        if not isinstance(clip_id, str) or not clip_id:
            raise DecisionValidationError("clip_id must be a non-empty string")
        wav_sha256 = payload.get("wav_sha256")
        if not is_sha256(wav_sha256):
            raise DecisionValidationError("wav_sha256 must be 64 lowercase hex characters")
        text_sha256 = payload.get("text_sha256")
        if text_sha256 is not None and not is_sha256(text_sha256):
            raise DecisionValidationError("text_sha256 must be 64 lowercase hex characters or null")
        expected_revision = payload.get("expected_revision")
        if isinstance(expected_revision, bool) or not isinstance(expected_revision, int) or expected_revision < 0:
            raise DecisionValidationError("expected_revision must be an integer >= 0")
        verdict = payload.get("verdict")
        if verdict not in VERDICTS:
            raise DecisionValidationError(f"verdict must be one of {', '.join(VERDICTS)}")
        defects = _validate_defects(payload.get("defects"))
        comment = payload.get("comment", "")
        if not isinstance(comment, str):
            raise DecisionValidationError("comment must be a string")
        if len(comment) > self.max_comment_chars:
            raise DecisionValidationError(f"comment exceeds {self.max_comment_chars} characters")
        reviewer = payload.get("reviewer", self.default_reviewer)
        if not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer) > 128:
            raise DecisionValidationError("reviewer must be a non-empty string (<=128 chars)")
        return {
            "event_id": event_id,
            "review_id": review_id,
            "clip_id": clip_id,
            "wav_sha256": wav_sha256,
            "text_sha256": text_sha256,
            "expected_revision": expected_revision,
            "verdict": verdict,
            "defects": defects,
            "comment": comment,
            "reviewer": reviewer,
        }

    def _check_clip_hashes(self, payload: dict[str, Any]) -> None:
        clip = self.clips.get(payload["clip_id"])
        if clip is None:
            raise ClipNotFoundError(f"unknown clip_id {payload['clip_id']!r}")
        expected_wav = clip.get("wav_sha256") or clip.get("manifest_wav_sha256")
        if payload["wav_sha256"] != expected_wav:
            raise StaleHashError("wav_sha256")
        expected_text = clip.get("text_sha256")
        if payload["text_sha256"] != expected_text:
            raise StaleHashError("text_sha256")

    # ------------------------------------------------------------------ #
    #  Queries
    # ------------------------------------------------------------------ #

    def history(self, clip_id: str) -> list[dict[str, Any]]:
        with self._lock:
            self._refresh_locked()
            return list(self._by_clip.get(clip_id, []))

    def latest(self, clip_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._refresh_locked()
            events = self._by_clip.get(clip_id)
            return events[-1] if events else None

    def summary(self, clip_id: str) -> dict[str, Any]:
        with self._lock:
            self._refresh_locked()
            events = list(self._by_clip.get(clip_id, []))
        return {
            "clip_id": clip_id,
            "revision": events[-1]["revision"] if events else 0,
            "latest": events[-1] if events else None,
            "history": events,
        }

    def latest_by_clip(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            self._refresh_locked()
            return {clip_id: events[-1] for clip_id, events in self._by_clip.items() if events}

    def event_count(self) -> int:
        with self._lock:
            self._refresh_locked()
            return len(self._events)

    def all_events(self) -> list[dict[str, Any]]:
        with self._lock:
            self._refresh_locked()
            return [dict(event) for event in self._events]

    # ------------------------------------------------------------------ #
    #  Append
    # ------------------------------------------------------------------ #

    def append_event(self, raw_payload: Any) -> tuple[dict[str, Any], bool]:
        """Validate and append a decision; returns (event, created)."""
        payload = self.validate_payload(raw_payload)
        with self._lock:
            self._refresh_locked()
            self._check_clip_hashes(payload)
            existing = self._by_event_id.get(payload["event_id"])
            if existing is not None:
                same = (
                    existing["review_id"] == payload["review_id"]
                    and existing["clip_id"] == payload["clip_id"]
                    and existing["wav_sha256"] == payload["wav_sha256"]
                    and existing["text_sha256"] == payload["text_sha256"]
                    and existing["verdict"] == payload["verdict"]
                    and existing["defects"] == payload["defects"]
                    and existing["comment"] == payload["comment"]
                    and existing["reviewer"] == payload["reviewer"]
                    and existing["revision"] == payload["expected_revision"] + 1
                )
                if not same:
                    raise EventIdConflictError(
                        f"event_id {payload['event_id']!r} already exists with different content"
                    )
                return dict(existing), False

            clip_history = self._by_clip.get(payload["clip_id"], [])
            current_revision = clip_history[-1]["revision"] if clip_history else 0
            latest_event = clip_history[-1] if clip_history else None
            if payload["expected_revision"] != current_revision:
                raise RevisionConflictError(current_revision, dict(latest_event) if latest_event else None)

            event = {
                "event_id": payload["event_id"],
                "review_id": payload["review_id"],
                "clip_id": payload["clip_id"],
                "wav_sha256": payload["wav_sha256"],
                "text_sha256": payload["text_sha256"],
                "revision": current_revision + 1,
                "supersedes": latest_event["event_id"] if latest_event else None,
                "verdict": payload["verdict"],
                "defects": payload["defects"],
                "comment": payload["comment"],
                "created_at": utc_now(),
                "reviewer": payload["reviewer"],
            }
            line = json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n"
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with open(self.path, "ab") as handle:
                    handle.write(line.encode("utf-8"))
                    handle.flush()
                    os.fsync(handle.fileno())
            except OSError as exc:
                raise DecisionError(f"cannot append to decisions journal: {exc}") from exc
            self._events.append(event)
            self._by_event_id[event["event_id"]] = event
            self._by_clip.setdefault(event["clip_id"], []).append(event)
            return dict(event), True
