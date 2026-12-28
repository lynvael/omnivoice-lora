"""Shared constants, validation helpers and canonical JSON serialization."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

CHECK_STATUSES = ("ok", "suspect", "not_applicable", "not_run", "error")
VERDICTS = ("keep", "review", "fix_text", "regenerate", "exclude_candidate")
DEFECT_CODES = ("A", "B", "F", "H")
CHECKS = ("technical", "duplicates", "text")
SEVERITIES = ("high", "medium", "low")

REVIEW_QUEUES = {
    1: "technical",
    2: "text_mismatch",
    3: "short_original",
    4: "control",
}

REVIEW_CSV_COLUMNS = (
    "review_id",
    "clip_id",
    "wav_sha256",
    "source",
    "split",
    "pool",
    "queue",
    "priority",
    "flag_ids",
    "candidate_defect",
    "start_s",
    "end_s",
    "context_start_s",
    "context_end_s",
    "reason",
    "metric",
    "value",
    "unit",
    "audio",
    "text",
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_WHITESPACE_RE = re.compile(r"\s+")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class SchemaValidationError(ValueError):
    """Invalid object shape for an audit artifact."""


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def utc_compact() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def validate_safe_id(value: Any, kind: str = "id") -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value) or ".." in value:
        raise SchemaValidationError(f"invalid {kind}: {value!r}")
    return value


def normalize_text_key(text: str) -> str:
    """Normalized text key: NFC, collapsed whitespace, casefold (keeps ё and accents)."""
    normalized = unicodedata.normalize("NFC", text)
    return _WHITESPACE_RE.sub(" ", normalized).strip().casefold()


def finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def rounded(value: float | None, digits: int = 6) -> float | None:
    number = finite_float(value)
    if number is None:
        return None
    return round(number, digits)


def to_jsonable(value: Any) -> Any:
    """Convert nested data to strict JSON types; non-finite floats become null."""
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return value.as_posix()
    if hasattr(value, "item"):
        try:
            return to_jsonable(value.item())
        except (TypeError, ValueError):
            pass
    raise SchemaValidationError(f"value is not JSON-serializable: {type(value).__name__}")


def strict_json_loads(text: str) -> Any:
    """Parse JSON rejecting NaN/Infinity constants (and huge-int ValueError passes through)."""

    def reject_constant(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant: {token}")

    return json.loads(text, parse_constant=reject_constant)


def json_dumps_line(obj: Any) -> str:
    return json.dumps(to_jsonable(obj), ensure_ascii=False, allow_nan=False)


def json_dumps_pretty(obj: Any) -> str:
    return json.dumps(to_jsonable(obj), ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def parse_json_line(line: str) -> Any:
    return json.loads(line)


def make_check(status: str, reason: str | None = None, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    if status not in CHECK_STATUSES:
        raise SchemaValidationError(f"invalid check status: {status!r}")
    return {"status": status, "reason": reason, "metrics": metrics if metrics is not None else {}}


def make_flag(
    *,
    check: str,
    code: str,
    severity: str,
    start_s: float,
    end_s: float,
    reason: str,
    metric: str | None = None,
    value: float | int | None = None,
    unit: str | None = None,
    threshold_id: str | None = None,
    threshold_value: float | None = None,
    candidate_defect: str | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if check not in CHECKS:
        raise SchemaValidationError(f"invalid check: {check!r}")
    if not isinstance(code, str) or not code:
        raise SchemaValidationError("flag code must be a non-empty string")
    if severity not in SEVERITIES:
        raise SchemaValidationError(f"invalid severity: {severity!r}")
    if candidate_defect is not None and candidate_defect not in DEFECT_CODES:
        raise SchemaValidationError(f"invalid candidate_defect: {candidate_defect!r}")
    start = float(start_s)
    end = float(end_s)
    if not math.isfinite(start) or not math.isfinite(end) or end < start:
        raise SchemaValidationError(f"invalid flag interval: {start_s!r}..{end_s!r}")
    value_out = finite_float(value) if value is not None else None
    if value_out is not None:
        value_out = round(value_out, 6)
    return {
        "flag_id": None,
        "clip_id": None,
        "check": check,
        "code": code,
        "severity": severity,
        "start_s": round(start, 6),
        "end_s": round(end, 6),
        "metric": metric,
        "value": value_out,
        "unit": unit,
        "threshold_id": threshold_id,
        "threshold_value": rounded(threshold_value),
        "reason": reason,
        "candidate_defect": candidate_defect,
        "details": to_jsonable(details or {}),
    }


def make_error(code: str, message: str, stage: str) -> dict[str, str]:
    return {"code": code, "message": message, "stage": stage}


def append_flag(clip: dict[str, Any], flag: dict[str, Any]) -> dict[str, Any]:
    """Assign a deterministic flag_id and attach the flag to a clip result."""
    flags = clip.setdefault("flags", [])
    stored = dict(flag)
    stored["clip_id"] = clip["clip_id"]
    stored["flag_id"] = f"{clip['clip_id']}:{len(flags):02d}:{stored['code']}"
    flags.append(stored)
    return stored


def severity_priority(severity: str) -> int:
    return {"high": 1, "medium": 2, "low": 3}.get(severity, 3)
