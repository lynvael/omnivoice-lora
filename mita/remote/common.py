"""Small time, JSON and hashing helpers shared by the remote commands (stdlib only)."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GB = 1_000_000_000


class RemoteError(RuntimeError):
    """Base error for remote command helpers."""


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def utc_stamp(moment: datetime | None = None) -> str:
    return (moment or datetime.now(UTC)).astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def read_json(path: str | os.PathLike[str]) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RemoteError(f"cannot read JSON {path}: {exc}") from exc


def atomic_write_json(path: str | os.PathLike[str], data: Any) -> None:
    """Write JSON atomically: temp file in the same directory, fsync, then ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        last_error: Exception | None = None
        for attempt in range(10):
            try:
                os.replace(tmp, target)
                return
            except PermissionError as exc:  # Windows AV/indexer transient lock
                last_error = exc
                time.sleep(0.05 * (attempt + 1))
        raise RemoteError(f"cannot atomically replace {target}: {last_error}")
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
