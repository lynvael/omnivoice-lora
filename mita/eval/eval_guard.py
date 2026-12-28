"""Shared write-path guard for eval tools.

Every eval writer must resolve its output targets through this module before any
mkdir/unlink/rmtree/write. Write protection delegates to ``paths.protected_write_reason``:
frozen ``eval/``, read-only artifact trees (``inputs``/``derived``/``releases``), the builds
root and promoted build directories, tracked/code roots, and their ancestors are never
writable by evaluation.
"""

from __future__ import annotations

import re
from pathlib import Path

from mita import paths

_VARIANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_WINDOWS_RESERVED_RE = re.compile(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?$", re.IGNORECASE)


class EvalPathError(RuntimeError):
    """An eval output target resolves into a protected read-only location."""


def _resolve(path: str | Path) -> Path:
    candidate = Path(str(path).replace("\\", "/"))
    try:
        return candidate.resolve()
    except OSError:
        return candidate.absolute()


def validate_variant(value: object) -> str:
    """Validate a variant name as a single safe path component; return it unchanged."""
    if not isinstance(value, str) or not value:
        raise ValueError("variant must be a non-empty string")
    if value in {".", ".."} or not _VARIANT_RE.fullmatch(value) or value.endswith("."):
        raise ValueError(
            f"variant {value!r} must be a single safe path component "
            "(starts with letter/digit; only letters, digits, '.', '_', '-'; no trailing '.')"
        )
    if _WINDOWS_RESERVED_RE.match(value):
        raise ValueError(f"variant {value!r} is a Windows reserved device name")
    if Path(value).name != value or "/" in value or "\\" in value:
        raise ValueError(f"variant {value!r} must be a single safe path component")
    return value


def protected_reason(path: str | Path) -> str | None:
    """Return why ``path`` is read-only for eval output, or None when writable."""
    resolved = _resolve(path)
    reason = paths.protected_write_reason(resolved)
    if reason is None:
        return None
    eval_root = _resolve(paths.eval_root())
    if resolved == eval_root or resolved.is_relative_to(eval_root):
        return f"frozen tracked eval/ is read-only ({reason})"
    return reason


def ensure_writable(path: str | Path, *, label: str = "output") -> Path:
    """Resolve ``path`` and refuse it when it lands in a protected tree."""
    resolved = _resolve(path)
    reason = protected_reason(resolved)
    if reason is not None:
        raise EvalPathError(f"refusing to write {label} at {path} (resolved {resolved}): {reason}")
    return resolved


def ensure_within(root: str | Path, path: str | Path, *, label: str = "output") -> Path:
    """Resolve ``path`` and require it to stay inside the resolved ``root``."""
    root_resolved = _resolve(root)
    resolved = _resolve(path)
    if not resolved.is_relative_to(root_resolved):
        raise EvalPathError(f"refusing {label}: {path} resolves outside its output root {root} ({resolved})")
    return resolved
