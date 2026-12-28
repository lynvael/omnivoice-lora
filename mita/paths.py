"""Single source of truth for repository and artifact root paths.

Every default artifact path in the ``mita`` package resolves through this module.
Generated local data lives under the ignored ``artifacts/`` root; git-tracked
frozen ``eval/``, ``vendor/``, ``configs/`` and ``.venv/`` stay at the repository
root.

Importing this module has no side effects: it reads no environment, performs no
filesystem access beyond resolving ``__file__``, and creates or scans nothing.
The release pointer is read lazily only by the ``current_*`` accessors.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_BUILD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_WINDOWS_RESERVED_RE = re.compile(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?$", re.IGNORECASE)
RELEASE_SCHEMA_VERSION = 1

_LEGACY_DATA_TARGETS: dict[str, tuple[str, ...]] = {
    "raw": ("inputs", "raw"),
    "dataset": ("inputs", "dataset"),
    "expressive": ("inputs", "expressive"),
    "distil": ("inputs", "distil"),
    "eval": ("inputs", "eval"),
    "omni": ("derived", "omni"),
    "omni_v2": ("derived", "omni_v2"),
    "piper": ("derived", "piper"),
}

_PROTECTED_PROJECT_DIRS = (
    "eval",
    "configs",
    "mita",
    "docs",
    "scripts",
    "requirements",
    "tests",
    ".git",
    ".venv",
    "vendor",
)
_PROTECTED_ROOT_FILES = (
    ".gitattributes",
    ".gitignore",
    ".python-version",
    "MEMORY.md",
    "README.md",
    "pyproject.toml",
    "pyrightconfig.json",
    "uv.lock",
)
_READ_ONLY_ARTIFACT_TREES = ("inputs", "derived", "releases")
_SECRET_NAME_RE = re.compile(
    r"(?:\.env(?:rc|\..*)?|.*\.pem|.*\.key|.*\.p12|.*\.pfx|.*\.secret|"
    r".*credentials.*|.*id_rsa.*|.*id_ed25519.*)",
    re.IGNORECASE,
)


def _is_secret_name(name: str) -> bool:
    return _SECRET_NAME_RE.fullmatch(name) is not None


def _secret_path_reason(target_abs: Path, root: Path, raw_target: Path) -> str | None:
    if target_abs.is_relative_to(root):
        for part in target_abs.relative_to(root).parts:
            if _is_secret_name(part):
                return f"target {target_abs} has secret-protected path component {part!r} inside the repository"
    parent = raw_target.parent.resolve()
    if parent.is_relative_to(root) and _is_secret_name(raw_target.name):
        return f"target {target_abs} has secret-protected path name {raw_target.name!r} inside the repository"
    return None


class ReleasePointerError(RuntimeError):
    """The release pointer ``artifacts/releases/current.json`` is missing or invalid."""


def repo_root() -> Path:
    return REPO_ROOT


def artifacts_root() -> Path:
    return REPO_ROOT / "artifacts"


def inputs_root() -> Path:
    return artifacts_root() / "inputs"


def derived_root() -> Path:
    return artifacts_root() / "derived"


def legacy_artifact_path(path: str | Path) -> Path | None:
    """Map a legacy repo-root ``data/...`` path to its ``artifacts/`` location without touching disk.

    Relative paths resolve against the repository root, not the current working directory.
    Returns ``None`` for unmapped paths or paths that escape the repository root.
    """
    candidate = Path(str(path).replace("\\", "/"))
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    try:
        relative = candidate.resolve().relative_to(REPO_ROOT.resolve())
    except (OSError, ValueError):
        return None
    parts = relative.parts
    if len(parts) < 2 or parts[0] != "data":
        return None
    target = _LEGACY_DATA_TARGETS.get(parts[1])
    if target is None:
        return None
    return artifacts_root().joinpath(*target, *parts[2:])


def resolve_artifact_file(path: str | Path) -> Path:
    """Return the path to read for an artifact reference, applying the legacy ``data/`` mapping.

    An existing path is returned as given; otherwise a legacy repo-root path is mapped to the
    ``artifacts/`` layout when that file exists. If neither exists, the original ``Path`` is
    returned so the caller reports the path recorded in the reference.
    """
    original = Path(path)
    if original.is_file():
        return original
    mapped = legacy_artifact_path(path)
    if mapped is not None and mapped.is_file():
        return mapped
    return original


def runs_root() -> Path:
    return artifacts_root() / "runs"


def builds_root() -> Path:
    return artifacts_root() / "models"


def releases_root() -> Path:
    return artifacts_root() / "releases"


def cache_root() -> Path:
    return artifacts_root() / "cache"


def scratch_root() -> Path:
    return artifacts_root() / "scratch"


def logs_root() -> Path:
    return artifacts_root() / "logs"


def eval_root() -> Path:
    return REPO_ROOT / "eval"


def eval_outputs_root() -> Path:
    return runs_root() / "eval"


def vendor_root() -> Path:
    return REPO_ROOT / "vendor"


def configs_root() -> Path:
    return REPO_ROOT / "configs"


def venv_root() -> Path:
    return REPO_ROOT / ".venv"


def validate_build_id(value: object) -> str:
    """Validate a build id as a single safe path component; return it unchanged."""
    if not isinstance(value, str) or not value:
        raise ValueError("build_id must be a non-empty string")
    if value in {".", ".."} or not _BUILD_ID_RE.fullmatch(value) or value.endswith("."):
        raise ValueError(
            f"build_id {value!r} must be a single safe path component "
            "(starts with letter/digit; only letters, digits, '.', '_', '-'; no trailing '.')"
        )
    if _WINDOWS_RESERVED_RE.match(value):
        raise ValueError(f"build_id {value!r} is a Windows reserved device name")
    if Path(value).name != value:
        raise ValueError(f"build_id {value!r} must be a single safe path component")
    return value


def current_release_path() -> Path:
    return releases_root() / "current.json"


def _load_current_release() -> dict:
    path = current_release_path()
    if not path.is_file():
        raise ReleasePointerError(f"release pointer missing: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReleasePointerError(f"release pointer invalid: {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ReleasePointerError(f"release pointer invalid: {path}: expected a JSON object")
    if doc.get("schema_version") != RELEASE_SCHEMA_VERSION:
        raise ReleasePointerError(
            f"release pointer invalid: {path}: unsupported schema_version {doc.get('schema_version')!r}"
        )
    try:
        validate_build_id(doc.get("build_id"))
    except ValueError as exc:
        raise ReleasePointerError(f"release pointer invalid: {path}: {exc}") from exc
    return doc


def promoted_build_ids() -> set[str]:
    """Build ids referenced by any release record (or the current pointer) under releases_root.

    A promoted build must not be modified in place: rebuild a new build id instead. Unreadable or
    malformed release files are ignored here (the current pointer has its own strict loader).
    """
    root = releases_root()
    if not root.is_dir():
        return set()
    ids: set[str] = set()
    for path in sorted(root.glob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(doc, dict):
            continue
        try:
            ids.add(validate_build_id(doc.get("build_id")))
        except ValueError:
            continue
    return ids


def promoted_build_paths() -> tuple[Path, ...]:
    """Resolved directories of every promoted build under builds_root."""
    root = builds_root().resolve()
    return tuple((root / build_id).resolve() for build_id in sorted(promoted_build_ids()))


def paths_overlap(a: str | Path, b: str | Path) -> bool:
    """True when two paths are equal, one is inside the other, or one is an ancestor of the other."""
    pa = Path(a).resolve()
    pb = Path(b).resolve()
    return pa == pb or pa.is_relative_to(pb) or pb.is_relative_to(pa)


def protected_write_reason(target: str | Path, *, extra: tuple[str | Path, ...] | list[str | Path] = ()) -> str | None:
    """Why ``target`` is not a safe write destination, or None when writing there is allowed.

    Refuses the repository root and its ancestors, secret-file paths inside the repository
    (``.env``, ``.env.*``, ``.envrc``, ``*.pem``, ``*.key``, ``*.p12``, ``*.pfx``, ``*.secret``,
    ``*credentials*``, ``*id_rsa*``, ``*id_ed25519*``), protected project trees and root files,
    read-only artifact trees (inputs/derived/releases), the builds root itself, every promoted
    build directory, and any caller-supplied ``extra`` protected path. Overlap means equal,
    inside, or ancestor after resolving symlinks and Windows case. Temporary, scratch, logs,
    runs, and unpromoted build directories remain allowed unless supplied via ``extra``.
    """
    target_abs = Path(target).resolve()
    root = repo_root().resolve()
    if target_abs == root or root.is_relative_to(target_abs):
        return f"target {target_abs} is or contains the repository root {root}"
    secret_reason = _secret_path_reason(target_abs, root, Path(target))
    if secret_reason:
        return secret_reason
    builds = builds_root().resolve()
    if target_abs == builds:
        return f"target {target_abs} is the builds root {builds}"
    for name in _PROTECTED_PROJECT_DIRS:
        area = (root / name).resolve()
        if paths_overlap(target_abs, area):
            return f"target {target_abs} overlaps protected project area {area}"
    for name in _PROTECTED_ROOT_FILES:
        area = (root / name).resolve()
        if paths_overlap(target_abs, area):
            return f"target {target_abs} overlaps protected root file {area}"
    for name in _READ_ONLY_ARTIFACT_TREES:
        area = (artifacts_root() / name).resolve()
        if paths_overlap(target_abs, area):
            return f"target {target_abs} overlaps read-only artifact tree {area}"
    for build_dir in promoted_build_paths():
        if paths_overlap(target_abs, build_dir):
            build_id = build_dir.name
            return (
                f"target {target_abs} overlaps promoted build {build_id!r} ({build_dir}) — "
                "use a new build ID instead"
            )
    for item in extra:
        item_abs = Path(item).resolve()
        if paths_overlap(target_abs, item_abs):
            return f"target {target_abs} overlaps protected path {item_abs}"
    return None


def current_build_id() -> str:
    return _load_current_release()["build_id"]


def current_build_root() -> Path:
    return builds_root() / current_build_id()


def current_full_model_dir() -> Path:
    return current_build_root() / "models"


def current_pruned_model_dir() -> Path:
    return current_build_root() / "models_compact_pruned"


def current_gguf_dir() -> Path:
    return current_build_root() / "models_gguf"


def current_package_dir() -> Path:
    return current_build_root() / "build"
