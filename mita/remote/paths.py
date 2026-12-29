"""Server layout, run paths and path validation for the ``work-ai`` deployment (stdlib only).

All server paths live under the server root (``/deploy/train``) except the
allowlisted external paths: ``~/.local/bin/uv`` (execute) and
``~/.cache/huggingface`` (read-only). ``~/.local/bin/python3.12`` is always
refused; managed Python lives under ``<root>/.runtime/python``.
"""

from __future__ import annotations

import os
import posixpath
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from mita import paths as project_paths

DEFAULT_HOST = "work-ai"
DEFAULT_ROOT = PurePosixPath("/deploy/train")
PROJECT_SUBDIR = "omnivoice"
RUNTIME_SUBDIR = ".runtime"

EXTERNAL_UV = "~/.local/bin/uv"
EXTERNAL_HF_CACHE_READONLY = "~/.cache/huggingface"
FORBIDDEN_EXTERNAL_PYTHON = "~/.local/bin/python3.12"
ALLOWED_EXTERNAL_PATHS: dict[str, str] = {
    EXTERNAL_UV: "execute",
    EXTERNAL_HF_CACHE_READONLY: "read-only",
}
FORBIDDEN_EXTERNAL_PATHS: tuple[str, ...] = (FORBIDDEN_EXTERNAL_PYTHON,)

RUN_JSON = "run.json"
CONFIG_JSON = "config.json"
DATA_CONFIG_JSON = "data_config.json"
DATA_LST = "data.lst"
TRAIN_RESULT_JSON = "train.result.json"
EVAL_RESULT_JSON = "eval.result.json"
EXPORTS_JSON = "exports.json"

_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]*$")
_REMOTE_PATH_RE = re.compile(r"^[A-Za-z0-9._/@+-]+$")
# MSYS2 bash rewrites POSIX arguments like /deploy/train into <drive>:/msys64/deploy/train.
_MSYS_MOUNT_RE = re.compile(
    r"^[A-Za-z]:/(?:msys64|msys32|msys|Program Files/Git)(?=/|$)",
    re.IGNORECASE,
)
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_CONFIG_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.json$")
_INVALID_NAME_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_RUN_ID = 160


class PathError(ValueError):
    """An unsafe, malformed or escaping path or identifier."""


@dataclass(frozen=True)
class ServerLayout:
    root: PurePosixPath
    project: PurePosixPath
    runtime: PurePosixPath
    project_venv: PurePosixPath
    project_python: PurePosixPath
    vendor: PurePosixPath
    vendor_venv: PurePosixPath
    vendor_python: PurePosixPath
    eval_v2: PurePosixPath
    eval_v2_venv: PurePosixPath
    eval_v2_python: PurePosixPath
    eval_v2_models: PurePosixPath
    managed_python: PurePosixPath
    managed_python_bin: PurePosixPath
    hf_home: PurePosixPath
    hf_hub_cache: PurePosixPath
    hf_datasets_cache: PurePosixPath
    torch_home: PurePosixPath
    runtime_dirs: tuple[PurePosixPath, ...]
    project_dirs: tuple[PurePosixPath, ...]


def normalize_root(root: str | os.PathLike[str] | PurePosixPath = DEFAULT_ROOT) -> PurePosixPath:
    """Return a clean absolute POSIX server root (reject relative paths, ``..`` and ``/``)."""
    if isinstance(root, PurePosixPath):
        raw = root.as_posix()
    elif isinstance(root, Path):
        raw = root.as_posix()
    else:
        raw = str(root)
    raw = raw.replace("\\", "/")
    mount = _MSYS_MOUNT_RE.match(raw)
    if mount:
        raw = raw[mount.end() :] or "/"
    if raw.startswith("//"):
        raw = "/" + raw.lstrip("/")
    if not raw.startswith("/"):
        raise PathError(f"server root must be an absolute POSIX path: {root!r}")
    if "\x00" in raw or "\r" in raw or "\n" in raw:
        raise PathError(f"server root contains control characters: {root!r}")
    if ".." in PurePosixPath(raw).parts:
        raise PathError(f"server root must not contain '..': {root!r}")
    norm = posixpath.normpath(raw)
    if norm == "/":
        raise PathError("server root must not be '/'")
    if not _REMOTE_PATH_RE.fullmatch(norm):
        raise PathError(f"server root contains unsafe characters: {root!r}")
    return PurePosixPath(norm)


def server_layout(root: str | os.PathLike[str] | PurePosixPath = DEFAULT_ROOT) -> ServerLayout:
    base = normalize_root(root)
    runtime = base / RUNTIME_SUBDIR
    project = base / PROJECT_SUBDIR
    project_venv = project / ".venv"
    vendor = project / "vendor" / "OmniVoice"
    vendor_venv = vendor / ".venv"
    eval_v2 = project / "artifacts" / "cache" / "eval_v2"
    eval_v2_venv = eval_v2 / ".venv"
    hf_home = project / "artifacts" / "cache" / "hf"
    artifacts = project / "artifacts"
    cache = artifacts / "cache"
    runs = artifacts / "runs"
    inputs = artifacts / "inputs"
    uv = runtime / "uv"
    xdg = runtime / "xdg"
    torch = runtime / "torch"
    runtime_dirs = (
        runtime / "home",
        runtime / "python",
        runtime / "python" / "bin",
        uv, uv / "cache", uv / "tools", uv / "tools" / "bin",
        runtime / "pip", runtime / "pip" / "cache",
        runtime / "tmp",
        xdg, xdg / "cache", xdg / "config", xdg / "data", xdg / "state",
        runtime / "cuda", runtime / "triton",
        torch, torch / "extensions", torch / "inductor",
        runtime / "matplotlib", runtime / "numba", runtime / "pycache", runtime / "locks",
    )
    project_dirs = (
        project, project / "mita", project / "configs", project / "eval",
        project / "requirements", project / "scripts",
        project / "vendor", vendor, project / "vendor" / "eval_models",
        artifacts, inputs, inputs / "raw", inputs / "dataset", inputs / "eval",
        artifacts / "derived", artifacts / "derived" / "omni",
        cache, hf_home, hf_home / "hub", hf_home / "datasets", hf_home / "xet", hf_home / "assets",
        cache / "torch", eval_v2, eval_v2_venv, eval_v2 / "models",
        runs, runs / "data_quality", runs / "data_quality" / "20261227T182906Z-derived",
        runs / "experiments", runs / "train", runs / "eval",
        artifacts / "logs",
    )
    return ServerLayout(
        root=base,
        project=project,
        runtime=runtime,
        project_venv=project_venv,
        project_python=project_venv / "bin" / "python",
        vendor=vendor,
        vendor_venv=vendor_venv,
        vendor_python=vendor_venv / "bin" / "python",
        eval_v2=eval_v2,
        eval_v2_venv=eval_v2_venv,
        eval_v2_python=eval_v2_venv / "bin" / "python",
        eval_v2_models=eval_v2 / "models",
        managed_python=runtime / "python",
        managed_python_bin=runtime / "python" / "bin",
        hf_home=hf_home,
        hf_hub_cache=hf_home / "hub",
        hf_datasets_cache=hf_home / "datasets",
        torch_home=project / "artifacts" / "cache" / "torch",
        runtime_dirs=runtime_dirs,
        project_dirs=project_dirs,
    )


def validate_host(host: str) -> str:
    if not isinstance(host, str) or not _HOST_RE.fullmatch(host):
        raise PathError(f"invalid ssh host: {host!r}")
    return host


def validate_run_id(value: Any, label: str = "run-id") -> str:
    if not isinstance(value, str) or not value:
        raise PathError(f"{label} must be a non-empty string")
    if value in {".", ".."} or not _RUN_ID_RE.fullmatch(value) or value.endswith("."):
        raise PathError(f"{label} {value!r} must be a single safe path component")
    if "/" in value or "\\" in value or Path(value).name != value or len(value) > _MAX_RUN_ID:
        raise PathError(f"{label} {value!r} must be a single safe path component of at most {_MAX_RUN_ID} chars")
    return value


def new_run_id(
    config_path: str | os.PathLike[str],
    steps: int,
    *,
    now: datetime | None = None,
    existing: tuple[str, ...] | list[str] = (),
) -> str:
    """Build ``<config-stem>-<steps>-<UTC stamp>`` from a training config path."""
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        raise PathError(f"steps must be a positive integer, got {steps!r}")
    name = PurePosixPath(str(config_path).replace("\\", "/")).name
    name = name.removesuffix(".json").removeprefix("train_config_")
    stem = _INVALID_NAME_CHARS_RE.sub("_", name).strip("._-") or "run"
    stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = f"-{steps}-{stamp}"
    stem = stem[: _MAX_RUN_ID - len(suffix)].rstrip("._-") or "run"
    run_id = validate_run_id(f"{stem}{suffix}")
    if run_id in existing:
        raise PathError(f"run id collision: {run_id} already exists; retry in a second")
    return run_id


def posix_within(
    root: str | os.PathLike[str] | PurePosixPath,
    path: str | os.PathLike[str] | PurePosixPath,
    *,
    allow_equal: bool = True,
) -> PurePosixPath:
    """Normalize a POSIX server path and require it to stay under ``root``."""
    root_pure = normalize_root(root)
    if isinstance(path, PurePosixPath):
        raw = path.as_posix()
    elif isinstance(path, Path):
        raw = path.as_posix()
    else:
        raw = str(path)
    if not raw:
        raise PathError("empty remote path")
    if "\x00" in raw or "\r" in raw or "\n" in raw:
        raise PathError(f"remote path contains control characters: {raw!r}")
    if "\\" in raw:
        raise PathError(f"remote path must be POSIX (backslash found): {raw!r}")
    if not raw.startswith("/"):
        raw = posixpath.join(root_pure.as_posix(), raw)
    if not _REMOTE_PATH_RE.fullmatch(raw):
        raise PathError(f"remote path contains unsafe characters: {raw!r}")
    normalized = posixpath.normpath(raw)
    if normalized.startswith("//"):
        normalized = "/" + normalized.lstrip("/")
    candidate = PurePosixPath(normalized)
    if not candidate.is_relative_to(root_pure):
        raise PathError(f"remote path {path!s} escapes allowed root {root_pure}")
    if not allow_equal and candidate == root_pure:
        raise PathError(f"remote path must be strictly inside {root_pure}")
    return candidate


def resolve_within(root: str | os.PathLike[str], path: str | os.PathLike[str]) -> Path:
    """Resolve ``path`` (relative joins ``root``) and refuse anything outside ``root``."""
    root_resolved = Path(root).resolve()
    candidate = Path(path)
    target = candidate.resolve() if candidate.is_absolute() else (root_resolved / candidate).resolve()
    if not target.is_relative_to(root_resolved):
        raise PathError(f"path {path!s} escapes allowed root {root_resolved}")
    return target


def local_path_within(root: str | os.PathLike[str], rel: str | os.PathLike[str]) -> Path:
    """Resolve a relative repo-style path inside a local root, rejecting escapes and symlink walks."""
    raw = str(rel)
    if not raw or "\\" in raw or "\x00" in raw:
        raise PathError(f"unsafe relative path: {rel!r}")
    pure = PurePosixPath(raw)
    if pure.is_absolute() or not pure.parts:
        raise PathError(f"path must be relative: {rel!r}")
    if any(part in {".", ".."} or ":" in part for part in pure.parts):
        raise PathError(f"unsafe relative path: {rel!r}")
    return resolve_within(root, Path(*pure.parts))


def classify_external_path(path: str | os.PathLike[str] | PurePosixPath) -> str | None:
    raw = path.as_posix() if isinstance(path, (PurePosixPath, Path)) else str(path)
    raw = raw.replace("\\", "/")
    for prefix in FORBIDDEN_EXTERNAL_PATHS:
        if raw == prefix or raw.startswith(prefix + "/"):
            return "forbidden"
    for prefix, policy in ALLOWED_EXTERNAL_PATHS.items():
        if raw == prefix or raw.startswith(prefix + "/"):
            return policy
    return None


def validate_remote_path(
    path: str | os.PathLike[str] | PurePosixPath,
    *,
    root: str | os.PathLike[str] | PurePosixPath = DEFAULT_ROOT,
    allow_external: str | None = None,
) -> PurePosixPath:
    policy = classify_external_path(path)
    if policy == "forbidden":
        raise PathError(f"forbidden external path: {path!s}")
    if policy is not None:
        if allow_external == policy:
            raw = path.as_posix() if isinstance(path, (PurePosixPath, Path)) else str(path)
            return PurePosixPath(raw)
        raise PathError(f"external path {path!s} is not allowed here (policy {policy})")
    return posix_within(root, path)


def train_dir(layout: ServerLayout, run_id: str) -> PurePosixPath:
    validate_run_id(run_id)
    return layout.project / "artifacts" / "runs" / "train" / run_id


def eval_dir(layout: ServerLayout, run_id: str) -> PurePosixPath:
    validate_run_id(run_id)
    return layout.project / "artifacts" / "runs" / "eval" / run_id


def experiment_dir(layout: ServerLayout, run_id: str) -> PurePosixPath:
    validate_run_id(run_id)
    return layout.project / "artifacts" / "runs" / "experiments" / run_id


def report_dir(layout: ServerLayout, run_id: str) -> PurePosixPath:
    return experiment_dir(layout, run_id) / "report"


def logs_dir(layout: ServerLayout, run_id: str) -> PurePosixPath:
    validate_run_id(run_id)
    return layout.project / "artifacts" / "logs" / run_id


def validate_config_name(name: str) -> str:
    if not isinstance(name, str) or not _CONFIG_NAME_RE.fullmatch(name) or ".." in name:
        raise PathError(f"invalid config name: {name!r}")
    return name


def server_config_path(layout: ServerLayout, name: str) -> PurePosixPath:
    validate_config_name(name)
    return posix_within(layout.root, layout.project / "configs" / name)


def resolve_config_path(config: str | os.PathLike[str], *, repo: str | os.PathLike[str] | None = None) -> Path:
    """Find a local ``.json`` training config: absolute, relative to repo/cwd, or ``configs/<name>``."""
    raw = str(config)
    if not raw or "\x00" in raw:
        raise PathError(f"invalid config path: {config!r}")
    given = Path(raw)
    repo_root = Path(repo) if repo is not None else project_paths.repo_root()
    if given.is_absolute():
        candidates = [given]
    else:
        candidates = [repo_root / given, Path.cwd() / given]
        if len(given.parts) == 1:
            candidates.append(repo_root / "configs" / given)
    found = next((path for path in candidates if path.is_file()), None)
    if found is None:
        raise PathError(f"config file not found: {config!s}")
    if found.suffix != ".json":
        raise PathError(f"config file must be a .json file: {found}")
    return found


def repo_root() -> Path:
    return project_paths.repo_root()
