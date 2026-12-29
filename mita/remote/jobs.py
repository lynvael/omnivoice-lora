"""Detached job primitives: advisory locks, launch scripts and result files (stdlib only).

Lock files live under the repo root (``<repo>/artifacts/runs/.gpu.lock`` for the
single global GPU job slot, ``<repo>/artifacts/runs/experiments/<run-id>/.<kind>.lock``
per run). Workers acquire the locks non-blockingly and write ``<kind>.result.json``
atomically; a busy lock writes ``<kind>.lock_busy.json`` instead, leaving any prior
result untouched.
"""

from __future__ import annotations

import os
import posixpath
import re
import shlex
import subprocess
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any

from mita.remote import common, paths, transport

try:  # POSIX
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None

try:  # Windows
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - POSIX
    _msvcrt = None

JOB_KINDS = ("train", "eval")
_SAFE_ARG_RE = re.compile(r"^[^\x00\r\n]*$")
_REL_PATH_RE = re.compile(r"^[A-Za-z0-9._/@+-]+$")
_IN_PROCESS_LOCKS: set[str] = set()
_IN_PROCESS_GUARD = threading.Lock()


class JobError(RuntimeError):
    """Invalid job specification or unusable lock/result path."""


class LockBusy(JobError):
    """A non-blocking lock is already held."""


def _try_os_lock(fd: int) -> bool:
    if _fcntl is not None:
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            return True
        except OSError:
            return False
    if _msvcrt is not None:
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"\0")
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            _msvcrt.locking(fd, _msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    return True  # pragma: no cover - platform without any lock primitive


def _release_os_lock(fd: int) -> None:
    try:
        if _fcntl is not None:
            _fcntl.flock(fd, _fcntl.LOCK_UN)
        elif _msvcrt is not None:
            os.lseek(fd, 0, os.SEEK_SET)
            _msvcrt.locking(fd, _msvcrt.LK_UNLCK, 1)
    except OSError:
        pass


@contextmanager
def advisory_lock(path: str | os.PathLike[str], *, timeout: float = 0.0) -> Iterator[None]:
    """Advisory file lock (``fcntl`` POSIX / ``msvcrt`` Windows); raises ``LockBusy`` on timeout."""
    lock_path = Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    key = str(lock_path.resolve())
    with _IN_PROCESS_GUARD:
        if key in _IN_PROCESS_LOCKS:
            raise LockBusy(f"lock is busy: {lock_path}")
        _IN_PROCESS_LOCKS.add(key)
    try:
        fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
    except OSError:
        with _IN_PROCESS_GUARD:
            _IN_PROCESS_LOCKS.discard(key)
        raise
    try:
        deadline = time.monotonic() + max(0.0, timeout)
        while not _try_os_lock(fd):
            if time.monotonic() >= deadline:
                raise LockBusy(f"lock is busy: {lock_path}")
            time.sleep(0.02)
        try:
            yield
        finally:
            _release_os_lock(fd)
    finally:
        os.close(fd)
        with _IN_PROCESS_GUARD:
            _IN_PROCESS_LOCKS.discard(key)


def try_lock(path: str | os.PathLike[str]):
    return advisory_lock(path)


def is_locked(path: str | os.PathLike[str]) -> bool:
    lock_path = Path(path)
    if not lock_path.exists():
        return False
    try:
        with advisory_lock(lock_path):
            return False
    except LockBusy:
        return True


def gpu_lock_path(repo_root: str | os.PathLike[str]) -> Path:
    return Path(repo_root) / "artifacts" / "runs" / ".gpu.lock"


def job_lock_path(repo_root: str | os.PathLike[str], run_id: str, kind: str) -> Path:
    paths.validate_run_id(run_id)
    if kind not in JOB_KINDS:
        raise JobError(f"unknown job kind: {kind!r}")
    return Path(repo_root) / "artifacts" / "runs" / "experiments" / run_id / f".{kind}.lock"


def gpu_lock(repo_root: str | os.PathLike[str]):
    return try_lock(gpu_lock_path(repo_root))


def job_lock(repo_root: str | os.PathLike[str], run_id: str, kind: str):
    return try_lock(job_lock_path(repo_root, run_id, kind))


@contextmanager
def exclusive_job(repo_root: str | os.PathLike[str], run_id: str, kind: str) -> Iterator[None]:
    """Hold the global GPU slot and the per-run/kind slot for the lifetime of the job."""
    with gpu_lock(repo_root):
        with job_lock(repo_root, run_id, kind):
            yield


def result_path(experiment_dir: str | os.PathLike[str], kind: str) -> Path:
    if kind not in JOB_KINDS:
        raise JobError(f"unknown job kind: {kind!r}")
    return Path(experiment_dir) / f"{kind}.result.json"


def lock_busy_path(result_file: str | os.PathLike[str]) -> Path:
    """Sibling path for lock-busy reports, so a prior result is never overwritten."""
    path = Path(result_file)
    suffix = ".result.json"
    if path.name.endswith(suffix):
        return path.with_name(path.name[: -len(suffix)] + ".lock_busy.json")
    return path.with_name(path.name + ".lock_busy.json")


def write_result(
    path: str | os.PathLike[str],
    *,
    status: str,
    exit_code: int | None,
    started_at: str,
    finished_at: str | None = None,
    error: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(status, str) or not status:
        raise JobError("result status must be a non-empty string")
    if exit_code is not None and (not isinstance(exit_code, int) or isinstance(exit_code, bool)):
        raise JobError(f"exit_code must be an int or None, got {exit_code!r}")
    doc: dict[str, Any] = {
        "status": status,
        "exit_code": exit_code,
        "started_at": started_at,
        "finished_at": finished_at or common.now_utc(),
        "error": error,
    }
    if extra:
        doc.update(extra)
    common.atomic_write_json(path, doc)
    return doc


def _validate_argv_token(token: object, root: PurePosixPath) -> str:
    text = str(token)
    if not _SAFE_ARG_RE.fullmatch(text):
        raise ValueError(f"command argument contains control characters: {text!r}")
    if text.startswith("/") or text.startswith("~"):
        paths.posix_within(root, text)
        return text
    if "/" in text and (".." in PurePosixPath(text).parts or not _REL_PATH_RE.fullmatch(text)):
        raise ValueError(f"relative path argument escapes or contains unsafe characters: {text!r}")
    return text


def detached_script(
    *,
    workdir: str | os.PathLike[str],
    log_path: str | os.PathLike[str],
    pid_path: str | os.PathLike[str],
    argv: Sequence[str | os.PathLike[str]],
    env: Mapping[str, str] | None = None,
    root: str | os.PathLike[str] | PurePosixPath = paths.DEFAULT_ROOT,
    use_nohup: bool = True,
) -> str:
    """POSIX script that starts ``argv`` detached from ssh, logging to ``log_path``."""
    root_pure = paths.normalize_root(root)
    workdir_p = paths.posix_within(root_pure, workdir)
    log_p = paths.posix_within(root_pure, log_path)
    pid_p = paths.posix_within(root_pure, pid_path)
    tokens = [str(item) for item in argv]
    if not tokens:
        raise ValueError("detached argv must not be empty")
    executable = _validate_argv_token(tokens[0], root_pure)
    if not executable.startswith("/"):
        raise ValueError(f"detached executable must be an absolute path inside {root_pure}: {executable!r}")
    validated_args = [_validate_argv_token(token, root_pure) for token in tokens[1:]]
    prefix = transport.env_prefix(dict(env) if env else {})
    command = " ".join(shlex.quote(token) for token in [executable, *validated_args])
    inner = 'echo $$ > "$1"; shift; exec "$@"'
    launcher = f"{prefix} nohup setsid sh -c {shlex.quote(inner)} sh {shlex.quote(pid_p.as_posix())} {command}"
    if not use_nohup:
        launcher = f"{prefix} setsid sh -c {shlex.quote(inner)} sh {shlex.quote(pid_p.as_posix())} {command}"
    log_dir = posixpath.dirname(log_p.as_posix())
    pid_dir = posixpath.dirname(pid_p.as_posix())
    lines = [
        "set -eu",
        f"mkdir -p {shlex.quote(log_dir)} {shlex.quote(pid_dir)}",
        f"cd {shlex.quote(workdir_p.as_posix())}",
        f"({launcher}) </dev/null >>{shlex.quote(log_p.as_posix())} 2>&1 &",
        "echo $!",
    ]
    return "\n".join(lines)


def job_log_path(layout: paths.ServerLayout, run_id: str, kind: str) -> PurePosixPath:
    if kind not in JOB_KINDS:
        raise JobError(f"unknown job kind: {kind!r}")
    return paths.logs_dir(layout, run_id) / f"{kind}.log"


def launch_job_ssh_argv(
    host: str,
    layout: paths.ServerLayout,
    run_id: str,
    kind: str,
    argv: Sequence[str | os.PathLike[str]],
    *,
    env: Mapping[str, str] | None = None,
    connect_timeout: int = 10,
) -> list[str]:
    log_p = job_log_path(layout, run_id, kind)
    pid_p = log_p.with_name(f"{kind}.pid")
    script = detached_script(
        workdir=layout.project,
        log_path=log_p,
        pid_path=pid_p,
        argv=argv,
        env=env,
        root=layout.root,
    )
    return transport.ssh_argv(host, transport.remote_shell(script), connect_timeout=connect_timeout)


def launch_job(
    host: str,
    layout: paths.ServerLayout,
    run_id: str,
    kind: str,
    argv: Sequence[str | os.PathLike[str]],
    *,
    env: Mapping[str, str] | None = None,
    connect_timeout: int = 10,
    timeout: float | None = 30.0,
    runner: transport.Runner | None = None,
) -> transport.CommandResult:
    """Launch a detached job over ssh; ``stdout`` is the outer background PID."""
    ssh_args = launch_job_ssh_argv(
        host, layout, run_id, kind, argv, env=env, connect_timeout=connect_timeout
    )
    return transport.run(ssh_args, timeout=timeout, runner=runner)


def run_worker(
    repo_root: str | os.PathLike[str],
    run_id: str,
    kind: str,
    result_file: str | os.PathLike[str],
    command: Sequence[str | os.PathLike[str]],
    *,
    cwd: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
    started_at: str | None = None,
) -> dict[str, Any]:
    """Acquire job locks, run ``command`` with inherited stdio, write the result file."""
    started = started_at or common.now_utc()
    extra = {"run_id": run_id, "kind": kind}
    try:
        with exclusive_job(repo_root, run_id, kind):
            try:
                completed = subprocess.run(
                    [str(item) for item in command],
                    cwd=str(cwd) if cwd is not None else None,
                    env=dict(env) if env is not None else None,
                    shell=False,
                    check=False,
                )
                exit_code: int | None = completed.returncode
                status = "ok" if exit_code == 0 else "failed"
                error = None if exit_code == 0 else f"command exited with {exit_code}"
            except Exception as exc:  # worker records spawn failures instead of dying silently
                exit_code = None
                status = "error"
                error = str(exc)
            return write_result(
                result_file,
                status=status,
                exit_code=exit_code,
                started_at=started,
                error=error,
                extra=extra,
            )
    except LockBusy as exc:
        return write_result(
            lock_busy_path(result_file),
            status="lock_busy",
            exit_code=None,
            started_at=started,
            error=str(exc),
            extra=extra,
        )
