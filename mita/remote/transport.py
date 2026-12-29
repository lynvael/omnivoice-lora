"""Local<->server transport and command builders (stdlib only).

Builders return argv lists or shell scripts and never execute anything; ``run`` is the
single subprocess entry point and accepts a ``runner`` for tests.

Server commands must run inside the managed environment: use ``isolation_env(layout)``
(with offline Hugging Face flags) and its shell/argv forms ``env_prefix`` / ``env_argv``.
``python_module_argv`` / ``python_module_script`` / ``python_module_ssh_argv`` compose
the isolated environment, the project venv Python, ``-m <module>`` and the working
directory ``<root>/omnivoice``.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from mita.remote.paths import (
    DEFAULT_ROOT,
    PathError,
    ServerLayout,
    posix_within,
    validate_host,
)

MSYS2_USR_BIN = Path(r"C:\msys64\usr\bin")
_MSYS2_TOOL_NAMES = ("ssh", "rsync")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_REMOTE_SPEC_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._@-]*):(.*)$")
_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")

Runner = Callable[[Sequence[str], "str | None"], "CommandResult"]


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""
    argv: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def resolve_local_tool(name: str) -> str | None:
    """Resolve a local tool, preferring the verified MSYS2 binary for ssh/rsync."""
    if name in _MSYS2_TOOL_NAMES:
        candidate = MSYS2_USR_BIN / f"{name}.exe"
        if candidate.is_file():
            return candidate.as_posix()
    return shutil.which(name)


def resolve_local_ssh() -> str | None:
    return resolve_local_tool("ssh")


def resolve_local_rsync() -> str | None:
    return resolve_local_tool("rsync")


def remote_shell(script: str) -> str:
    """Wrap a POSIX shell script so ssh executes it through ``sh -c``."""
    if not isinstance(script, str) or "\x00" in script:
        raise ValueError("remote script must not contain NUL")
    return "sh -c " + shlex.quote(script)


def ssh_argv(
    host: str,
    script: str,
    *,
    connect_timeout: int = 10,
    extra_options: Sequence[str] = (),
) -> list[str]:
    validate_host(host)
    if not isinstance(script, str) or not script or "\x00" in script:
        raise ValueError("remote command must be a non-empty string")
    if not isinstance(connect_timeout, int) or connect_timeout <= 1:
        raise ValueError("connect_timeout must be an integer > 1")
    options = [str(opt) for opt in extra_options]
    if any("\x00" in opt or "\n" in opt or "\r" in opt for opt in options):
        raise ValueError("invalid ssh extra option")
    ssh_tool = resolve_local_ssh() or "ssh"
    argv = [ssh_tool, "-o", "BatchMode=yes", "-o", f"ConnectTimeout={connect_timeout}"]
    argv.extend(options)
    argv.extend([host, script])
    return argv


def remote_target(
    host: str,
    remote_path: str | os.PathLike[str] | PurePosixPath,
    *,
    root: str | os.PathLike[str] | PurePosixPath = DEFAULT_ROOT,
) -> str:
    validate_host(host)
    path = posix_within(root, remote_path)
    return f"{host}:{path.as_posix()}"


def local_rsync_path(path: str | os.PathLike[str]) -> str:
    """Convert a local Windows path to an MSYS2 POSIX path for the MSYS2 rsync binary."""
    text = str(path)
    if os.name != "nt":
        return text
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if match:
        return f"/{match.group(1).lower()}/{match.group(2).replace(chr(92), '/')}"
    return text.replace("\\", "/")


def _split_remote_spec(
    spec: str,
    root: str | os.PathLike[str] | PurePosixPath,
    *,
    strict: bool = False,
) -> tuple[str, str] | None:
    if re.match(r"^[A-Za-z]:[\\/]", spec) or (os.name == "nt" and re.match(r"^[A-Za-z]:", spec)):
        return None
    match = _REMOTE_SPEC_RE.match(spec)
    if not match:
        if strict and ":" in spec:
            raise ValueError(f"invalid remote rsync target: {spec!r}")
        return None
    host, path = match.group(1), match.group(2)
    validate_host(host)
    validated = posix_within(root, path)
    return host, validated.as_posix()


def rsync_argv(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    *,
    excludes: Sequence[str] = (),
    delete: bool = False,
    dry_run: bool = False,
    extra: Sequence[str] = (),
    root: str | os.PathLike[str] | PurePosixPath = DEFAULT_ROOT,
) -> list[str]:
    """Build an rsync argv; remote paths are validated to stay under ``root``."""
    src_text = str(src)
    dst_text = str(dst)
    if not src_text or not dst_text or "\x00" in src_text or "\x00" in dst_text:
        raise ValueError("rsync src/dst must be non-empty paths")
    if src_text.startswith("-") or dst_text.startswith("-"):
        raise ValueError("rsync paths must not start with '-'")
    if _split_remote_spec(src_text, root) is not None:
        src_arg = src_text
    else:
        src_arg = local_rsync_path(src_text)
    if _split_remote_spec(dst_text, root, strict=True) is not None:
        dst_arg = dst_text
    else:
        dst_arg = local_rsync_path(dst_text)
    extra_items: list[str] = []
    for item in extra:
        text = str(item)
        if not text or "\x00" in text or "\n" in text or "\r" in text:
            raise ValueError(f"invalid rsync extra option: {item!r}")
        extra_items.append(text)
    argv = [
        resolve_local_rsync() or "rsync", "-a", "-s", "--no-owner", "--no-group",
        "--prune-empty-dirs", "--human-readable", "--itemize-changes",
    ]
    if not any(text in {"-e", "--rsh"} or text.startswith("--rsh=") for text in extra_items):
        argv.extend(["-e", resolve_local_ssh() or "ssh"])
    if dry_run:
        argv.append("--dry-run")
    if delete:
        argv.append("--delete")
    for pattern in excludes:
        text = str(pattern)
        if not text or "\x00" in text or "\n" in text or "\r" in text:
            raise ValueError(f"invalid rsync exclude pattern: {pattern!r}")
        argv.append(f"--exclude={text}")
    argv.extend(extra_items)
    argv.extend([src_arg, dst_arg])
    return argv


def build_rsync_download_argv(
    host: str,
    remote_dir: str | os.PathLike[str] | PurePosixPath,
    local_dir: str | os.PathLike[str],
    *,
    root: str | os.PathLike[str] | PurePosixPath = DEFAULT_ROOT,
    dry_run: bool = False,
) -> list[str]:
    """Rsync ``host:<remote_dir>/`` into local ``local_dir`` (directory contents copy)."""
    validate_host(host)
    remote = posix_within(root, remote_dir, allow_equal=False)
    src = f"{host}:{remote.as_posix().rstrip('/')}/"
    return rsync_argv(src, str(local_dir), dry_run=dry_run, root=root)


def isolation_env(layout: ServerLayout, *, offline: bool = True) -> dict[str, str]:
    """Environment for server-side commands: all state under the layout, HF offline."""
    rt = layout.runtime
    return {
        "HOME": str(rt / "home"), "TMPDIR": str(rt / "tmp"),
        "TMP": str(rt / "tmp"), "TEMP": str(rt / "tmp"),
        "XDG_CACHE_HOME": str(rt / "xdg" / "cache"), "XDG_CONFIG_HOME": str(rt / "xdg" / "config"),
        "XDG_DATA_HOME": str(rt / "xdg" / "data"), "XDG_STATE_HOME": str(rt / "xdg" / "state"),
        "UV_CACHE_DIR": str(rt / "uv" / "cache"), "UV_PYTHON_INSTALL_DIR": str(layout.managed_python),
        "UV_PYTHON_BIN_DIR": str(layout.managed_python_bin), "UV_TOOL_DIR": str(rt / "uv" / "tools"),
        "UV_TOOL_BIN_DIR": str(rt / "uv" / "tools" / "bin"), "UV_PROJECT_ENVIRONMENT": str(layout.project_venv),
        "UV_NO_CONFIG": "1", "UV_PYTHON_PREFERENCE": "only-managed",
        "PIP_CACHE_DIR": str(rt / "pip" / "cache"), "PIP_CONFIG_FILE": str(rt / "pip" / "pip.conf"),
        "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_INPUT": "1",
        "HF_HOME": str(layout.hf_home), "HF_HUB_CACHE": str(layout.hf_hub_cache),
        "HF_DATASETS_CACHE": str(layout.hf_datasets_cache), "HF_XET_CACHE": str(layout.hf_home / "xet"),
        "HF_ASSETS_CACHE": str(layout.hf_home / "assets"), "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_OFFLINE": "1" if offline else "0", "TRANSFORMERS_OFFLINE": "1" if offline else "0",
        "HF_DATASETS_OFFLINE": "1" if offline else "0", "TORCH_HOME": str(layout.torch_home),
        "TORCH_EXTENSIONS_DIR": str(rt / "torch" / "extensions"),
        "TORCHINDUCTOR_CACHE_DIR": str(rt / "torch" / "inductor"),
        "TRITON_CACHE_DIR": str(rt / "triton"), "CUDA_CACHE_PATH": str(rt / "cuda"),
        "MPLCONFIGDIR": str(rt / "matplotlib"), "NUMBA_CACHE_DIR": str(rt / "numba"),
        "PYTHONPYCACHEPREFIX": str(rt / "pycache"), "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1",
        "PYTHONUTF8": "1", "TOKENIZERS_PARALLELISM": "false",
        "DO_NOT_TRACK": "1",
    }


def _env_pairs(env: Mapping[str, str]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for key in sorted(env):
        if not _ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"invalid environment key: {key!r}")
        value = str(env[key])
        if "\x00" in value:
            raise ValueError(f"environment value for {key} contains NUL")
        pairs.append((key, value))
    return pairs


def env_prefix(env: Mapping[str, str]) -> str:
    """Return ``env K=V ...`` with validated keys and shell-quoted values."""
    return " ".join(["env", *(f"{key}={shlex.quote(value)}" for key, value in _env_pairs(env))])


def env_argv(env: Mapping[str, str]) -> list[str]:
    """Return the unquoted argv form ``["env", "K=V", ...]``."""
    return ["env", *(f"{key}={value}" for key, value in _env_pairs(env))]


def _validate_module(module: str) -> str:
    if not isinstance(module, str) or not _MODULE_RE.fullmatch(module):
        raise ValueError(f"invalid Python module name: {module!r}")
    return module


def _clean_args(args: Sequence[str | os.PathLike[str]]) -> list[str]:
    tokens = [str(item) for item in args]
    if any("\x00" in token for token in tokens):
        raise ValueError("command argument contains NUL")
    return tokens


def python_module_argv(
    layout: ServerLayout,
    python: str | os.PathLike[str] | PurePosixPath,
    module: str,
    args: Sequence[str | os.PathLike[str]] = (),
    *,
    offline: bool = True,
) -> list[str]:
    """Isolated ``env ... <python> -m <module> <args>`` argv (run with cwd ``layout.project``)."""
    _validate_module(module)
    python_path = posix_within(layout.root, python, allow_equal=False)
    if not python_path.as_posix().startswith("/"):
        raise PathError(f"python path must be absolute: {python!r}")
    return env_argv(isolation_env(layout, offline=offline)) + [python_path.as_posix(), "-m", module, *_clean_args(args)]


def python_module_script(
    layout: ServerLayout,
    python: str | os.PathLike[str] | PurePosixPath,
    module: str,
    args: Sequence[str | os.PathLike[str]] = (),
    *,
    offline: bool = True,
) -> str:
    """Shell script that changes into the project directory and runs an isolated module."""
    argv = python_module_argv(layout, python, module, args, offline=offline)
    command = " ".join(shlex.quote(token) for token in argv)
    return f"cd {shlex.quote(layout.project.as_posix())} && {command}"


def python_module_ssh_argv(
    host: str,
    layout: ServerLayout,
    python: str | os.PathLike[str] | PurePosixPath,
    module: str,
    args: Sequence[str | os.PathLike[str]] = (),
    *,
    offline: bool = True,
    connect_timeout: int = 10,
) -> list[str]:
    """SSH argv that runs an isolated Python module inside the project directory."""
    script = python_module_script(layout, python, module, args, offline=offline)
    return ssh_argv(host, remote_shell(script), connect_timeout=connect_timeout)


def run(
    argv: Sequence[str | os.PathLike[str]],
    *,
    input_text: str | None = None,
    timeout: float | None = None,
    runner: Runner | None = None,
) -> CommandResult:
    """Run an argv list without a shell; non-zero return codes and timeouts are results."""
    args = [str(item) for item in argv]
    if not args:
        raise ValueError("argv must not be empty")
    if runner is not None:
        return runner(args, input_text)
    try:
        completed = subprocess.run(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            input=input_text,
            shell=False,
            check=False,
        )
    except FileNotFoundError as exc:
        return CommandResult(127, "", str(exc), tuple(args))
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        return CommandResult(124, stdout, f"timeout after {timeout}s", tuple(args))
    return CommandResult(completed.returncode, completed.stdout or "", completed.stderr or "", tuple(args))
