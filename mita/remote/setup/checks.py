"""Read-only preflight checks, local config detection and HF target validation."""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path

from mita.remote import paths, transport
from mita.remote.setup import models, q, ssh_script_argv

MIN_FREE_GB = 40.0
# Training needs roughly 20 GB VRAM on the H200; pass when at least this much is
# free on one GPU. Occupied memory or utilization from other workloads is reported
# but does not fail as long as enough free VRAM remains.
GPU_MIN_FREE_MIB = 20 * 1024.0


def tail(text: str, limit: int = 300) -> str:
    cleaned = " ".join(text.strip().split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."


def result_detail(result: transport.CommandResult) -> str:
    if result.ok:
        return tail(result.stdout) or "ok"
    parts = [f"exit={result.returncode}"]
    if result.stdout.strip():
        parts.append(f"stdout={tail(result.stdout)}")
    if result.stderr.strip():
        parts.append(f"stderr={tail(result.stderr)}")
    return "; ".join(parts)


def json_detail(step_name: str, result: transport.CommandResult) -> str:
    if not result.ok:
        return result_detail(result)
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        return "ok"
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError:
        return tail(result.stdout) or "ok"
    if not isinstance(payload, dict):
        return tail(result.stdout) or "ok"
    if step_name == "copy-hf-omnivoice":
        return (
            f"repo={models.HF_OMNIVOICE_REPO_ID} copied={payload.get('copied')} "
            f"already_current={payload.get('already_current')} files={payload.get('files_verified')} "
            f"bytes={payload.get('bytes_verified')} snapshot={payload.get('snapshot_path')}"
        )
    return (
        f"repo={payload.get('repo_id', step_name)} skipped={payload.get('skipped')} "
        f"bytes={payload.get('bytes')} path={payload.get('path')}"
    )


def is_msys2_tool_path(path: str | os.PathLike[str] | None) -> bool:
    if not path:
        return False
    raw = str(path).replace("\\", "/").rstrip("/").lower()
    prefix = transport.MSYS2_USR_BIN.as_posix().replace("\\", "/").rstrip("/").lower()
    if not prefix:
        return False
    if not raw.startswith("/") and not re.match(r"^[a-z]:/", raw):
        return False
    return raw == prefix or raw.startswith(prefix + "/")


def local_tools_check() -> tuple[bool, str]:
    found: dict[str, str] = {}
    missing: list[str] = []
    for name in ("ssh", "rsync"):
        path = transport.resolve_local_tool(name)
        if path:
            found[name] = path
        else:
            missing.append(name)
    if missing:
        hint = (
            "missing local tool(s): "
            + ", ".join(missing)
            + "; hint: MSYS2 binaries are preferred (C:\\msys64\\usr\\bin\\ssh.exe, "
            "C:\\msys64\\usr\\bin\\rsync.exe) with fallback to PATH; install MSYS2 rsync or run "
            "from an environment where it exists; nothing was installed automatically"
        )
        return False, hint
    described = ", ".join(
        f"{name}={found[name]} ({'msys2' if is_msys2_tool_path(found[name]) else 'PATH'})"
        for name in ("ssh", "rsync")
    )
    if (
        is_msys2_tool_path(found["rsync"])
        and not is_msys2_tool_path(found["ssh"])
    ):
        return False, (
            "incompatible local tool pair: MSYS2 rsync with non-MSYS2 ssh "
            f"(ssh={found['ssh']}, rsync={found['rsync']}); MSYS rsync does not interoperate with "
            f"Windows OpenSSH; use C:\\msys64\\usr\\bin\\ssh.exe | {described}"
        )
    return True, described


def preflight_bodies(layout: paths.ServerLayout) -> list[tuple[str, list[str]]]:
    root_s = q(layout.root.as_posix())
    required_files = " ".join(q(name) for name in models.HF_OMNIVOICE_REQUIRED_FILES)
    required_dirs = " ".join(q(name) for name in models.HF_OMNIVOICE_REQUIRED_DIRS)
    hf_body = [
        f'SRC="$REAL_HOME/.cache/huggingface/hub/{models.HF_OMNIVOICE_CACHE_NAME}"',
        'if [ ! -d "$SRC" ]; then echo "missing $SRC"; exit 20; fi',
        'found=""',
        'for snap in "$SRC"/snapshots/*; do',
        '  [ -d "$snap" ] || continue',
        '  missing=""',
        f'  for f in {required_files}; do [ -f "$snap/$f" ] || missing="$missing $f"; done',
        f'  for d in {required_dirs}; do [ -d "$snap/$d" ] || missing="$missing $d/"; done',
        '  if [ -z "$missing" ]; then found="$snap"; break; fi',
        "done",
        'if [ -z "$found" ]; then echo "no complete snapshot under $SRC/snapshots"; exit 21; fi',
        'echo "$found"',
    ]
    tools_body = [
        "for tool in rsync setsid nohup sh; do",
        '  command -v "$tool" >/dev/null 2>&1 || { echo "missing $tool"; exit 31; }',
        "done",
        'echo "rsync setsid nohup sh ok"',
    ]
    python_body = [
        'PYPATH="$(command -v python3 2>/dev/null || true)"',
        'RESOLVED=""',
        'if [ -n "$PYPATH" ]; then RESOLVED="$(readlink -f "$PYPATH" 2>/dev/null || printf "%s" "$PYPATH")"; fi',
        'echo "path=$PYPATH"',
        'echo "resolved=$RESOLVED"',
        'for cand in "$PYPATH" "$RESOLVED"; do',
        '  [ -n "$cand" ] || continue',
        '  case "$cand" in',
        '    "$REAL_HOME"/.local/bin/python3.12|*/.local/bin/python3.12)',
        '      echo "policy=forbidden_path_not_executed"; exit 0 ;;',
        "  esac",
        "done",
        'if [ -z "$PYPATH" ]; then',
        '  echo "policy=not_found_not_required"',
        "else",
        '  echo "policy=allowed_not_executed"',
        "fi",
    ]
    return [
        ("ssh-access", ["iso uname -s"]),
        (
            "root-exists-writable",
            [f"if iso test -d {root_s} && iso test -w {root_s}; then echo OK; else echo MISSING; exit 10; fi"],
        ),
        ("disk-free", [f"iso df -Pk {root_s}"]),
        (
            "gpu",
            [
                "iso nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu "
                "--format=csv,noheader,nounits"
            ],
        ),
        ("uv-executable", ['test -x "$UV_BIN"', 'iso "$UV_BIN" --version']),
        ("hf-source-omnivoice", hf_body),
        ("python3-version", python_body),
        ("server-tools", ["iso sh -c " + q("\n".join(tools_body))]),
    ]


def preflight_specs(
    host: str, layout: paths.ServerLayout
) -> list[tuple[str, tuple[str, ...]]]:
    specs: list[tuple[str, tuple[str, ...]]] = []
    for name, body in preflight_bodies(layout):
        specs.append((name, ssh_script_argv(host, layout, body)))
    return specs


def parse_preflight(
    name: str,
    result: transport.CommandResult,
    *,
    min_free_gb: float = MIN_FREE_GB,
    gpu_min_free_mib: float = GPU_MIN_FREE_MIB,
) -> tuple[bool, str]:
    if not result.ok:
        return False, result_detail(result)
    out = result.stdout.strip()
    if name == "ssh-access":
        return out == "Linux", f"uname -s={out or '<empty>'}"
    if name == "root-exists-writable":
        return out == "OK", "root exists and is writable" if out == "OK" else out
    if name == "disk-free":
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        if len(lines) < 2:
            return False, f"unexpected df output: {tail(result.stdout)}"
        fields = lines[-1].split()
        if len(fields) < 6:
            return False, f"unexpected df row: {tail(lines[-1])}"
        try:
            total_kib, used_kib, avail_kib = int(fields[-5]), int(fields[-4]), int(fields[-3])
        except ValueError:
            return False, f"unexpected df row: {tail(lines[-1])}"
        free_gb = avail_kib * 1024 / 1e9
        detail = (
            f"{free_gb:.1f} GB free (need {min_free_gb:.0f} GB) "
            f"mount={fields[-1]} total={total_kib * 1024 / 1e9:.1f} GB used={used_kib * 1024 / 1e9:.1f} GB"
        )
        return free_gb >= min_free_gb, detail
    if name == "gpu":
        rows = [line.strip() for line in out.splitlines() if line.strip()]
        if not rows:
            return False, "nvidia-smi returned no rows"
        summaries: list[str] = []
        free_values: list[float] = []
        for row in rows:
            parts = [part.strip() for part in row.split(",")]
            if len(parts) != 6:
                return False, f"unexpected nvidia-smi row: {tail(row)}"
            index, gpu_name, total_s, used_s, free_s, util_s = parts
            try:
                total, used, free, util = float(total_s), float(used_s), float(free_s), float(util_s)
            except ValueError:
                return False, f"unexpected nvidia-smi row: {tail(row)}"
            free_values.append(free)
            summaries.append(
                f"gpu{index} {gpu_name} free={free:.0f} MiB used={used:.0f} MiB "
                f"total={total:.0f} MiB util={util:.0f}%"
            )
        if any(free >= gpu_min_free_mib for free in free_values):
            return True, f"free VRAM >= {gpu_min_free_mib:.0f} MiB: " + "; ".join(summaries)
        return False, (
            f"GPU free VRAM below {gpu_min_free_mib:.0f} MiB "
            "(foreign processes not touched/listed): " + "; ".join(summaries)
        )
    if name == "uv-executable":
        return "uv" in out.lower(), tail(out) or "uv executable ok"
    if name == "hf-source-omnivoice":
        snapshot = out.splitlines()[-1].strip() if out else ""
        ok = snapshot.endswith("/") is False and "/snapshots/" in snapshot
        return ok, f"source snapshot {snapshot}" if ok else tail(out)
    if name == "python3-version":
        fields_map: dict[str, str] = {}
        for line in result.stdout.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                fields_map[key.strip()] = value.strip()
        path = fields_map.get("path", "")
        resolved = fields_map.get("resolved", "")
        policy = fields_map.get("policy", "")
        if policy == "forbidden_path_not_executed":
            return False, (
                f"forbidden ~/.local/bin/python3.12 found in PATH ({path or resolved}); NOT executed; "
                "policy: only managed Python 3.12 under .runtime/python is used"
            )
        if policy == "not_found_not_required":
            return True, (
                "python3 not found on PATH (not required; managed Python 3.12 is installed by uv; not executed)"
            )
        if policy != "allowed_not_executed":
            return False, f"unexpected python3 policy output: {tail(result.stdout)}"
        detail = f"path={path or resolved} (not executed; system python3 not required for deploy)"
        match = re.search(r"python(\d+(?:\.\d+)?)$", resolved or path)
        if match:
            detail += f" version_hint={match.group(1)}"
        return True, detail
    if name == "server-tools":
        return bool(out), out or "tools check returned empty output"
    return False, f"unknown preflight check: {name}"


def validate_hf_cache_dest(dest: str | os.PathLike[str], *, root: str | os.PathLike[str] = paths.DEFAULT_ROOT) -> Path:
    if os.name == "nt":
        return Path(dest)
    return paths.resolve_within(str(paths.normalize_root(root)), dest)


def hf_cache_root_from_env(env: Mapping[str, str] | None = None) -> Path:
    environ = os.environ if env is None else env
    hub = environ.get("HF_HUB_CACHE")
    if hub:
        return Path(hub)
    home = environ.get("HF_HOME")
    if home:
        return Path(home) / "hub"
    raise models.HfCacheError("HF_HUB_CACHE or HF_HOME must be set to the project HF cache")


def validate_hf_download_target(
    path: str | os.PathLike[str],
    *,
    cache_root: str | os.PathLike[str],
    hf_home: str | os.PathLike[str],
    server_root: str | os.PathLike[str],
) -> Path:
    """Refuse any snapshot download target outside the project HF cache and server root."""
    root_resolved = Path(server_root).resolve()
    hf_resolved = Path(hf_home).resolve()
    cache_resolved = Path(cache_root).resolve()
    if not hf_resolved.is_relative_to(root_resolved):
        raise models.HfCacheError(f"project HF cache {hf_resolved} is outside server root {root_resolved}")
    if not (cache_resolved == hf_resolved or cache_resolved.is_relative_to(hf_resolved)):
        raise models.HfCacheError(f"cache root {cache_resolved} is outside project HF cache {hf_resolved}")
    target = Path(path).resolve()
    if not target.is_relative_to(root_resolved):
        raise models.HfCacheError(f"download target {target} is outside server root {root_resolved}")
    if not target.is_relative_to(hf_resolved):
        raise models.HfCacheError(f"download target {target} is outside project HF cache {hf_resolved}")
    return target


def _arg_error(message: str) -> int:
    print(f"ERROR: {message}", file=sys.stderr)
    return 2


def copy_hf_cache_cli(source_arg: str, dest_arg: str, repo_id: str, root_arg: str) -> int:
    if not models._REPO_ID_RE.fullmatch(repo_id):
        return _arg_error(f"invalid repo id {repo_id!r}")
    try:
        root = paths.normalize_root(root_arg)
    except ValueError as exc:
        return _arg_error(f"invalid server root: {exc}")
    expected_name = "models--" + repo_id.replace("/", "--")
    source = Path(source_arg)
    if source.name != expected_name:
        return _arg_error(f"source basename {source.name!r} != {expected_name!r}")
    if "/.cache/huggingface/hub/" not in source.as_posix():
        return _arg_error(f"source is not under the allowed HF cache: {source}")
    try:
        dest = validate_hf_cache_dest(dest_arg, root=root)
    except ValueError as exc:
        return _arg_error(f"invalid destination: {exc}")
    source_resolved, dest_resolved = source.resolve(), dest.resolve()
    if dest_resolved == source_resolved or dest_resolved.is_relative_to(source_resolved):
        return _arg_error("destination must not be the source cache or inside it")
    if source_resolved.is_relative_to(dest_resolved):
        return _arg_error("destination must not contain the source cache")
    try:
        result = models.copy_hf_cache_model(source, dest)
    except (models.HfCacheError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result.to_dict(), ensure_ascii=False))
    return 0
