"""Shared primitives for the deploy setup steps: actions and isolated SSH scripts."""

from __future__ import annotations

import shlex
from collections.abc import Sequence
from dataclasses import dataclass

from mita.remote import paths, transport


@dataclass(frozen=True)
class Action:
    name: str
    argv: tuple[str, ...]
    detail: str
    json_result: bool = False


def q(value: object) -> str:
    return shlex.quote(str(value))


def isolated_script(layout: paths.ServerLayout, body: Sequence[str], *, offline: bool = True) -> str:
    env = transport.isolation_env(layout, offline=offline)
    lines = [
        "set -eu",
        'REAL_HOME="${HOME:-}"',
        'case "$REAL_HOME" in /*) ;; *) echo "ABORT: real HOME is not absolute"; exit 91 ;; esac',
        'UV_BIN="$REAL_HOME/.local/bin/uv"',
        f'iso() {{ {transport.env_prefix(env)} "$@"; }}',
        *body,
        f"# server root: {layout.root.as_posix()}",
    ]
    return "\n".join(lines)


def ssh_script_argv(
    host: str,
    layout: paths.ServerLayout,
    body: Sequence[str],
    *,
    offline: bool = True,
) -> tuple[str, ...]:
    script = isolated_script(layout, body, offline=offline)
    return tuple(transport.ssh_argv(host, transport.remote_shell(script)))
