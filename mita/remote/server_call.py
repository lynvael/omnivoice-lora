"""Local client helper for calling server-side Python module CLIs over ssh (stdlib only)."""

from __future__ import annotations

import json
from typing import Any

from mita.remote import common, paths, transport


class ServerCallError(common.RemoteError):
    """A server-side module call failed or returned an invalid payload."""


def call_server(
    host: str,
    root: str,
    module: str,
    args: list[str],
    *,
    runner: transport.Runner | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Run ``python -m <module> ... --repo-root <project>`` on the server and parse its JSON."""
    layout = paths.server_layout(paths.normalize_root(root))
    argv = transport.python_module_ssh_argv(
        host,
        layout,
        layout.project_python,
        module,
        [*args, "--repo-root", layout.project.as_posix()],
    )
    result = transport.run(argv, timeout=timeout, runner=runner)
    payload = _parse_payload(result.stdout)
    if not result.ok:
        detail = payload.get("error") if isinstance(payload, dict) else None
        message = detail or result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
        raise ServerCallError(f"server {module} failed: {message}")
    if not isinstance(payload, dict):
        raise ServerCallError(f"server {module} returned non-object payload")
    return payload


def _parse_payload(stdout: str) -> Any:
    text = (stdout or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        lines = [line for line in text.splitlines() if line.strip()]
        if lines:
            try:
                return json.loads(lines[-1])
            except json.JSONDecodeError:
                return None
        return None
