"""Tests for the static review UI (local-only assets, CSP-safe HTML, served via review server)."""

from __future__ import annotations

import http.client
import json
import re
import threading
from pathlib import Path

import pytest

from mita.audit.review import server as server_mod

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "mita" / "audit" / "review" / "static"


def _read_static(name: str) -> str:
    return (STATIC_DIR / name).read_text(encoding="utf-8")


def test_review_static_files_are_present_and_local() -> None:
    for name in ("index.html", "styles.css", "app.js"):
        path = STATIC_DIR / name
        assert path.is_file(), f"missing static asset {name}"
        assert path.read_text(encoding="utf-8").strip(), f"empty static asset {name}"

    html = _read_static("index.html")
    css = _read_static("styles.css")
    js = _read_static("app.js")

    assert re.search(r'<script\s+[^>]*src="/static/app\.js"', html)
    assert re.search(r'<link\s+[^>]*href="/static/styles\.css"', html)
    # No inline scripts, inline styles, or inline event handlers (CSP-safe by construction).
    assert not re.search(r"<script\b(?![^>]*\bsrc\s*=)", html, re.IGNORECASE)
    assert not re.search(r"<style\b", html, re.IGNORECASE)
    assert not re.search(r"\sstyle\s*=", html, re.IGNORECASE)
    assert not re.search(r"\son[a-z]+\s*=", html, re.IGNORECASE)

    combined = html + "\n" + css + "\n" + js
    # Everything is local: no CDN, external fonts, images, or telemetry endpoints.
    assert not re.search(r"https?://", combined, re.IGNORECASE)
    assert "@import" not in css.lower()
    assert not re.search(r"url\(\s*['\"]?\s*(?:https?:)?//", combined, re.IGNORECASE)
    # No private texts/audio persisted in browser storage; no innerHTML interpolation of run data.
    assert "localStorage" not in js
    assert "sessionStorage" not in js
    assert "innerHTML" not in js

    # Key contract hooks the UI depends on.
    for needle in ("/api/queue", "/api/clips/", "/api/audio/", "/api/decisions", "revision_conflict", "read_only"):
        assert needle in js, f"missing API integration marker {needle!r}"


def _request(
    port: int,
    method: str,
    path: str,
    *,
    token: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers: dict[str, str] = {}
    if token is not None:
        headers["X-Audit-Token"] = token
    conn.request(method, path, headers=headers)
    response = conn.getresponse()
    body = response.read()
    response_headers = {key.lower(): value for key, value in response.getheaders()}
    conn.close()
    return response.status, response_headers, body


def _make_minimal_run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "runs" / "static_ui_run"
    run_dir.mkdir(parents=True)
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    meta = {
        "schema_version": 1,
        "run_id": "static_ui_run",
        "created_at": "2026-01-01T00:00:00Z",
        "status": "complete",
        "profile": "core",
        "inputs": {"dataset_dir": str(dataset_dir)},
        "counts": {"clips": 0, "flags": 0, "review_rows": 0},
        "config": {
            "review": {
                "seed": 1,
                "control_per_source": 0,
                "context_pad_s": 0.5,
                "short_original_s": 1.0,
                "long_duration_s": 15.0,
                "reviewer": "local",
                "max_comment_chars": 4000,
            }
        },
    }
    (run_dir / "run.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (run_dir / "clips.jsonl").write_text("", encoding="utf-8")
    return run_dir


def test_review_static_served_with_csp_and_auth(tmp_path: Path) -> None:
    run_dir = _make_minimal_run(tmp_path)
    server = server_mod.create_server(run_dir, allow_writes=False, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        token = server.session_token
        status, headers, body = _request(server.port, "GET", f"/?token={token}")
        assert status == 200
        assert headers["content-type"].startswith("text/html")
        csp = headers.get("content-security-policy", "")
        assert "default-src 'self'" in csp
        assert "object-src 'none'" in csp
        assert not any(key.startswith("access-control-") for key in headers)
        assert "set-cookie" in headers and "HttpOnly" in headers["set-cookie"]
        html = body.decode("utf-8")
        assert "ручная проверка" in html
        assert "/static/app.js" in html
        assert "/static/styles.css" in html

        for path, filename, content_type_prefix in (
            ("/static/app.js", "app.js", "text/javascript"),
            ("/static/styles.css", "styles.css", "text/css"),
        ):
            status, headers, body = _request(server.port, "GET", path, token=token)
            assert status == 200, path
            assert headers["content-type"].startswith(content_type_prefix)
            assert "default-src 'self'" in headers.get("content-security-policy", "")
            assert body == (STATIC_DIR / filename).read_bytes()

        status, _, body = _request(server.port, "GET", "/api/queue", token=token)
        assert status == 200
        queue_data = json.loads(body.decode("utf-8"))
        assert queue_data["read_only"] is True
        assert queue_data["items"] == []
        assert queue_data["count"] == 0

        status, _, _ = _request(server.port, "GET", "/static/app.js")
        assert status == 401
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("path", ["/static/../server.py", "/static/%2e%2e/server.py", "/static/missing.js"])
def test_review_static_rejects_escape_and_missing_assets(tmp_path: Path, path: str) -> None:
    run_dir = _make_minimal_run(tmp_path)
    server = server_mod.create_server(run_dir, allow_writes=False, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, _, _ = _request(server.port, "GET", path, token=server.session_token)
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
