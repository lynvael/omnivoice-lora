"""Local stdlib HTTP review server (127.0.0.1, session token, no CORS, range audio)."""

from __future__ import annotations

import hmac
import json
import mimetypes
import re
import secrets
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from mita.audit import artifacts
from mita.audit.inventory import resolve_audio_path, resolve_repo_path
from mita.audit.review.decisions import (
    ClipNotFoundError,
    DecisionError,
    DecisionJournal,
    DecisionValidationError,
    EventIdConflictError,
    JournalCorruptError,
    RevisionConflictError,
    StaleHashError,
)
from mita.audit.review.queue import build_review_queue
from mita.audit.schema import REVIEW_QUEUES, strict_json_loads

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY_BYTES = 64 * 1024
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")

_STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".wav": "audio/wav",
    ".map": "application/json; charset=utf-8",
}

_CSP = (
    "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; "
    "media-src 'self' blob:; img-src 'self' data:; connect-src 'self'; object-src 'none'; "
    "base-uri 'none'; frame-ancestors 'none'"
)


class AuditHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        run_data: dict[str, Any],
        queue_items: list[dict[str, Any]],
        journal: DecisionJournal,
        audio_paths: dict[str, Path | None],
        allow_writes: bool,
        token: str,
        dataset_dir: Path,
    ) -> None:
        self.run_data = run_data
        self.meta = run_data["meta"]
        self.clips = run_data["clips"]
        self.clips_by_id = run_data["clips_by_id"]
        self.queue_items = queue_items
        self.journal = journal
        self.audio_paths = audio_paths
        self.allow_writes = allow_writes
        self.session_token = token
        self.dataset_dir = dataset_dir
        super().__init__(server_address, AuditRequestHandler)
        self.port = int(self.server_address[1])


class AuditRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: AuditHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    # ------------------------------------------------------------------ #
    #  Response helpers
    # ------------------------------------------------------------------ #

    def _base_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")

    def _send_json(
        self,
        status: int,
        payload: Any,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        try:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, TypeError, OverflowError):
            status = HTTPStatus.INTERNAL_SERVER_ERROR
            body = json.dumps({
                "error": {
                    "code": "serialization_error",
                    "message": "response contains non-finite or non-serializable data",
                }
            }).encode("utf-8")
            extra_headers = {key: value for key, value in (extra_headers or {}).items() if key != "Set-Cookie"}
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._base_headers()
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_error_json(
        self,
        status: int,
        code: str,
        message: str,
        *,
        details: Any = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        error: dict[str, Any] = {"code": code, "message": message}
        if details is not None:
            error["details"] = details
        self._send_json(status, {"error": error}, extra_headers=extra_headers)

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._base_headers()
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    # ------------------------------------------------------------------ #
    #  Security checks
    # ------------------------------------------------------------------ #

    def _host_allowed(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        port = self.server.port
        return host in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _origin_allowed(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        port = self.server.port
        return origin.strip().lower() in {
            f"http://127.0.0.1:{port}",
            f"http://localhost:{port}",
        }

    def _extract_token(self, parsed_query: dict[str, list[str]]) -> str | None:
        header_token = self.headers.get("X-Audit-Token")
        if header_token:
            return header_token.strip()
        authorization = self.headers.get("Authorization")
        if authorization and authorization.lower().startswith("bearer "):
            return authorization[7:].strip()
        query_tokens = parsed_query.get("token")
        if query_tokens:
            return query_tokens[0]
        cookie = self.headers.get("Cookie") or ""
        for part in cookie.split(";"):
            name, _, value = part.strip().partition("=")
            if name == "audit_session" and value:
                return value
        return None

    @staticmethod
    def _tokens_match(candidate: str | None, expected: str) -> bool:
        if not candidate:
            return False
        try:
            return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))
        except (UnicodeEncodeError, TypeError):
            return False

    def _security_check(self, parsed_query: dict[str, list[str]]) -> tuple[bool, bool]:
        """Validate Host/Origin/token; returns (ok, token_came_from_query)."""
        if not self._host_allowed():
            self._send_error_json(HTTPStatus.FORBIDDEN, "invalid_host", "Host header is not allowed")
            return False, False
        if not self._origin_allowed():
            self._send_error_json(HTTPStatus.FORBIDDEN, "invalid_origin", "Origin header is not allowed")
            return False, False
        token = self._extract_token(parsed_query)
        expected = self.server.session_token
        if not self._tokens_match(token, expected):
            self._send_error_json(HTTPStatus.UNAUTHORIZED, "unauthorized", "missing or invalid session token")
            return False, False
        query_tokens = parsed_query.get("token")
        token_from_query = bool(query_tokens and self._tokens_match(query_tokens[0], expected))
        return True, token_from_query

    def _cookie_header(self) -> dict[str, str]:
        token = self.server.session_token
        return {"Set-Cookie": f"audit_session={token}; HttpOnly; SameSite=Strict; Path=/"}

    # ------------------------------------------------------------------ #
    #  Routing
    # ------------------------------------------------------------------ #

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlsplit(self.path)
        query = parse_qs(parsed.query, keep_blank_values=True)
        path = unquote(parsed.path)
        ok, token_from_query = self._security_check(query)
        if not ok:
            return
        extra_headers = self._cookie_header() if token_from_query else None

        if path in ("/", "/index.html"):
            self._serve_static_file(STATIC_DIR / "index.html", extra_headers=extra_headers)
            return
        if path == "/favicon.ico":
            self._send_bytes(HTTPStatus.NO_CONTENT, b"", "image/x-icon", extra_headers=extra_headers)
            return
        if path.startswith("/static/"):
            self._serve_static_asset(path[len("/static/") :], extra_headers=extra_headers)
            return
        if path == "/api/queue":
            items = []
            for item in self.server.queue_items:
                enriched = dict(item)
                enriched["queue_name"] = REVIEW_QUEUES.get(int(item["queue"]), "unknown")
                items.append(enriched)
            self._send_json(HTTPStatus.OK, {
                "run_id": self.server.meta.get("run_id"),
                "read_only": not self.server.allow_writes,
                "queues": {str(key): value for key, value in REVIEW_QUEUES.items()},
                "count": len(items),
                "items": items,
            }, extra_headers=extra_headers)
            return
        if path == "/api/run":
            meta = self.server.meta
            self._send_json(HTTPStatus.OK, {
                "run": {
                    "schema_version": meta.get("schema_version"),
                    "run_id": meta.get("run_id"),
                    "created_at": meta.get("created_at"),
                    "status": meta.get("status"),
                    "profile": meta.get("profile"),
                    "checks": meta.get("checks"),
                    "counts": meta.get("counts"),
                    "inputs": meta.get("inputs"),
                    "provenance": meta.get("provenance"),
                },
                "read_only": not self.server.allow_writes,
            }, extra_headers=extra_headers)
            return
        if path.startswith("/api/clips/"):
            self._handle_get_clip(path[len("/api/clips/") :], extra_headers)
            return
        if path.startswith("/api/audio/"):
            self._handle_get_audio(path[len("/api/audio/") :])
            return
        if path.startswith("/api/decisions/"):
            self._handle_get_decisions(path[len("/api/decisions/") :], extra_headers)
            return
        if path.startswith("/api/"):
            self._send_error_json(
                HTTPStatus.NOT_FOUND, "not_found", "unknown API endpoint", extra_headers=extra_headers
            )
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, "not_found", "not found", extra_headers=extra_headers)

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlsplit(self.path)
        query = parse_qs(parsed.query, keep_blank_values=True)
        path = unquote(parsed.path)
        ok, token_from_query = self._security_check(query)
        if not ok:
            return
        extra_headers = self._cookie_header() if token_from_query else None
        if path != "/api/decisions":
            self._send_error_json(
                HTTPStatus.NOT_FOUND, "not_found", "unknown API endpoint", extra_headers=extra_headers
            )
            return
        if not self.server.allow_writes:
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "read_only",
                "server started read-only; pass --yes to enable writing decisions",
                extra_headers=extra_headers,
            )
            return
        content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if content_type != "application/json":
            self._send_error_json(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                "unsupported_media_type",
                "Content-Type must be application/json",
            )
            return
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            self._send_error_json(HTTPStatus.LENGTH_REQUIRED, "length_required", "Content-Length is required")
            return
        try:
            length = int(raw_length)
        except ValueError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid_content_length", "invalid Content-Length")
            return
        if length < 0:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid_content_length", "invalid Content-Length")
            return
        if length > MAX_BODY_BYTES:
            self._send_error_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "body_too_large", "request body is too large")
            return
        body = self.rfile.read(length)
        if len(body) != length:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "incomplete_body", "request body is incomplete")
            return
        try:
            payload = strict_json_loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid_json", f"invalid JSON body: {exc}")
            return
        if not isinstance(payload, dict):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid_json", "request body must be a JSON object")
            return
        try:
            event, created = self.server.journal.append_event(payload)
        except DecisionValidationError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid_decision", str(exc))
            return
        except ClipNotFoundError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, "clip_not_found", str(exc))
            return
        except StaleHashError as exc:
            self._send_error_json(HTTPStatus.CONFLICT, "stale_hash", str(exc), details={"field": exc.field})
            return
        except RevisionConflictError as exc:
            self._send_error_json(
                HTTPStatus.CONFLICT,
                "revision_conflict",
                str(exc),
                details={"current_revision": exc.current_revision, "latest": exc.latest},
            )
            return
        except EventIdConflictError as exc:
            self._send_error_json(HTTPStatus.CONFLICT, "event_id_conflict", str(exc))
            return
        except JournalCorruptError as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "journal_corrupt", str(exc))
            return
        except DecisionError as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "decision_error", str(exc))
            return
        status = HTTPStatus.CREATED if created else HTTPStatus.OK
        self._send_json(status, {"ok": True, "created": created, "event": event}, extra_headers=extra_headers)

    def _method_not_allowed(self) -> None:
        self._send_error_json(
            HTTPStatus.METHOD_NOT_ALLOWED,
            "method_not_allowed",
            "method is not allowed",
            extra_headers={"Allow": "GET, POST"},
        )

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_PUT(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_PATCH(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_DELETE(self) -> None:  # noqa: N802
        self._method_not_allowed()

    # ------------------------------------------------------------------ #
    #  Static files
    # ------------------------------------------------------------------ #

    def _serve_static_file(
        self,
        path: Path,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        if not path.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "not_found", "asset not found")
            return
        suffix = path.suffix.lower()
        content_type = _STATIC_TYPES.get(suffix) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        headers = {"Content-Security-Policy": _CSP}
        if extra_headers:
            headers.update(extra_headers)
        self._send_bytes(HTTPStatus.OK, path.read_bytes(), content_type, extra_headers=headers)

    def _serve_static_asset(self, relative: str, *, extra_headers: dict[str, str] | None = None) -> None:
        if not relative or "\\" in relative or relative.startswith("/"):
            self._send_error_json(HTTPStatus.NOT_FOUND, "not_found", "asset not found")
            return
        parts = relative.split("/")
        if any(part in ("", ".", "..") or not _SEGMENT_RE.fullmatch(part) for part in parts):
            self._send_error_json(HTTPStatus.NOT_FOUND, "not_found", "asset not found")
            return
        base = STATIC_DIR.resolve()
        resolved = (base / relative).resolve()
        if not resolved.is_relative_to(base) or not resolved.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "not_found", "asset not found")
            return
        self._serve_static_file(resolved, extra_headers=extra_headers)

    # ------------------------------------------------------------------ #
    #  API handlers
    # ------------------------------------------------------------------ #

    def _single_clip_id(self, raw: str) -> str | None:
        clip_id = raw
        if not clip_id or "/" in clip_id or clip_id in (".", ".."):
            return None
        if clip_id not in self.server.clips_by_id:
            return None
        return clip_id

    def _handle_get_clip(self, raw_clip_id: str, extra_headers: dict[str, str] | None) -> None:
        clip_id = self._single_clip_id(raw_clip_id)
        if clip_id is None:
            self._send_error_json(
                HTTPStatus.NOT_FOUND, "clip_not_found", "unknown clip_id", extra_headers=extra_headers
            )
            return
        try:
            summary = self.server.journal.summary(clip_id)
        except JournalCorruptError as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "journal_corrupt", str(exc))
            return
        review_items = []
        for item in self.server.queue_items:
            if item["clip_id"] == clip_id:
                enriched = dict(item)
                enriched["queue_name"] = REVIEW_QUEUES.get(int(item["queue"]), "unknown")
                review_items.append(enriched)
        clip = self.server.clips_by_id[clip_id]
        payload = dict(clip)
        payload["clip"] = clip
        payload["latest_decision"] = summary["latest"]
        payload["decision_revision"] = summary["revision"]
        payload["review_items"] = review_items
        payload["read_only"] = not self.server.allow_writes
        self._send_json(HTTPStatus.OK, payload, extra_headers=extra_headers)

    def _handle_get_decisions(self, raw_clip_id: str, extra_headers: dict[str, str] | None) -> None:
        clip_id = self._single_clip_id(raw_clip_id)
        if clip_id is None:
            self._send_error_json(
                HTTPStatus.NOT_FOUND, "clip_not_found", "unknown clip_id", extra_headers=extra_headers
            )
            return
        try:
            summary = self.server.journal.summary(clip_id)
        except JournalCorruptError as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "journal_corrupt", str(exc))
            return
        self._send_json(HTTPStatus.OK, summary, extra_headers=extra_headers)

    def _handle_get_audio(self, raw_clip_id: str) -> None:
        clip_id = self._single_clip_id(raw_clip_id)
        if clip_id is None:
            self._send_error_json(HTTPStatus.NOT_FOUND, "clip_not_found", "unknown clip_id")
            return
        audio_path = self.server.audio_paths.get(clip_id)
        if audio_path is None or not audio_path.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "audio_not_found", "audio file is not available")
            return
        try:
            total = audio_path.stat().st_size
        except OSError:
            self._send_error_json(HTTPStatus.NOT_FOUND, "audio_not_found", "audio file is not available")
            return
        range_header = self.headers.get("Range")
        if range_header is None:
            self._send_audio_full(audio_path, total)
            return
        parsed_range = self._parse_range(range_header, total)
        if parsed_range is None:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{total}")
            self.send_header("Content-Length", "0")
            self.send_header("Accept-Ranges", "bytes")
            self._base_headers()
            self.end_headers()
            return
        start, end = parsed_range
        length = end - start + 1
        try:
            with open(audio_path, "rb") as handle:
                handle.seek(start)
                chunk = handle.read(length)
        except OSError:
            self._send_error_json(HTTPStatus.NOT_FOUND, "audio_not_found", "audio file is not available")
            return
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(chunk)))
        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        self.send_header("Accept-Ranges", "bytes")
        self._base_headers()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(chunk)

    def _send_audio_full(self, audio_path: Path, total: int) -> None:
        try:
            data = audio_path.read_bytes()
        except OSError:
            self._send_error_json(HTTPStatus.NOT_FOUND, "audio_not_found", "audio file is not available")
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Accept-Ranges", "bytes")
        self._base_headers()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    @staticmethod
    def _parse_range(header: str, total: int) -> tuple[int, int] | None:
        if total <= 0:
            return None
        match = _RANGE_RE.fullmatch(header.strip())
        if not match:
            return None
        start_raw, end_raw = match.group(1), match.group(2)
        if start_raw == "" and end_raw == "":
            return None
        try:
            if start_raw == "":
                suffix = int(end_raw)
                if suffix <= 0:
                    return None
                start = max(0, total - suffix)
                end = total - 1
            else:
                start = int(start_raw)
                end = int(end_raw) if end_raw else total - 1
        except (ValueError, OverflowError):
            return None
        if start >= total or end < start:
            return None
        end = min(end, total - 1)
        return start, end


def create_server(
    run_dir: Path,
    *,
    allow_writes: bool = False,
    port: int = 0,
    host: str = "127.0.0.1",
    token: str | None = None,
) -> AuditHTTPServer:
    run_data = artifacts.load_run(run_dir)
    meta = run_data["meta"]
    config = meta.get("config")
    if not isinstance(config, dict):
        raise artifacts.ArtifactError("run.json has no resolved config")
    dataset_dir_raw = ((meta.get("inputs") or {}).get("dataset_dir")) or ""
    dataset_dir = resolve_repo_path(dataset_dir_raw)
    clips = run_data["clips"]
    queue_items = build_review_queue(clips, config)
    journal = DecisionJournal(
        run_dir / artifacts.RUN_FILES["decisions"],
        run_data["clips_by_id"],
        default_reviewer=str((config.get("review") or {}).get("reviewer", "local")),
        max_comment_chars=int((config.get("review") or {}).get("max_comment_chars", 4000)),
    )
    audio_paths: dict[str, Path | None] = {}
    for clip in clips:
        audio_paths[clip["clip_id"]] = resolve_audio_path(dataset_dir, clip.get("audio"))
    session_token = token or secrets.token_urlsafe(24)
    server = AuditHTTPServer(
        (host, int(port)),
        run_data=run_data,
        queue_items=queue_items,
        journal=journal,
        audio_paths=audio_paths,
        allow_writes=allow_writes,
        token=session_token,
        dataset_dir=dataset_dir,
    )
    return server


def server_url(server: AuditHTTPServer) -> str:
    return f"http://127.0.0.1:{server.port}/?token={server.session_token}"
