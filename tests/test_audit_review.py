"""Offline tests for review queue, decision journal and local HTTP review server."""

from __future__ import annotations

import concurrent.futures
import hashlib
import http.client
import io
import json
import math
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pytest

from mita.audit import artifacts, pipeline
from mita.audit.review import queue as queue_mod
from mita.audit.review import server as server_mod
from mita.audit.review.decisions import (
    ClipNotFoundError,
    DecisionJournal,
    DecisionValidationError,
    EventIdConflictError,
    JournalCorruptError,
    RevisionConflictError,
    StaleHashError,
)

SR = 22050
ROOT = Path(__file__).resolve().parents[1]
_MISSING = object()


# --------------------------------------------------------------------------- #
#  Synthetic run helper
# --------------------------------------------------------------------------- #

def _tone(duration_s: float = 0.5, *, freq: float = 220.0, amp: float = 0.3) -> np.ndarray:
    n = int(round(duration_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    sig = amp * np.sin(2.0 * math.pi * freq * t) * (0.75 + 0.25 * np.sin(2.0 * math.pi * 3.0 * t))
    fade = int(round(0.05 * SR))
    if len(sig) > 2 * fade:
        sig[:fade] *= np.linspace(0.0, 1.0, fade)
        sig[-fade:] *= np.linspace(1.0, 0.0, fade)
    lead = np.zeros(int(round(0.05 * SR)))
    tail = np.zeros(int(round(0.05 * SR)))
    return np.concatenate([lead, sig, tail])


def _wav_bytes(samples: np.ndarray) -> bytes:
    ints = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(ints.tobytes())
    return buffer.getvalue()


def _make_run(tmp_path: Path, *, run_id: str = "rv") -> Path:
    dataset_dir = tmp_path / "dataset"
    audio_dir = dataset_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        {
            "clip_id": "game_clean",
            "phrase_id": "p_game_clean",
            "source": "game",
            "split": "train",
            "pool": "real",
            "text": "Привет, друг.",
            "samples": _tone(0.45, freq=200.0),
        },
        {
            "clip_id": "teacher_imp",
            "phrase_id": "p_teacher_imp",
            "source": "teacher",
            "split": "dev",
            "pool": "short",
            "text": "Это импульс.",
            "samples": _tone(0.6, freq=350.0),
            "impulse": True,
        },
        {
            "clip_id": "teacher_repeat",
            "phrase_id": "p_teacher_repeat",
            "source": "teacher",
            "split": "train",
            "pool": "short",
            "text": "Это очень очень странно.",
            "samples": _tone(0.5, freq=280.0),
        },
        {
            "clip_id": "teacher_missing",
            "phrase_id": "p_teacher_missing",
            "source": "teacher",
            "split": "dev",
            "pool": "short",
            "text": "Нет файла.",
            "missing": True,
        },
    ]
    rows: list[dict[str, Any]] = []
    for spec in specs:
        clip_id = spec["clip_id"]
        path = audio_dir / f"{clip_id}.wav"
        if spec.get("missing"):
            sha = "0" * 64
            duration = 0.5
        else:
            samples = spec["samples"].copy()
            if spec.get("impulse"):
                samples[len(samples) // 2] = 0.95
            raw = _wav_bytes(samples)
            path.write_bytes(raw)
            sha = hashlib.sha256(raw).hexdigest()
            duration = round(len(samples) / SR, 6)
        rows.append({
            "clip_id": clip_id,
            "phrase_id": spec["phrase_id"],
            "take": 1,
            "split": spec["split"],
            "pool": spec["pool"],
            "source": spec["source"],
            "text": spec["text"],
            "audio": f"audio/{clip_id}.wav",
            "duration_s": duration,
            "sample_rate": SR,
            "wav_sha256": sha,
        })
    manifest = dataset_dir / "manifest.jsonl"
    manifest.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    runs_dir = tmp_path / f"runs_{run_id}"
    result = pipeline.run_scan(
        manifest_override=manifest,
        runs_dir_override=runs_dir,
        overrides={
            "analysis": {"lufs_enabled": False},
            "thresholds": {"outlier_min_group": 999},
            "review": {"seed": 7, "control_per_source": 2, "long_duration_s": 15.0},
        },
        run_id=run_id,
    )
    return result["run_dir"]


def _clips_by_id(run_dir: Path) -> dict[str, dict[str, Any]]:
    return {clip["clip_id"]: clip for clip in artifacts.read_jsonl(run_dir / "clips.jsonl")}


def _decision_payload(clip: dict[str, Any], *, event_id: str = "evt-1", expected_revision: int = 0,
                      review_id: str = "r3:game_clean:short", verdict: str = "review",
                      defects: list[dict[str, Any]] | None = None, comment: str = "ok") -> dict[str, Any]:
    return {
        "event_id": event_id,
        "review_id": review_id,
        "clip_id": clip["clip_id"],
        "wav_sha256": clip["wav_sha256"] or clip["manifest_wav_sha256"],
        "text_sha256": clip["text_sha256"],
        "expected_revision": expected_revision,
        "verdict": verdict,
        "defects": defects or [],
        "comment": comment,
    }


# --------------------------------------------------------------------------- #
#  Decision journal
# --------------------------------------------------------------------------- #

def test_decision_journal_validation_revisions_idempotency_and_corruption(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path)
    clips = _clips_by_id(run_dir)
    clip = clips["game_clean"]
    journal_path = tmp_path / "journal" / "decisions.jsonl"
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    journal_path.write_bytes(b"")
    journal = DecisionJournal(journal_path, clips, default_reviewer="local", max_comment_chars=100)

    first_payload = _decision_payload(clip, event_id="e1")
    event1, created1 = journal.append_event(first_payload)
    assert created1 is True
    assert event1["revision"] == 1
    assert event1["supersedes"] is None
    assert event1["reviewer"] == "local"
    assert event1["created_at"].endswith("Z")
    assert event1["defects"] == []
    stored = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()]
    assert stored == [event1]

    replay, created_replay = journal.append_event(first_payload)
    assert created_replay is False
    assert replay == event1
    assert len(journal_path.read_text(encoding="utf-8").splitlines()) == 1

    with pytest.raises(EventIdConflictError):
        journal.append_event({**first_payload, "verdict": "keep"})
    with pytest.raises(RevisionConflictError) as conflict:
        journal.append_event({**first_payload, "event_id": "e2"})
    assert conflict.value.current_revision == 1
    assert conflict.value.latest is not None and conflict.value.latest["event_id"] == "e1"

    second_payload = _decision_payload(
        clip,
        event_id="e2",
        expected_revision=1,
        verdict="fix_text",
        defects=[{"code": "B", "start_s": 0.1, "end_s": 0.2}],
    )
    event2, created2 = journal.append_event(second_payload)
    assert created2 is True
    assert event2["revision"] == 2
    assert event2["supersedes"] == "e1"
    assert event2["defects"] == [{"code": "B", "start_s": 0.1, "end_s": 0.2}]

    summary = journal.summary(clip["clip_id"])
    assert summary["revision"] == 2
    assert summary["latest"]["event_id"] == "e2"
    assert [item["event_id"] for item in summary["history"]] == ["e1", "e2"]
    assert journal.latest(clip["clip_id"])["revision"] == 2
    assert journal.event_count() == 2
    assert set(journal.latest_by_clip()) == {clip["clip_id"]}

    with pytest.raises(StaleHashError) as stale_wav:
        journal.append_event({**second_payload, "event_id": "e3", "expected_revision": 2,
                              "wav_sha256": "0" * 64})
    assert stale_wav.value.field == "wav_sha256"
    with pytest.raises(StaleHashError) as stale_text:
        journal.append_event({**second_payload, "event_id": "e3", "expected_revision": 2,
                              "text_sha256": "0" * 64})
    assert stale_text.value.field == "text_sha256"
    with pytest.raises(ClipNotFoundError):
        journal.append_event({**second_payload, "event_id": "e3", "expected_revision": 2,
                              "clip_id": "unknown"})

    invalid_payloads: list[dict[str, Any]] = [
        {**second_payload, "event_id": "e4", "expected_revision": 2, "verdict": "bogus"},
        {**second_payload, "event_id": "e4", "expected_revision": 2, "review_id": ""},
        {**second_payload, "event_id": "bad id", "expected_revision": 2},
        {**second_payload, "event_id": "e4", "expected_revision": 2, "wav_sha256": "xyz"},
        {**second_payload, "event_id": "e4", "expected_revision": 2, "text_sha256": "xyz"},
        {**second_payload, "event_id": "e4", "expected_revision": -1},
        {**second_payload, "event_id": "e4", "expected_revision": True},
        {**second_payload, "event_id": "e4", "expected_revision": 2, "comment": "x" * 101},
        {**second_payload, "event_id": "e4", "expected_revision": 2,
         "defects": [{"code": "Z", "start_s": 0.0, "end_s": 0.1}]},
        {**second_payload, "event_id": "e4", "expected_revision": 2,
         "defects": [{"code": "A", "start_s": 0.2, "end_s": 0.1}]},
        {**second_payload, "event_id": "e4", "expected_revision": 2,
         "defects": [{"code": "A", "start_s": -0.1, "end_s": 0.1}]},
        {**second_payload, "event_id": "e4", "expected_revision": 2,
         "defects": [{"code": "A", "start_s": 10**400, "end_s": 1.0}]},
        {**second_payload, "event_id": "e4", "expected_revision": 2,
         "defects": [{"code": "A", "start_s": 0.0, "end_s": 10**400}]},
        {**second_payload, "event_id": "e4", "expected_revision": 2,
         "defects": [{"code": "A", "start_s": 0.0, "end_s": 1e9}]},
        {**second_payload, "event_id": "e4", "expected_revision": 2,
         "defects": [{"code": "A", "start_s": float("nan"), "end_s": 0.1}]},
        {**second_payload, "event_id": "e4", "expected_revision": 2,
         "defects": [{"code": "A", "start_s": 0.0, "end_s": float("inf")}]},
    ]
    for payload in invalid_payloads:
        with pytest.raises(DecisionValidationError):
            journal.append_event(payload)
    with pytest.raises(DecisionValidationError):
        journal.append_event(["not", "an", "object"])

    reloaded = DecisionJournal(journal_path, clips, default_reviewer="local", max_comment_chars=100)
    assert reloaded.event_count() == 2

    with open(journal_path, "ab") as handle:
        handle.write(b'{"event_id": "broken"\n')
    corrupted = journal_path.read_bytes()
    with pytest.raises(JournalCorruptError) as corrupt:
        reloaded.summary(clip["clip_id"])
    assert corrupt.value.line_no == 3
    with pytest.raises(JournalCorruptError):
        reloaded.append_event({**second_payload, "event_id": "e9", "expected_revision": 2})
    assert journal_path.read_bytes() == corrupted
    with pytest.raises(JournalCorruptError):
        DecisionJournal(journal_path, clips)


# --------------------------------------------------------------------------- #
#  Queue and CSV
# --------------------------------------------------------------------------- #

def test_review_queue_contains_expected_queues_and_csv(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, run_id="queue")
    clips = list(_clips_by_id(run_dir).values())
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    rows = queue_mod.build_review_queue(clips, meta["config"])
    assert rows
    assert all(list(row.keys()) == list(artifacts.REVIEW_CSV_COLUMNS) for row in rows)
    by_queue: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_queue.setdefault(int(row["queue"]), []).append(row)

    queue1 = by_queue.get(1, [])
    assert any(row["flag_ids"] and row["candidate_defect"] == "B" for row in queue1)
    assert any("audio_missing" in row["reason"] for row in queue1)
    assert all(row["priority"] in (1, 2, 3) for row in queue1)
    for row in queue1:
        assert row["context_start_s"] <= row["start_s"]
        assert row["end_s"] <= row["context_end_s"]

    queue2 = by_queue.get(2, [])
    assert queue2
    assert any(row["clip_id"] == "teacher_repeat" and row["flag_ids"] for row in queue2)
    assert any("adjacent word repetition" in row["reason"] for row in queue2)

    queue3 = by_queue.get(3, [])
    assert queue3
    assert all(row["source"] == "game" for row in queue3)
    assert all(row["clip_id"] == "game_clean" for row in queue3)
    assert any(row["clip_id"] == "game_clean" for row in queue3)

    queue4 = by_queue.get(4, [])
    assert queue4
    assert [row["clip_id"] for row in queue4] == ["game_clean"]
    assert queue4[0]["source"] == "game"
    assert all(row["flag_ids"] == [] for row in queue4)
    assert [row["review_id"] for row in rows] == [row["review_id"] for row in
                                                 queue_mod.build_review_queue(clips, meta["config"])]

    with open(run_dir / "review.csv", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv_dict(handle))
    assert len(csv_rows) == len(rows)
    assert {int(row["queue"]) for row in csv_rows} <= {1, 2, 3, 4}


def csv_dict(handle: Any) -> list[dict[str, str]]:
    import csv

    return list(csv.DictReader(handle))


# --------------------------------------------------------------------------- #
#  HTTP server
# --------------------------------------------------------------------------- #

def _start(run_dir: Path, *, allow_writes: bool = False) -> tuple[server_mod.AuditHTTPServer, threading.Thread]:
    server = server_mod.create_server(run_dir, allow_writes=allow_writes, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop(server: server_mod.AuditHTTPServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _request(
    server: server_mod.AuditHTTPServer,
    method: str,
    path: str,
    *,
    token: Any = _MISSING,
    headers: dict[str, str] | None = None,
    payload: Any = _MISSING,
    raw_body: bytes | None = None,
    content_type: str = "application/json",
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    request_headers: dict[str, str] = {}
    if headers:
        request_headers.update(headers)
    if token is _MISSING:
        request_headers.setdefault("X-Audit-Token", server.session_token)
    elif token is not None:
        request_headers["X-Audit-Token"] = str(token)
    body: bytes | None = None
    if raw_body is not None:
        body = raw_body
        request_headers.setdefault("Content-Type", content_type)
    elif payload is not _MISSING:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request_headers.setdefault("Content-Type", content_type)
    conn.request(method, path, body=body, headers=request_headers)
    response = conn.getresponse()
    data = response.read()
    response_headers = {key.lower(): value for key, value in response.getheaders()}
    conn.close()
    return response.status, response_headers, data


def _json(data: bytes) -> Any:
    return json.loads(data.decode("utf-8"))


def _assert_no_cors(headers: dict[str, str]) -> None:
    assert not any(key.startswith("access-control-") for key in headers)


def test_review_server_read_only_security_static_and_audio_ranges(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, run_id="srv_ro")
    clips = _clips_by_id(run_dir)
    audio_path = tmp_path / "dataset" / "audio" / "game_clean.wav"
    server, thread = _start(run_dir, allow_writes=False)
    try:
        status, headers, body = _request(server, "GET", "/api/queue")
        assert status == 200
        _assert_no_cors(headers)
        queue_data = _json(body)
        assert queue_data["run_id"] == "srv_ro"
        assert queue_data["read_only"] is True
        assert [item["queue"] for item in queue_data["items"]]
        item = next(row for row in queue_data["items"] if row["clip_id"] == "game_clean")

        status, headers, body = _request(server, "GET", "/api/clips/game_clean")
        assert status == 200
        clip_data = _json(body)
        assert clip_data["clip"]["clip_id"] == "game_clean"
        assert clip_data["clip"]["text_sha256"] == clips["game_clean"]["text_sha256"]
        assert clip_data["latest_decision"] is None
        assert clip_data["decision_revision"] == 0
        assert isinstance(clip_data["review_items"], list)

        status, _, body = _request(server, "GET", "/api/clips/unknown")
        assert status == 404
        assert _json(body)["error"]["code"] == "clip_not_found"

        status, headers, body = _request(server, "GET", "/api/audio/game_clean")
        assert status == 200
        assert headers["content-type"] == "audio/wav"
        assert headers["accept-ranges"] == "bytes"
        assert headers["content-length"] == str(audio_path.stat().st_size)
        assert body == audio_path.read_bytes()
        _assert_no_cors(headers)

        total = len(body)
        status, headers, body = _request(
            server, "GET", "/api/audio/game_clean", headers={"Range": "bytes=0-15"}
        )
        assert status == 206
        assert headers["content-range"] == f"bytes 0-15/{total}"
        assert headers["content-length"] == "16"
        assert body == audio_path.read_bytes()[:16]

        status, headers, body = _request(
            server, "GET", "/api/audio/game_clean", headers={"Range": "bytes=-10"}
        )
        assert status == 206
        assert headers["content-range"] == f"bytes {total - 10}-{total - 1}/{total}"
        assert body == audio_path.read_bytes()[-10:]

        status, headers, body = _request(
            server, "GET", "/api/audio/game_clean", headers={"Range": "bytes=0-"}
        )
        assert status == 206
        assert body == audio_path.read_bytes()

        huge_digits = "9" * 5000
        for bad_range in (
            "bytes=999999-",
            "bytes=abc",
            "bytes=5-3",
            f"bytes={huge_digits}-",
            f"bytes=0-{huge_digits}",
        ):
            status, headers, _ = _request(
                server, "GET", "/api/audio/game_clean", headers={"Range": bad_range}
            )
            assert status == 416
            assert headers["content-range"] == f"bytes */{total}"

        status, _, _ = _request(server, "GET", "/api/audio/../manifest.json")
        assert status == 404
        status, _, _ = _request(server, "GET", "/api/audio/unknown")
        assert status == 404

        status, headers, body = _request(server, "GET", "/")
        assert status == 200
        assert headers["content-type"].startswith("text/html")
        assert "ручная проверка".encode() in body
        assert b"/static/app.js" in body
        csp = headers.get("content-security-policy", "")
        assert "script-src 'self'" in csp
        assert "script-src 'self' 'unsafe-inline'" not in csp
        assert "frame-ancestors 'none'" in csp
        _assert_no_cors(headers)

        status, _, body = _request(server, "GET", "/static/index.html")
        assert status == 200
        assert "ручная проверка".encode() in body
        assert b"/static/app.js" in body
        for path in ("/static/../server.py", "/static/%2e%2e/server.py", "/static/nope.js"):
            status, _, _ = _request(server, "GET", path)
            assert status == 404

        status, headers, body = _request(server, "HEAD", "/api/queue")
        assert status == 200
        assert body == b""
        assert int(headers["content-length"]) > 0
        status, headers, body = _request(server, "HEAD", "/")
        assert status == 200
        assert body == b""
        assert headers["content-type"].startswith("text/html")

        # Token via query sets an HttpOnly cookie usable for later API calls.
        status, headers, _ = _request(server, "GET", f"/?token={server.session_token}", token=None)
        assert status == 200
        assert "set-cookie" in headers
        assert "HttpOnly" in headers["set-cookie"]
        status, _, _ = _request(
            server, "GET", "/api/queue", token=None,
            headers={"Cookie": f"audit_session={server.session_token}"},
        )
        assert status == 200

        # Auth / host / origin checks.
        status, _, _ = _request(server, "GET", "/api/queue", token=None)
        assert status == 401
        status, _, _ = _request(server, "GET", "/api/queue", token="wrong")
        assert status == 401
        status, _, _ = _request(server, "GET", "/api/queue", token="é")
        assert status == 401
        status, _, _ = _request(server, "GET", "/api/queue?token=%C3%A9", token=None)
        assert status == 401
        status, _, _ = _request(
            server, "GET", "/api/queue", token=None,
            headers={"Cookie": "audit_session=é"},
        )
        assert status == 401
        status, _, _ = _request(
            server, "GET", "/api/queue", headers={"Host": "evil.example"}
        )
        assert status == 403
        status, _, _ = _request(
            server, "GET", "/api/queue", headers={"Host": f"localhost:{server.port}"}
        )
        assert status == 200
        status, _, _ = _request(
            server, "GET", "/api/queue", headers={"Origin": "http://evil.example"}
        )
        assert status == 403
        status, headers, _ = _request(
            server, "GET", "/api/queue", headers={"Origin": f"http://127.0.0.1:{server.port}"}
        )
        assert status == 200
        _assert_no_cors(headers)
        status, headers, _ = _request(server, "OPTIONS", "/api/queue")
        assert status == 405
        _assert_no_cors(headers)

        status, _, body = _request(server, "GET", "/api/decisions/game_clean")
        assert status == 200
        assert _json(body) == {
            "clip_id": "game_clean",
            "revision": 0,
            "latest": None,
            "history": [],
        }
        status, _, body = _request(server, "GET", "/api/run")
        assert status == 200
        assert _json(body)["run"]["run_id"] == "srv_ro"

        # Read-only server must reject writes and leave the journal empty.
        payload = _decision_payload(clips["game_clean"], event_id="ro-1", review_id=item["review_id"])
        status, _, body = _request(server, "POST", "/api/decisions", payload=payload)
        assert status == 403
        assert _json(body)["error"]["code"] == "read_only"
        assert (run_dir / "decisions.jsonl").read_bytes() == b""
    finally:
        _stop(server, thread)


def test_review_server_writable_decisions_errors_and_corruption(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, run_id="srv_rw")
    clips = _clips_by_id(run_dir)
    clip = clips["game_clean"]
    server, thread = _start(run_dir, allow_writes=True)
    try:
        status, _, body = _request(server, "GET", "/api/queue")
        items = _json(body)["items"]
        item = next(row for row in items if row["clip_id"] == "game_clean")
        payload = _decision_payload(clip, event_id="w-1", review_id=item["review_id"])

        status, _, body = _request(server, "POST", "/api/decisions", payload=payload)
        assert status == 201
        result = _json(body)
        assert result["created"] is True
        event1 = result["event"]
        assert event1["revision"] == 1
        assert event1["supersedes"] is None
        journal_lines = (run_dir / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(journal_lines) == 1
        assert json.loads(journal_lines[0]) == event1

        status, _, body = _request(server, "POST", "/api/decisions", payload=payload)
        assert status == 200
        assert _json(body)["created"] is False
        assert _json(body)["event"] == event1
        assert len((run_dir / "decisions.jsonl").read_text(encoding="utf-8").splitlines()) == 1

        status, _, body = _request(
            server, "POST", "/api/decisions", payload={**payload, "verdict": "keep"}
        )
        assert status == 409
        assert _json(body)["error"]["code"] == "event_id_conflict"

        status, _, body = _request(
            server, "POST", "/api/decisions",
            payload={**payload, "event_id": "w-2", "expected_revision": 0},
        )
        assert status == 409
        error = _json(body)["error"]
        assert error["code"] == "revision_conflict"
        assert error["details"]["current_revision"] == 1
        assert error["details"]["latest"]["event_id"] == "w-1"

        second = {**payload, "event_id": "w-2", "expected_revision": 1, "verdict": "exclude_candidate",
                  "defects": [{"code": "A", "start_s": 0.0, "end_s": 0.2}], "comment": "second"}
        status, _, body = _request(server, "POST", "/api/decisions", payload=second)
        assert status == 201
        event2 = _json(body)["event"]
        assert event2["revision"] == 2
        assert event2["supersedes"] == "w-1"
        status, _, body = _request(server, "GET", "/api/decisions/game_clean")
        history = _json(body)
        assert history["revision"] == 2
        assert [event["event_id"] for event in history["history"]] == ["w-1", "w-2"]
        status, _, body = _request(server, "GET", "/api/clips/game_clean")
        assert _json(body)["latest_decision"]["event_id"] == "w-2"

        payload_stale = {**second, "event_id": "w-3", "expected_revision": 2, "wav_sha256": "0" * 64}
        status, _, body = _request(server, "POST", "/api/decisions", payload=payload_stale)
        assert status == 409
        error = _json(body)["error"]
        assert error["code"] == "stale_hash"
        assert error["details"]["field"] == "wav_sha256"
        payload_stale_text = {**second, "event_id": "w-3", "expected_revision": 2, "text_sha256": "0" * 64}
        status, _, body = _request(server, "POST", "/api/decisions", payload=payload_stale_text)
        assert status == 409
        assert _json(body)["error"]["details"]["field"] == "text_sha256"
        payload_unknown = {**second, "event_id": "w-3", "expected_revision": 2, "clip_id": "nope"}
        status, _, body = _request(server, "POST", "/api/decisions", payload=payload_unknown)
        assert status == 404
        assert _json(body)["error"]["code"] == "clip_not_found"
        payload_bad = {**second, "event_id": "w-3", "expected_revision": 2, "verdict": "nope"}
        status, _, body = _request(server, "POST", "/api/decisions", payload=payload_bad)
        assert status == 400
        assert _json(body)["error"]["code"] == "invalid_decision"

        status, _, _ = _request(server, "POST", "/api/decisions", raw_body=b"{not json")
        assert status == 400
        status, _, body = _request(
            server, "POST", "/api/decisions", raw_body=b'{"x": ' + b"9" * 5000 + b"}"
        )
        assert status == 400
        assert _json(body)["error"]["code"] == "invalid_json"
        status, _, body = _request(
            server, "POST", "/api/decisions", raw_body=b'{"event_id": NaN}'
        )
        assert status == 400
        assert _json(body)["error"]["code"] == "invalid_json"
        huge_defect = {
            **second,
            "event_id": "w-3",
            "expected_revision": 2,
            "defects": [{"code": "A", "start_s": 10**400, "end_s": 1.0}],
        }
        status, _, body = _request(
            server, "POST", "/api/decisions", raw_body=json.dumps(huge_defect).encode("utf-8")
        )
        assert status == 400
        assert _json(body)["error"]["code"] == "invalid_decision"
        status, _, _ = _request(
            server, "POST", "/api/decisions", raw_body=b"{}", content_type="text/plain"
        )
        assert status == 415
        status, _, _ = _request(
            server, "POST", "/api/decisions", raw_body=b"x" * (65 * 1024)
        )
        assert status == 413

        before_corrupt = (run_dir / "decisions.jsonl").read_bytes()
        with open(run_dir / "decisions.jsonl", "ab") as handle:
            handle.write(b'{"corrupt": \n')
        after_corrupt = (run_dir / "decisions.jsonl").read_bytes()
        assert after_corrupt != before_corrupt
        status, _, body = _request(server, "GET", "/api/decisions/game_clean")
        assert status == 500
        assert _json(body)["error"]["code"] == "journal_corrupt"
        status, _, body = _request(
            server, "POST", "/api/decisions",
            payload={**second, "event_id": "w-4", "expected_revision": 2},
        )
        assert status == 500
        assert _json(body)["error"]["code"] == "journal_corrupt"
        assert (run_dir / "decisions.jsonl").read_bytes() == after_corrupt
    finally:
        _stop(server, thread)


def test_review_server_serialization_error_returns_json(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, run_id="srv_ser")
    server, thread = _start(run_dir, allow_writes=False)
    try:
        server.meta["status"] = float("nan")
        status, headers, body = _request(server, "GET", "/api/run")
        assert status == 500
        assert headers["content-type"].startswith("application/json")
        assert _json(body)["error"]["code"] == "serialization_error"
        _assert_no_cors(headers)
    finally:
        _stop(server, thread)


def test_cli_review_server_smoke(tmp_path: Path) -> None:
    _make_run(tmp_path, run_id="cli_rv")
    runs_dir = tmp_path / "runs_cli_rv"
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "mita.audit", "review", "--run", "cli_rv",
            "--runs-dir", str(runs_dir), "--port", "0", "--read-only",
        ],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    lines: list[str] = []
    assert proc.stdout is not None and proc.stderr is not None

    def read_stdout() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line.rstrip("\r\n"))

    threading.Thread(target=read_stdout, daemon=True).start()
    try:
        deadline = time.time() + 15.0
        while time.time() < deadline:
            if any(line.startswith("Open: ") for line in lines):
                break
            if proc.poll() is not None:
                break
            time.sleep(0.05)
        url_line = next((line for line in lines if line.startswith("Open: ")), None)
        assert url_line is not None, f"review server did not print URL: {lines!r}"
        url = url_line[len("Open: "):].strip()
        parsed = urlsplit(url)
        assert parsed.hostname == "127.0.0.1"
        assert parsed.port
        token = parsed.query.split("=", 1)[1]
        conn = http.client.HTTPConnection("127.0.0.1", parsed.port, timeout=10)
        conn.request("GET", "/api/queue", headers={"X-Audit-Token": token})
        response = conn.getresponse()
        body = response.read()
        conn.close()
        assert response.status == 200
        assert json.loads(body)["read_only"] is True
        proc.terminate()
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()


def test_review_server_concurrent_posts_single_writer(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, run_id="srv_conc")
    clip = _clips_by_id(run_dir)["game_clean"]
    server, thread = _start(run_dir, allow_writes=True)
    try:
        barrier = threading.Barrier(2)

        def post(event_id: str) -> int:
            payload = _decision_payload(clip, event_id=event_id, expected_revision=0)
            barrier.wait(timeout=5)
            status, _, _ = _request(server, "POST", "/api/decisions", payload=payload)
            return status

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(post, "c-1"), pool.submit(post, "c-2")]
            statuses = sorted(future.result(timeout=15) for future in futures)
        assert statuses == [201, 409]
        lines = (run_dir / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        event = json.loads(lines[0])
        assert event["revision"] == 1
        status, _, body = _request(server, "GET", "/api/decisions/game_clean")
        assert status == 200
        assert _json(body)["revision"] == 1
    finally:
        _stop(server, thread)
