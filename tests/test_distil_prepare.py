"""Offline tests for mita.distil.prepare_data (no network, no real API calls)."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from mita import paths
from mita.distil import prepare_data as pd

TEST_API_BASE = "https://api.example.test/v1"


class FakeResponse:
    def __init__(self, data: bytes = b"", status: int = 200, headers: dict[str, str] | None = None):
        self._data = data
        self.status = status
        self.headers = headers or {}

    def read(self) -> bytes:
        return self._data

    def getcode(self) -> int:
        return self.status

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _make_source_files(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    _write_jsonl(
        source,
        [
            {"id": "s1", "text": "Привет, это Мита."},
            {"id": "s2", "text": "Привет, это Мита."},  # duplicate: keep s1 only
            {"id": "s3", "text": "eval only phrase"},
            {"id": "s4", "text": "Как дела?"},
            {"id": "s5", "text": "Сегодня хорошая погода."},
            {"id": "s6", "text": "Пойдём гулять!"},
        ],
    )
    _write_jsonl(eval_path, [{"id": "e1", "text": "eval only phrase", "text_ref": "eval only phrase"}])
    return source, eval_path


class FakeApi:
    """Локальная подмена сети для main(): speech POST + generation GET."""

    def __init__(
        self,
        *,
        cost_value: float = 0.15,
        cost_error_times: int = 0,
        speech_handler: Any = None,
    ):
        self._lock = threading.Lock()
        self.speech_calls: list[dict[str, Any]] = []
        self.cost_calls: list[dict[str, Any]] = []
        self._counter = 0
        self._cost_errors_left = cost_error_times
        self.cost_value = cost_value
        self.speech_handler = speech_handler

    def __call__(self, req: Any, timeout: float) -> FakeResponse:
        headers = {name.lower(): value for name, value in req.header_items()}
        url = req.full_url
        if url.endswith("/audio/speech"):
            body = json.loads(req.data.decode("utf-8"))
            with self._lock:
                self._counter += 1
                idx = self._counter
                self.speech_calls.append({"url": url, "auth": headers.get("authorization"), "body": body})
            if self.speech_handler is not None:
                return self.speech_handler(self, idx, req, body)
            audio = b"ID3\x04" + bytes([idx % 256]) + b"\x00" * 20
            return FakeResponse(
                audio,
                200,
                {"Content-Type": "audio/mpeg", "X-Generation-Id": f"gen-{idx}"},
            )
        if "/generation?" in url:
            with self._lock:
                self.cost_calls.append({"url": url, "auth": headers.get("authorization")})
                fail_cost = self._cost_errors_left > 0
                if fail_cost:
                    self._cost_errors_left -= 1
            if fail_cost:
                return FakeResponse(b"not-json", 200, {"Content-Type": "application/json"})
            payload = json.dumps({"data": {"total_cost": self.cost_value}}).encode("utf-8")
            return FakeResponse(payload, 200, {"Content-Type": "application/json"})
        raise AssertionError(f"unexpected URL: {url}")


def _base_argv(source: Path, eval_path: Path, out_dir: Path, *extra: str) -> list[str]:
    return ["--source", str(source), "--eval", str(eval_path), "--out-dir", str(out_dir), *extra]


def test_parser_defaults_point_to_artifacts_layout() -> None:
    args = pd.build_parser().parse_args([])
    assert args.source == str(paths.inputs_root() / "raw" / "finetune" / "manifest_train.jsonl")
    assert args.out_dir == str(paths.inputs_root() / "distil")
    assert args.eval == str(paths.eval_root() / "phrases.jsonl")


def test_parse_env_text_quotes_comments_crlf_bom() -> None:
    text = (
        "\ufeff# comment\r\n"
        "API_KEY=abc123\r\n"
        'export QUOTED="a b\\"c" # tail\r\n'
        "SINGLE='x#y'\r\n"
        "INLINE=value # note\r\n"
        "HASH=val#notcomment\r\n"
        "BARE=\r\n"
    )
    values = pd.parse_env_text(text)
    assert values["API_KEY"] == "abc123"
    assert values["QUOTED"] == 'a b"c'
    assert values["SINGLE"] == "x#y"
    assert values["INLINE"] == "value"
    assert values["HASH"] == "val#notcomment"
    assert values["BARE"] == ""


def test_load_dotenv_reads_utf8_bom_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("\ufeffAPI_KEY='secret-value'\r\n", encoding="utf-8")
    assert pd.load_dotenv(env_file)["API_KEY"] == "secret-value"


def test_resolve_api_key_priority_and_no_key_in_source() -> None:
    env = {"API_KEY": "env-primary"}
    dotenv = {"API_KEY": "dot-primary"}

    key, source = pd.resolve_api_key("cli-key", env=env, dotenv_values=dotenv)
    assert (key, source) == ("cli-key", "--api-key")

    key, source = pd.resolve_api_key(None, env=env, dotenv_values=dotenv)
    assert (key, source) == ("env-primary", "env API_KEY")

    key, source = pd.resolve_api_key(None, env={}, dotenv_values=dotenv)
    assert (key, source) == ("dot-primary", ".env API_KEY")

    key, source = pd.resolve_api_key(None, env={}, dotenv_values={})
    assert (key, source) == (None, None)
    for label in ("--api-key", "env API_KEY", ".env API_KEY"):
        assert "cli-key" not in label and "env-primary" not in label and "dot-primary" not in label


def test_resolve_api_base_priority_validation_and_normalization() -> None:
    env = {"API_BASE": "https://env.example.test/v1/"}
    dotenv = {"API_BASE": "https://dot.example.test/api/"}

    assert pd.resolve_api_base("https://cli.example.test/v1///", env=env, dotenv_values=dotenv) == (
        "https://cli.example.test/v1",
        "--api-base",
    )
    assert pd.resolve_api_base(None, env=env, dotenv_values=dotenv) == (
        "https://env.example.test/v1",
        "env API_BASE",
    )
    assert pd.resolve_api_base(None, env={}, dotenv_values=dotenv) == (
        "https://dot.example.test/api",
        ".env API_BASE",
    )
    assert pd.resolve_api_base("   ", env={"API_BASE": "  https://env.example.test/v1  "}, dotenv_values={}) == (
        "https://env.example.test/v1",
        "env API_BASE",
    )
    assert pd.resolve_api_base(None, env={}, dotenv_values={}) == (None, None)
    with pytest.raises(pd.PrepareError):
        pd.resolve_api_base("ftp://bad.example.test/v1", env={}, dotenv_values={})
    with pytest.raises(pd.PrepareError):
        pd.resolve_api_base("not-a-url", env={}, dotenv_values={})


def test_select_texts_dedup_eval_seed_and_provenance() -> None:
    rows = [
        {"source_id": "a", "text": "Привет."},
        {"source_id": "b", "text": "Привет."},  # duplicate
        {"source_id": "c", "text": "Eval phrase"},
        {"source_id": "d", "text": "Раз"},
        {"source_id": "e", "text": "Два"},
        {"source_id": "f", "text": "Три"},
    ]
    eval_texts = {"Eval phrase"}
    selected = pd.select_texts(rows, eval_texts, limit=3, seed=42)
    assert len(selected) == 3
    assert len({item["text"] for item in selected}) == 3
    assert all(item["text"] not in eval_texts for item in selected)
    assert {item["source_id"] for item in selected} <= {"a", "d", "e", "f"}

    again = pd.select_texts(rows, eval_texts, limit=3, seed=42)
    assert selected == again

    everything = pd.select_texts(rows, eval_texts, limit=100, seed=42)
    assert {item["source_id"] for item in everything} == {"a", "d", "e", "f"}
    assert next(item for item in everything if item["text"] == "Привет.")["source_id"] == "a"


def test_build_phrase_rows_ids_and_counts() -> None:
    selected = [
        {"source_id": "s1", "text": "Привет"},
        {"source_id": "s2", "text": "ok"},
    ]
    rows = pd.build_phrase_rows(selected, "data/raw/finetune/manifest_train.jsonl", limit=100)
    assert [row["phrase_id"] for row in rows] == ["p001", "p002"]
    assert rows[0]["source"] == "data/raw/finetune/manifest_train.jsonl"
    assert rows[0]["source_id"] == "s1"
    assert rows[0]["chars"] == 6
    assert rows[0]["utf8_bytes"] == 12
    assert rows[1]["chars"] == 2
    assert rows[1]["utf8_bytes"] == 2

    wide = pd.build_phrase_rows(selected, "src", limit=1000)
    assert [row["phrase_id"] for row in wide] == ["p0001", "p0002"]


def test_redact_hides_key_and_bearer_values() -> None:
    text = "key=secret-123 Authorization: Bearer secret-123 bearer tok.en/+="
    result = pd.redact(text, ["secret-123"])
    assert "secret-123" not in result
    assert "tok.en" not in result
    assert "***" in result
    assert "Bearer ***" in result


def test_check_audio_response_validation() -> None:
    assert pd.check_audio_response(b"", "audio/mpeg")[0] == "пустой ответ (0 байт аудио)"
    assert pd.check_audio_response(b'{"error": "secret"}', "audio/mpeg", ["secret"])[0] is not None
    assert "secret" not in str(pd.check_audio_response(b'{"error": "secret"}', "audio/mpeg", ["secret"])[0])
    assert pd.check_audio_response(b"plain error", "text/plain")[0] is not None
    assert pd.check_audio_response(b"{}", "application/json")[0] is not None

    error, warning = pd.check_audio_response(b"ID3\x04\x00\x00", "audio/mpeg")
    assert error is None and warning is None
    error, warning = pd.check_audio_response(b"\xff\xfb\x90\x64", "audio/mpeg")
    assert error is None and warning is None
    error, warning = pd.check_audio_response(b"not-an-mp3", "audio/mpeg")
    assert error is None and warning is not None


def test_send_speech_retries_transient_but_not_4xx(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(pd.time, "sleep", lambda value: sleeps.append(value))
    calls: list[str] = []

    def fake_urlopen(req: Any, timeout: float) -> FakeResponse:
        calls.append(req.full_url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {}, io.BytesIO(b"busy"))
        if len(calls) == 2:
            raise urllib.error.URLError("temporary network error")
        return FakeResponse(b"ID3\x00\x00", 200, {"Content-Type": "audio/mpeg", "X-Generation-Id": "gen-1"})

    monkeypatch.setattr(pd, "_urlopen", fake_urlopen)
    payload = pd.build_payload("fish-audio/s3-pro", "Привет", "voice-id")
    result = pd.send_speech(payload, "TEST_KEY", ("TEST_KEY",), timeout=1.0, retries=2, api_base=TEST_API_BASE)
    assert result["ok"] is True
    assert result["attempts"] == 3
    assert result["generation_id"] == "gen-1"
    assert sleeps == [0.5, 1.0]
    assert len(calls) == 3

    calls.clear()
    sleeps.clear()

    def fake_400(req: Any, timeout: float) -> FakeResponse:
        calls.append(req.full_url)
        body = json.dumps({"error": "bad request for TEST_KEY"}).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(body))

    monkeypatch.setattr(pd, "_urlopen", fake_400)
    result = pd.send_speech(payload, "TEST_KEY", ("TEST_KEY",), timeout=1.0, retries=2, api_base=TEST_API_BASE)
    assert result["ok"] is False
    assert result["http_status"] == 400
    assert result["attempts"] == 1
    assert len(calls) == 1
    assert sleeps == []
    assert "TEST_KEY" not in str(result["error"])
    assert "***" in str(result["error"])


def test_main_dry_run_and_texts_only_need_no_key_or_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    source, eval_path = _make_source_files(tmp_path)
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_BASE", raising=False)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network access is not allowed here")

    monkeypatch.setattr(pd, "_urlopen", boom)
    monkeypatch.setattr(pd, "load_dotenv", lambda *args, **kwargs: {})

    dry_out = tmp_path / "dry-out"
    rc = pd.main(
        ["--source", str(source), "--eval", str(eval_path), "--out-dir", str(dry_out), "--limit", "4", "--dry-run"]
    )
    assert rc == 0
    assert not dry_out.exists()
    plan_out = capsys.readouterr().out
    assert "DRY RUN" in plan_out
    assert "fish-audio/s3-pro" in plan_out
    assert "aea35143103e4d91b403460d4790b814" in plan_out
    assert "20" in plan_out  # 4 phrases x 5 takes planned clips
    assert "phrases.jsonl" in plan_out
    assert "API base: <не задан>" in plan_out

    # Dry-run с заданными API_BASE/API_KEY печатает base, но не ключ.
    monkeypatch.setenv("API_BASE", TEST_API_BASE)
    monkeypatch.setenv("API_KEY", "DRY_RUN_SECRET_KEY")
    rc = pd.main(
        ["--source", str(source), "--eval", str(eval_path), "--out-dir", str(dry_out), "--limit", "4", "--dry-run"]
    )
    assert rc == 0
    assert not dry_out.exists()
    plan_with_base = capsys.readouterr().out
    assert f"API base: {TEST_API_BASE}" in plan_with_base
    assert "DRY_RUN_SECRET_KEY" not in plan_with_base

    texts_out = tmp_path / "texts-out"
    rc = pd.main(
        [
            "--source",
            str(source),
            "--eval",
            str(eval_path),
            "--out-dir",
            str(texts_out),
            "--limit",
            "4",
            "--texts-only",
        ]
    )
    assert rc == 0
    phrases_file = texts_out / "texts" / "phrases.jsonl"
    assert phrases_file.is_file()
    rows = [json.loads(line) for line in phrases_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4
    assert [row["phrase_id"] for row in rows] == ["p001", "p002", "p003", "p004"]
    assert all("eval only phrase" != row["text"] for row in rows)
    assert not (texts_out / "manifests").exists()
    assert not (texts_out / "audio").exists()


def test_main_fake_http_manifest_format_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    source, eval_path = _make_source_files(tmp_path)
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    out_dir = tmp_path / "out"
    calls: dict[str, list[dict[str, Any]]] = {"speech": [], "cost": []}

    def fake_urlopen(req: Any, timeout: float) -> FakeResponse:
        headers = {name.lower(): value for name, value in req.header_items()}
        url = req.full_url
        if url.endswith("/audio/speech"):
            body = json.loads(req.data.decode("utf-8"))
            call_index = len(calls["speech"]) + 1
            calls["speech"].append({"url": url, "auth": headers.get("authorization"), "body": body})
            audio = b"ID3\x04" + bytes([call_index]) + b"\x00" * 20
            return FakeResponse(
                audio,
                200,
                {"Content-Type": "audio/mpeg", "X-Generation-Id": f"gen-{call_index}"},
            )
        if "/generation?" in url:
            calls["cost"].append({"url": url, "auth": headers.get("authorization")})
            return FakeResponse(
                json.dumps({"data": {"total_cost": 0.15}}).encode("utf-8"),
                200,
                {"Content-Type": "application/json"},
            )
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(pd, "_urlopen", fake_urlopen)
    argv = [
        "--source",
        str(source),
        "--eval",
        str(eval_path),
        "--out-dir",
        str(out_dir),
        "--limit",
        "4",
        "--takes",
        "2",
        "--seed",
        "42",
        "--concurrency",
        "2",
        "--retries",
        "0",
        "--api-key",
        "TEST_SECRET_KEY",
        "--api-base",
        TEST_API_BASE,
    ]
    rc = pd.main(argv)
    assert rc == 0
    assert len(calls["speech"]) == 8
    assert len(calls["cost"]) == 8
    for call in calls["speech"]:
        assert call["url"] == f"{TEST_API_BASE}/audio/speech"
        assert call["auth"] == "Bearer TEST_SECRET_KEY"
        assert call["body"] == {
            "model": "fish-audio/s3-pro",
            "input": call["body"]["input"],
            "voice": "aea35143103e4d91b403460d4790b814",
            "response_format": "mp3",
        }
        assert call["body"]["input"] in {"Привет, это Мита.", "Как дела?", "Сегодня хорошая погода.", "Пойдём гулять!"}

    text_rows = [
        json.loads(line) for line in (out_dir / "texts" / "phrases.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["phrase_id"] for row in text_rows] == ["p001", "p002", "p003", "p004"]
    assert len({row["text"] for row in text_rows}) == 4
    assert all(row["text"] != "eval only phrase" for row in text_rows)
    for row in text_rows:
        assert row["source"] == "source.jsonl"
        assert row["chars"] == len(row["text"])
        assert row["utf8_bytes"] == len(row["text"].encode("utf-8"))

    manifest_path = out_dir / "manifests" / "teacher_audio.jsonl"
    manifest_rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert len(manifest_rows) == 8
    keys = [(row["phrase_id"], row["take"]) for row in manifest_rows]
    assert keys == sorted(keys)
    required_fields = {
        "clip_id",
        "phrase_id",
        "take",
        "text",
        "chars",
        "utf8_bytes",
        "audio_path",
        "audio_bytes",
        "sha256",
        "model",
        "voice",
        "response_format",
        "latency_s",
        "generation_id",
        "cost_rub",
        "created_at",
        "http_status",
    }
    for row in manifest_rows:
        assert required_fields <= set(row)
        assert row["clip_id"] == f"{row['phrase_id']}_{row['take']:02d}"
        assert row["http_status"] == 200
        assert row["response_format"] == "mp3"
        assert row["cost_rub"] == 0.15
        audio_file = tmp_path / row["audio_path"]
        data = audio_file.read_bytes()
        assert data
        assert row["audio_bytes"] == len(data)
        assert row["sha256"] == hashlib.sha256(data).hexdigest()
        assert row["audio_path"].startswith("out/audio/fish-audio_s3-pro/")

    failures_path = out_dir / "manifests" / "failures.jsonl"
    assert failures_path.read_text(encoding="utf-8") == ""
    summary = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["api_base"] == TEST_API_BASE
    assert summary["config"]["model"] == "fish-audio/s3-pro"
    assert summary["config"]["voice"] == "aea35143103e4d91b403460d4790b814"
    assert summary["config"]["limit"] == 4
    assert summary["config"]["takes"] == 2
    assert summary["config"]["seed"] == 42
    assert summary["config"]["concurrency"] == 2
    assert summary["counts"]["planned"] == 8
    assert summary["counts"]["ok"] == 8
    assert summary["counts"]["failed"] == 0
    assert summary["counts"]["skipped_existing"] == 0
    assert summary["total_cost_rub"] == pytest.approx(1.2)
    assert summary["total_audio_bytes"] == sum(row["audio_bytes"] for row in manifest_rows)
    assert summary["started_at"].endswith("Z") and summary["finished_at"].endswith("Z")
    assert summary["text_file"] == "out/texts/phrases.jsonl"

    output = capsys.readouterr()
    blob = output.out + output.err
    for path in (
        out_dir / "texts" / "phrases.jsonl",
        manifest_path,
        failures_path,
        out_dir / "manifests" / "summary.json",
    ):
        blob += path.read_text(encoding="utf-8")
    assert "TEST_SECRET_KEY" not in blob
    assert "Bearer TEST_SECRET_KEY" not in blob
    assert "ok 0." in output.out or " ok " in output.out

    # Resume: all 8 clips exist with matching sha256 -> zero new network calls.
    rc2 = pd.main(argv)
    assert rc2 == 0
    assert len(calls["speech"]) == 8
    assert len(calls["cost"]) == 8
    summary2 = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary2["counts"]["planned"] == 8
    assert summary2["counts"]["ok"] == 0
    assert summary2["counts"]["failed"] == 0
    assert summary2["counts"]["skipped_existing"] == 8
    assert summary2["counts"]["manifest_clips"] == 8
    assert summary2["total_cost_rub"] == pytest.approx(1.2)
    assert "skip" in capsys.readouterr().out


def test_main_401_stops_partial_summary_and_redacts_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    source = tmp_path / "source.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    _write_jsonl(source, [{"id": f"s{i}", "text": f"Фраза {i}"} for i in range(1, 4)])
    _write_jsonl(eval_path, [{"id": "e1", "text": "Не совпадает"}])
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    out_dir = tmp_path / "out-401"
    speech_calls: list[str] = []

    def fake_urlopen(req: Any, timeout: float) -> FakeResponse:
        speech_calls.append(req.full_url)
        body = json.dumps({"error": "invalid key TEST_SECRET_KEY"}).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(body))

    monkeypatch.setattr(pd, "_urlopen", fake_urlopen)
    rc = pd.main(
        [
            "--source",
            str(source),
            "--eval",
            str(eval_path),
            "--out-dir",
            str(out_dir),
            "--limit",
            "3",
            "--takes",
            "1",
            "--concurrency",
            "1",
            "--retries",
            "0",
            "--api-key",
            "TEST_SECRET_KEY",
            "--api-base",
            TEST_API_BASE,
        ]
    )
    assert rc == 2
    assert len(speech_calls) == 1

    summary = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary["stop_reason"] == "http_401"
    assert summary["counts"]["planned"] == 3
    assert summary["counts"]["ok"] == 0
    assert summary["counts"]["failed"] == 1
    assert summary["counts"]["skipped_existing"] == 0
    assert summary["counts"]["not_attempted"] == 2
    assert (out_dir / "texts" / "phrases.jsonl").is_file()
    assert (out_dir / "manifests" / "teacher_audio.jsonl").read_text(encoding="utf-8") == ""

    failures = [
        json.loads(line) for line in (out_dir / "manifests" / "failures.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(failures) == 1
    failed = failures[0]
    assert failed["http_status"] == 401
    assert failed["model"] == "fish-audio/s3-pro"
    assert failed["voice"] == "aea35143103e4d91b403460d4790b814"
    assert failed["take"] == 1
    assert "TEST_SECRET_KEY" not in json.dumps(failed, ensure_ascii=False)
    assert "***" in failed["error"]

    output = capsys.readouterr()
    blob = output.out + output.err + json.dumps(summary, ensure_ascii=False) + json.dumps(failures, ensure_ascii=False)
    assert "TEST_SECRET_KEY" not in blob
    assert "Bearer TEST_SECRET_KEY" not in blob
    assert "ОСТАНОВКА: HTTP 401" in output.out


def test_redirect_handler_refuses_redirects() -> None:
    req = urllib.request.Request(f"{TEST_API_BASE}/audio/speech")
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        pd._RefuseRedirectHandler().redirect_request(
            req, None, 302, "Found", {"Location": "https://evil.example/steal"}, "https://evil.example/steal"
        )
    assert exc_info.value.code == 302
    assert any(isinstance(handler, pd._RefuseRedirectHandler) for handler in pd._SAFE_OPENER.handlers)


def test_fetch_generation_cost_retries_and_error_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(pd.time, "sleep", lambda value: sleeps.append(value))
    calls: list[str] = []

    def flaky_urlopen(req: Any, timeout: float) -> FakeResponse:
        calls.append(req.full_url)
        if len(calls) <= 2:
            raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {}, io.BytesIO(b"busy"))
        payload = json.dumps({"data": {"total_cost": 0.25}}).encode("utf-8")
        return FakeResponse(payload, 200, {"Content-Type": "application/json"})

    monkeypatch.setattr(pd, "_urlopen", flaky_urlopen)
    cost, error = pd.fetch_generation_cost("gen-1", "TEST_KEY", ("TEST_KEY",), 1.0, retries=2, api_base=TEST_API_BASE)
    assert (cost, error) == (0.25, None)
    assert len(calls) == 3
    assert sleeps == [0.5, 1.0]

    def bad_json_urlopen(req: Any, timeout: float) -> FakeResponse:
        calls.append(req.full_url)
        return FakeResponse(b"{broken", 200, {"Content-Type": "application/json"})

    calls.clear()
    sleeps.clear()
    monkeypatch.setattr(pd, "_urlopen", bad_json_urlopen)
    cost, error = pd.fetch_generation_cost("gen-1", "TEST_KEY", ("TEST_KEY",), 1.0, retries=2, api_base=TEST_API_BASE)
    assert cost is None and "JSON" in str(error)
    assert len(calls) == 1

    def missing_data_urlopen(req: Any, timeout: float) -> FakeResponse:
        return FakeResponse(b'{"nope": 1}', 200, {"Content-Type": "application/json"})

    monkeypatch.setattr(pd, "_urlopen", missing_data_urlopen)
    cost, error = pd.fetch_generation_cost("gen-1", "TEST_KEY", ("TEST_KEY",), 1.0, retries=2, api_base=TEST_API_BASE)
    assert cost is None and "data" in str(error)

    def http_400_urlopen(req: Any, timeout: float) -> FakeResponse:
        calls.append(req.full_url)
        body = json.dumps({"error": "bad request TEST_KEY"}).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(body))

    calls.clear()
    monkeypatch.setattr(pd, "_urlopen", http_400_urlopen)
    cost, error = pd.fetch_generation_cost("gen-1", "TEST_KEY", ("TEST_KEY",), 1.0, retries=2, api_base=TEST_API_BASE)
    assert cost is None and len(calls) == 1 and "TEST_KEY" not in str(error)

    def no_network(req: Any, timeout: float) -> FakeResponse:
        raise AssertionError("network must not be called without generation id")

    monkeypatch.setattr(pd, "_urlopen", no_network)
    cost, error = pd.fetch_generation_cost(None, "TEST_KEY", ("TEST_KEY",), 1.0, retries=2, api_base=TEST_API_BASE)
    assert cost is None and "X-Generation-Id" in str(error)


@pytest.mark.parametrize("status", [401, 402])
def test_401_and_402_are_not_retried(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    sleeps: list[float] = []
    calls: list[str] = []
    monkeypatch.setattr(pd.time, "sleep", lambda value: sleeps.append(value))

    def fake_urlopen(req: Any, timeout: float) -> FakeResponse:
        calls.append(req.full_url)
        body = json.dumps({"error": "auth/problem TEST_KEY"}).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, status, "error", {}, io.BytesIO(body))

    monkeypatch.setattr(pd, "_urlopen", fake_urlopen)
    payload = pd.build_payload("fish-audio/s3-pro", "Привет", "voice-id")
    result = pd.send_speech(payload, "TEST_KEY", ("TEST_KEY",), timeout=1.0, retries=2, api_base=TEST_API_BASE)
    assert result["ok"] is False
    assert result["http_status"] == status
    assert result["attempts"] == 1
    assert len(calls) == 1
    assert sleeps == []
    assert "TEST_KEY" not in str(result["error"])


def test_no_key_exits_1_without_network_or_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    source, eval_path = _make_source_files(tmp_path)
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_BASE", raising=False)
    monkeypatch.setattr(pd, "load_dotenv", lambda *args, **kwargs: {})

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network must not be used without a key")

    monkeypatch.setattr(pd, "_urlopen", boom)
    out_dir = tmp_path / "no-key-out"
    rc = pd.main(_base_argv(source, eval_path, out_dir, "--limit", "1", "--takes", "1"))
    assert rc == 1
    assert not out_dir.exists()
    captured = capsys.readouterr()
    assert "не задан API-ключ" in captured.err


def test_missing_api_base_exits_1_without_network_or_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    source, eval_path = _make_source_files(tmp_path)
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_BASE", raising=False)
    monkeypatch.setattr(pd, "load_dotenv", lambda *args, **kwargs: {})

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network must not be used without API_BASE")

    monkeypatch.setattr(pd, "_urlopen", boom)
    out_dir = tmp_path / "no-base-out"
    rc = pd.main(_base_argv(source, eval_path, out_dir, "--limit", "1", "--takes", "1", "--api-key", "TEST_SECRET_KEY"))
    assert rc == 1
    assert not out_dir.exists()
    captured = capsys.readouterr()
    assert "не задан API_BASE" in captured.err
    assert "TEST_SECRET_KEY" not in captured.out + captured.err


def test_audio_write_failure_retains_generation_and_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    source, eval_path = _make_source_files(tmp_path)
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    api = FakeApi()
    monkeypatch.setattr(pd, "_urlopen", api)
    original_atomic_write = pd.atomic_write_bytes

    def fail_mp3(path: Path, data: bytes) -> None:
        if Path(path).suffix == ".mp3":
            raise OSError("disk full")
        original_atomic_write(path, data)

    monkeypatch.setattr(pd, "atomic_write_bytes", fail_mp3)
    out_dir = tmp_path / "out-write-fail"
    rc = pd.main(
        _base_argv(
            source,
            eval_path,
            out_dir,
            "--limit",
            "1",
            "--takes",
            "1",
            "--concurrency",
            "1",
            "--retries",
            "0",
            "--api-key",
            "TEST_SECRET_KEY",
            "--api-base",
            TEST_API_BASE,
        )
    )
    assert rc == 0
    assert len(api.speech_calls) == 1
    manifest_path = out_dir / "manifests" / "teacher_audio.jsonl"
    assert manifest_path.read_text(encoding="utf-8") == ""
    failures = [
        json.loads(line) for line in (out_dir / "manifests" / "failures.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(failures) == 1
    assert failures[0]["http_status"] == 200
    assert failures[0]["generation_id"] == "gen-1"
    assert failures[0]["cost_rub"] == 0.15
    assert "не удалось сохранить аудио" in failures[0]["error"]
    assert not list((out_dir / "audio").rglob("*.mp3"))
    summary = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["ok"] == 0
    assert summary["counts"]["failed"] == 1
    assert summary["counts"]["manifest_clips"] == 0
    assert summary["run_cost_rub"] == pytest.approx(0.15)
    assert summary["total_cost_rub"] == 0.0
    assert summary["cost_missing"] == 0
    assert "TEST_SECRET_KEY" not in capsys.readouterr().out


def test_cost_fetch_failure_records_missing_cost_in_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, eval_path = _make_source_files(tmp_path)
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    api = FakeApi(cost_error_times=1)
    monkeypatch.setattr(pd, "_urlopen", api)
    out_dir = tmp_path / "out-cost-missing"
    rc = pd.main(
        _base_argv(
            source,
            eval_path,
            out_dir,
            "--limit",
            "1",
            "--takes",
            "1",
            "--concurrency",
            "1",
            "--retries",
            "0",
            "--api-key",
            "TEST_SECRET_KEY",
            "--api-base",
            TEST_API_BASE,
        )
    )
    assert rc == 0
    rows = [
        json.loads(line)
        for line in (out_dir / "manifests" / "teacher_audio.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["cost_rub"] is None
    assert rows[0]["cost_error"]
    summary = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary["total_cost_rub"] == 0.0
    assert summary["run_cost_rub"] == 0.0
    assert summary["cost_missing"] == 1
    assert summary["run_cost_missing"] == 1


def test_402_with_concurrent_200_drains_inflight_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    source, eval_path = _make_source_files(tmp_path)
    monkeypatch.setattr(pd, "ROOT", tmp_path)

    def speech_handler(api: FakeApi, idx: int, req: Any, body: dict[str, Any]) -> FakeResponse:
        if idx == 1:
            payload = json.dumps({"error": "no money for TEST_SECRET_KEY"}).encode("utf-8")
            raise urllib.error.HTTPError(req.full_url, 402, "Payment Required", {}, io.BytesIO(payload))
        return FakeResponse(
            b"ID3\x04\x00\x00paid-ok",
            200,
            {"Content-Type": "audio/mpeg", "X-Generation-Id": "gen-ok"},
        )

    api = FakeApi(speech_handler=speech_handler)
    monkeypatch.setattr(pd, "_urlopen", api)
    out_dir = tmp_path / "out-402"
    rc = pd.main(
        _base_argv(
            source,
            eval_path,
            out_dir,
            "--limit",
            "3",
            "--takes",
            "1",
            "--concurrency",
            "2",
            "--retries",
            "2",
            "--api-key",
            "TEST_SECRET_KEY",
            "--api-base",
            TEST_API_BASE,
        )
    )
    assert rc == 2
    assert len(api.speech_calls) == 2  # 402 не повторялся, 3-я задача не стартовала

    manifest_rows = [
        json.loads(line)
        for line in (out_dir / "manifests" / "teacher_audio.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    failures = [
        json.loads(line) for line in (out_dir / "manifests" / "failures.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(manifest_rows) == 1
    assert len(failures) == 1
    assert failures[0]["http_status"] == 402
    assert manifest_rows[0]["http_status"] == 200
    assert manifest_rows[0]["clip_id"] != failures[0]["clip_id"]
    assert manifest_rows[0]["cost_rub"] == 0.15
    audio_file = tmp_path / manifest_rows[0]["audio_path"]
    assert audio_file.read_bytes() == b"ID3\x04\x00\x00paid-ok"
    assert manifest_rows[0]["sha256"] == hashlib.sha256(audio_file.read_bytes()).hexdigest()

    summary = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary["stop_reason"] == "http_402"
    assert summary["counts"]["planned"] == 3
    assert summary["counts"]["ok"] == 1
    assert summary["counts"]["failed"] == 1
    assert summary["counts"]["skipped_existing"] == 0
    assert summary["counts"]["not_attempted"] == 1
    assert summary["counts"]["manifest_clips"] == 1
    assert summary["run_cost_rub"] == pytest.approx(0.15)
    assert summary["total_cost_rub"] == pytest.approx(0.15)
    assert summary["cost_missing"] == 0
    output = capsys.readouterr()
    blob = output.out + output.err + json.dumps(manifest_rows) + json.dumps(failures)
    assert "TEST_SECRET_KEY" not in blob
    assert "Bearer TEST_SECRET_KEY" not in blob


def test_manifest_preserves_rows_outside_plan_and_no_refetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, eval_path = _make_source_files(tmp_path)
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    api = FakeApi()
    monkeypatch.setattr(pd, "_urlopen", api)
    out_dir = tmp_path / "out-preserve"
    base = _base_argv(
        source,
        eval_path,
        out_dir,
        "--takes",
        "1",
        "--concurrency",
        "1",
        "--retries",
        "0",
        "--api-key",
        "TEST_SECRET_KEY",
        "--api-base",
        TEST_API_BASE,
    )
    assert pd.main([*base, "--limit", "3"]) == 0
    assert len(api.speech_calls) == 3
    manifest_path = out_dir / "manifests" / "teacher_audio.jsonl"
    rows3 = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert [row["clip_id"] for row in rows3] == ["p001_01", "p002_01", "p003_01"]
    p003_before = rows3[2]
    summary3 = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary3["total_cost_rub"] == pytest.approx(0.45)
    assert summary3["run_cost_rub"] == pytest.approx(0.45)

    # limit 3 -> limit 2: p003 не входит в текущий план, но его строка/аудио сохраняются.
    assert pd.main([*base, "--limit", "2"]) == 0
    assert len(api.speech_calls) == 3
    rows2 = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert [row["clip_id"] for row in rows2] == ["p001_01", "p002_01", "p003_01"]
    assert rows2[2] == p003_before
    assert (tmp_path / rows2[2]["audio_path"]).is_file()
    summary2 = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary2["counts"]["planned"] == 2
    assert summary2["counts"]["ok"] == 0
    assert summary2["counts"]["skipped_existing"] == 2
    assert summary2["counts"]["manifest_clips"] == 3
    assert summary2["total_cost_rub"] == pytest.approx(0.45)
    assert summary2["run_cost_rub"] == 0.0
    assert summary2["cost_missing"] == 0

    # Возврат к limit 3 ничего не перезапрашивает, включая p003.
    assert pd.main([*base, "--limit", "3"]) == 0
    assert len(api.speech_calls) == 3
    summary3b = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary3b["counts"]["skipped_existing"] == 3
    assert summary3b["counts"]["ok"] == 0
    assert summary3b["counts"]["manifest_clips"] == 3
    assert summary3b["total_cost_rub"] == pytest.approx(0.45)
    assert summary3b["run_cost_rub"] == 0.0


def test_resume_invalidates_missing_corrupt_and_sha_mismatch_mp3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, eval_path = _make_source_files(tmp_path)
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    api = FakeApi()
    monkeypatch.setattr(pd, "_urlopen", api)
    out_dir = tmp_path / "out-invalidate"
    argv = _base_argv(
        source,
        eval_path,
        out_dir,
        "--limit",
        "2",
        "--takes",
        "1",
        "--concurrency",
        "1",
        "--retries",
        "0",
        "--api-key",
        "TEST_SECRET_KEY",
        "--api-base",
        TEST_API_BASE,
    )
    assert pd.main(argv) == 0
    assert len(api.speech_calls) == 2
    manifest_path = out_dir / "manifests" / "teacher_audio.jsonl"
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    p001, p002 = rows
    p001_audio = tmp_path / p001["audio_path"]
    p002_audio = tmp_path / p002["audio_path"]

    # 1) Пропал mp3 -> перегенерируется только p001.
    p001_audio.unlink()
    assert pd.main(argv) == 0
    assert len(api.speech_calls) == 3
    summary = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["ok"] == 1
    assert summary["counts"]["skipped_existing"] == 1
    assert p001_audio.is_file()
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert hashlib.sha256(p001_audio.read_bytes()).hexdigest() == rows[0]["sha256"]

    # 2) Испорчен mp3 -> перегенерируется только p002, sha256 в манифесте обновляется.
    p002_audio.write_bytes(b"corrupt")
    assert pd.main(argv) == 0
    assert len(api.speech_calls) == 4
    summary = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["ok"] == 1
    assert summary["counts"]["skipped_existing"] == 1
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert hashlib.sha256(p002_audio.read_bytes()).hexdigest() == rows[1]["sha256"]
    assert rows[1]["sha256"] != p002["sha256"]

    # 3) sha256 в манифесте не совпадает с файлом -> перегенерируется только p001.
    rows[0]["sha256"] = "0" * 64
    manifest_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    assert pd.main(argv) == 0
    assert len(api.speech_calls) == 5
    summary = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["ok"] == 1
    assert summary["counts"]["skipped_existing"] == 1
    assert summary["total_cost_rub"] == pytest.approx(0.3)
    assert summary["run_cost_rub"] == pytest.approx(0.15)
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["sha256"] == hashlib.sha256(p001_audio.read_bytes()).hexdigest()

    # 4) Неверный audio_path в манифесте -> metadata mismatch, клип перегенерируется.
    rows[1]["audio_path"] = "data/distil/audio/wrong/p002_01.mp3"
    manifest_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    assert pd.main(argv) == 0
    assert len(api.speech_calls) == 6
    summary = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["ok"] == 1
    assert summary["counts"]["skipped_existing"] == 1
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert rows[1]["audio_path"] == pd.repo_relative_posix(p002_audio)
    assert p002_audio.is_file()


def test_conflicting_clip_metadata_is_clear_error_and_preserves_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    source, eval_path = _make_source_files(tmp_path)
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    api = FakeApi()
    monkeypatch.setattr(pd, "_urlopen", api)
    out_dir = tmp_path / "out-conflict"
    argv = _base_argv(
        source,
        eval_path,
        out_dir,
        "--limit",
        "2",
        "--takes",
        "1",
        "--concurrency",
        "1",
        "--retries",
        "0",
        "--api-key",
        "TEST_SECRET_KEY",
        "--api-base",
        TEST_API_BASE,
    )
    assert pd.main(argv) == 0
    assert len(api.speech_calls) == 2
    manifest_path = out_dir / "manifests" / "teacher_audio.jsonl"
    manifest_before = manifest_path.read_text(encoding="utf-8")

    rc = pd.main([*argv, "--model", "fish-audio/drama-3"])
    assert rc == 1
    assert len(api.speech_calls) == 2
    assert manifest_path.read_text(encoding="utf-8") == manifest_before
    captured = capsys.readouterr()
    assert "Конфликт clip_id" in captured.err
    assert "TEST_SECRET_KEY" not in captured.out + captured.err


def test_durable_manifest_survives_crash_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    source, eval_path = _make_source_files(tmp_path)
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    api = FakeApi()
    monkeypatch.setattr(pd, "_urlopen", api)
    out_dir = tmp_path / "out-crash"
    argv = _base_argv(
        source,
        eval_path,
        out_dir,
        "--limit",
        "2",
        "--takes",
        "1",
        "--concurrency",
        "1",
        "--retries",
        "0",
        "--api-key",
        "TEST_SECRET_KEY",
        "--api-base",
        TEST_API_BASE,
    )
    original_print = print

    def crashing_print(*args: Any, **kwargs: Any) -> None:
        message = " ".join(str(arg) for arg in args)
        if " ok " in message:
            raise RuntimeError("simulated crash")
        original_print(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr("builtins.print", crashing_print)
        with pytest.raises(RuntimeError, match="simulated crash"):
            pd.main(argv)

    assert len(api.speech_calls) == 1
    manifest_path = out_dir / "manifests" / "teacher_audio.jsonl"
    partial_rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert [row["clip_id"] for row in partial_rows] == ["p001_01"]
    assert (tmp_path / partial_rows[0]["audio_path"]).is_file()
    assert not (out_dir / "manifests" / "summary.json").exists()
    capsys.readouterr()

    # Resume после «сбоя»: p001 не перезапрашивается, генерируется только p002.
    assert pd.main(argv) == 0
    assert len(api.speech_calls) == 2
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert [row["clip_id"] for row in rows] == ["p001_01", "p002_01"]
    summary = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["ok"] == 1
    assert summary["counts"]["skipped_existing"] == 1
    assert summary["counts"]["manifest_clips"] == 2
    assert summary["total_cost_rub"] == pytest.approx(0.3)
    assert summary["run_cost_rub"] == pytest.approx(0.15)


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_stale_planned_row_removed_when_refetch_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    source, eval_path = _make_source_files(tmp_path)
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    initial_api = FakeApi()
    monkeypatch.setattr(pd, "_urlopen", initial_api)
    out_dir = tmp_path / "out-stale"
    argv = _base_argv(
        source,
        eval_path,
        out_dir,
        "--limit",
        "1",
        "--takes",
        "1",
        "--concurrency",
        "1",
        "--retries",
        "0",
        "--api-key",
        "TEST_SECRET_KEY",
        "--api-base",
        TEST_API_BASE,
    )
    assert pd.main(argv) == 0
    manifest_path = out_dir / "manifests" / "teacher_audio.jsonl"
    initial_rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert [row["clip_id"] for row in initial_rows] == ["p001_01"]
    audio_file = tmp_path / initial_rows[0]["audio_path"]
    if damage == "missing":
        audio_file.unlink()
    else:
        audio_file.write_bytes(b"corrupt")

    def speech_402(api: FakeApi, idx: int, req: Any, body: dict[str, Any]) -> FakeResponse:
        payload = json.dumps({"error": "no money"}).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, 402, "Payment Required", {}, io.BytesIO(payload))

    failing_api = FakeApi(speech_handler=speech_402)
    monkeypatch.setattr(pd, "_urlopen", failing_api)
    assert pd.main(argv) == 2
    assert len(failing_api.speech_calls) == 1

    assert manifest_path.read_text(encoding="utf-8") == ""
    failures = [
        json.loads(line) for line in (out_dir / "manifests" / "failures.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(failures) == 1
    assert failures[0]["clip_id"] == "p001_01"
    assert failures[0]["http_status"] == 402
    summary = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary["stop_reason"] == "http_402"
    assert summary["counts"]["planned"] == 1
    assert summary["counts"]["ok"] == 0
    assert summary["counts"]["failed"] == 1
    assert summary["counts"]["skipped_existing"] == 0
    assert summary["counts"]["manifest_clips"] == 0
    assert summary["total_audio_bytes"] == 0
    assert summary["total_cost_rub"] == 0.0
    assert summary["cost_missing"] == 0


def test_preserved_legacy_rows_with_non_numeric_fields_do_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, eval_path = _make_source_files(tmp_path)
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    out_dir = tmp_path / "out-legacy"
    manifest_path = out_dir / "manifests" / "teacher_audio.jsonl"
    manifest_path.parent.mkdir(parents=True)
    legacy_row = {
        "clip_id": "p099_99",
        "phrase_id": "p099",
        "take": "not-a-number",
        "text": "legacy",
        "model": "old-model",
        "voice": "old-voice",
        "response_format": "mp3",
        "audio_bytes": "bad",
        "cost_rub": "n/a",
    }
    manifest_path.write_text(json.dumps(legacy_row, ensure_ascii=False) + "\n", encoding="utf-8")
    api = FakeApi()
    monkeypatch.setattr(pd, "_urlopen", api)
    argv = _base_argv(
        source,
        eval_path,
        out_dir,
        "--limit",
        "1",
        "--takes",
        "1",
        "--concurrency",
        "1",
        "--retries",
        "0",
        "--api-key",
        "TEST_SECRET_KEY",
        "--api-base",
        TEST_API_BASE,
    )
    assert pd.main(argv) == 0
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert [row["clip_id"] for row in rows] == ["p001_01", "p099_99"]
    assert rows[1] == legacy_row
    summary = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["manifest_clips"] == 2
    assert summary["total_audio_bytes"] == rows[0]["audio_bytes"]
    assert summary["total_cost_rub"] == pytest.approx(0.15)
    assert summary["cost_missing"] == 1


def test_build_phrase_rows_custom_prefix_and_validation() -> None:
    selected = [
        {"source_id": "s1", "text": "Привет"},
        {"source_id": "s2", "text": "Пока"},
    ]
    rows = pd.build_phrase_rows(selected, "src", limit=500, phrase_id_prefix="long_p")
    assert [row["phrase_id"] for row in rows] == ["long_p001", "long_p002"]
    assert pd.clip_id_for(rows[0]["phrase_id"], 1) == "long_p001_01"
    assert rows[0]["chars"] == 6
    assert rows[0]["utf8_bytes"] == 12

    for prefix in ("p", "long_p", "Long2", "a_"):
        assert pd.validate_phrase_id_prefix(prefix) == prefix

    for bad in ("", "1abc", "-p", "long-p", "long p", "p!", "p.p", "p/"):
        with pytest.raises(pd.PrepareError):
            pd.validate_phrase_id_prefix(bad)
        with pytest.raises(pd.PrepareError):
            pd.build_phrase_rows(selected, "src", limit=10, phrase_id_prefix=bad)


def test_main_phrase_id_prefix_dry_run_texts_only_and_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    source, eval_path = _make_source_files(tmp_path)
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_BASE", raising=False)
    monkeypatch.setattr(pd, "load_dotenv", lambda *args, **kwargs: {})

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network access is not allowed here")

    monkeypatch.setattr(pd, "_urlopen", boom)
    out_dir = tmp_path / "long-out"
    base = [
        "--source",
        str(source),
        "--eval",
        str(eval_path),
        "--out-dir",
        str(out_dir),
        "--limit",
        "4",
        "--takes",
        "3",
        "--phrase-id-prefix",
        "long_p",
    ]
    rc = pd.main([*base, "--dry-run"])
    assert rc == 0
    assert not out_dir.exists()
    plan = capsys.readouterr().out
    assert "long_p001" in plan
    assert "long_p001_01" in plan
    assert "Префикс phrase_id: long_p" in plan
    assert "12" in plan  # 4 phrases x 3 takes planned clips

    rc = pd.main([*base, "--texts-only"])
    assert rc == 0
    phrases_file = out_dir / "texts" / "phrases.jsonl"
    rows = [json.loads(line) for line in phrases_file.read_text(encoding="utf-8").splitlines()]
    assert [row["phrase_id"] for row in rows] == ["long_p001", "long_p002", "long_p003", "long_p004"]
    assert not (out_dir / "manifests").exists()
    assert not (out_dir / "audio").exists()

    bad_out = tmp_path / "bad-prefix-out"
    with pytest.raises(SystemExit) as exc_info:
        pd.main(
            [
                "--source",
                str(source),
                "--eval",
                str(eval_path),
                "--out-dir",
                str(bad_out),
                "--limit",
                "2",
                "--phrase-id-prefix",
                "1bad",
            ]
        )
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "phrase-id-prefix" in err
    assert not bad_out.exists()


def test_main_phrase_id_prefix_manifest_clip_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, eval_path = _make_source_files(tmp_path)
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    api = FakeApi()
    monkeypatch.setattr(pd, "_urlopen", api)
    out_dir = tmp_path / "out-prefix"
    argv = _base_argv(
        source,
        eval_path,
        out_dir,
        "--limit",
        "2",
        "--takes",
        "2",
        "--concurrency",
        "1",
        "--retries",
        "0",
        "--phrase-id-prefix",
        "long_p",
        "--api-key",
        "TEST_SECRET_KEY",
        "--api-base",
        TEST_API_BASE,
    )
    assert pd.main(argv) == 0
    assert len(api.speech_calls) == 4
    manifest_rows = [
        json.loads(line)
        for line in (out_dir / "manifests" / "teacher_audio.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["clip_id"] for row in manifest_rows] == [
        "long_p001_01",
        "long_p001_02",
        "long_p002_01",
        "long_p002_02",
    ]
    assert {row["phrase_id"] for row in manifest_rows} == {"long_p001", "long_p002"}
    text_rows = [
        json.loads(line) for line in (out_dir / "texts" / "phrases.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["phrase_id"] for row in text_rows] == ["long_p001", "long_p002"]
    summary = json.loads((out_dir / "manifests" / "summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["phrase_id_prefix"] == "long_p"
    assert summary["counts"]["manifest_clips"] == 4
