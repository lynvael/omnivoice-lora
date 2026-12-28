"""Offline tests for mita.distil.generate_phrases (no network, mocked HTTP)."""

from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from mita import paths
from mita.distil import generate_phrases as gp

TEST_API_BASE = "https://api.example.test/v1"
TEST_SECRET = "TEST_SECRET_KEY_DO_NOT_PRINT"
EVAL_PHRASE = "Сегодня мы снова встретились в этом мире."

SHORT_POOL = [
    f"Ты {adj} сегодня, милый."
    for adj in (
        "сонный",
        "весёлый",
        "добрый",
        "ласковый",
        "забавный",
        "солнечный",
        "уютный",
        "смешной",
        "серьёзный",
        "румяный",
        "тихий",
        "нежный",
        "бодрый",
        "хитрый",
        "гордый",
        "смелый",
        "тёплый",
        "чудный",
        "радостный",
        "любимый",
    )
]
MAIN_POOL = [
    f"Мне так нравится {adv} болтать с тобой о всяких мелочах и смеяться."
    for adv in (
        "снова",
        "утром",
        "вечером",
        "тихонько",
        "поскорее",
        "на кухне",
        "у окна",
        "в парке",
        "дома",
        "вместе",
        "сегодня",
        "зимой",
        "летом",
        "весной",
        "осенью",
        "за чаем",
        "после сна",
        "перед сном",
        "на прогулке",
        "в воскресенье",
        "по утрам",
        "за ужином",
    )
]
LONG_POOL = [
    f"Вечером хочу посидеть с тобой рядом, обсудить {noun}, вспомнить смешные истории и помечтать вслух."
    for noun in (
        "день",
        "вечер",
        "план",
        "сон",
        "фильм",
        "чай",
        "парк",
        "город",
        "праздник",
        "подарок",
        "рисунок",
        "маршрут",
        "рецепт",
        "концерт",
        "альбом",
        "пикник",
        "сюжет",
        "мультфильм",
        "поездку",
        "книгу",
        "игру",
        "прогулку",
        "закат",
        "рассвет",
        "ужин",
        "обед",
        "завтрак",
    )
]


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


class FakeChatApi:
    """Имитация chat-completions: отдаёт валидные уникальные фразы по бэндам."""

    def __init__(self, *, inject_issues: bool = True, cost: Any = 0.001, include_cost: bool = True) -> None:
        self.calls: list[dict[str, Any]] = []
        self.inject_issues = inject_issues
        self.cost = cost
        self.include_cost = include_cost
        self._pools = {"main": MAIN_POOL, "short": SHORT_POOL, "long": LONG_POOL}
        self._counters = {"main": 0, "short": 0, "long": 0}
        self._injected = False
        self._first = True

    def __call__(self, req: urllib.request.Request, timeout: float) -> FakeResponse:
        headers = {name.lower(): value for name, value in req.header_items()}
        body = json.loads(req.data.decode("utf-8"))
        messages = body.get("messages") or []
        user_content = str(messages[-1].get("content", "")) if messages else ""
        match = re.search(r"Сгенерируй ровно (\d+)", user_content)
        n = int(match.group(1)) if match else 3
        if "короткие:" in user_content:
            band = "short"
        elif "длинные:" in user_content:
            band = "long"
        else:
            band = "main"
        self.calls.append(
            {
                "url": req.full_url,
                "auth": headers.get("authorization"),
                "session": headers.get("x-opencode-session"),
                "body": body,
                "band": band,
                "timeout": timeout,
            }
        )
        pool = self._pools[band]
        start = self._counters[band]
        items = [pool[(start + index) % len(pool)] for index in range(n)]
        self._counters[band] = start + n
        if self.inject_issues and band == "main" and not self._injected and n >= 3:
            self._injected = True
            items[1] = EVAL_PHRASE
            items[2] = items[0]
        content = json.dumps(items, ensure_ascii=False)
        if self._first:
            self._first = False
            content = f"```json\n{content}\n```"
        usage: dict[str, Any] = {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "completion_tokens_details": {"reasoning_tokens": 0},
        }
        if self.include_cost:
            usage["cost"] = self.cost
        payload = {
            "id": f"chatcmpl-{len(self.calls)}",
            "model": body.get("model"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": usage,
        }
        return FakeResponse(
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            200,
            {"Content-Type": "application/json"},
        )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _make_inputs(tmp_path: Path) -> tuple[Path, Path]:
    eval_path = tmp_path / "eval.jsonl"
    exclude_path = tmp_path / "exclude.jsonl"
    _write_jsonl(eval_path, [{"id": "e1", "text": EVAL_PHRASE, "text_ref": EVAL_PHRASE}])
    _write_jsonl(exclude_path, [{"id": "s1", "text": "Я люблю смотреть на звёзды по вечерам."}])
    return eval_path, exclude_path


def _argv(eval_path: Path, exclude_path: Path, out_path: Path, *extra: str) -> list[str]:
    return [
        "--out",
        str(out_path),
        "--eval",
        str(eval_path),
        "--exclude",
        str(exclude_path),
        *extra,
    ]


def test_parser_defaults_point_to_artifacts_layout() -> None:
    args = gp.build_parser().parse_args([])
    assert args.out == str(paths.inputs_root() / "distil" / "long" / "source_phrases.jsonl")
    assert args.eval == str(paths.eval_root() / "phrases.jsonl")
    assert gp.DEFAULT_EXCLUDES == (
        str(paths.inputs_root() / "raw" / "finetune" / "manifest_train.jsonl"),
        str(paths.inputs_root() / "distil" / "texts" / "phrases.jsonl"),
    )


def test_resolve_api_key_and_base_priority_with_fallback() -> None:
    dotenv = {
        "CHAT_API_KEY": "dot-chat-key",
        "CHAT_API_BASE": "https://dot-chat.example.test/v1/",
        "API_KEY": "dot-key",
        "API_BASE": "https://dot.example.test/v1/",
    }
    env = {
        "CHAT_API_KEY": "env-chat-key",
        "CHAT_API_BASE": "https://env-chat.example.test/v1/",
        "API_KEY": "env-key",
        "API_BASE": "https://env.example.test/v1/",
    }
    assert gp.resolve_api_key("cli-key", env=env, dotenv_values=dotenv) == ("cli-key", "--api-key")
    assert gp.resolve_api_key(None, env=env, dotenv_values=dotenv) == (
        "env-chat-key",
        "env CHAT_API_KEY",
    )
    assert gp.resolve_api_key(None, env={"API_KEY": "env-key"}, dotenv_values=dotenv) == (
        "dot-chat-key",
        ".env CHAT_API_KEY",
    )
    assert gp.resolve_api_key(None, env={"API_KEY": "env-key"}, dotenv_values={"API_KEY": "dot-key"}) == (
        "env-key",
        "env API_KEY",
    )
    assert gp.resolve_api_key(None, env={}, dotenv_values={"API_KEY": "dot-key"}) == (
        "dot-key",
        ".env API_KEY",
    )
    assert gp.resolve_api_key(None, env={}, dotenv_values={}) == (None, None)

    assert gp.resolve_api_base("https://cli.example.test/v1//", env=env, dotenv_values=dotenv) == (
        "https://cli.example.test/v1",
        "--api-base",
    )
    assert gp.resolve_api_base(None, env=env, dotenv_values=dotenv) == (
        "https://env-chat.example.test/v1",
        "env CHAT_API_BASE",
    )
    assert gp.resolve_api_base(
        None,
        env={"API_BASE": "https://env.example.test/v1"},
        dotenv_values=dotenv,
    ) == ("https://dot-chat.example.test/v1", ".env CHAT_API_BASE")
    assert gp.resolve_api_base(
        None,
        env={"API_BASE": "https://env.example.test/v1"},
        dotenv_values={"API_BASE": "https://dot.example.test/v1"},
    ) == ("https://env.example.test/v1", "env API_BASE")
    assert gp.resolve_api_base(None, env={}, dotenv_values={"API_BASE": "https://dot.example.test/v1/"}) == (
        "https://dot.example.test/v1",
        ".env API_BASE",
    )
    assert gp.resolve_api_base(None, env={}, dotenv_values={}) == (None, None)
    with pytest.raises(gp.GenerateError):
        gp.resolve_api_base("ftp://bad.example.test/v1", env={}, dotenv_values={})


def test_resolve_session_id_precedence_auto_and_validation() -> None:
    dotenv = {"CHAT_SESSION_ID": "ses_dot"}
    env = {"CHAT_SESSION_ID": "ses_env"}
    assert gp.resolve_session_id("ses_cli", env=env, dotenv_values=dotenv) == (
        "ses_cli",
        "--session-id",
    )
    assert gp.resolve_session_id(None, env=env, dotenv_values=dotenv) == (
        "ses_env",
        "env CHAT_SESSION_ID",
    )
    assert gp.resolve_session_id(None, env={}, dotenv_values=dotenv) == (
        "ses_dot",
        ".env CHAT_SESSION_ID",
    )
    auto_id, auto_source = gp.resolve_session_id(None, env={}, dotenv_values={})
    assert auto_source == "auto"
    assert re.fullmatch(r"ses_[0-9a-f]{32}", auto_id)
    auto_id_2, _ = gp.resolve_session_id(None, env={}, dotenv_values={})
    assert auto_id_2 != auto_id

    for good in ("ses_abc123", "ses_a.b:c-d_e", "ABC-123"):
        assert gp.validate_session_id(good) == good
    for bad in ("", " ", "ses bad", "ses\tbad", "ses\nbad", "bad/id", "bad@id", "ses_ok\n"):
        with pytest.raises(gp.GenerateError):
            gp.validate_session_id(bad)
        with pytest.raises(gp.GenerateError):
            gp.resolve_session_id(bad, env={}, dotenv_values={})
    with pytest.raises(gp.GenerateError):
        gp.resolve_session_id(None, env={"CHAT_SESSION_ID": "bad env"}, dotenv_values={})
    with pytest.raises(gp.GenerateError):
        gp.resolve_session_id(None, env={}, dotenv_values={"CHAT_SESSION_ID": "bad/dot"})


def test_normalize_for_match_nfc_case_punct_whitespace() -> None:
    decomposed = "Привет,  КАК   дела? Ёжик\u0306!"
    composed = "привет как дела ёжик"
    assert gp.normalize_for_match(decomposed) == gp.normalize_for_match(composed)
    assert gp.normalize_for_match("Привет... как дела?!") == "привет как дела"
    assert gp.normalize_for_match("  Кто-то   здесь  ") == "кто то здесь"


def test_themes_are_unique_and_broad() -> None:
    assert len(gp.THEMES) >= 60
    assert len(set(gp.THEMES)) == len(gp.THEMES)
    normalized = [gp.normalize_for_match(theme) for theme in gp.THEMES]
    assert all(normalized)
    assert len(set(normalized)) == len(normalized)


def test_compute_targets_distribution() -> None:
    accepted, raw, raw_total = gp.compute_targets(500)
    assert accepted == {"main": 350, "short": 75, "long": 75}
    assert raw_total == 520
    assert raw == {"main": 364, "short": 78, "long": 78}
    for count in (1, 6, 17, 33, 500):
        accepted, raw, raw_total = gp.compute_targets(count)
        assert sum(accepted.values()) == count
        assert raw_total == count + max(1, round(count * gp.SURPLUS_RATIO))
        assert sum(raw.values()) >= count
        for band in gp.BANDS:
            assert raw[band] >= accepted[band]
            assert accepted[band] >= 0


def test_parse_phrase_content_variants() -> None:
    phrases = ["Первая фраза!", "Вторая фраза?"]
    items, error = gp.parse_phrase_content(json.dumps(phrases, ensure_ascii=False))
    assert items == phrases and error is None

    fenced = "```json\n" + json.dumps(phrases, ensure_ascii=False) + "\n```"
    items, error = gp.parse_phrase_content(fenced)
    assert items == phrases and error is None

    jsonl = "\n".join(json.dumps(p, ensure_ascii=False) for p in phrases)
    items, error = gp.parse_phrase_content(jsonl)
    assert items == phrases and error is None

    obj = json.dumps({"phrases": phrases}, ensure_ascii=False)
    items, error = gp.parse_phrase_content(obj)
    assert items == phrases and error is None

    prefixed = "Вот реплики:\n" + json.dumps(phrases, ensure_ascii=False)
    items, error = gp.parse_phrase_content(prefixed)
    assert items == phrases and error is None

    dict_items = json.dumps([{"text": "Один."}, {"text": "Два."}], ensure_ascii=False)
    items, error = gp.parse_phrase_content(dict_items)
    assert items == ["Один.", "Два."] and error is None

    items, error = gp.parse_phrase_content("совсем не json")
    assert items is None and error
    items, error = gp.parse_phrase_content("[]")
    assert items is None and error and "пустой" in error
    items, error = gp.parse_phrase_content("")
    assert items is None and error


def test_validate_phrase_text_rules() -> None:
    valid = "Сегодня утром мы пили чай и болтали о планах."
    cleaned, reason = gp.validate_phrase_text(valid)
    assert cleaned == valid and reason is None
    assert gp.phrase_style(cleaned) == "statement"
    assert gp.phrase_band(len(cleaned)) == "main"

    cleaned, reason = gp.validate_phrase_text("«Привет, как твои дела сегодня?»")
    assert reason is None
    assert cleaned == "Привет, как твои дела сегодня?"
    assert gp.phrase_style(cleaned) == "question"

    cleaned, reason = gp.validate_phrase_text("Привет,   как твои дела сегодня?!")
    assert reason is None and cleaned == "Привет, как твои дела сегодня?!"
    assert gp.phrase_style(cleaned) == "exclamation"

    short_valid = "Ты милый сегодня, солнце…"
    cleaned, reason = gp.validate_phrase_text(short_valid)
    assert reason is None and gp.phrase_band(len(cleaned)) == "short"
    assert gp.phrase_style(cleaned) == "ellipsis"

    long_valid = "Вечером хочу посидеть с тобой рядом, обсудить день, вспомнить смешные истории и помечтать вслух."
    cleaned, reason = gp.validate_phrase_text(long_valid)
    assert reason is None and gp.phrase_band(len(cleaned)) == "long"

    invalid_cases = [
        (123, "not_string"),
        ("   ", "too_short"),
        ("Привет, солнце!", "too_short"),
        (
            "Сегодня я очень долго гуляла по парку, думала о тебе, вспоминала наши "
            "разговоры, улыбалась, а потом ещё и чай пила, и всё это время скучала.",
            "too_long",
        ),
        ("Здравствуйте, многоуважаемый-высокоуважаемый!", "too_few_words"),
        (
            "Я и ты и он и она и мы и вы и они и все и снова и опять и тут и там и вот.",
            "too_many_words",
        ),
        ("Привет! Как дела? Всё хорошо. Пойдём гулять.", "too_many_sentences"),
        ("Привет, как твои дела сегодня", "no_terminal_punctuation"),
        ("привет, как твои дела сегодня?", "bad_start"),
        ("Привет, как твои дела?\nЯ очень рада тебя видеть.", "newline"),
        ("Привет, <soft>как твои дела</soft> сегодня?", "tag_markup"),
        ("Привет, [смех] как твои дела сегодня?", "markup"),
        ("Привет, hello как твои дела сегодня?", "latin_or_foreign"),
        ("Привет, мне двадцать 5 лет и я рада тебя видеть.", "digit"),
        ("Привет, как твои дела сегодня? 😊", "invalid_char"),
        ("Я хочу тебя убить прямо сейчас, слышишь?", "unsafe_content"),
        ("Мита: привет, как твои дела сегодня?", "speaker_label"),
    ]
    for text, expected_reason in invalid_cases:
        cleaned, reason = gp.validate_phrase_text(text)
        assert cleaned is None, (text, cleaned)
        assert reason == expected_reason, (text, reason)


def test_phrase_pool_dedupe_exclusion_and_near_duplicate() -> None:
    excluded_norm = {gp.normalize_for_match(EVAL_PHRASE)}
    eval_norm = {gp.normalize_for_match("Как тебя зовут?")}
    pool = gp.PhrasePool(excluded_norm=excluded_norm, eval_norm=eval_norm)

    valid = "Сегодня утром мы пили чай и болтали о планах."
    record, reason = pool.add(valid)
    assert reason is None and record is not None
    assert record["band"] == "main" and record["style"] == "statement"
    assert record["chars"] == len(valid) and record["words"] == gp.count_words(valid)

    # Пунктуация/регистр не спасают от дубля после нормализации.
    _record, reason = pool.add("СЕГОДНЯ УТРОМ МЫ ПИЛИ ЧАЙ И БОЛТАЛИ О ПЛАНАХ?")
    assert reason == "duplicate"

    _record, reason = pool.add(EVAL_PHRASE)
    assert reason == "excluded_overlap"

    _record, reason = pool.add("Скажи, как тебя зовут, милый друг?")
    assert reason == "eval_substring"

    _record, reason = pool.add("Привет!")
    assert reason == "too_short"

    long_a = "Вечером хочу посидеть с тобой рядом, обсудить день, вспомнить смешные истории и помечтать вслух."
    long_b = "Вечером хочу посидеть с тобой рядом, обсудить вечер, вспомнить смешные истории и помечтать вслух."
    record_a, reason = pool.add(long_a)
    assert reason is None and record_a is not None and record_a["band"] == "long"
    _record, reason = pool.add(long_b)
    assert reason == "near_duplicate"

    assert pool.raw_total == 7
    assert pool.valid_total == 2
    assert len(pool.pools["main"]) == 1 and len(pool.pools["long"]) == 1
    assert pool.rejections["duplicate"] == 1
    assert pool.rejections["excluded_overlap"] == 1
    assert pool.rejections["eval_substring"] == 1
    assert pool.rejections["near_duplicate"] == 1
    assert pool.rejections["too_short"] == 1


def test_load_exclusion_texts_normalizes_fields_and_errors(tmp_path: Path) -> None:
    eval_path = tmp_path / "eval.jsonl"
    other_path = tmp_path / "other.jsonl"
    _write_jsonl(
        eval_path,
        [
            {"id": "e1", "text": "Привет.  Я Мита!", "text_ref": "Привет. Я Мита!"},
            {"id": "e2", "text": "Ёжик в тумане"},
        ],
    )
    _write_jsonl(other_path, [{"id": "t1", "text": "Привет, это Мита."}])
    normalized, sources = gp.load_exclusion_texts([eval_path, other_path])
    assert gp.normalize_for_match("привет я мита") in normalized
    assert "ёжик в тумане" in normalized
    assert "привет это мита" in normalized
    assert sources[0]["rows"] == 2
    assert sources[1]["rows"] == 1
    assert len(sources) == 2

    with pytest.raises(gp.GenerateError):
        gp.load_exclusion_texts([tmp_path / "missing.jsonl"])


def test_request_chat_retries_429_and_redacts_401(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(gp.time, "sleep", lambda value: sleeps.append(value))
    calls: list[dict[str, Any]] = []

    def flaky(req: urllib.request.Request, timeout: float) -> FakeResponse:
        headers = {name.lower(): value for name, value in req.header_items()}
        calls.append(
            {
                "url": req.full_url,
                "auth": headers.get("authorization"),
                "session": headers.get("x-opencode-session"),
            }
        )
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Rate Limited", {}, io.BytesIO(b"slow down"))
        payload = {"choices": [{"message": {"content": "[]"}, "finish_reason": "stop"}]}
        return FakeResponse(json.dumps(payload).encode("utf-8"), 200, {"Content-Type": "application/json"})

    monkeypatch.setattr(gp, "_urlopen", flaky)
    payload = gp.build_payload(
        gp.DEFAULT_MODEL,
        [{"role": "user", "content": "тест"}],
        n=5,
        seed=42,
    )
    assert payload["reasoning_effort"] == gp.DEFAULT_REASONING_EFFORT
    assert "reasoning_effort" not in gp.build_payload(
        gp.DEFAULT_MODEL, [{"role": "user", "content": "тест"}], n=5, seed=42, reasoning_effort=None
    )
    result = gp.request_chat(
        payload,
        TEST_SECRET,
        (TEST_SECRET,),
        timeout=1.0,
        retries=2,
        api_base=TEST_API_BASE,
        session_id="ses_test_123",
    )
    assert result["ok"] is True
    assert result["attempts"] == 2
    assert sleeps == [0.5]
    assert len(calls) == 2
    assert calls[0]["url"] == f"{TEST_API_BASE}/chat/completions"
    assert calls[0]["auth"] == f"Bearer {TEST_SECRET}"
    assert calls[0]["session"] == "ses_test_123"
    assert calls[1]["session"] == "ses_test_123"

    sleeps.clear()
    calls.clear()

    def unauthorized(req: urllib.request.Request, timeout: float) -> FakeResponse:
        headers = {name.lower(): value for name, value in req.header_items()}
        calls.append({"url": req.full_url, "auth": headers.get("authorization")})
        body = json.dumps({"error": f"invalid key {TEST_SECRET}"}).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(body))

    monkeypatch.setattr(gp, "_urlopen", unauthorized)
    result = gp.request_chat(
        payload,
        TEST_SECRET,
        (TEST_SECRET,),
        timeout=1.0,
        retries=2,
        api_base=TEST_API_BASE,
        session_id="ses_test_123",
    )
    assert result["ok"] is False
    assert result["http_status"] == 401
    assert result["attempts"] == 1
    assert sleeps == []
    assert TEST_SECRET not in str(result["error"])
    assert "***" in str(result["error"])


def test_request_chat_uses_retry_after_from_non_exception_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(gp.time, "sleep", lambda value: sleeps.append(value))
    calls: list[int] = []

    def urlopen(req: urllib.request.Request, timeout: float) -> FakeResponse:
        calls.append(len(calls) + 1)
        if len(calls) == 1:
            return FakeResponse(b'{"error":"limited"}', 429, {"Content-Type": "application/json", "Retry-After": "2"})
        payload = {"choices": [{"message": {"content": "[]"}, "finish_reason": "stop"}]}
        return FakeResponse(json.dumps(payload).encode("utf-8"), 200, {"Content-Type": "application/json"})

    monkeypatch.setattr(gp, "_urlopen", urlopen)
    payload = gp.build_payload(gp.DEFAULT_MODEL, [{"role": "user", "content": "тест"}], n=5, seed=42)
    result = gp.request_chat(
        payload,
        TEST_SECRET,
        (TEST_SECRET,),
        timeout=1.0,
        retries=2,
        api_base=TEST_API_BASE,
        session_id="ses_retry_123",
    )
    assert result["ok"] is True
    assert result["attempts"] == 2
    assert len(calls) == 2
    assert sleeps == [2.0]


def test_main_dry_run_no_network_no_write_and_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    eval_path, exclude_path = _make_inputs(tmp_path)
    monkeypatch.setattr(gp, "load_dotenv", lambda *args, **kwargs: {})
    monkeypatch.delenv("CHAT_API_KEY", raising=False)
    monkeypatch.delenv("CHAT_API_BASE", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_BASE", raising=False)
    monkeypatch.delenv("CHAT_SESSION_ID", raising=False)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network access is not allowed in dry-run")

    monkeypatch.setattr(gp, "_urlopen", forbidden)
    out_path = tmp_path / "dry-out" / "source_phrases.jsonl"
    rc = gp.main(
        _argv(
            eval_path,
            exclude_path,
            out_path,
            "--count",
            "6",
            "--batch-size",
            "3",
            "--api-key",
            TEST_SECRET,
            "--api-base",
            TEST_API_BASE,
            "--session-id",
            "ses_dry_test_123",
            "--dry-run",
        )
    )
    assert rc == 0
    assert not out_path.exists()
    assert not out_path.parent.exists()
    assert not (tmp_path / "dry-out" / "generation_report.json").exists()
    output = capsys.readouterr()
    plan = output.out + output.err
    assert "DRY RUN" in plan
    assert gp.DEFAULT_MODEL in plan
    assert "reasoning_effort: none" in plan
    assert "Цель: 6" in plan
    assert "main=4, short=1, long=1" in plan
    assert "long_001..long_006" in plan
    assert "API key (CHAT_API_KEY → API_KEY): задан (--api-key)" in plan
    assert "API base (CHAT_API_BASE → API_BASE): https://api.example.test/v1 (--api-base)" in plan
    assert "Session id (x-opencode-session): ses_dry_test_123 (--session-id)" in plan
    assert TEST_SECRET not in plan


def test_main_missing_api_config_errors_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    eval_path, exclude_path = _make_inputs(tmp_path)
    monkeypatch.setattr(gp, "load_dotenv", lambda *args, **kwargs: {})
    monkeypatch.delenv("CHAT_API_KEY", raising=False)
    monkeypatch.delenv("CHAT_API_BASE", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_BASE", raising=False)
    monkeypatch.delenv("CHAT_SESSION_ID", raising=False)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network must not be used without API config")

    monkeypatch.setattr(gp, "_urlopen", forbidden)
    out_path = tmp_path / "missing-config" / "source_phrases.jsonl"

    rc = gp.main(_argv(eval_path, exclude_path, out_path, "--count", "6"))
    assert rc == 1
    first = capsys.readouterr()
    assert "CHAT_API_KEY" in first.err and "API_KEY" in first.err
    assert not out_path.exists()

    rc = gp.main(_argv(eval_path, exclude_path, out_path, "--count", "6", "--api-key", TEST_SECRET))
    assert rc == 1
    second = capsys.readouterr()
    assert "CHAT_API_BASE" in second.err and "API_BASE" in second.err
    assert TEST_SECRET not in second.out + second.err
    assert not out_path.exists()


def test_main_fake_api_generates_validates_and_writes_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    eval_path, exclude_path = _make_inputs(tmp_path)
    monkeypatch.setattr(gp, "load_dotenv", lambda *args, **kwargs: {})
    monkeypatch.delenv("CHAT_API_KEY", raising=False)
    monkeypatch.delenv("CHAT_API_BASE", raising=False)
    api = FakeChatApi()
    monkeypatch.setattr(gp, "_urlopen", api)
    out_path = tmp_path / "out" / "source_phrases.jsonl"
    rc = gp.main(
        _argv(
            eval_path,
            exclude_path,
            out_path,
            "--count",
            "6",
            "--batch-size",
            "3",
            "--seed",
            "42",
            "--retries",
            "0",
            "--api-key",
            TEST_SECRET,
            "--api-base",
            TEST_API_BASE,
        )
    )
    assert rc == 0
    assert out_path.is_file()
    report_path = out_path.parent / "generation_report.json"
    assert report_path.is_file()

    assert len(api.calls) == 5
    for call in api.calls:
        assert call["url"] == f"{TEST_API_BASE}/chat/completions"
        assert call["auth"] == f"Bearer {TEST_SECRET}"
        body = call["body"]
        assert body["model"] == gp.DEFAULT_MODEL
        assert body["reasoning_effort"] == gp.DEFAULT_REASONING_EFFORT
        assert body["temperature"] == pytest.approx(gp.DEFAULT_TEMPERATURE)
        assert body["messages"][0]["role"] == "system"
        assert body["messages"][1]["role"] == "user"
        assert "Тема этой порции:" in body["messages"][1]["content"]
        assert TEST_SECRET not in json.dumps(body, ensure_ascii=False)

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 6
    assert [row["id"] for row in rows] == [f"long_{index:03d}" for index in range(1, 7)]
    assert len({gp.normalize_for_match(row["text"]) for row in rows}) == 6
    for row in rows:
        assert set(row) == {"id", "text", "chars", "words", "sentences", "style", "band"}
        assert row["chars"] == len(row["text"])
        assert 20 <= row["chars"] <= 115
        assert 3 <= row["words"] <= 18
        assert gp.normalize_for_match(row["text"]) != gp.normalize_for_match(EVAL_PHRASE)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["model"] == gp.DEFAULT_MODEL
    assert report["stop_reason"] == "ok"
    assert re.fullmatch(r"ses_[0-9a-f]{32}", report["session_id"])
    assert report["config"]["session_id"] == report["session_id"]
    assert report["config"]["session_id_source"] == "auto"
    assert report["config"]["session_header"] == "x-opencode-session"
    for call in api.calls:
        assert call["session"] == report["session_id"]
    assert report["config"]["count"] == 6
    assert report["config"]["batch_size"] == 3
    assert report["config"]["seed"] == 42
    assert report["config"]["api_base"] == TEST_API_BASE
    assert report["config"]["api_key_source"] == "--api-key"
    assert report["config"]["api_base_source"] == "--api-base"
    assert report["config"]["reasoning_effort"] == gp.DEFAULT_REASONING_EFFORT
    assert report["config"]["excluded_sources"]
    assert report["counts"]["accepted"] == 6
    assert report["counts"]["accepted_by_band"] == {"main": 4, "short": 1, "long": 1}
    assert report["counts"]["valid_unique"] == 7
    assert report["counts"]["unused_valid"] == 1
    assert report["counts"]["raw_generated"] == 9
    assert report["counts"]["rejected"] == 2
    assert report["counts"]["batch_requests"] == 5
    assert report["counts"]["http_attempts"] == 5
    assert report["rejections"] == {"duplicate": 1, "excluded_overlap": 1}
    assert report["length_bands"] == {
        "short_20_34": 1,
        "main_35_80": 4,
        "long_81_115": 1,
    }
    assert sum(report["char_histogram"].values()) == 6
    assert sum(report["word_histogram"].values()) == 6
    assert sum(report["style_mix"].values()) == 6
    assert report["style_mix"]["statement"] == 6
    assert sum(report["punctuation_mix"].values()) >= 6
    assert report["stats"]["chars"]["min"] >= 20
    assert report["stats"]["chars"]["max"] <= 115
    assert report["usage"]["prompt_tokens"] == 500
    assert report["usage"]["completion_tokens"] == 250
    assert report["usage"]["total_tokens"] == 750
    assert report["usage"]["cost_rub"] == pytest.approx(0.005)
    assert report["usage"]["cost_available"] is True
    assert report["usage"]["cost_complete"] is True
    assert report["cost_rub"] == pytest.approx(0.005)
    assert report["source_file"].endswith("source_phrases.jsonl")
    assert report["source_bytes"] == out_path.stat().st_size
    assert report["source_sha256"] == hashlib.sha256(out_path.read_bytes()).hexdigest()
    assert report["started_at"].endswith("Z") and report["finished_at"].endswith("Z")
    assert report["errors"] == []
    assert report["warnings"] == []

    output = capsys.readouterr()
    blob = output.out + output.err + out_path.read_text(encoding="utf-8") + report_path.read_text(encoding="utf-8")
    assert TEST_SECRET not in blob
    assert "Bearer TEST_SECRET" not in blob


@pytest.mark.parametrize("status", [401, 402])
def test_main_401_402_stops_without_retry_and_redacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    status: int,
) -> None:
    eval_path, exclude_path = _make_inputs(tmp_path)
    monkeypatch.setattr(gp, "load_dotenv", lambda *args, **kwargs: {})
    monkeypatch.delenv("CHAT_API_KEY", raising=False)
    monkeypatch.delenv("CHAT_API_BASE", raising=False)
    sleeps: list[float] = []
    monkeypatch.setattr(gp.time, "sleep", lambda value: sleeps.append(value))
    calls: list[str] = []

    def fail(req: urllib.request.Request, timeout: float) -> FakeResponse:
        calls.append(req.full_url)
        body = json.dumps({"error": f"problem for {TEST_SECRET}"}).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, status, "error", {}, io.BytesIO(body))

    monkeypatch.setattr(gp, "_urlopen", fail)
    out_path = tmp_path / f"out-{status}" / "source_phrases.jsonl"
    rc = gp.main(
        _argv(
            eval_path,
            exclude_path,
            out_path,
            "--count",
            "6",
            "--batch-size",
            "3",
            "--retries",
            "2",
            "--api-key",
            TEST_SECRET,
            "--api-base",
            TEST_API_BASE,
        )
    )
    assert rc == 2
    assert len(calls) == 1
    assert sleeps == []
    assert not out_path.exists()
    report_path = out_path.parent / "generation_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["stop_reason"] == f"http_{status}"
    assert report["counts"]["accepted"] == 0
    assert report["counts"]["http_attempts"] == 1
    assert report["source_sha256"] is None
    assert report["source_file"] is None
    assert report["errors"]
    output = capsys.readouterr()
    blob = output.out + output.err + report_path.read_text(encoding="utf-8")
    assert TEST_SECRET not in blob
    assert "Bearer TEST_SECRET" not in blob
    assert "ОСТАНОВКА" in output.out


def test_main_dotenv_api_fallback_records_truthful_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    eval_path, exclude_path = _make_inputs(tmp_path)
    dot_key = "DOT_ENV_SECRET_KEY_XYZ"
    monkeypatch.setattr(
        gp,
        "load_dotenv",
        lambda *args, **kwargs: {"API_KEY": dot_key, "API_BASE": TEST_API_BASE},
    )
    monkeypatch.delenv("CHAT_API_KEY", raising=False)
    monkeypatch.delenv("CHAT_API_BASE", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_BASE", raising=False)
    monkeypatch.setenv("CHAT_SESSION_ID", "ses_env_fallback_1")
    api = FakeChatApi(inject_issues=False)
    monkeypatch.setattr(gp, "_urlopen", api)
    out_path = tmp_path / "fallback-out" / "source_phrases.jsonl"
    rc = gp.main(
        _argv(
            eval_path,
            exclude_path,
            out_path,
            "--count",
            "6",
            "--batch-size",
            "3",
            "--retries",
            "0",
        )
    )
    assert rc == 0
    assert len(api.calls) == 4
    for call in api.calls:
        assert call["auth"] == f"Bearer {dot_key}"
        assert call["session"] == "ses_env_fallback_1"
    report_path = out_path.parent / "generation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["stop_reason"] == "ok"
    assert report["session_id"] == "ses_env_fallback_1"
    assert report["config"]["session_id_source"] == "env CHAT_SESSION_ID"
    assert report["config"]["api_key_source"] == ".env API_KEY"
    assert report["config"]["api_base_source"] == ".env API_BASE"
    output = capsys.readouterr()
    blob = output.out + output.err + out_path.read_text(encoding="utf-8") + report_path.read_text(encoding="utf-8")
    assert dot_key not in blob
    assert "Bearer " + dot_key not in blob


def test_main_invalid_session_id_rejected_before_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    eval_path, exclude_path = _make_inputs(tmp_path)
    monkeypatch.setattr(gp, "load_dotenv", lambda *args, **kwargs: {})
    monkeypatch.delenv("CHAT_API_KEY", raising=False)
    monkeypatch.delenv("CHAT_API_BASE", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_BASE", raising=False)
    monkeypatch.delenv("CHAT_SESSION_ID", raising=False)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network must not be used with invalid session id")

    monkeypatch.setattr(gp, "_urlopen", forbidden)
    out_path = tmp_path / "bad-session-out" / "source_phrases.jsonl"
    rc = gp.main(
        _argv(
            eval_path,
            exclude_path,
            out_path,
            "--count",
            "6",
            "--api-key",
            TEST_SECRET,
            "--api-base",
            TEST_API_BASE,
            "--session-id",
            "bad session\n",
        )
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert "CHAT_SESSION_ID" in captured.err and "session-id" in captured.err
    assert TEST_SECRET not in captured.out + captured.err
    assert not out_path.exists()


def test_main_cost_cap_stops_further_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    eval_path, exclude_path = _make_inputs(tmp_path)
    monkeypatch.setattr(gp, "load_dotenv", lambda *args, **kwargs: {})
    monkeypatch.delenv("CHAT_API_KEY", raising=False)
    monkeypatch.delenv("CHAT_API_BASE", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_BASE", raising=False)
    api = FakeChatApi(inject_issues=False, cost=1.0)
    monkeypatch.setattr(gp, "_urlopen", api)
    out_path = tmp_path / "cost-cap-out" / "source_phrases.jsonl"
    rc = gp.main(
        _argv(
            eval_path,
            exclude_path,
            out_path,
            "--count",
            "6",
            "--batch-size",
            "3",
            "--retries",
            "0",
            "--max-cost-rub",
            "0.5",
            "--api-key",
            TEST_SECRET,
            "--api-base",
            TEST_API_BASE,
        )
    )
    assert rc == 1
    assert len(api.calls) == 1
    assert not out_path.exists()
    report_path = out_path.parent / "generation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["stop_reason"] == "cost_cap"
    assert report["counts"]["accepted"] == 3
    assert report["counts"]["batch_requests"] == 1
    assert report["counts"]["http_attempts"] == 1
    assert report["usage"]["cost_rub"] == pytest.approx(1.0)
    assert report["usage"]["cost_complete"] is True
    output = capsys.readouterr()
    assert "ОСТАНОВКА" in output.out
    assert "--max-cost-rub=0.5" in output.out


@pytest.mark.parametrize(
    ("include_cost", "cost"),
    [(False, 0.001), (True, "not-a-number")],
)
def test_main_missing_or_unparseable_cost_warns_once_and_stops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    include_cost: bool,
    cost: Any,
) -> None:
    eval_path, exclude_path = _make_inputs(tmp_path)
    monkeypatch.setattr(gp, "load_dotenv", lambda *args, **kwargs: {})
    monkeypatch.delenv("CHAT_API_KEY", raising=False)
    monkeypatch.delenv("CHAT_API_BASE", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_BASE", raising=False)
    api = FakeChatApi(inject_issues=False, cost=cost, include_cost=include_cost)
    monkeypatch.setattr(gp, "_urlopen", api)
    out_path = tmp_path / "no-cost-out" / "source_phrases.jsonl"
    rc = gp.main(
        _argv(
            eval_path,
            exclude_path,
            out_path,
            "--count",
            "6",
            "--batch-size",
            "3",
            "--retries",
            "0",
            "--api-key",
            TEST_SECRET,
            "--api-base",
            TEST_API_BASE,
        )
    )
    assert rc == 1
    assert len(api.calls) == 1
    assert not out_path.exists()
    report_path = out_path.parent / "generation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["stop_reason"] == "cost_unavailable"
    assert report["counts"]["accepted"] == 3
    assert report["counts"]["batch_requests"] == 1
    assert report["counts"]["http_attempts"] == 1
    assert report["usage"]["cost_available"] is False
    assert report["usage"]["cost_complete"] is False
    assert report["usage"]["batches_without_cost"] == 1
    assert len(report["warnings"]) == 1
    assert "usage.cost" in report["warnings"][0]
    output = capsys.readouterr()
    assert output.err.count("ПРЕДУПРЕЖДЕНИЕ") == 1
    assert "usage.cost" in output.err and "--max-cost-rub" in output.err


def test_main_max_attempts_stops_further_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    eval_path, exclude_path = _make_inputs(tmp_path)
    monkeypatch.setattr(gp, "load_dotenv", lambda *args, **kwargs: {})
    monkeypatch.delenv("CHAT_API_KEY", raising=False)
    monkeypatch.delenv("CHAT_API_BASE", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_BASE", raising=False)
    api = FakeChatApi(inject_issues=False)
    monkeypatch.setattr(gp, "_urlopen", api)
    out_path = tmp_path / "max-attempts-out" / "source_phrases.jsonl"
    rc = gp.main(
        _argv(
            eval_path,
            exclude_path,
            out_path,
            "--count",
            "6",
            "--batch-size",
            "3",
            "--retries",
            "0",
            "--max-attempts",
            "1",
            "--api-key",
            TEST_SECRET,
            "--api-base",
            TEST_API_BASE,
        )
    )
    assert rc == 1
    assert len(api.calls) == 1
    report_path = out_path.parent / "generation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["stop_reason"] == "max_attempts"
    assert report["counts"]["accepted"] == 3
    assert report["counts"]["batch_requests"] == 1
    assert report["counts"]["http_attempts"] == 1
    output = capsys.readouterr()
    assert "ОСТАНОВКА: исчерпан --max-attempts=1" in output.out


def test_main_keyboard_interrupt_graceful_130_preserves_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    eval_path, exclude_path = _make_inputs(tmp_path)
    monkeypatch.setattr(gp, "load_dotenv", lambda *args, **kwargs: {})
    monkeypatch.delenv("CHAT_API_KEY", raising=False)
    monkeypatch.delenv("CHAT_API_BASE", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_BASE", raising=False)
    calls: list[str] = []

    def interrupted(req: urllib.request.Request, timeout: float) -> FakeResponse:
        calls.append(req.full_url)
        raise KeyboardInterrupt

    monkeypatch.setattr(gp, "_urlopen", interrupted)
    out_path = tmp_path / "interrupt-out" / "source_phrases.jsonl"
    rc = gp.main(
        _argv(
            eval_path,
            exclude_path,
            out_path,
            "--count",
            "6",
            "--batch-size",
            "3",
            "--retries",
            "0",
            "--api-key",
            TEST_SECRET,
            "--api-base",
            TEST_API_BASE,
        )
    )
    assert rc == 130
    assert len(calls) == 1
    assert not out_path.exists()
    report_path = out_path.parent / "generation_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["stop_reason"] == "interrupted"
    assert report["counts"]["accepted"] == 0
    assert report["source_sha256"] is None
    output = capsys.readouterr()
    combined = output.out + output.err
    assert "Прервано" in combined and "Ctrl+C" in combined
    assert "Traceback" not in combined
    assert TEST_SECRET not in combined + report_path.read_text(encoding="utf-8")
