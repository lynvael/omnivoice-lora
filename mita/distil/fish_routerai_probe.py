#!/usr/bin/env python3
"""Пробный скрипт: TTS API (только стандартная библиотека Python).

Что делает
----------
Для каждой пары «модель x фраза» отправляет POST {API_BASE}/audio/speech,
сохраняет полученное аудио в <out-dir>/<модель>/<номер фразы>.<ext>,
запрашивает стоимость через GET {API_BASE}/generation?id=<X-Generation-Id>,
пишет по JSON-строке на каждую попытку в <out-dir>/results.jsonl.
В конце печатает таблицу и пишет <out-dir>/summary.json и <out-dir>/summary.md.
Ошибки отдельных запросов не прерывают прогон (кроме 401/402 — ранняя остановка).

Ключ API (любой способ; ключ НИКОГДА не печатается и не пишется в файлы):
  1) константа API_KEY в начале этого файла (вставьте ключ между кавычек);
  2) переменная окружения API_KEY;
  3) аргумент --api-key (наивысший приоритет).

Голос:
  * режим voice: --voice <ID голоса Fish> (или DEFAULT_VOICE в файле, или env VOICE);
    что именно ушло в поле voice, видно в консоли, results.jsonl и summary.json;
  * режим zero-shot: --reference-audio <файл.wav|.mp3> (10-30 с чистой речи одного
    человека) — файл кодируется в data URI и уходит в input_references, поле voice не
    отправляется;
  * --voice и --reference-audio вместе запрещены (API отвечает 400);
  * если не задано ни то, ни другое: --dry-run покажет план с предупреждением,
    реальный запуск завершится ошибкой с подсказкой.

Поддержка input_references (по документации API, openapi.json, декабрь 2026):
  * заявлена поддержка: fish-audio/s2.1-pro, fish-audio/drama-3
    (а также bytedance-seed/seed-audio-1-0, heygen/heygen-voice-1*);
  * fish-audio/s2-pro — явно НЕ поддерживает: 503
    «No endpoints supporting voice cloning found for this model»;
  * fish-audio/s3-pro и fish-audio/s1 в списке для input_references не указаны;
  * скрипт всё равно пытается отправить запрос ВСЕМ выбранным моделям (эмпирическая
    матрица), а предупреждения о поддержке печатает заранее. Ошибки неподдерживающих
    моделей (503/400) по документации не тарифицируются.

Оплата: API тарифицирует по символам input (в results.jsonl пишутся chars и
utf8_bytes). Стоимость в сводке — total_cost из GET /v1/generation в RUB (валюта
баланса), а не оценка. Публичные цены Fish (справочно, в логику не зашиты,
проверяйте актуальные): s3-pro 1613 RUB / 1M символов, s2.1-pro 1613 RUB / 1M
символов, drama-3 1075 RUB / 1M символов; напрямую Fish берёт $15 / 1M UTF-8 байт.

Выходные файлы (перезаписываются при каждом реальном запуске):
  <out-dir>/<safe_model>/<NNN>.<mp3|pcm|wav>
  <out-dir>/results.jsonl   — одна JSON-строка на каждую попытку запроса
  <out-dir>/summary.json    — сводка по моделям (машиночитаемая)
  <out-dir>/summary.md      — та же сводка для человека

Коды возврата: 0 — прогон завершён (даже если часть запросов с ошибками);
1 — ошибка настроек/входных данных; 2 — ранняя остановка (HTTP 401/402) или
ошибка аргументов.

Примеры (запускать из корня проекта; также работает как script-файл
mita/distil/fish_routerai_probe.py):
  # 1) План без сети и без ключа
  python -m mita.distil.fish_routerai_probe --dry-run

  # 2) Режим voice: ID голоса Fish через поле voice
  #   Windows cmd:  set API_KEY=...
  #   bash:         export API_KEY=...
  python -m mita.distil.fish_routerai_probe --voice <FISH_VOICE_ID> --limit 3

  # 3) Zero-shot по референсу (по документации поддерживают s2.1-pro и drama-3;
  #    остальные модели тоже будут попробованы — так и задумано)
  python -m mita.distil.fish_routerai_probe \
      --reference-audio artifacts/scratch/mita_ref.wav ^
      --models fish-audio/s2.1-pro,fish-audio/drama-3 --response-format wav --retries 1

  # 4) Свои фразы, ключ аргументом, без лимита
  python -m mita.distil.fish_routerai_probe --api-key <KEY> \
      --phrases-file artifacts/scratch/phrases.jsonl ^
      --limit 0 --voice <FISH_VOICE_ID> --delay 1 \
      --out-dir artifacts/scratch/fish_routerai_out

  # 5) PCM и без запроса стоимости
  python -m mita.distil.fish_routerai_probe --voice <FISH_VOICE_ID> \
      --response-format pcm --no-cost

Формат --phrases-file: .jsonl с полем "text" (например {"text": "Привет!"}) или
обычный текст, одна фраза на строку; кодировка UTF-8 (BOM допускается).
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mita import paths  # noqa: E402

# --------------------------------------------------------------------------- #
#  НАСТРОЙКИ ПО УМОЛЧАНИЮ — МОЖНО ПРАВИТЬ ЗДЕСЬ
# --------------------------------------------------------------------------- #

# Необязательный fallback; лучше задать --api-key, env API_KEY или .env API_KEY.
API_KEY = ""

# Голос для режима voice (reference id из библиотеки голосов).
# Если оставить пустым — нужен --voice или env VOICE, иначе реальный
# запуск завершится ошибкой с подсказкой (dry-run покажет предупреждение).
DEFAULT_VOICE = "aea35143103e4d91b403460d4790b814"

# База API (http/https URL); задаётся --api-base / env API_BASE / .env API_BASE.
API_BASE = ""
ROOT = paths.repo_root()
DEFAULT_OUT_DIR = paths.scratch_root() / "fish_routerai_out"
DEFAULT_MODELS = [
    "fish-audio/s3-pro",
    "fish-audio/s2.1-pro",
    "fish-audio/s2-pro",
    "fish-audio/drama-3",
    "fish-audio/s1",
]

# Информация из документации API (только для предупреждений, не для блокировки).
REFERENCE_DOC_SUPPORTED = {"fish-audio/s2.1-pro", "fish-audio/drama-3"}
REFERENCE_DOC_UNSUPPORTED = {"fish-audio/s2-pro"}

# Встроенные фразы для голоса в духе Миты: нейтральная, вопрос, восклицание.
BUILTIN_PHRASES = [
    "Привет! Меня зовут Мита, и я очень рада тебя слышать.",
    "Скажи, пожалуйста, который сейчас час?",
    "Как же здорово, что мы наконец-то встретились!",
]

RESPONSE_FORMATS = ("mp3", "pcm", "wav")
USER_AGENT = "omnivoice-tts-probe/1.0"

# --------------------------------------------------------------------------- #


class ProbeError(Exception):
    """Фатальная ошибка настроек или входных данных (прогон не начинается)."""


def parse_env_text(text: str) -> dict[str, str]:
    """Простой парсер .env: KEY=VALUE, комментарии, кавычки, CRLF/BOM."""
    values: dict[str, str] = {}
    if text.startswith("\ufeff"):
        text = text[1:]
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        name, raw_value = line.split("=", 1)
        name = name.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            continue
        value = raw_value.strip()
        if value and value[0] in ("'", '"'):
            quote = value[0]
            chars: list[str] = []
            escaped = False
            closed = False
            for ch in value[1:]:
                if quote == '"' and escaped:
                    if ch in ('"', "\\"):
                        chars.append(ch)
                    else:
                        chars.append("\\")
                        chars.append(ch)
                    escaped = False
                elif quote == '"' and ch == "\\":
                    escaped = True
                elif ch == quote:
                    closed = True
                    break
                else:
                    chars.append(ch)
            value = "".join(chars) if closed else value[1:]
        else:
            comment = re.search(r"(?:^|\s)#", value)
            if comment:
                value = value[: comment.start()].rstrip()
        values[name] = value
    return values


def load_dotenv(path: Path | None = None) -> dict[str, str]:
    env_path = path if path is not None else ROOT / ".env"
    try:
        content = env_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return {}
    return parse_env_text(content)


def resolve_api_key(
    cli_value: str | None = None,
    env: dict[str, str] | None = None,
    dotenv_values: dict[str, str] | None = None,
) -> tuple[str | None, str | None]:
    environ = os.environ if env is None else env
    for source, value in (
        ("--api-key", cli_value),
        ("env API_KEY", environ.get("API_KEY")),
    ):
        if isinstance(value, str) and value.strip():
            return value.strip(), source
    dotenv = load_dotenv() if dotenv_values is None else dotenv_values
    dotenv_value = dotenv.get("API_KEY")
    if isinstance(dotenv_value, str) and dotenv_value.strip():
        return dotenv_value.strip(), ".env API_KEY"
    if isinstance(API_KEY, str) and API_KEY.strip():
        return API_KEY.strip(), "константа API_KEY"
    return None, None


def normalize_api_base(value: str) -> str:
    base = value.strip().rstrip("/")
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ProbeError(f"Некорректный API_BASE (нужен http/https URL): {value!r}")
    return base


def resolve_api_base(
    cli_value: str | None = None,
    env: dict[str, str] | None = None,
    dotenv_values: dict[str, str] | None = None,
) -> tuple[str | None, str | None]:
    environ = os.environ if env is None else env
    for source, value in (
        ("--api-base", cli_value),
        ("env API_BASE", environ.get("API_BASE")),
    ):
        if isinstance(value, str) and value.strip():
            return normalize_api_base(value), source
    dotenv = load_dotenv() if dotenv_values is None else dotenv_values
    dotenv_value = dotenv.get("API_BASE")
    if isinstance(dotenv_value, str) and dotenv_value.strip():
        return normalize_api_base(dotenv_value), ".env API_BASE"
    return None, None


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def speech_url() -> str:
    return f"{API_BASE}/audio/speech"


def generation_url(generation_id: str) -> str:
    return f"{API_BASE}/generation?id={urllib.parse.quote(generation_id, safe='')}"


def safe_model_name(model: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._ ")
    return s or "model"


def format_rub(value: float | None) -> str:
    if value is None:
        return "—"
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def short_text(text: str, limit: int = 400) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        return text[: limit - 1] + "…"
    return text


def redact(text: str, secrets: Iterable[str]) -> str:
    """Убирает секреты и Bearer-токены из строки перед печатью/записью."""
    s = str(text)
    for secret in secrets:
        if secret:
            s = s.replace(secret, "***")
    s = re.sub(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+", "Bearer ***", s)
    return s


def _urlopen(req: urllib.request.Request, timeout: float) -> Any:
    """Единственная точка выхода в сеть (удобно подменять в тестах)."""
    return urllib.request.urlopen(req, timeout=timeout)


# --------------------------------------------------------------------------- #
#  ВХОДНЫЕ ДАННЫЕ: фразы, референс, модели
# --------------------------------------------------------------------------- #


def parse_models(raw: list[str] | None) -> list[str]:
    if not raw:
        return list(DEFAULT_MODELS)
    models: list[str] = []
    for chunk in raw:
        for part in chunk.split(","):
            name = part.strip()
            if name and name not in models:
                models.append(name)
    if not models:
        raise ProbeError("Список моделей пуст. Пример: --models fish-audio/s3-pro,fish-audio/drama-3")
    return models


def load_phrases(phrases_file: str | None, limit: int) -> tuple[list[str], str]:
    """Возвращает (фразы, источник). limit=0 — без ограничения."""
    if phrases_file:
        path = Path(phrases_file).expanduser()
        if not path.is_file():
            raise ProbeError(f"Файл фраз не найден: {path}")
        try:
            content = path.read_text(encoding="utf-8-sig")
        except OSError as exc:
            raise ProbeError(f"Не удалось прочитать файл фраз {path}: {exc}") from exc
        except UnicodeDecodeError as exc:
            raise ProbeError(f"Файл фраз {path} не в UTF-8: {exc}") from exc
        phrases: list[str] = []
        for line_no, raw_line in enumerate(content.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ProbeError(f"{path}:{line_no}: некорректный JSON: {exc}") from exc
                if not isinstance(obj, dict) or not isinstance(obj.get("text"), str):
                    raise ProbeError(f'{path}:{line_no}: ожидается объект с полем "text" (строка)')
                text = obj["text"].strip()
                if not text:
                    raise ProbeError(f'{path}:{line_no}: пустое поле "text"')
                phrases.append(text)
            else:
                phrases.append(line)
        if not phrases:
            raise ProbeError(f"В файле фраз {path} нет ни одной непустой фразы.")
        source = str(path)
    else:
        phrases = list(BUILTIN_PHRASES)
        source = "builtin"
    if limit > 0:
        phrases = phrases[:limit]
    return phrases, source


def _detect_audio_format(data: bytes) -> tuple[str, str] | None:
    """Возвращает (формат, mime) по сигнатуре файла или None."""
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav", "audio/wav"
    if data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "mp3", "audio/mpeg"
    return None


def load_reference_audio(path_str: str) -> dict[str, Any]:
    path = Path(path_str).expanduser()
    if not path.exists():
        raise ProbeError(f"Файл референса не найден: {path}")
    if not path.is_file():
        raise ProbeError(f"Путь референса не является файлом: {path}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ProbeError(f"Не удалось прочитать референс {path}: {exc}") from exc
    if not data:
        raise ProbeError(f"Файл референса пуст: {path}")
    detected = _detect_audio_format(data)
    if detected is None:
        raise ProbeError(
            f"Не удалось распознать формат референса {path}: нужен WAV (RIFF/WAVE) "
            "или MP3 (ID3 / кадр 0xFF Ex/Fx), 10–30 с чистой речи. Файл повреждён "
            "или формат не поддерживается."
        )
    fmt, mime = detected
    ext = path.suffix.lower()
    if ext == ".wav" and fmt != "wav":
        raise ProbeError(f"Расширение .wav, но содержимое {path} не WAV (файл повреждён?).")
    if ext == ".mp3" and fmt != "mp3":
        raise ProbeError(f"Расширение .mp3, но содержимое {path} не MP3 (файл повреждён?).")
    if ext not in (".wav", ".mp3"):
        raise ProbeError(
            f"Неподдерживаемое расширение референса {ext or '(нет)'}: нужен .wav или .mp3 ({path})."
        )
    data_uri = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
    return {
        "name": path.name,
        "path": str(path),
        "format": fmt,
        "mime": mime,
        "bytes": len(data),
        "data_uri": data_uri,
    }


def reference_support_warning(model: str) -> str | None:
    if model in REFERENCE_DOC_SUPPORTED:
        return None
    if model in REFERENCE_DOC_UNSUPPORTED:
        return (
            f"{model}: input_references не поддерживается по документации API "
            "(ожидается 503, ошибка не тарифицируется)"
        )
    return (
        f"{model}: input_references не указан в документации API; запрос всё равно "
        "будет отправлен (при 503/400 ошибка не тарифицируется)"
    )


# --------------------------------------------------------------------------- #
#  HTTP
# --------------------------------------------------------------------------- #


def build_payload(
    model: str,
    text: str,
    response_format: str,
    voice: str | None = None,
    reference_data_uri: str | None = None,
) -> dict[str, Any]:
    if voice and reference_data_uri:
        raise ValueError("voice и input_references несовместимы (API вернёт 400)")
    if not voice and not reference_data_uri:
        raise ValueError("нужен voice или reference_data_uri")
    payload: dict[str, Any] = {
        "model": model,
        "input": text,
        "response_format": response_format,
    }
    if reference_data_uri:
        payload["input_references"] = [
            {"type": "input_audio", "input_audio": {"data": reference_data_uri}}
        ]
    else:
        payload["voice"] = voice
    return payload


def check_audio_magic(data: bytes, response_format: str) -> str | None:
    """Мягкая проверка сигнатуры. Возвращает предупреждение или None."""
    if response_format == "mp3":
        if data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
            return None
        return "сигнатура MP3 (ID3 / 0xFFEx) не распознана"
    if response_format == "wav":
        if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
            return None
        return "сигнатура WAV (RIFF/WAVE) не распознана"
    return None  # raw PCM — заголовка нет, не проверяем


def send_speech(
    payload: dict[str, Any],
    api_key: str,
    secrets: list[str],
    timeout: float,
    retries: int,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Одна генерация с повторами только на сетевые ошибки и 5xx (кроме 503 voice cloning)."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "audio/*, application/json",
        "User-Agent": USER_AGENT,
    }
    url = speech_url()
    total_attempt_time = 0.0
    attempts = 0
    while True:
        attempts += 1
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        attempt_t0 = time.perf_counter()
        result: dict[str, Any]
        try:
            with _urlopen(req, timeout) as resp:
                data = resp.read()
                status = getattr(resp, "status", None) or resp.getcode()
                resp_headers = resp.headers
                generation_id = resp_headers.get("X-Generation-Id")
                content_type = (resp_headers.get("Content-Type") or "").split(";")[0].strip().lower()
            total_attempt_time += time.perf_counter() - attempt_t0
            return {
                "ok": True,
                "http_status": int(status) if status is not None else 200,
                "data": data,
                "generation_id": generation_id,
                "content_type": content_type,
                "latency_s": total_attempt_time,
                "attempts": attempts,
                "error": None,
                "retryable": False,
            }
        except urllib.error.HTTPError as exc:
            total_attempt_time += time.perf_counter() - attempt_t0
            try:
                raw = exc.read()
            except Exception:  # noqa: BLE001 - тело ошибки может отсутствовать
                raw = b""
            finally:
                try:
                    exc.close()
                except Exception:  # noqa: BLE001
                    pass
            body_text = raw.decode("utf-8", "replace") if raw else str(exc.reason or "")
            body_text = short_text(redact(body_text, secrets))
            err = f"HTTP {exc.code}: {body_text}" if body_text else f"HTTP {exc.code}"
            retryable = exc.code in (500, 502, 504) or (
                exc.code == 503 and "voice cloning" not in body_text.lower()
            )
            result = {
                "ok": False,
                "http_status": int(exc.code),
                "data": b"",
                "generation_id": None,
                "content_type": "",
                "latency_s": total_attempt_time,
                "attempts": attempts,
                "error": err,
                "retryable": retryable,
            }
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            total_attempt_time += time.perf_counter() - attempt_t0
            reason = getattr(exc, "reason", None) or exc
            err = short_text(redact(f"{type(exc).__name__}: {reason}", secrets))
            result = {
                "ok": False,
                "http_status": None,
                "data": b"",
                "generation_id": None,
                "content_type": "",
                "latency_s": total_attempt_time,
                "attempts": attempts,
                "error": err,
                "retryable": True,
            }
        if result["retryable"] and attempts <= retries:
            backoff = float(min(2 ** (attempts - 1), 8))
            if log:
                log(
                    f"    попытка {attempts} не удалась ({short_text(result['error'], 120)}); "
                    f"повтор через {backoff:g} с"
                )
            time.sleep(backoff)
            continue
        return result


def fetch_generation_cost(
    generation_id: str | None,
    api_key: str,
    secrets: list[str],
    timeout: float,
) -> tuple[float | None, int | None, str | None]:
    """Возвращает (total_cost_rub, upstream_latency_ms, cost_error). Не бросает исключений."""
    if not generation_id:
        return None, None, "в ответе нет заголовка X-Generation-Id"
    req = urllib.request.Request(
        generation_url(generation_id),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="GET",
    )
    try:
        with _urlopen(req, timeout) as resp:
            raw = resp.read()
        obj = json.loads(raw.decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            body = ""
        finally:
            try:
                exc.close()
            except Exception:  # noqa: BLE001
                pass
        msg = short_text(redact(body or str(exc.reason or ""), secrets))
        return None, None, f"HTTP {exc.code} при запросе стоимости: {msg}"
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, ValueError) as exc:
        reason = getattr(exc, "reason", None) or exc
        return None, None, short_text(redact(f"ошибка запроса стоимости: {type(exc).__name__}: {reason}", secrets))
    data = obj.get("data") if isinstance(obj, dict) else None
    if not isinstance(data, dict):
        return None, None, "неожиданный формат ответа /v1/generation (нет поля data)"
    cost = data.get("total_cost")
    latency_ms = data.get("latency_ms")
    cost_val = float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None
    latency_val = int(latency_ms) if isinstance(latency_ms, (int, float)) and not isinstance(latency_ms, bool) else None
    cost_err = None if cost_val is not None else "в ответе /v1/generation нет числового total_cost"
    return cost_val, latency_val, cost_err


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    epilog = (
        "Примеры:\n"
        "  python -m mita.distil.fish_routerai_probe --dry-run\n"
        "  python -m mita.distil.fish_routerai_probe --voice <FISH_VOICE_ID>\n"
        "  python -m mita.distil.fish_routerai_probe --reference-audio artifacts/scratch/ref.wav "
        "--models fish-audio/s2.1-pro,fish-audio/drama-3 --response-format wav\n"
        "  python -m mita.distil.fish_routerai_probe --voice <FISH_VOICE_ID> "
        "--phrases-file artifacts/scratch/phrases.jsonl --limit 0 "
        "--out-dir artifacts/scratch/fish_routerai_out\n"
        "\n"
        "API_KEY: константа API_KEY в файле, env API_KEY или --api-key; "
        "ключ никогда не выводится и не сохраняется.\n"
        "API_BASE: --api-base, env API_BASE или репозиторный .env (http/https URL)."
    )
    parser = argparse.ArgumentParser(
        prog="fish_routerai_probe.py",
        description=(
            "Проба TTS API: синтез русских фраз, сохранение аудио, "
            "замер задержки/стоимости/ошибок по каждой модели. Только стандартная библиотека."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=epilog,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="MODEL",
        help=(
            "Модели через запятую и/или пробел. По умолчанию все пять: "
            + ", ".join(DEFAULT_MODELS)
        ),
    )
    parser.add_argument(
        "--phrases-file",
        default=None,
        metavar="PATH",
        help="Файл фраз: .jsonl с полем text или обычный текст (одна фраза на строку, UTF-8).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        metavar="N",
        help="Сколько первых фраз взять (по умолчанию 3; 0 = все фразы из файла).",
    )
    parser.add_argument(
        "--voice",
        default=None,
        metavar="ID",
        help="ID голоса Fish для поля voice (например, reference id из библиотеки Fish).",
    )
    parser.add_argument(
        "--reference-audio",
        default=None,
        metavar="PATH",
        help="WAV/MP3-референс для zero-shot (input_references вместо voice). Один файл.",
    )
    parser.add_argument(
        "--response-format",
        choices=list(RESPONSE_FORMATS),
        default="mp3",
        help="Формат ответа: mp3 (по умолчанию), pcm или wav.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        metavar="DIR",
        help="Каталог результатов (по умолчанию artifacts/scratch/fish_routerai_out).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        metavar="SEC",
        help="Таймаут одного HTTP-запроса в секундах (по умолчанию 120).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        metavar="SEC",
        help="Пауза между запросами в секундах (по умолчанию 0).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Сколько повторов при сетевых ошибках и 5xx (кроме 503 про voice cloning). "
            "По умолчанию 1; 0 = без повторов."
        ),
    )
    parser.add_argument(
        "--api-key",
        default=None,
        metavar="KEY",
        help=(
            "Ключ API (приоритет выше env API_KEY, .env API_KEY и константы в файле). "
            "Лучше задавать через env/.env, чтобы не светить в истории команд."
        ),
    )
    parser.add_argument(
        "--api-base",
        default=None,
        metavar="URL",
        help="Базовый URL API (http/https; приоритетнее env API_BASE и .env).",
    )
    parser.add_argument(
        "--no-cost",
        action="store_true",
        help="Не запрашивать GET /v1/generation (стоимость останется пустой).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Показать план запросов и пути файлов, ничего не отправлять; ключ не нужен.",
    )
    return parser


# --------------------------------------------------------------------------- #
#  СВОДКА
# --------------------------------------------------------------------------- #


def _summarize(models: list[str], rows: list[dict[str, Any]], planned_per_model: int) -> dict[str, Any]:
    models_summary: dict[str, Any] = {}
    total_cost = 0.0
    any_cost = False
    all_lat: list[float] = []
    total_ok = 0
    total_err = 0
    total_bytes = 0
    cost_missing_total = 0
    for model in models:
        mrows = [r for r in rows if r["model"] == model]
        ok_rows = [r for r in mrows if r["status"] == "ok"]
        err_rows = [r for r in mrows if r["status"] != "ok"]
        lat = [r["latency_s"] for r in ok_rows if isinstance(r.get("latency_s"), (int, float))]
        costs = [r["total_cost_rub"] for r in ok_rows if isinstance(r.get("total_cost_rub"), (int, float))]
        model_cost: float | None = round(sum(costs), 6) if costs else None
        if model_cost is not None:
            total_cost += sum(costs)
            any_cost = True
        cost_missing = sum(1 for r in ok_rows if r.get("total_cost_rub") is None)
        cost_missing_total += cost_missing
        status_counts: dict[str, int] = {}
        for r in err_rows:
            key = str(r.get("http_status")) if r.get("http_status") is not None else "network"
            status_counts[key] = status_counts.get(key, 0) + 1
        audio_bytes = sum(int(r.get("audio_bytes") or 0) for r in ok_rows)
        avg_lat = round(sum(lat) / len(lat), 3) if lat else None
        models_summary[model] = {
            "planned": planned_per_model,
            "attempted": len(mrows),
            "ok": len(ok_rows),
            "errors": len(err_rows),
            "error_statuses": status_counts,
            "avg_latency_s": avg_lat,
            "total_cost_rub": model_cost,
            "cost_missing": cost_missing,
            "total_audio_bytes": audio_bytes,
        }
        all_lat.extend(lat)
        total_ok += len(ok_rows)
        total_err += len(err_rows)
        total_bytes += audio_bytes
    return {
        "models": models_summary,
        "totals": {
            "planned_requests": len(models) * planned_per_model,
            "attempted": len(rows),
            "ok": total_ok,
            "errors": total_err,
            "avg_latency_s": round(sum(all_lat) / len(all_lat), 3) if all_lat else None,
            "total_cost_rub": round(total_cost, 6) if any_cost else None,
            "cost_missing": cost_missing_total,
            "total_audio_bytes": total_bytes,
        },
    }


def _format_voice_mode(mode: str, voice: str | None, ref: dict[str, Any] | None) -> str:
    if mode == "reference" and ref is not None:
        return f"input_references (zero-shot), файл: {ref['name']} ({ref['format'].upper()}, {ref['bytes']} байт)"
    if voice:
        return f"voice, voice={voice}"
    return "voice, голос не задан"


def render_summary_markdown(summary: dict[str, Any]) -> str:
    cfg = summary["config"]
    lines = ["# TTS API probe — сводка", ""]
    lines.append(f"- Когда (UTC): {summary['generated_at']}")
    lines.append(f"- Endpoint: `POST {summary['endpoint']}`")
    lines.append(f"- Модели: {len(cfg['models'])}; фраз: {cfg['phrases']} (источник: {cfg['phrases_source']})")
    lines.append(f"- Формат ответа: {cfg['response_format']}")
    if cfg["mode"] == "reference":
        lines.append(
            f"- Голос: zero-shot, референс `{cfg['reference_audio']}` "
            f"({cfg.get('reference_format', '?')}, {cfg.get('reference_bytes', '?')} байт)"
        )
    else:
        lines.append(f"- Голос: voice, `{cfg.get('voice')}`")
    lines.append(f"- Таймаут: {cfg['timeout_s']} с; повторов: {cfg['retries']}; пауза: {cfg['delay_s']} с")
    lines.append(f"- Остановка: {summary.get('stop_reason') or 'нет'}")
    lines.append(
        "- Задержка — средняя по успешным запросам (сумма длительностей попыток, без пауз "
        "между повторами); стоимость — `total_cost` из `GET /v1/generation` (RUB)."
    )
    lines.append("")
    lines.append("| Модель | ok/всего | ср. задержка, с | стоимость, RUB | аудио, байт | ошибки |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for model in cfg["models"]:
        m = summary["models"][model]
        avg = "—" if m["avg_latency_s"] is None else f"{m['avg_latency_s']:.2f}"
        lines.append(
            f"| `{model}` | {m['ok']}/{m['attempted']} | {avg} | {format_rub(m['total_cost_rub'])} "
            f"| {m['total_audio_bytes']} | {m['errors']} |"
        )
    t = summary["totals"]
    avg_all = "—" if t["avg_latency_s"] is None else f"{t['avg_latency_s']:.2f}"
    lines.append(
        f"| **ИТОГО** | {t['ok']}/{t['attempted']} | {avg_all} | {format_rub(t['total_cost_rub'])} "
        f"| {t['total_audio_bytes']} | {t['errors']} |"
    )
    lines.append("")
    cost_note = []
    if t["total_cost_rub"] is None:
        cost_note.append("стоимость не получена ни по одному запросу")
    if t["cost_missing"]:
        cost_note.append(f"без стоимости успешных запросов: {t['cost_missing']}")
    if cost_note:
        lines.append("Стоимость: " + "; ".join(cost_note) + ".")
        lines.append("")
    errors = summary.get("errors") or []
    if errors:
        lines.append("## Ошибки")
        lines.append("")
        for e in errors[:40]:
            lines.append(
                f"- `{e['model']}` фраза {e['phrase_index']}: "
                f"{e['error']} (HTTP {e['http_status']})"
            )
        if len(errors) > 40:
            lines.append(f"- … ещё {len(errors) - 40}")
        lines.append("")
    lines.append(f"Подробности: `{summary['results_file']}`")
    lines.append("")
    return "\n".join(lines)


def print_console_summary(summary: dict[str, Any]) -> None:
    cfg = summary["config"]
    t = summary["totals"]
    print("")
    print("=== Итог ===")
    header = f"{'модель':<24} {'ok/всего':>9} {'ср.с':>7} {'RUB':>12} {'аудио,байт':>12} {'ошибки':>7}"
    print(header)
    print("-" * len(header))
    for model in cfg["models"]:
        m = summary["models"][model]
        avg = "—" if m["avg_latency_s"] is None else f"{m['avg_latency_s']:.2f}"
        errors_txt = str(m["errors"])
        if m["error_statuses"]:
            errors_txt += " (" + ", ".join(f"{k}x{v}" for k, v in m["error_statuses"].items()) + ")"
        print(
            f"{model:<24} {m['ok'] + 0:>4}/{m['attempted']:<4} {avg:>7} "
            f"{format_rub(m['total_cost_rub']):>12} {m['total_audio_bytes']:>12} {errors_txt:>7}"
        )
    avg_all = "—" if t["avg_latency_s"] is None else f"{t['avg_latency_s']:.2f}"
    print("-" * len(header))
    print(
        f"{'ИТОГО':<24} {t['ok']:>4}/{t['attempted']:<4} {avg_all:>7} "
        f"{format_rub(t['total_cost_rub']):>12} {t['total_audio_bytes']:>12} {t['errors']:>7}"
    )
    print("")
    print("Ср. задержка — по успешным запросам; RUB — сумма total_cost из GET /v1/generation.")
    if t["total_cost_rub"] is None and t["ok"]:
        print("Внимание: стоимость не получена ни по одному успешному запросу (см. cost_error в results.jsonl).")
    elif t["cost_missing"]:
        print(f"Успешных запросов без стоимости: {t['cost_missing']}.")
    errors = summary.get("errors") or []
    if errors:
        print("")
        print("Ошибки:")
        for e in errors[:12]:
            print(f"  - {e['model']} [фраза {e['phrase_index']}]: {short_text(e['error'], 160)}")
        if len(errors) > 12:
            print(f"  ... ещё {len(errors) - 12} (полный список в summary.json / results.jsonl)")


# --------------------------------------------------------------------------- #
#  ОСНОВНОЙ СЦЕНАРИЙ
# --------------------------------------------------------------------------- #


def print_plan(
    models: list[str],
    phrases: list[str],
    phrases_source: str,
    mode: str,
    voice: str | None,
    ref: dict[str, Any] | None,
    response_format: str,
    out_dir: Path,
    timeout: float,
    delay: float,
    retries: int,
    cost_enabled: bool,
    voice_missing: bool,
) -> None:
    ext = response_format
    cost_note = " — отключено" if not cost_enabled else ""
    print("=== DRY RUN: запросы не отправляются, ключ не требуется ===")
    print(f"Endpoint: POST {speech_url()} (+ GET {API_BASE}/generation?id=...{cost_note})")
    print(f"Формат ответа: {response_format}; таймаут {timeout:g} с; повторов: {retries}; пауза: {delay:g} с")
    src = "встроенные" if phrases_source == "builtin" else phrases_source
    print(f"Фраз: {len(phrases)} (источник: {src})")
    if mode == "reference" and ref is not None:
        print(
            f"Режим голоса: input_references (zero-shot); файл: {ref['path']} "
            f"({ref['format'].upper()}, {ref['mime']}, {ref['bytes']} байт); "
            "data URI собирается при отправке и в лог не выводится"
        )
    elif voice:
        print(f"Режим голоса: voice; voice={voice}")
    else:
        print(
            "Режим голоса: voice; голос НЕ задан — реальный запуск потребует --voice <ID> "
            "или --reference-audio <файл>"
        )
        print(
            "ВНИМАНИЕ: без --voice / --reference-audio (или DEFAULT_VOICE / env VOICE) "
            "реальный запуск завершится ошибкой."
        )
    total_chars = sum(len(p) for p in phrases)
    total_bytes = sum(len(p.encode("utf-8")) for p in phrases)
    print("")
    print(f"Фразы ({len(phrases)}):")
    for idx, text in enumerate(phrases, start=1):
        print(
            f"  {idx}. {len(text)} симв. / {len(text.encode('utf-8'))} байт UTF-8 | {short_text(text, 120)}"
        )
    print("")
    print(f"Модели ({len(models)}) x {len(phrases)} фраз = {len(models) * len(phrases)} запросов:")
    warnings: list[str] = []
    for model in models:
        model_dir = out_dir / safe_model_name(model)
        print(f"  {model} -> {model_dir}")
        for idx in range(1, len(phrases) + 1):
            print(f"      {model_dir / f'{idx:03d}.{ext}'}")
        if mode == "reference":
            warn = reference_support_warning(model)
            if warn:
                warnings.append(warn)
                print(f"      [!] {warn}")
            else:
                print(f"      [i] {model}: input_references поддерживается по документации API")
    if warnings:
        print("")
        print("Предупреждения по input_references (по документации API):")
        for w in warnings:
            print(f"  [!] {w}")
    print("")
    print(
        f"Итого на модель: {len(phrases)} фраз, {total_chars} символов, {total_bytes} байт UTF-8; "
        f"всего запросов: {len(models) * len(phrases)}, символов: {total_chars * len(models)}, "
        f"байт UTF-8: {total_bytes * len(models)}."
    )
    if voice_missing:
        print("Dry-run завершён; для реального запуска добавьте --voice или --reference-audio.")
    else:
        print(f"Результаты реального запуска: {out_dir / 'results.jsonl'}, summary.json, summary.md")


def main(argv: list[str] | None = None) -> int:
    global API_BASE
    # Консоль/пайп в UTF-8, чтобы русский текст не превращался в кракозябры
    # (в Windows консоли Python сам декодирует UTF-8 и пишет через Unicode API).
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.limit < 0:
        parser.error("--limit должен быть >= 0 (0 = все фразы).")
    if args.timeout <= 0:
        parser.error("--timeout должен быть > 0.")
    if args.delay < 0:
        parser.error("--delay должен быть >= 0.")
    if args.retries < 0:
        parser.error("--retries должен быть >= 0 (0 = без повторов).")
    if args.voice is not None and args.reference_audio is not None:
        parser.error(
            "--voice и --reference-audio нельзя использовать вместе: API принимает либо voice, "
            "либо input_references (иначе 400)."
        )

    try:
        models = parse_models(args.models)
    except ProbeError as exc:
        parser.error(str(exc))

    response_format: str = args.response_format
    out_dir = Path(args.out_dir).expanduser()
    dry_run: bool = bool(args.dry_run)

    # --- база API ----------------------------------------------------------- #
    try:
        resolved_base, api_base_source = resolve_api_base(args.api_base)
    except ProbeError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    if dry_run:
        API_BASE = resolved_base or "<API_BASE не задан>"
    elif not resolved_base:
        print(
            "ОШИБКА: не задан API_BASE. Укажите --api-base https://host/api/v1, "
            "env API_BASE или API_BASE=https://host/api/v1 в репозиторном .env.",
            file=sys.stderr,
        )
        return 1
    else:
        API_BASE = resolved_base

    # --- голос / референс -------------------------------------------------- #
    ref: dict[str, Any] | None = None
    voice: str | None = None
    mode: str
    voice_missing = False
    if args.reference_audio is not None:
        mode = "reference"
        try:
            ref = load_reference_audio(args.reference_audio)
        except ProbeError as exc:
            print(f"ОШИБКА: {exc}", file=sys.stderr)
            return 1
    else:
        mode = "voice"
        voice = (args.voice or os.environ.get("VOICE") or DEFAULT_VOICE or "").strip() or None
        if voice is None:
            voice_missing = True

    # --- фразы -------------------------------------------------------------- #
    try:
        phrases, phrases_source = load_phrases(args.phrases_file, args.limit)
    except ProbeError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1

    # --- dry-run ------------------------------------------------------------ #
    if dry_run:
        print_plan(
            models=models,
            phrases=phrases,
            phrases_source=phrases_source,
            mode=mode,
            voice=voice,
            ref=ref,
            response_format=response_format,
            out_dir=out_dir,
            timeout=args.timeout,
            delay=args.delay,
            retries=args.retries,
            cost_enabled=not args.no_cost,
            voice_missing=voice_missing,
        )
        return 0

    # --- ключ --------------------------------------------------------------- #
    key, key_source = resolve_api_key(args.api_key)
    if not key:
        print(
            "ОШИБКА: не задан API-ключ. Укажите один из вариантов:\n"
            "  1) константа API_KEY в начале файла;\n"
            "  2) переменная окружения API_KEY или .env API_KEY;\n"
            "  3) аргумент --api-key <KEY>.\n"
            "План без ключа и без сети: --dry-run",
            file=sys.stderr,
        )
        return 1
    if voice_missing:
        print(
            "ОШИБКА: не задан голос. Укажите --voice <voice id> (режим voice) "
            "или --reference-audio <файл.wav|.mp3> (zero-shot).\n"
            "Также можно задать env VOICE или константу DEFAULT_VOICE в начале скрипта.\n"
            "Посмотреть план: --dry-run",
            file=sys.stderr,
        )
        return 1
    secrets = [key]

    # --- подготовка вывода -------------------------------------------------- #
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"ОШИБКА: не удалось создать каталог результатов {out_dir}: {exc}", file=sys.stderr)
        return 1
    results_path = out_dir / "results.jsonl"
    try:
        results_fh = open(results_path, "w", encoding="utf-8", newline="\n")
    except OSError as exc:
        print(f"ОШИБКА: не удалось открыть {results_path} для записи: {exc}", file=sys.stderr)
        return 1

    cost_timeout = min(float(args.timeout), 30.0)

    print("=== TTS API probe ===")
    print(f"Endpoint: POST {speech_url()}")
    print(f"API base: {API_BASE} ({api_base_source or 'unknown'})")
    print(f"Модели ({len(models)}): {', '.join(models)}")
    src = "встроенные" if phrases_source == "builtin" else phrases_source
    print(f"Фраз: {len(phrases)} (источник: {src})")
    print(f"Режим голоса: {_format_voice_mode(mode, voice, ref)}")
    print(
        f"Формат: {response_format}; таймаут {args.timeout:g} с; повторов: {args.retries}; "
        f"пауза {args.delay:g} с; стоимость: {'запрашивается' if not args.no_cost else 'не запрашивается'}"
    )
    print(f"Ключ: {key_source} (значение скрыто)")
    print(f"Вывод: {out_dir}")
    if mode == "reference":
        ref_supported = [m for m in models if m in REFERENCE_DOC_SUPPORTED]
        ref_warnings = [w for w in (reference_support_warning(m) for m in models) if w]
        if ref_supported:
            print(f"input_references по документации API поддерживают: {', '.join(ref_supported)}")
        if ref_warnings:
            print("Предупреждения по input_references (по документации API; запросы всё равно отправляются):")
            for w in ref_warnings:
                print(f"  [!] {w}")

    rows: list[dict[str, Any]] = []
    stop_reason: str | None = None
    total_requests = len(models) * len(phrases)
    counter = 0
    ref_data_uri = ref["data_uri"] if ref is not None else None
    ref_name = ref["name"] if ref is not None else None
    try:
        for model in models:
            model_dir = out_dir / safe_model_name(model)
            for phrase_index, text in enumerate(phrases, start=1):
                if counter > 0 and args.delay > 0:
                    time.sleep(args.delay)
                counter += 1
                chars = len(text)
                utf8_bytes = len(text.encode("utf-8"))
                payload = build_payload(
                    model=model,
                    text=text,
                    response_format=response_format,
                    voice=voice if mode == "voice" else None,
                    reference_data_uri=ref_data_uri if mode == "reference" else None,
                )
                voice_label = voice if mode == "voice" else f"ref:{ref_name}"
                print(
                    f"[{counter}/{total_requests}] {model} | фраза {phrase_index}/{len(phrases)} "
                    f"({chars} симв., {utf8_bytes} байт UTF-8) | {voice_label} ... ",
                    end="",
                    flush=True,
                )
                res = send_speech(
                    payload=payload,
                    api_key=key,
                    secrets=secrets,
                    timeout=float(args.timeout),
                    retries=int(args.retries),
                    log=lambda msg: print("\n" + msg, flush=True),
                )
                latency_s = round(float(res["latency_s"]), 3)
                status = "error"
                error: str | None = res["error"]
                audio_data: bytes = res["data"] or b""
                generation_id: str | None = res["generation_id"]
                audio_path_str: str | None = None
                audio_bytes = 0
                audio_warning: str | None = None
                content_type = res.get("content_type") or ""
                http_status = res["http_status"]

                if res["ok"]:
                    # Проверяем, что это действительно аудио, а не JSON/текст с ошибкой.
                    json_error: str | None = None
                    stripped = audio_data.lstrip()
                    parsed: Any = None
                    if stripped[:1] in (b"{", b"["):
                        try:
                            parsed = json.loads(audio_data.decode("utf-8"))
                        except Exception:  # noqa: BLE001
                            parsed = None
                    if parsed is not None or content_type.startswith("text/") or content_type in (
                        "application/json",
                        "application/problem+json",
                    ):
                        desc = (
                            json.dumps(parsed, ensure_ascii=False)
                            if parsed is not None
                            else audio_data.decode("utf-8", "replace")
                        )
                        json_error = "ответ не является аудио: " + short_text(redact(desc, secrets))
                    if json_error is not None:
                        error = json_error
                        generation_id = None  # генерации не было — стоимость не запрашиваем
                    elif not audio_data:
                        error = "пустой ответ (0 байт аудио)"
                    else:
                        audio_warning = check_audio_magic(audio_data, response_format)
                        if audio_warning:
                            audio_warning = f"{audio_warning} (файл всё равно сохранён)"

                cost: float | None = None
                upstream_latency_ms: int | None = None
                cost_error: str | None = None
                if res["ok"] and error is None:
                    if not args.no_cost:
                        cost, upstream_latency_ms, cost_error = fetch_generation_cost(
                            generation_id, key, secrets, cost_timeout
                        )
                    else:
                        cost_error = "проверка стоимости отключена (--no-cost)"
                    try:
                        model_dir.mkdir(parents=True, exist_ok=True)
                        audio_path = model_dir / f"{phrase_index:03d}.{response_format}"
                        audio_path.write_bytes(audio_data)
                        audio_path_str = str(audio_path)
                        audio_bytes = len(audio_data)
                        status = "ok"
                    except OSError as exc:
                        error = short_text(
                            redact(f"не удалось сохранить аудио в {model_dir}: {exc}", secrets)
                        )

                row: dict[str, Any] = {
                    "timestamp": utc_now_iso(),
                    "model": model,
                    "phrase_index": phrase_index,
                    "text": text,
                    "chars": chars,
                    "utf8_bytes": utf8_bytes,
                    "voice": voice if mode == "voice" else None,
                    "reference_audio": ref_name if mode == "reference" else None,
                    "response_format": response_format,
                    "status": status,
                    "http_status": http_status,
                    "latency_s": latency_s,
                    "attempts": res["attempts"],
                    "audio_bytes": audio_bytes,
                    "audio_path": audio_path_str,
                    "audio_warning": audio_warning,
                    "generation_id": generation_id,
                    "total_cost_rub": cost,
                    "upstream_latency_ms": upstream_latency_ms,
                    "cost_error": cost_error,
                    "error": error,
                }
                rows.append(row)
                results_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                results_fh.flush()

                if status == "ok":
                    size_kb = audio_bytes / 1024.0
                    cost_txt = (
                        "стоимость н/д"
                        if cost is None
                        else f"{format_rub(cost)} RUB"
                    )
                    warn_txt = f" | [!] {audio_warning}" if audio_warning else ""
                    print(
                        f"ok {latency_s:.2f} с, {size_kb:.1f} КБ, {cost_txt}"
                        f"{f', попыток: {res['attempts']}' if res['attempts'] > 1 else ''}{warn_txt}",
                        flush=True,
                    )
                else:
                    print(f"ОШИБКА {short_text(error or 'неизвестная ошибка', 300)}", flush=True)

                if http_status in (401, 402):
                    stop_reason = f"http_{http_status}"
                    print("")
                    if http_status == 401:
                        print(
                            "ОСТАНОВКА: HTTP 401 — ключ не принят API (неверный, "
                            "просроченный или не для этого API). Проверьте API_KEY / --api-key."
                        )
                    else:
                        print(
                            "ОСТАНОВКА: HTTP 402 — недостаточно средств на балансе API. "
                            "Пополните баланс и повторите запуск."
                        )
                    break
            if stop_reason:
                break
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        print("\nПрервано пользователем (Ctrl+C). Записываю частичную сводку...")
    finally:
        try:
            results_fh.close()
        except Exception:  # noqa: BLE001
            pass

    summary_body = _summarize(models, rows, len(phrases))
    summary: dict[str, Any] = {
        "generated_at": utc_now_iso(),
        "endpoint": speech_url(),
        "config": {
            "models": models,
            "api_base": API_BASE,
            "phrases": len(phrases),
            "phrases_source": phrases_source,
            "limit": args.limit,
            "response_format": response_format,
            "mode": mode,
            "voice": voice if mode == "voice" else None,
            "reference_audio": ref_name if mode == "reference" else None,
            "reference_format": ref.get("format") if ref is not None else None,
            "reference_bytes": ref.get("bytes") if ref is not None else None,
            "timeout_s": args.timeout,
            "delay_s": args.delay,
            "retries": args.retries,
            "cost_lookup": not args.no_cost,
            "out_dir": str(out_dir),
        },
        "stop_reason": stop_reason,
        "results_file": str(results_path),
        **summary_body,
        "errors": [
            {
                "model": r["model"],
                "phrase_index": r["phrase_index"],
                "http_status": r["http_status"],
                "error": r["error"],
                "timestamp": r["timestamp"],
            }
            for r in rows
            if r["status"] != "ok"
        ],
    }

    try:
        with open(out_dir / "summary.json", "w", encoding="utf-8", newline="\n") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        with open(out_dir / "summary.md", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(render_summary_markdown(summary))
    except OSError as exc:
        print(f"ВНИМАНИЕ: не удалось записать summary: {exc}", file=sys.stderr)

    print_console_summary(summary)
    print("")
    print(f"Файлы: {results_path} | {out_dir / 'summary.json'} | {out_dir / 'summary.md'}")
    if stop_reason == "http_401":
        return 2
    if stop_reason == "http_402":
        return 2
    if stop_reason == "interrupted":
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
