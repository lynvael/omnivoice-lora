#!/usr/bin/env python3
"""Подготовка teacher-датасета для пилота distillation (Piper student).

Что делает
----------
1) Читает строки Mita из ``artifacts/inputs/raw/finetune/manifest_train.jsonl`` (поля ``id``,
   ``text``), убирает дубли по точному тексту (оставляет первую строку-источник)
   и исключает тексты из held-out ``eval/phrases.jsonl``.
2) Детерминированно сэмплирует ``--limit`` уникальных фраз (seed по умолчанию 42)
   и пишет ``artifacts/inputs/distil/texts/phrases.jsonl`` (phrase_id, source_id, source,
   text, chars, utf8_bytes).
3) Если не ``--texts-only``/``--dry-run``: для каждой фразы и каждого take
   1..``--takes`` генерирует mp3 через TTS API
   (``POST {API_BASE}/audio/speech``, модель по умолчанию ``fish-audio/s3-pro``),
   пишет аудио в ``artifacts/inputs/distil/audio/<safe_model>/<phrase_id>_<take:02d>.mp3``
   и манифесты ``teacher_audio.jsonl``, ``failures.jsonl``, ``summary.json``.

Только стандартная библиотека Python (без внешних зависимостей).

Конфигурация API (ключ никогда не печатается и не пишется в файлы; ошибки
редактируются; URL базы не является секретом):
  * ключ ``API_KEY``: ``--api-key`` > env ``API_KEY`` > репозиторный ``.env``;
  * база ``API_BASE`` (http/https URL): ``--api-base`` > env ``API_BASE`` >
    репозиторный ``.env``; хвостовой ``/`` отбрасывается;
  * ``.env`` — простой KEY=VALUE (поддерживает кавычки/комментарии);
  * ``--dry-run`` и ``--texts-only`` работают без ключа; ``--dry-run`` также
    работает без ``API_BASE`` (печатает ``<не задан>``).

Повторный запуск resume-safe: клипы, уже записанные в ``teacher_audio.jsonl``
с совпадающими phrase/take/моделью/голосом/текстом, существующим непустым
mp3 и совпадающим sha256, повторно не запрашиваются.

Фразы нумеруются как ``<prefix><номер>`` (``--phrase-id-prefix``, по умолчанию
``p`` -> ``p001``; например ``long_p`` -> ``long_p001``), клипы —
``<prefix><номер>_<take:02d>``. Это позволяет писать отдельные корпуса в свои
``--out-dir`` без коллизий phrase/clip id при последующем объединении манифестов.

Надёжность и манифест:
  * строка teacher_audio.jsonl дописывается (flush+fsync) сразу после атомарной
    записи каждого mp3; в конце файл атомарно переписывается в отсортированном
    виде без дублей;
  * существующие строки манифеста вне текущего плана сохраняются (например,
    после уменьшения --limit/--takes); конфликт метаданных для того же clip_id
    (другая модель/голос/текст/формат) — явная ошибка до сети, чтобы не
    перезаписать чужой клип молча (используйте другой --out-dir);
  * summary содержит run_cost_rub (этот запуск) и total_cost_rub (весь
    манифест), а также cost_missing/run_cost_missing;
  * редиректы HTTP запрещены (Authorization не уходит на другой хост).

Примеры:
  python -m mita.distil.prepare_data --help
  python -m mita.distil.prepare_data --texts-only   # только texts/phrases.jsonl
  python -m mita.distil.prepare_data --dry-run      # план, без сети и без файлов
  python -m mita.distil.prepare_data                # 100 фраз x 5 take -> TTS API
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mita import paths  # noqa: E402

ROOT = paths.repo_root()

SOURCE_DEFAULT = str(paths.inputs_root() / "raw" / "finetune" / "manifest_train.jsonl")
EVAL_DEFAULT = str(paths.eval_root() / "phrases.jsonl")
OUT_DIR_DEFAULT = str(paths.inputs_root() / "distil")
DEFAULT_LIMIT = 100
DEFAULT_TAKES = 5
DEFAULT_SEED = 42
DEFAULT_MODEL = "fish-audio/s3-pro"
DEFAULT_VOICE = "aea35143103e4d91b403460d4790b814"
DEFAULT_PHRASE_ID_PREFIX = "p"
DEFAULT_CONCURRENCY = 4
DEFAULT_RETRIES = 2
DEFAULT_TIMEOUT = 120.0
RESPONSE_FORMAT = "mp3"
USER_AGENT = "omnivoice-distil-prepare/1.0"

_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+")
_PHRASE_ID_PREFIX_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


class PrepareError(Exception):
    """Фатальная ошибка входных данных/настроек (до сетевых запросов)."""


# --------------------------------------------------------------------------- #
#  Пути, время, редактирование секретов
# --------------------------------------------------------------------------- #


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_repo_path(value: str | Path) -> Path:
    """Относительные пути трактуются от корня репозитория (ROOT)."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path


def repo_relative_posix(path: Path) -> str:
    """POSIX-путь относительно корня репозитория (как в манифестах)."""
    try:
        rel = os.path.relpath(str(path.resolve()), str(ROOT))
    except (OSError, ValueError):
        return path.as_posix()
    return Path(rel).as_posix()


def redact(text: str, secrets: Iterable[str] = ()) -> str:
    """Убирает секреты и Bearer-токены из строки перед печатью/записью."""
    result = str(text)
    for secret in secrets:
        if secret:
            result = result.replace(secret, "***")
    return _BEARER_RE.sub("Bearer ***", result)


def short_text(text: str, limit: int = 400) -> str:
    collapsed = re.sub(r"\s+", " ", text).strip()
    if len(collapsed) > limit:
        return collapsed[: limit - 1] + "…"
    return collapsed


def safe_model_name(model: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._ ")
    return name or "model"


def clip_id_for(phrase_id: str, take: int) -> str:
    return f"{phrase_id}_{take:02d}"


def safe_int(value: Any, default: int = 0) -> int:
    """Безопасное int() для полей legacy-манифеста (take, audio_bytes и т.п.)."""
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def phrase_id_width(limit: int) -> int:
    return max(3, len(str(max(1, limit))))


def validate_phrase_id_prefix(value: str) -> str:
    """Проверяет безопасный префикс phrase_id: ^[A-Za-z][A-Za-z0-9_]*$."""
    prefix = str(value)
    if not _PHRASE_ID_PREFIX_RE.fullmatch(prefix):
        raise PrepareError(
            "--phrase-id-prefix должен соответствовать ^[A-Za-z][A-Za-z0-9_]*$ "
            f"(латинская буква в начале, затем буквы/цифры/подчёркивание): {value!r}"
        )
    return prefix


# --------------------------------------------------------------------------- #
#  .env и API-ключ
# --------------------------------------------------------------------------- #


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
            if closed:
                value = "".join(chars)
            else:
                # Незакрытая кавычка: оставляем как есть без первой кавычки.
                value = value[1:]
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
    env: Mapping[str, str] | None = None,
    dotenv_values: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None]:
    """Ключ: --api-key > env API_KEY > репозиторный .env API_KEY.

    Возвращает (ключ, метка источника). Метка никогда не содержит ключ.
    """
    environ: Mapping[str, str] = os.environ if env is None else env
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
    return None, None


def normalize_api_base(value: str) -> str:
    """Проверяет http(s) URL и убирает хвостовые '/'."""
    base = value.strip().rstrip("/")
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise PrepareError(f"Некорректный API_BASE (нужен http/https URL): {value!r}")
    return base


def resolve_api_base(
    cli_value: str | None = None,
    env: Mapping[str, str] | None = None,
    dotenv_values: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None]:
    """База: --api-base > env API_BASE > репозиторный .env API_BASE.

    Возвращает (нормализованный URL без хвостового '/', метка источника) или
    (None, None), если база не задана. Некорректный URL -> PrepareError.
    """
    environ: Mapping[str, str] = os.environ if env is None else env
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


# --------------------------------------------------------------------------- #
#  Выбор фраз
# --------------------------------------------------------------------------- #


def _read_jsonl_objects(path: Path, label: str) -> list[dict[str, Any]]:
    try:
        content = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise PrepareError(f"{label} не найден: {path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise PrepareError(f"Не удалось прочитать {label} {path}: {exc}") from exc
    rows: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PrepareError(f"{path}:{line_no}: некорректный JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise PrepareError(f"{path}:{line_no}: ожидается JSON-объект")
        rows.append(obj)
    return rows


def load_source_rows(path: Path) -> list[dict[str, str]]:
    rows = _read_jsonl_objects(path, "исходный манифест")
    result: list[dict[str, str]] = []
    for idx, obj in enumerate(rows, start=1):
        source_id = obj.get("id")
        text = obj.get("text")
        if not isinstance(source_id, str) or not source_id:
            raise PrepareError(f"{path}: строка {idx}: нет строкового поля id")
        if not isinstance(text, str):
            raise PrepareError(f"{path}: строка {idx}: нет строкового поля text")
        result.append({"source_id": source_id, "text": text})
    return result


def load_eval_texts(path: Path) -> set[str]:
    texts: set[str] = set()
    for idx, obj in enumerate(_read_jsonl_objects(path, "eval-фразы"), start=1):
        found = False
        for field in ("text", "text_ref"):
            value = obj.get(field)
            if isinstance(value, str) and value:
                texts.add(value)
                found = True
        if not found:
            raise PrepareError(f"{path}: строка {idx}: нет строкового поля text")
    return texts


def select_texts(
    rows: Sequence[Mapping[str, str]],
    eval_texts: set[str],
    limit: int,
    seed: int,
) -> list[dict[str, str]]:
    """Дедуп по точному тексту (первая строка), исключение eval, seed-сэмпл."""
    seen: set[str] = set()
    candidates: list[dict[str, str]] = []
    for row in rows:
        text = row["text"]
        if text in seen:
            continue
        seen.add(text)
        if text in eval_texts:
            continue
        candidates.append({"source_id": str(row["source_id"]), "text": text})
    if not candidates:
        raise PrepareError("Не осталось уникальных текстов после исключения eval.")
    rng = random.Random(seed)
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    return shuffled[:limit]


def build_phrase_rows(
    selected: Sequence[Mapping[str, str]],
    source_display: str,
    limit: int,
    phrase_id_prefix: str = DEFAULT_PHRASE_ID_PREFIX,
) -> list[dict[str, Any]]:
    prefix = validate_phrase_id_prefix(phrase_id_prefix)
    width = phrase_id_width(limit)
    result: list[dict[str, Any]] = []
    for index, item in enumerate(selected, start=1):
        text = str(item["text"])
        result.append(
            {
                "phrase_id": f"{prefix}{index:0{width}d}",
                "source_id": str(item["source_id"]),
                "source": source_display,
                "text": text,
                "chars": len(text),
                "utf8_bytes": len(text.encode("utf-8")),
            }
        )
    return result


# --------------------------------------------------------------------------- #
#  Запись файлов и загрузка существующего манифеста
# --------------------------------------------------------------------------- #


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.parent / f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    try:
        with open(temp_path, "wb") as handle:
            handle.write(data)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(temp_path, path)
    except BaseException:
        try:
            temp_path.unlink()
        except OSError:
            pass
        raise


def jsonl_text(rows: Iterable[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_existing_manifest(path: Path) -> dict[str, dict[str, Any]]:
    """Читает teacher_audio.jsonl; битые строки пропускает с предупреждением."""
    if not path.is_file():
        return {}
    result: dict[str, dict[str, Any]] = {}
    try:
        content = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        print(f"ВНИМАНИЕ: не удалось прочитать существующий манифест {path}: {exc}", file=sys.stderr)
        return {}
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            print(f"ВНИМАНИЕ: {path}:{line_no}: битый JSON, строка пропущена", file=sys.stderr)
            continue
        clip_id = obj.get("clip_id") if isinstance(obj, dict) else None
        if not isinstance(clip_id, str) or not clip_id:
            print(f"ВНИМАНИЕ: {path}:{line_no}: нет clip_id, строка пропущена", file=sys.stderr)
            continue
        result[clip_id] = obj
    return result


def existing_clip_is_valid(
    existing: Mapping[str, Any] | None,
    *,
    phrase_row: Mapping[str, Any],
    take: int,
    clip_id: str,
    expected_audio_path: Path,
    model: str,
    voice: str,
) -> bool:
    if not isinstance(existing, Mapping):
        return False
    if (
        existing.get("clip_id") != clip_id
        or existing.get("phrase_id") != phrase_row["phrase_id"]
        or existing.get("take") != take
        or existing.get("text") != phrase_row["text"]
        or existing.get("chars") != phrase_row["chars"]
        or existing.get("utf8_bytes") != phrase_row["utf8_bytes"]
        or existing.get("model") != model
        or existing.get("voice") != voice
        or existing.get("response_format") != RESPONSE_FORMAT
    ):
        return False
    expected_rel = repo_relative_posix(expected_audio_path)
    if existing.get("audio_path") != expected_rel:
        return False
    expected_sha = existing.get("sha256")
    if not isinstance(expected_sha, str) or not expected_sha:
        return False
    try:
        if not expected_audio_path.is_file() or expected_audio_path.stat().st_size <= 0:
            return False
        return sha256_file(expected_audio_path) == expected_sha
    except OSError:
        return False


def clip_metadata_conflict(
    existing: Mapping[str, Any],
    *,
    phrase_row: Mapping[str, Any],
    take: int,
    clip_id: str,
    model: str,
    voice: str,
) -> str | None:
    """Сравнивает неизменяемые поля существующей строки манифеста с планом.

    Возвращает описание конфликта или None. Конфликтующие clip_id не
    перезаписываются молча: пользователь должен взять другой --out-dir или
    явно перенести/очистить старый манифест.
    """
    expected = {
        "clip_id": clip_id,
        "phrase_id": phrase_row["phrase_id"],
        "take": take,
        "text": phrase_row["text"],
        "model": model,
        "voice": voice,
        "response_format": RESPONSE_FORMAT,
    }
    diffs: list[str] = []
    for field, value in expected.items():
        current = existing.get(field)
        if current != value:
            diffs.append(f"{field}: в манифесте {current!r}, запрошено {value!r}")
    return "; ".join(diffs) if diffs else None


def append_jsonl_durable(path: Path, row: Mapping[str, Any]) -> None:
    """Дописывает строку манифеста с flush+fsync (защита от жёсткого сбоя)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    needs_newline = False
    try:
        if path.is_file() and path.stat().st_size > 0:
            with open(path, "rb") as check:
                check.seek(-1, os.SEEK_END)
                needs_newline = check.read(1) != b"\n"
    except OSError:
        needs_newline = False
    with open(path, "ab") as handle:
        if needs_newline:
            handle.write(b"\n")
        handle.write(line)
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass


# --------------------------------------------------------------------------- #
#  HTTP TTS API
# --------------------------------------------------------------------------- #


def speech_url(api_base: str) -> str:
    return f"{api_base.rstrip('/')}/audio/speech"


def generation_url(api_base: str, generation_id: str) -> str:
    return f"{api_base.rstrip('/')}/generation?id={urllib.parse.quote(generation_id, safe='')}"


class _RefuseRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Редиректы запрещены: Authorization не должен уйти на другой хост."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""),
            code,
            f"redirect заблокирован: {newurl}",
            headers,
            fp,
        )


_SAFE_OPENER = urllib.request.build_opener(_RefuseRedirectHandler)


def _urlopen(req: urllib.request.Request, timeout: float) -> Any:
    """Единственная точка выхода в сеть (удобно подменять в тестах)."""
    return _SAFE_OPENER.open(req, timeout=timeout)


def build_payload(model: str, text: str, voice: str) -> dict[str, Any]:
    return {
        "model": model,
        "input": text,
        "voice": voice,
        "response_format": RESPONSE_FORMAT,
    }


def check_audio_response(
    data: bytes,
    content_type: str,
    secrets: Iterable[str] = (),
) -> tuple[str | None, str | None]:
    """Возвращает (error, warning). Явный JSON/текст/пустота — ошибка; слабая
    сигнатура mp3 — только предупреждение (файл всё равно сохраняется)."""
    if not data:
        return "пустой ответ (0 байт аудио)", None
    ctype = (content_type or "").split(";")[0].strip().lower()
    if ctype.startswith("text/") or ctype in ("application/json", "application/problem+json"):
        snippet = short_text(redact(data.decode("utf-8", "replace"), secrets))
        return f"ответ не является аудио (Content-Type {ctype}): {snippet}", None
    stripped = data.lstrip()
    if stripped[:1] in (b"{", b"["):
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed = None
        if parsed is not None:
            snippet = short_text(redact(json.dumps(parsed, ensure_ascii=False), secrets))
            return f"ответ не является аудио (JSON): {snippet}", None
    if data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return None, None
    return None, "сигнатура MP3 (ID3 / 0xFFEx) не распознана (файл всё равно сохранён)"


def send_speech(
    payload: dict[str, Any],
    api_key: str,
    secrets: Sequence[str],
    timeout: float,
    retries: int,
    *,
    api_base: str,
) -> dict[str, Any]:
    """POST {API_BASE}/audio/speech; повторы только для сети, 429 и 5xx."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "audio/*, application/json",
        "User-Agent": USER_AGENT,
    }
    url = speech_url(api_base)
    total_time = 0.0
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
            total_time += time.perf_counter() - attempt_t0
            status_int = int(status) if status is not None else 200
            if status_int != 200:
                return {
                    "ok": False,
                    "http_status": status_int,
                    "data": b"",
                    "generation_id": None,
                    "content_type": content_type,
                    "latency_s": total_time,
                    "attempts": attempts,
                    "error": f"HTTP {status_int}: неожиданный статус ответа",
                    "retryable": status_int == 429 or 500 <= status_int <= 599,
                }
            return {
                "ok": True,
                "http_status": status_int,
                "data": data,
                "generation_id": generation_id,
                "content_type": content_type,
                "latency_s": total_time,
                "attempts": attempts,
                "error": None,
                "retryable": False,
            }
        except urllib.error.HTTPError as exc:
            total_time += time.perf_counter() - attempt_t0
            try:
                raw = exc.read()
            except Exception:  # noqa: BLE001 - тело ошибки может отсутствовать
                raw = b""
            finally:
                try:
                    exc.close()
                except Exception:  # noqa: BLE001
                    pass
            body_text = short_text(redact(raw.decode("utf-8", "replace") if raw else str(exc.reason or ""), secrets))
            error = f"HTTP {exc.code}: {body_text}" if body_text else f"HTTP {exc.code}"
            result = {
                "ok": False,
                "http_status": int(exc.code),
                "data": b"",
                "generation_id": None,
                "content_type": "",
                "latency_s": total_time,
                "attempts": attempts,
                "error": error,
                "retryable": exc.code == 429 or 500 <= exc.code <= 599,
            }
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            total_time += time.perf_counter() - attempt_t0
            reason = getattr(exc, "reason", None) or exc
            error = short_text(redact(f"{type(exc).__name__}: {reason}", secrets))
            result = {
                "ok": False,
                "http_status": None,
                "data": b"",
                "generation_id": None,
                "content_type": "",
                "latency_s": total_time,
                "attempts": attempts,
                "error": error,
                "retryable": True,
            }
        if result["retryable"] and attempts <= retries:
            backoff = min(0.5 * (2 ** (attempts - 1)), 4.0)
            time.sleep(backoff)
            continue
        return result


COST_RETRIES = 2


def fetch_generation_cost(
    generation_id: str | None,
    api_key: str,
    secrets: Sequence[str],
    timeout: float,
    retries: int = COST_RETRIES,
    *,
    api_base: str,
) -> tuple[float | None, str | None]:
    """GET /generation?id=... -> (total_cost_rub, error). Не бросает исключений.

    Транзиентные сетевые ошибки и HTTP 429/5xx повторяются до ``retries`` раз;
    ошибки формата/JSON и 4xx не повторяются.
    """
    if not generation_id:
        return None, "в ответе нет заголовка X-Generation-Id"
    attempts = 0
    max_retries = max(0, int(retries))
    while True:
        attempts += 1
        req = urllib.request.Request(
            generation_url(api_base, generation_id),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            },
            method="GET",
        )
        retryable = False
        error: str
        try:
            with _urlopen(req, timeout) as resp:
                raw = resp.read()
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
            message = short_text(redact(body or str(exc.reason or ""), secrets))
            error = f"HTTP {exc.code} при запросе стоимости: {message}"
            retryable = exc.code == 429 or 500 <= exc.code <= 599
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            reason = getattr(exc, "reason", None) or exc
            error = short_text(redact(f"ошибка запроса стоимости: {type(exc).__name__}: {reason}", secrets))
            retryable = True
        else:
            try:
                obj = json.loads(raw.decode("utf-8", "replace"))
            except (UnicodeDecodeError, ValueError):
                return None, "не удалось разобрать JSON ответа /generation"
            data = obj.get("data") if isinstance(obj, dict) else None
            if not isinstance(data, dict):
                return None, "неожиданный формат ответа /generation (нет поля data)"
            cost = data.get("total_cost")
            if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                return float(cost), None
            return None, "в ответе /generation нет числового total_cost"
        if retryable and attempts <= max_retries:
            backoff = min(0.5 * (2 ** (attempts - 1)), 4.0)
            time.sleep(backoff)
            continue
        return None, error


def request_clip(
    *,
    phrase_row: Mapping[str, Any],
    take: int,
    model: str,
    voice: str,
    api_key: str,
    api_base: str,
    secrets: Sequence[str],
    timeout: float,
    retries: int,
) -> dict[str, Any]:
    """Сетевой этап одного клипа (выполняется в ThreadPoolExecutor)."""
    payload = build_payload(model, str(phrase_row["text"]), voice)
    result = send_speech(payload, api_key, secrets, timeout, retries, api_base=api_base)
    if not result["ok"]:
        return {
            "ok": False,
            "http_status": result["http_status"],
            "error": result["error"],
            "latency_s": round(float(result["latency_s"]), 3),
            "attempts": result["attempts"],
            "data": b"",
            "audio_warning": None,
            "generation_id": None,
            "cost_rub": None,
            "cost_error": None,
        }
    data: bytes = result["data"] or b""
    error, warning = check_audio_response(data, result["content_type"], secrets)
    if error is not None:
        return {
            "ok": False,
            "http_status": result["http_status"],
            "error": error,
            "latency_s": round(float(result["latency_s"]), 3),
            "attempts": result["attempts"],
            "data": b"",
            "audio_warning": None,
            "generation_id": None,
            "cost_rub": None,
            "cost_error": None,
        }
    cost, cost_error = fetch_generation_cost(
        result["generation_id"],
        api_key,
        secrets,
        min(float(timeout), 30.0),
        retries=retries,
        api_base=api_base,
    )
    return {
        "ok": True,
        "http_status": result["http_status"],
        "error": None,
        "latency_s": round(float(result["latency_s"]), 3),
        "attempts": result["attempts"],
        "data": data,
        "audio_warning": warning,
        "generation_id": result["generation_id"],
        "cost_rub": cost,
        "cost_error": cost_error,
    }


# --------------------------------------------------------------------------- #
#  CLI и план
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mita.distil.prepare_data",
        description=(
            "Подготовка teacher-датасета для distillation: выбор уникальных фраз Mita "
            "(дедуп, исключение eval), texts/phrases.jsonl и генерация mp3 через TTS API. "
            "Только stdlib."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "API_KEY: --api-key, env API_KEY или репозиторный .env (KEY=VALUE).\n"
            "API_BASE: --api-base, env API_BASE или репозиторный .env (http/https URL).\n"
            "Ключ никогда не выводится и не пишется в файлы.\n"
            "Примеры:\n"
            "  python -m mita.distil.prepare_data --texts-only\n"
            "  python -m mita.distil.prepare_data --dry-run\n"
            "  python -m mita.distil.prepare_data\n"
        ),
    )
    parser.add_argument(
        "--source",
        default=SOURCE_DEFAULT,
        metavar="PATH",
        help=f"Исходный JSONL (id, text), по умолчанию {SOURCE_DEFAULT}",
    )
    parser.add_argument(
        "--eval",
        default=EVAL_DEFAULT,
        metavar="PATH",
        help=f"JSONL held-out eval-фраз для исключения, по умолчанию {EVAL_DEFAULT}",
    )
    parser.add_argument(
        "--out-dir",
        default=OUT_DIR_DEFAULT,
        metavar="DIR",
        help=f"Каталог результатов, по умолчанию {OUT_DIR_DEFAULT}",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        metavar="N",
        help=f"Сколько уникальных фраз сэмплировать, по умолчанию {DEFAULT_LIMIT}",
    )
    parser.add_argument(
        "--takes",
        type=int,
        default=DEFAULT_TAKES,
        metavar="N",
        help=f"Сколько дублей-генераций на фразу, по умолчанию {DEFAULT_TAKES}",
    )
    parser.add_argument(
        "--phrase-id-prefix",
        default=DEFAULT_PHRASE_ID_PREFIX,
        metavar="PREFIX",
        help=(
            "Безопасный префикс phrase_id (<prefix><номер>, например p001 или long_p001; "
            f"шаблон ^[A-Za-z][A-Za-z0-9_]*$), по умолчанию {DEFAULT_PHRASE_ID_PREFIX}"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        metavar="N",
        help=f"Seed детерминированного сэмпла, по умолчанию {DEFAULT_SEED}",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        metavar="ID",
        help=f"Модель TTS API, по умолчанию {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--voice",
        default=DEFAULT_VOICE,
        metavar="ID",
        help=f"Voice id, по умолчанию {DEFAULT_VOICE}",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        metavar="N",
        help=f"Число параллельных запросов, по умолчанию {DEFAULT_CONCURRENCY}",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        metavar="N",
        help=f"Повторов при сети/429/5xx (не для 400/401/402), по умолчанию {DEFAULT_RETRIES}",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        metavar="SEC",
        help=f"Таймаут HTTP-запроса, сек, по умолчанию {DEFAULT_TIMEOUT:g}",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        metavar="KEY",
        help="Ключ API (приоритетнее env API_KEY и .env; значение нигде не выводится).",
    )
    parser.add_argument(
        "--api-base",
        default=None,
        metavar="URL",
        help="Базовый URL API (http/https; приоритетнее env API_BASE и .env).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Показать план без сети, ключа и записи файлов.",
    )
    parser.add_argument(
        "--texts-only",
        action="store_true",
        help="Только записать texts/phrases.jsonl и выйти (без API и ключа).",
    )
    return parser


def format_rub(value: float | None) -> str:
    if value is None:
        return "—"
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def print_plan(
    *,
    phrase_rows: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
    source_display: str,
    eval_display: str,
    out_dir: Path,
    texts_file: Path,
    manifest_file: Path,
    failures_file: Path,
    summary_file: Path,
    api_base: str | None,
    api_base_source: str | None,
) -> None:
    phrase_count = len(phrase_rows)
    takes = int(args.takes)
    planned = phrase_count * takes
    total_chars = sum(int(row["chars"]) for row in phrase_rows)
    total_bytes = sum(int(row["utf8_bytes"]) for row in phrase_rows)
    model_dir = out_dir / "audio" / safe_model_name(args.model)
    print("=== DRY RUN: сеть не используется, ключ не нужен, файлы не создаются ===")
    print(f"Источник: {source_display}; eval-исключение: {eval_display}")
    print(f"Фраз выбрано: {phrase_count} (limit={args.limit}, seed={args.seed}, уникальные, без eval)")
    prefix = getattr(args, "phrase_id_prefix", DEFAULT_PHRASE_ID_PREFIX)
    width = phrase_id_width(int(args.limit))
    example_phrase_id = f"{prefix}{1:0{width}d}"
    print(f"Префикс phrase_id: {prefix} (например {example_phrase_id}, клипы {example_phrase_id}_01)")
    print(f"Takes на фразу: {takes}; запланировано клипов: {planned}")
    print(
        f"Символов: {total_chars}; UTF-8 байт: {total_bytes} "
        f"(с учётом takes: {total_chars * takes} симв., {total_bytes * takes} байт)"
    )
    print(f"Модель: {args.model}; voice: {args.voice}; response_format: {RESPONSE_FORMAT}")
    base_text = api_base if api_base else "<не задан>"
    if api_base and api_base_source:
        base_text += f" ({api_base_source})"
    print(f"API base: {base_text}")
    print(f"Concurrency: {args.concurrency}; retries: {args.retries}; timeout: {args.timeout:g} с")
    print(f"Тексты: {repo_relative_posix(texts_file)}")
    print(f"Аудио: {repo_relative_posix(model_dir)}/<phrase_id>_<take:02d>.mp3 (например {example_phrase_id}_01.mp3)")
    print(f"Манифест: {repo_relative_posix(manifest_file)}")
    print(f"Ошибки: {repo_relative_posix(failures_file)}")
    print(f"Сводка: {repo_relative_posix(summary_file)}")
    print("DRY RUN завершён; ничего не записано.")


def print_final_table(summary: Mapping[str, Any]) -> None:
    config = summary["config"]
    counts = summary["counts"]
    print("")
    print("=== Итог ===")
    rows = [
        ("source", config["source"]),
        ("api_base", config.get("api_base", "—")),
        ("model", config["model"]),
        ("voice", config["voice"]),
        ("phrases (limit, seed)", f"{config['limit']} (seed {config['seed']})"),
        ("phrase_id prefix", str(config.get("phrase_id_prefix", "p"))),
        ("takes", str(config["takes"])),
        ("planned clips", str(counts["planned"])),
        ("ok (this run)", str(counts["ok"])),
        ("skipped existing", str(counts["skipped_existing"])),
        ("failed", str(counts["failed"])),
        ("not attempted", str(counts.get("not_attempted", 0))),
        ("manifest clips", str(counts.get("manifest_clips", 0))),
        ("run_cost_rub", format_rub(summary.get("run_cost_rub"))),
        ("total_cost_rub", format_rub(summary.get("total_cost_rub"))),
        ("cost_missing", str(summary.get("cost_missing", 0))),
        ("total_audio_bytes", str(summary.get("total_audio_bytes", 0))),
        ("started_at", str(summary.get("started_at"))),
        ("finished_at", str(summary.get("finished_at"))),
        ("stop_reason", str(summary.get("stop_reason") or "—")),
        ("texts", str(summary.get("text_file"))),
        ("manifest", str(summary.get("manifest_file"))),
        ("failures", str(summary.get("failures_file"))),
        ("summary", str(summary.get("summary_file"))),
    ]
    width = max(len(name) for name, _ in rows)
    for name, value in rows:
        print(f"{name:<{width}}  {value}")


# --------------------------------------------------------------------------- #
#  Основной сценарий
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.limit < 1:
        parser.error("--limit должен быть >= 1")
    if args.takes < 1:
        parser.error("--takes должен быть >= 1")
    if args.concurrency < 1:
        parser.error("--concurrency должен быть >= 1")
    if args.retries < 0:
        parser.error("--retries должен быть >= 0")
    if args.timeout <= 0:
        parser.error("--timeout должен быть > 0")
    try:
        phrase_id_prefix = validate_phrase_id_prefix(args.phrase_id_prefix)
    except PrepareError as exc:
        parser.error(str(exc))

    source_path = resolve_repo_path(args.source)
    eval_path = resolve_repo_path(args.eval)
    out_dir = resolve_repo_path(args.out_dir)
    source_display = repo_relative_posix(source_path)
    eval_display = repo_relative_posix(eval_path)

    texts_file = out_dir / "texts" / "phrases.jsonl"
    audio_dir = out_dir / "audio" / safe_model_name(args.model)
    manifest_file = out_dir / "manifests" / "teacher_audio.jsonl"
    failures_file = out_dir / "manifests" / "failures.jsonl"
    summary_file = out_dir / "manifests" / "summary.json"

    try:
        source_rows = load_source_rows(source_path)
        eval_texts = load_eval_texts(eval_path)
        selected = select_texts(source_rows, eval_texts, args.limit, args.seed)
        phrase_rows = build_phrase_rows(selected, source_display, args.limit, phrase_id_prefix)
    except PrepareError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1

    # --- dry-run: ничего не пишем, ключ не читаем, сеть не трогаем --------- #
    if args.dry_run:
        try:
            plan_api_base, plan_api_base_source = resolve_api_base(args.api_base)
        except PrepareError as exc:
            print(f"ОШИБКА: {exc}", file=sys.stderr)
            return 1
        print_plan(
            phrase_rows=phrase_rows,
            args=args,
            source_display=source_display,
            eval_display=eval_display,
            out_dir=out_dir,
            texts_file=texts_file,
            manifest_file=manifest_file,
            failures_file=failures_file,
            summary_file=summary_file,
            api_base=plan_api_base,
            api_base_source=plan_api_base_source,
        )
        return 0

    # --- texts-only: только texts/phrases.jsonl, без ключа и сети ---------- #
    if args.texts_only:
        try:
            atomic_write_text(texts_file, jsonl_text(phrase_rows))
        except OSError as exc:
            print(f"ОШИБКА: не удалось записать {texts_file}: {exc}", file=sys.stderr)
            return 1
        total_chars = sum(int(row["chars"]) for row in phrase_rows)
        total_bytes = sum(int(row["utf8_bytes"]) for row in phrase_rows)
        print(
            f"Записано фраз: {len(phrase_rows)} ({total_chars} симв., {total_bytes} байт UTF-8) "
            f"-> {repo_relative_posix(texts_file)}"
        )
        return 0

    # --- реальный запуск: ключ и база API ---------------------------------- #
    api_key, key_source = resolve_api_key(args.api_key)
    if not api_key:
        print(
            "ОШИБКА: не задан API-ключ. Укажите --api-key, env API_KEY или "
            "API_KEY=... в репозиторном .env.\n"
            "Без ключа и сети: python -m mita.distil.prepare_data --dry-run "
            "(или --texts-only).",
            file=sys.stderr,
        )
        return 1
    try:
        resolved_base, api_base_source = resolve_api_base(args.api_base)
    except PrepareError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    if not resolved_base:
        print(
            "ОШИБКА: не задан API_BASE. Укажите --api-base https://host/api/v1, "
            "env API_BASE или API_BASE=https://host/api/v1 в репозиторном .env.",
            file=sys.stderr,
        )
        return 1
    api_base: str = resolved_base
    secrets: tuple[str, ...] = (api_key,)

    started_at = utc_now_iso()
    model = str(args.model)
    voice = str(args.voice)
    takes = int(args.takes)
    concurrency = int(args.concurrency)
    retries = int(args.retries)
    timeout = float(args.timeout)
    planned_total = len(phrase_rows) * takes

    # --- существующий манифест и план (с проверкой конфликтов) ------------- #
    existing_manifest = load_existing_manifest(manifest_file)
    planned_clip_ids: set[str] = set()
    skipped_rows: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    try:
        for phrase_row in phrase_rows:
            phrase_id = str(phrase_row["phrase_id"])
            for take in range(1, takes + 1):
                clip_id = clip_id_for(phrase_id, take)
                planned_clip_ids.add(clip_id)
                audio_path = audio_dir / f"{clip_id}.mp3"
                existing = existing_manifest.get(clip_id)
                if existing is not None:
                    conflict = clip_metadata_conflict(
                        existing,
                        phrase_row=phrase_row,
                        take=take,
                        clip_id=clip_id,
                        model=model,
                        voice=voice,
                    )
                    if conflict is not None:
                        raise PrepareError(
                            f"Конфликт clip_id {clip_id} в существующем манифесте {manifest_file}: "
                            f"{conflict}. Существующий клип не перезаписывается молча; "
                            "используйте другой --out-dir или явно перенесите/очистите манифест."
                        )
                    if existing_clip_is_valid(
                        existing,
                        phrase_row=phrase_row,
                        take=take,
                        clip_id=clip_id,
                        expected_audio_path=audio_path,
                        model=model,
                        voice=voice,
                    ):
                        skipped_rows.append(existing)
                        continue
                tasks.append(
                    {
                        "phrase_row": phrase_row,
                        "take": take,
                        "clip_id": clip_id,
                        "audio_path": audio_path,
                    }
                )
    except PrepareError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1

    # --- тексты ------------------------------------------------------------ #
    try:
        atomic_write_text(texts_file, jsonl_text(phrase_rows))
    except OSError as exc:
        print(f"ОШИБКА: не удалось записать {texts_file}: {exc}", file=sys.stderr)
        return 1

    print("=== Подготовка teacher-аудио (TTS API) ===")
    print(f"Endpoint: POST {speech_url(api_base)} (+ GET {api_base}/generation?id=...)")
    print(f"API base: {api_base} ({api_base_source or 'unknown'})")
    print(f"Модель: {model}; voice: {voice}; format: {RESPONSE_FORMAT}")
    print(
        f"Фраз: {len(phrase_rows)} (limit={args.limit}, seed={args.seed}); "
        f"takes: {takes}; запланировано клипов: {planned_total}"
    )
    print(
        f"Concurrency: {concurrency}; retries: {retries}; timeout: {timeout:g} с; ключ: {key_source} (значение скрыто)"
    )
    print(f"Вывод: {repo_relative_posix(out_dir)}")

    progress_done = 0
    for skipped_row in skipped_rows:
        progress_done += 1
        print(
            f"[{progress_done}/{planned_total}] {skipped_row.get('clip_id')} skip (existing mp3 + sha256 ok)",
            flush=True,
        )

    rows_new: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    run_costs: list[float] = []
    run_cost_missing = 0
    stop_reason: str | None = None
    stop_event = threading.Event()

    def is_numeric_cost(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    def fail_record(
        task: Mapping[str, Any],
        http_status: int | None,
        error: str,
        attempts: int,
        *,
        generation_id: str | None = None,
        cost_rub: float | None = None,
        cost_error: str | None = None,
    ) -> dict[str, Any]:
        phrase_row = task["phrase_row"]
        return {
            "created_at": utc_now_iso(),
            "clip_id": task["clip_id"],
            "phrase_id": phrase_row["phrase_id"],
            "take": task["take"],
            "text": phrase_row["text"],
            "model": model,
            "voice": voice,
            "http_status": http_status,
            "error": redact(str(error), secrets),
            "attempts": attempts,
            "generation_id": generation_id,
            "cost_rub": cost_rub,
            "cost_error": cost_error,
        }

    def handle_stop(http_status: int | None) -> None:
        nonlocal stop_reason
        if stop_event.is_set():
            return
        if http_status == 401:
            stop_event.set()
            stop_reason = "http_401"
            print("")
            print(
                "ОСТАНОВКА: HTTP 401 — ключ не принят API (неверный, просроченный "
                "или не для этого API). Новые запросы не запускаются; уже отправленные "
                "завершаются, пишу частичную сводку."
            )
        elif http_status == 402:
            stop_event.set()
            stop_reason = "http_402"
            print("")
            print(
                "ОСТАНОВКА: HTTP 402 — недостаточно средств на балансе API. "
                "Новые запросы не запускаются; уже отправленные завершаются, "
                "пишу частичную сводку."
            )

    def process_result(task: Mapping[str, Any], result: Mapping[str, Any]) -> None:
        nonlocal progress_done, run_cost_missing
        progress_done += 1
        clip_id = str(task["clip_id"])
        if result["ok"]:
            cost = result.get("cost_rub")
            if is_numeric_cost(cost):
                run_costs.append(float(cost))
            else:
                run_cost_missing += 1
            data: bytes = result["data"] or b""
            audio_path: Path = task["audio_path"]
            try:
                atomic_write_bytes(audio_path, data)
            except OSError as exc:
                error = redact(f"не удалось сохранить аудио в {audio_path}: {exc}", secrets)
                failures.append(
                    fail_record(
                        task,
                        result.get("http_status"),
                        error,
                        int(result.get("attempts") or 0),
                        generation_id=result.get("generation_id"),
                        cost_rub=float(cost) if is_numeric_cost(cost) else None,
                        cost_error=result.get("cost_error"),
                    )
                )
                print(
                    f"[{progress_done}/{planned_total}] {clip_id} ERROR {short_text(error, 200)}",
                    flush=True,
                )
                return
            phrase_row = task["phrase_row"]
            row: dict[str, Any] = {
                "clip_id": clip_id,
                "phrase_id": phrase_row["phrase_id"],
                "take": task["take"],
                "text": phrase_row["text"],
                "chars": phrase_row["chars"],
                "utf8_bytes": phrase_row["utf8_bytes"],
                "audio_path": repo_relative_posix(audio_path),
                "audio_bytes": len(data),
                "sha256": sha256_hex(data),
                "model": model,
                "voice": voice,
                "response_format": RESPONSE_FORMAT,
                "latency_s": round(float(result["latency_s"]), 3),
                "generation_id": result.get("generation_id"),
                "cost_rub": result.get("cost_rub"),
                "created_at": utc_now_iso(),
                "http_status": result.get("http_status"),
                "audio_warning": result.get("audio_warning"),
                "cost_error": result.get("cost_error"),
            }
            rows_new.append(row)
            try:
                # Дописываем строку сразу после атомарной записи mp3: при жёстком
                # сбое уже оплаченные клипы не потеряются.
                append_jsonl_durable(manifest_file, row)
            except OSError as exc:
                print(
                    f"ВНИМАНИЕ: не удалось сразу дописать {manifest_file}: {exc}",
                    file=sys.stderr,
                )
            latency_s = float(result["latency_s"])
            size_kb = len(data) / 1024.0
            cost_txt = "?RUB" if not is_numeric_cost(cost) else f"{float(cost):.2f}RUB"
            warn_txt = f" [!] {result['audio_warning']}" if result.get("audio_warning") else ""
            print(
                f"[{progress_done}/{planned_total}] {clip_id} ok {latency_s:.1f}s {size_kb:.0f}KB {cost_txt}{warn_txt}",
                flush=True,
            )
        else:
            http_status = result.get("http_status")
            error = redact(str(result.get("error") or "неизвестная ошибка"), secrets)
            failures.append(
                fail_record(
                    task,
                    http_status,
                    error,
                    int(result.get("attempts") or 0),
                    generation_id=result.get("generation_id"),
                    cost_rub=result.get("cost_rub") if is_numeric_cost(result.get("cost_rub")) else None,
                    cost_error=result.get("cost_error"),
                )
            )
            status_txt = f"HTTP {http_status}" if http_status is not None else "network"
            print(
                f"[{progress_done}/{planned_total}] {clip_id} ERROR {status_txt}: {short_text(error, 200)}",
                flush=True,
            )
            if http_status in (401, 402):
                handle_stop(http_status)

    executor = ThreadPoolExecutor(max_workers=concurrency)
    pending: dict[Future[dict[str, Any]], dict[str, Any]] = {}
    task_iter = iter(tasks)

    def submit_more() -> None:
        while len(pending) < concurrency and not stop_event.is_set():
            try:
                task = next(task_iter)
            except StopIteration:
                break
            future = executor.submit(
                request_clip,
                phrase_row=task["phrase_row"],
                take=task["take"],
                model=model,
                voice=voice,
                api_key=api_key,
                api_base=api_base,
                secrets=secrets,
                timeout=timeout,
                retries=retries,
            )
            pending[future] = task

    def process_done(done_futures: Iterable[Future[dict[str, Any]]]) -> None:
        for future in done_futures:
            if future not in pending:
                continue
            task = pending.pop(future)
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001 - неожиданная ошибка воркера
                result = {
                    "ok": False,
                    "http_status": None,
                    "error": redact(f"внутренняя ошибка: {type(exc).__name__}: {exc}", secrets),
                    "latency_s": 0.0,
                    "attempts": 0,
                    "data": b"",
                    "audio_warning": None,
                    "generation_id": None,
                    "cost_rub": None,
                    "cost_error": None,
                }
            process_result(task, result)

    def note_interrupt() -> None:
        nonlocal stop_reason
        stop_event.set()
        if stop_reason is None:
            stop_reason = "interrupted"
            print(
                "\nПрервано пользователем (Ctrl+C). Новые запросы не запускаются; "
                "дожидаюсь уже отправленных и пишу частичную сводку..."
            )

    try:
        submit_more()
        while pending:
            try:
                done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
            except KeyboardInterrupt:
                note_interrupt()
                continue
            process_done(done)
            if not stop_event.is_set():
                submit_more()
    except KeyboardInterrupt:
        note_interrupt()
        while pending:
            try:
                done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
            except KeyboardInterrupt:
                note_interrupt()
                continue
            process_done(done)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    # --- финальные манифесты (детерминированный порядок) ------------------- #
    # Сохраняем существующие строки только вне текущего плана (например, после
    # уменьшения --limit/--takes). Для planned clip_id источник истины — только
    # реально валидные skipped_rows этой проверки и новые успешные rows_new:
    # иначе устаревшая строка с пропавшим/битым mp3 пережила бы неудачный re-fetch.
    final_rows_by_clip: dict[str, dict[str, Any]] = {
        str(clip_id): row for clip_id, row in existing_manifest.items() if str(clip_id) not in planned_clip_ids
    }
    for row in skipped_rows:
        final_rows_by_clip[str(row["clip_id"])] = row
    for row in rows_new:
        final_rows_by_clip[str(row["clip_id"])] = row
    manifest_rows = sorted(
        final_rows_by_clip.values(),
        key=lambda r: (
            str(r.get("phrase_id", "")),
            safe_int(r.get("take"), 0),
            str(r.get("clip_id", "")),
        ),
    )
    failure_rows = sorted(
        failures,
        key=lambda r: (
            str(r.get("phrase_id", "")),
            safe_int(r.get("take"), 0),
            str(r.get("clip_id", "")),
        ),
    )

    manifest_costs = [
        float(row["cost_rub"])
        for row in manifest_rows
        if isinstance(row.get("cost_rub"), (int, float)) and not isinstance(row.get("cost_rub"), bool)
    ]
    total_cost_rub = round(sum(manifest_costs), 6)
    cost_missing = sum(
        1
        for row in manifest_rows
        if not (isinstance(row.get("cost_rub"), (int, float)) and not isinstance(row.get("cost_rub"), bool))
    )
    run_cost_rub = round(sum(run_costs), 6)
    total_audio_bytes = sum(safe_int(row.get("audio_bytes"), 0) for row in manifest_rows)
    finished_at = utc_now_iso()
    attempted_count = len(rows_new) + len(failure_rows)

    summary: dict[str, Any] = {
        "started_at": started_at,
        "finished_at": finished_at,
        "stop_reason": stop_reason,
        "config": {
            "source": source_display,
            "eval": eval_display,
            "api_base": api_base,
            "phrase_id_prefix": phrase_id_prefix,
            "limit": args.limit,
            "takes": takes,
            "seed": args.seed,
            "model": model,
            "voice": voice,
            "concurrency": concurrency,
            "response_format": RESPONSE_FORMAT,
            "retries": retries,
            "timeout_s": timeout,
            "out_dir": repo_relative_posix(out_dir),
        },
        "counts": {
            "planned": planned_total,
            "ok": len(rows_new),
            "failed": len(failure_rows),
            "skipped_existing": len(skipped_rows),
            "not_attempted": planned_total - len(skipped_rows) - attempted_count,
            "manifest_clips": len(manifest_rows),
        },
        "run_cost_rub": run_cost_rub,
        "run_cost_missing": run_cost_missing,
        "total_cost_rub": total_cost_rub,
        "cost_missing": cost_missing,
        "total_audio_bytes": total_audio_bytes,
        "text_file": repo_relative_posix(texts_file),
        "manifest_file": repo_relative_posix(manifest_file),
        "failures_file": repo_relative_posix(failures_file),
        "summary_file": repo_relative_posix(summary_file),
    }

    try:
        atomic_write_text(manifest_file, jsonl_text(manifest_rows))
        atomic_write_text(failures_file, jsonl_text(failure_rows))
        atomic_write_text(summary_file, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    except OSError as exc:
        print(f"ОШИБКА: не удалось записать манифесты в {out_dir / 'manifests'}: {exc}", file=sys.stderr)
        return 1

    print_final_table(summary)

    if stop_reason in ("http_401", "http_402"):
        return 2
    if stop_reason == "interrupted":
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
