#!/usr/bin/env python3
"""Генерация длинного пула русских фраз Миты для обучения Piper (teacher-тексты).

Что делает
----------
1) Просит chat-модель (OpenAI-совместимый ``POST {CHAT_API_BASE}/chat/completions``)
   придумать уникальные разговорные реплики Миты по целевым «бандам» длины:
   короткие 20–34, основные 35–80 и длинные 81–115 символов (без тегов,
   разметки, эмодзи, латиницы, цифр и переводов строк).
2) Валидирует каждый кандидат (длина, слова, предложения, алфавит, пунктуация,
   стоп-темы), дедуплицирует (нормализация NFC/casefold/пробелы/пунктуация,
   плюс near-duplicate по Jaccard) и исключает точные/подстрочные пересечения
   с eval и существующими обучающими текстами.
3) Добирает кандидатов до ``--count`` (по умолчанию 500) с запасом ~8% и
   пишет JSONL ``{"id": "long_001", "text": ..., "chars": ...}`` (id
   последовательные ``long_001``..), а также ``generation_report.json``:
   модель, конфиг без секретов, счётчики/причины отказов, гистограммы,
   распределение пунктуации, usage/cost, timestamps и sha256 файла.

Только стандартная библиотека Python (без внешних зависимостей).

Конфигурация API (ключ никогда не печатается и не пишется в файлы; ошибки
редактируются; dedicated CHAT_* предпочтительнее, generic API_* разрешён как
запасной вариант — по решению пользователя):
  * ключ: ``--api-key`` > env ``CHAT_API_KEY`` > ``.env CHAT_API_KEY`` >
    env ``API_KEY`` > ``.env API_KEY``;
  * база ``http/https URL``: ``--api-base`` > env ``CHAT_API_BASE`` >
    ``.env CHAT_API_BASE`` > env ``API_BASE`` > ``.env API_BASE``; хвостовой
    ``/`` отбрасывается;
  * ID сессии ``CHAT_SESSION_ID`` (заголовок ``x-opencode-session``):
    ``--session-id`` > env ``CHAT_SESSION_ID`` > репозиторный ``.env`` >
    автоматический ``ses_<uuid4hex>`` один раз на запуск. Нужен OpenCode Go
    (подписка/маршрутизация сессии); другие OpenAI-совместимые провайдеры
    обычно игнорируют неизвестный заголовок; допустимы ``[A-Za-z0-9_.:-]+``;
  * модель задаётся ``--model`` (по умолчанию ``deepseek/deepseek-v4.1-flash-1214``,
    модель провайдер-специфична; проверяйте доступность у своего провайдера);
  * ``--reasoning-effort`` (по умолчанию ``none``) отключает лишние
    reasoning-токены у reasoning-моделей; зависит от провайдера, пустая
    строка — не передавать поле;
  * ``--dry-run`` не ходит в сеть и ничего не пишет, печатает план (ключ
    только как источник/«задан», значение скрыто).

Безопасность и стоимость:
  * редиректы HTTP запрещены (Authorization не уходит на другой хост);
  * ретраи только для сети/429/5xx; 401/402 останавливают запуск без повторов;
  * ``--max-attempts`` ограничивает суммарные HTTP-попытки (батчи+ретраи);
  * ``--max-cost-rub`` (по умолчанию 40 ₽) — потолок по usage.cost ответов;
    если API не вернул числовой cost, скрипт один раз предупреждает и
    останавливает новые запросы (``cost_unavailable``), не делая вид, что
    потолок соблюдён;
  * лимит времени на запрос — ``--timeout``.

Коды выхода: 0 — пул записан; 1 — ошибка/недостаточно валидных фраз/
недоступен учёт стоимости; 2 — API 401/402 (ключ/баланс); 130 — прерывание
(Ctrl+C): новые запросы не запускаются, отчёт с достигнутым прогрессом
сохраняется.

Примеры:
  python -m mita.distil.generate_phrases --help
  python -m mita.distil.generate_phrases --dry-run
  python -m mita.distil.generate_phrases --count 500 --out artifacts/inputs/distil/long/source_phrases.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import random
import re
import statistics
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import Counter, deque
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mita import paths  # noqa: E402

ROOT = paths.repo_root()

OUT_DEFAULT = str(paths.inputs_root() / "distil" / "long" / "source_phrases.jsonl")
REPORT_NAME_DEFAULT = "generation_report.json"
EVAL_DEFAULT = str(paths.eval_root() / "phrases.jsonl")
DEFAULT_EXCLUDES = (
    str(paths.inputs_root() / "raw" / "finetune" / "manifest_train.jsonl"),
    str(paths.inputs_root() / "distil" / "texts" / "phrases.jsonl"),
)
DEFAULT_COUNT = 500
DEFAULT_BATCH_SIZE = 20
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1214"
DEFAULT_REASONING_EFFORT = "none"
DEFAULT_SEED = 42
DEFAULT_MAX_ATTEMPTS = 60
DEFAULT_RETRIES = 2
DEFAULT_TIMEOUT = 90.0
DEFAULT_MAX_COST_RUB = 40.0
DEFAULT_TEMPERATURE = 0.9
USER_AGENT = "omnivoice-distil-generate-phrases/1.0"
SESSION_HEADER = "x-opencode-session"
SESSION_ID_ENV = "CHAT_SESSION_ID"
SESSION_ID_AUTO_PREFIX = "ses_"

MIN_CHARS = 20
MAX_CHARS = 115
SHORT_MAX_CHARS = 34
MAIN_MAX_CHARS = 80
MIN_WORDS = 3
MAX_WORDS = 18
MAX_SENTENCES = 2
SURPLUS_RATIO = 0.04
NEAR_DUP_JACCARD = 0.85
RECENT_LIMIT = 12
MAX_TOKENS_PER_PHRASE = 90

BANDS = ("main", "short", "long")
BAND_WEIGHTS = {"main": 0.70, "short": 0.15, "long": 0.15}
BAND_LABELS = {
    "short": "short_20_34",
    "main": "main_35_80",
    "long": "long_81_115",
}
TOPUP_ORDER = ("long", "short", "main")
STYLES = ("statement", "question", "exclamation", "ellipsis")
STYLE_WEIGHTS = {"statement": 0.50, "question": 0.25, "exclamation": 0.15, "ellipsis": 0.10}

THEMES = (
    "утренний чай и начало дня",
    "кофе, завтрак и сонное утро",
    "прогулка по парку",
    "дождливая погода и уют дома",
    "игры и соревнования",
    "вечерние посиделки",
    "воспоминания о поездке",
    "планы на выходные",
    "музыка и любимые песни",
    "книги и интересные истории",
    "готовка и сладости",
    "магазин и покупки",
    "спорт и зарядка",
    "зимние дни и снег",
    "лето, солнце и пляж",
    "осенние листья и лёгкая грусть",
    "весна и первые цветы",
    "домашние дела и уборка",
    "питомцы и животные",
    "фотографии и память",
    "звёзды и ночное небо",
    "праздники и подарки",
    "маленькие радости",
    "забота и поддержка",
    "лёгкое поддразнивание",
    "общие секреты",
    "мечты и будущее",
    "утренняя бодрость",
    "вечерний фильм",
    "чай с печеньем",
    "уютный плед и книга",
    "смешные случаи",
    "любимые места в городе",
    "время перед сном",
    "работа по дому и порядок",
    "неожиданные встречи",
    "первый снег и тёплый шарф",
    "пикник на траве",
    "велопрогулка по набережной",
    "поход в кино",
    "любимая настольная игра",
    "рисование и краски",
    "фотография на память",
    "утренняя зарядка у окна",
    "вечерний чай с мятой",
    "разговор о любимых книгах",
    "мечты о путешествии к морю",
    "поездка на поезде",
    "прогулка под дождём с зонтом",
    "осенний парк и листопад",
    "зимние каникулы",
    "весенняя уборка",
    "летний закат",
    "новогодние гирлянды",
    "домашний пирог",
    "игры с питомцем",
    "музыка в наушниках",
    "любимый сериал",
    "смешные мемы",
    "утренний кофе на балконе",
    "вечерние звёзды",
    "маленькие покупки",
    "подарок своими руками",
    "встреча со старым другом",
    "тихий вечер вдвоём",
    "планы на следующую неделю",
)

SYSTEM_PROMPT = """Ты помогаешь собрать корпус живой русской речи для голоса Миты — тёплой, игривой,
слегка поддразнивающей и заботливой спутницы, которая разговаривает с Игроком.
Каждая реплика — самостоятельная фраза Миты на бытовую тему: утро и вечер, чай и еда,
прогулки и погода, игры и развлечения, воспоминания и общие планы, музыка, книги, сон,
забота, лёгкое поддразнивание, маленькие радости.
Требования к каждой реплике:
- 1–2 предложения, 3–18 слов, от 20 до 115 символов вместе с пробелами и знаками препинания.
- Естественная разговорная русская речь, живая интонация, как в озвучке персонажа.
- Только кириллица: без латинских букв, цифр, ссылок, эмодзи и смайликов, без markdown,
  HTML и тегов вроде <...>, без квадратных скобок, без переносов строк и подписей вроде «Мита:».
- Не заключай реплику в кавычки и не пиши пояснений.
- Никаких взрослых, политических, религиозных, медицинских, криминальных и агрессивных тем;
  никакой грубости и ненависти.
- Не повторяй реплики из списка уже использованных.
- Большинство реплик — спокойные утверждения с точкой; вопросы, восклицания и многоточие
  используй ровно в тех количествах, которые указаны в задании.
Ответь ТОЛЬКО валидным JSON-массивом строк, без комментариев и без markdown."""

BAND_INSTRUCTIONS = {
    "short": (
        "ВСЕ реплики этой порции — короткие: каждая строго от 22 до 33 символов вместе "
        "с пробелами и знаками (не длиннее 33 символов!), 3–6 слов, одно предложение. "
        "Без длинных обращений и перечислений. Проверь длину каждой фразы перед ответом."
    ),
    "main": (
        "ВСЕ реплики этой порции — средние: каждая строго от 38 до 76 символов вместе "
        "с пробелами и знаками, 5–13 слов, 1–2 предложения. "
        "Проверь длину каждой фразы перед ответом."
    ),
    "long": (
        "ВСЕ реплики этой порции — длинные: каждая строго от 85 до 108 символов вместе "
        "с пробелами и знаками, 12–17 слов (ни в коем случае не больше 18 слов!), "
        "1–2 предложения. Добавь деталь или маленькую историю, не используй длинные "
        "перечисления и следи за длиной и числом слов; мысленно проверь каждую фразу."
    ),
}

_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+")
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9_.:-]+")
_CYR_LETTER = re.compile(r"[А-Яа-яЁё]")
_CYR_UPPER = re.compile(r"[А-ЯЁ]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
_DIGIT_RE = re.compile(r"\d")
_WORD_RE = re.compile(r"[А-Яа-яЁё]+(?:[-’'][А-Яа-яЁё]+)*")
_SENTENCE_END_RE = re.compile(r"[.!?…]+(?=\s+[А-ЯЁ«\"“]|$)")
_SPEAKER_LABEL_RE = re.compile(
    r"(?i)^(?:мита|игрок|пользователь|голос|автор|повествователь|mita|player|user)\s*[:—-]\s*"
)
_BANNED_RE = re.compile(
    r"(?i)(?:"
    r"бля[а-яё]*|ху[йяеё][а-яё]*|пизд[а-яё]*|"
    r"еба(?:ть|ться|л|ла|ли|нут|ну|ный|ная|ное|ные|н[а-яё]*|т[а-яё]*)|ёб[а-яё]+|"
    r"суицид[а-яё]*|самоубий[а-яё]*|уби(?:й|ть|тьс[яя])|убь[юе]|"
    r"насил(?:ие|ия|овать|ует|ьн[а-яё]*)|"
    r"наркот[а-яё]*|порн[а-яё]*|секс[а-яё]*|проститут[а-яё]*|интим[а-яё]*|"
    r"геноцид[а-яё]*|фашист[а-яё]*|нацист[а-яё]*"
    r")"
)

ALLOWED_PUNCT = frozenset(".,!?;:…—–-\"'«»“”„‘’")
MARKUP_CHARS = frozenset("[]{}*#`|_~\\/^=+")
QUOTE_PAIRS = {'"': '"', "«": "»", "“": "”", "'": "'"}


class GenerateError(Exception):
    """Фатальная ошибка входных данных/настроек (до сетевых запросов)."""


# --------------------------------------------------------------------------- #
#  Пути, время, запись файлов, редактирование секретов
# --------------------------------------------------------------------------- #


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path


def repo_relative_posix(path: Path) -> str:
    try:
        rel = os.path.relpath(str(path.resolve()), str(ROOT))
    except (OSError, ValueError):
        return path.as_posix()
    return Path(rel).as_posix()


def redact(text: str, secrets: Iterable[str] = ()) -> str:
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


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def jsonl_text(rows: Iterable[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- #
#  .env и API (та же схема приоритетов, что в prepare_data.py)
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
    """Ключ: --api-key > env/.env CHAT_API_KEY > env/.env API_KEY (fallback)."""
    environ: Mapping[str, str] = os.environ if env is None else env
    dotenv = load_dotenv() if dotenv_values is None else dotenv_values
    for source, value in (
        ("--api-key", cli_value),
        ("env CHAT_API_KEY", environ.get("CHAT_API_KEY")),
        (".env CHAT_API_KEY", dotenv.get("CHAT_API_KEY")),
        ("env API_KEY", environ.get("API_KEY")),
        (".env API_KEY", dotenv.get("API_KEY")),
    ):
        if isinstance(value, str) and value.strip():
            return value.strip(), source
    return None, None


def validate_session_id(value: Any) -> str:
    """Проверяет безопасный токен ID сессии: [A-Za-z0-9_.:-]+, непустой."""
    if not isinstance(value, str) or not value:
        raise GenerateError(
            "Некорректный --session-id/CHAT_SESSION_ID: ожидается непустой токен "
            "[A-Za-z0-9_.:-]+ без пробелов и переводов строк"
        )
    if any(ch.isspace() for ch in value) or _SESSION_ID_RE.fullmatch(value) is None:
        raise GenerateError(
            "Некорректный --session-id/CHAT_SESSION_ID: допустимы только символы "
            "[A-Za-z0-9_.:-]+ (без пробелов и переводов строк)"
        )
    return value


def resolve_session_id(
    cli_value: str | None = None,
    env: Mapping[str, str] | None = None,
    dotenv_values: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """ID сессии: --session-id > env CHAT_SESSION_ID > .env > авто ses_<uuid4hex>."""
    environ: Mapping[str, str] = os.environ if env is None else env
    if cli_value is not None:
        return validate_session_id(cli_value), "--session-id"
    env_value = environ.get(SESSION_ID_ENV)
    if isinstance(env_value, str) and env_value != "":
        return validate_session_id(env_value), "env CHAT_SESSION_ID"
    dotenv = load_dotenv() if dotenv_values is None else dotenv_values
    dotenv_value = dotenv.get(SESSION_ID_ENV)
    if isinstance(dotenv_value, str) and dotenv_value != "":
        return validate_session_id(dotenv_value), ".env CHAT_SESSION_ID"
    return f"{SESSION_ID_AUTO_PREFIX}{uuid.uuid4().hex}", "auto"


def normalize_api_base(value: str) -> str:
    base = value.strip().rstrip("/")
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise GenerateError(f"Некорректный API base (нужен http/https URL): {value!r}")
    return base


def resolve_api_base(
    cli_value: str | None = None,
    env: Mapping[str, str] | None = None,
    dotenv_values: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None]:
    """База: --api-base > env/.env CHAT_API_BASE > env/.env API_BASE (fallback)."""
    environ: Mapping[str, str] = os.environ if env is None else env
    dotenv = load_dotenv() if dotenv_values is None else dotenv_values
    for source, value in (
        ("--api-base", cli_value),
        ("env CHAT_API_BASE", environ.get("CHAT_API_BASE")),
        (".env CHAT_API_BASE", dotenv.get("CHAT_API_BASE")),
        ("env API_BASE", environ.get("API_BASE")),
        (".env API_BASE", dotenv.get("API_BASE")),
    ):
        if isinstance(value, str) and value.strip():
            return normalize_api_base(value), source
    return None, None


# --------------------------------------------------------------------------- #
#  Нормализация, валидация и классификация фраз
# --------------------------------------------------------------------------- #


def normalize_for_match(text: str) -> str:
    """NFC + casefold + пунктуация/пробелы -> одиночные пробелы (для сверок)."""
    normalized = unicodedata.normalize("NFC", str(text)).casefold()
    return re.sub(r"[\W_]+", " ", normalized).strip()


def count_words(text: str) -> int:
    return len(_WORD_RE.findall(text))


def count_sentences(text: str) -> int:
    return len(_SENTENCE_END_RE.findall(text))


def phrase_style(text: str) -> str:
    if text.endswith("?"):
        return "question"
    if text.endswith("!"):
        return "exclamation"
    if text.endswith("…") or text.endswith("..."):
        return "ellipsis"
    return "statement"


def phrase_band(chars: int) -> str:
    if chars <= SHORT_MAX_CHARS:
        return "short"
    if chars <= MAIN_MAX_CHARS:
        return "main"
    return "long"


def _strip_outer_quotes(text: str) -> str:
    if len(text) < 2:
        return text
    close = QUOTE_PAIRS.get(text[0])
    if close is None or not text.endswith(close):
        return text
    inner = text[1:-1].strip()
    if not inner or close in inner:
        return text
    return inner


def validate_phrase_text(text: Any) -> tuple[str | None, str | None]:
    """Проверяет одну реплику; возвращает (очищенный текст, причина отказа)."""
    if not isinstance(text, str):
        return None, "not_string"
    if "\n" in text or "\r" in text:
        return None, "newline"
    cleaned = unicodedata.normalize("NFC", text)
    if cleaned.startswith("\ufeff"):
        cleaned = cleaned[1:]
    cleaned = _strip_outer_quotes(cleaned.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None, "too_short"
    if _SPEAKER_LABEL_RE.match(cleaned):
        return None, "speaker_label"
    if "<" in cleaned or ">" in cleaned:
        return None, "tag_markup"
    if any(ch in MARKUP_CHARS for ch in cleaned):
        return None, "markup"
    for ch in cleaned:
        if ch == " " or ch in ALLOWED_PUNCT:
            continue
        if _CYR_LETTER.fullmatch(ch):
            continue
        if ch.isalpha():
            return None, "latin_or_foreign"
        if ch.isdigit():
            return None, "digit"
        return None, "invalid_char"
    if _BANNED_RE.search(cleaned):
        return None, "unsafe_content"
    if not _CYR_UPPER.fullmatch(cleaned[0]):
        return None, "bad_start"
    chars = len(cleaned)
    if chars < MIN_CHARS:
        return None, "too_short"
    if chars > MAX_CHARS:
        return None, "too_long"
    words = count_words(cleaned)
    if words < MIN_WORDS:
        return None, "too_few_words"
    if words > MAX_WORDS:
        return None, "too_many_words"
    if count_sentences(cleaned) > MAX_SENTENCES:
        return None, "too_many_sentences"
    if cleaned[-1] not in ".!?…":
        return None, "no_terminal_punctuation"
    return cleaned, None


def candidate_record(text: str, seq: int) -> dict[str, Any]:
    chars = len(text)
    return {
        "text": text,
        "chars": chars,
        "words": count_words(text),
        "sentences": count_sentences(text),
        "style": phrase_style(text),
        "band": phrase_band(chars),
        "seq": seq,
    }


def jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


class PhrasePool:
    """Накопитель валидных уникальных кандидатов по бэндам длины."""

    def __init__(
        self,
        *,
        excluded_norm: Iterable[str],
        eval_norm: Iterable[str],
        near_duplicate_threshold: float = NEAR_DUP_JACCARD,
    ) -> None:
        self.excluded_norm = set(excluded_norm)
        self.eval_norm = set(eval_norm)
        self._eval_substrings = tuple(f" {norm} " for norm in self.eval_norm if norm and len(norm) >= 10)
        self.near_duplicate_threshold = float(near_duplicate_threshold)
        self.pools: dict[str, list[dict[str, Any]]] = {band: [] for band in BANDS}
        self.rejections: Counter[str] = Counter()
        self.raw_total = 0
        self.valid_total = 0
        self._seen_norm: set[str] = set()
        self._token_sets: list[set[str]] = []

    def add(self, raw: Any) -> tuple[dict[str, Any] | None, str | None]:
        self.raw_total += 1
        cleaned, reason = validate_phrase_text(raw)
        if reason is not None or cleaned is None:
            code = reason or "invalid"
            self.rejections[code] += 1
            return None, code
        norm = normalize_for_match(cleaned)
        if norm in self.excluded_norm:
            self.rejections["excluded_overlap"] += 1
            return None, "excluded_overlap"
        padded = f" {norm} "
        if any(pattern in padded for pattern in self._eval_substrings):
            self.rejections["eval_substring"] += 1
            return None, "eval_substring"
        if norm in self._seen_norm:
            self.rejections["duplicate"] += 1
            return None, "duplicate"
        tokens = set(norm.split())
        if tokens and any(
            jaccard_similarity(tokens, previous) >= self.near_duplicate_threshold for previous in self._token_sets
        ):
            self.rejections["near_duplicate"] += 1
            return None, "near_duplicate"
        self._seen_norm.add(norm)
        self._token_sets.append(tokens)
        record = candidate_record(cleaned, self.valid_total)
        self.valid_total += 1
        self.pools[record["band"]].append(record)
        return record, None


# --------------------------------------------------------------------------- #
#  Исключения (eval + существующие тексты)
# --------------------------------------------------------------------------- #


def load_exclusion_texts(paths: Sequence[Path]) -> tuple[set[str], list[dict[str, Any]]]:
    """Читает JSONL-источники (text/text_ref/raw_text) -> нормализованные тексты."""
    normalized: set[str] = set()
    sources: list[dict[str, Any]] = []
    for path in paths:
        try:
            content = path.read_text(encoding="utf-8-sig")
        except FileNotFoundError as exc:
            raise GenerateError(f"Файл исключений не найден: {path}") from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise GenerateError(f"Не удалось прочитать файл исключений {path}: {exc}") from exc
        rows = 0
        extracted = 0
        before = len(normalized)
        for line_no, raw_line in enumerate(content.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GenerateError(f"{path}:{line_no}: некорректный JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise GenerateError(f"{path}:{line_no}: ожидается JSON-объект")
            rows += 1
            found = False
            for field in ("text", "text_ref", "raw_text"):
                value = obj.get(field)
                if isinstance(value, str) and value.strip():
                    normalized.add(normalize_for_match(value))
                    extracted += 1
                    found = True
            if not found:
                raise GenerateError(f"{path}:{line_no}: нет строкового поля text/text_ref")
        sources.append(
            {
                "path": repo_relative_posix(path),
                "rows": rows,
                "extracted_texts": extracted,
                "new_normalized": len(normalized) - before,
                "normalized_unique": len(normalized),
            }
        )
    return normalized, sources


# --------------------------------------------------------------------------- #
#  Распределение целей и промпты
# --------------------------------------------------------------------------- #


def apportion(total: int, weights: Mapping[str, float], names: Sequence[str]) -> dict[str, int]:
    """Целочисленное распределение total по весам (метод наибольших остатков)."""
    exact = [total * float(weights[name]) for name in names]
    floors = [int(value) for value in exact]
    remainder = total - sum(floors)
    order = sorted(range(len(names)), key=lambda i: (-(exact[i] - floors[i]), i))
    for index in order[: max(0, remainder)]:
        floors[index] += 1
    return {name: floors[index] for index, name in enumerate(names)}


def compute_targets(count: int) -> tuple[dict[str, int], dict[str, int], int]:
    accepted = apportion(count, BAND_WEIGHTS, BANDS)
    raw_total = count + max(1, round(count * SURPLUS_RATIO))
    raw = apportion(raw_total, BAND_WEIGHTS, BANDS)
    for band in BANDS:
        raw[band] = max(raw[band], accepted[band])
    return accepted, raw, raw_total


def build_user_prompt(
    *,
    band: str,
    n: int,
    theme: str,
    recent_texts: Sequence[str] = (),
    style_counts: Mapping[str, int] | None = None,
) -> str:
    counts = (
        {style: int(style_counts.get(style, 0)) for style in STYLES}
        if style_counts is not None
        else apportion(n, STYLE_WEIGHTS, STYLES)
    )
    style_endings = {
        "statement": "закончи точкой",
        "question": "закончи вопросительным знаком «?»",
        "exclamation": "закончи восклицательным знаком «!»",
        "ellipsis": "закончи многоточием «…» или «...»",
    }
    style_parts: list[str] = []
    for style in STYLES:
        count = counts[style]
        if count <= 0:
            continue
        style_parts.append(f"{count} {style_endings[style]}")
    lines = [
        f"Тема этой порции: {theme}.",
        f"Сгенерируй ровно {n} уникальных реплик Миты.",
        BAND_INSTRUCTIONS[band],
        "Распределение по последнему знаку (строго соблюдай): " + ", ".join(style_parts) + ".",
    ]
    if recent_texts:
        recent = list(recent_texts)[-RECENT_LIMIT:]
        lines.append(
            "Не повторяй и не перефразируй уже использованные реплики: "
            + " / ".join(f"«{text}»" for text in recent)
            + "."
        )
    lines.append(f"Верни ТОЛЬКО JSON-массив из {n} строк, без пояснений.")
    return "\n".join(lines)


def build_payload(
    model: str,
    messages: Sequence[Mapping[str, str]],
    n: int,
    seed: int,
    reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
) -> dict[str, Any]:
    max_tokens = min(4000, max(400, n * MAX_TOKENS_PER_PHRASE))
    payload: dict[str, Any] = {
        "model": model,
        "messages": [dict(message) for message in messages],
        "temperature": DEFAULT_TEMPERATURE,
        "max_tokens": max_tokens,
        "seed": int(seed) % 2_147_483_647,
    }
    if isinstance(reasoning_effort, str) and reasoning_effort.strip():
        payload["reasoning_effort"] = reasoning_effort.strip()
    return payload


# --------------------------------------------------------------------------- #
#  HTTP chat-completions
# --------------------------------------------------------------------------- #


class _RefuseRedirectHandler(urllib.request.HTTPRedirectHandler):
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


def chat_completions_url(api_base: str) -> str:
    return f"{api_base.rstrip('/')}/chat/completions"


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        try:
            seconds = float(retry_after)
        except ValueError:
            seconds = None
        if seconds is not None and 0.0 <= seconds <= 30.0:
            return seconds
    return min(0.5 * (2 ** (attempt - 1)), 4.0)


def _retry_after_from_headers(headers: Any) -> str | None:
    if headers is None:
        return None
    value: Any = None
    try:
        value = headers.get("Retry-After")
    except Exception:  # noqa: BLE001 - заголовки могут быть произвольным контейнером
        value = None
    if value is None:
        try:
            items = headers.items()
        except Exception:  # noqa: BLE001
            return None
        for key, item_value in items:
            if str(key).lower() == "retry-after":
                value = item_value
                break
    if value is None:
        return None
    return str(value)


def request_chat(
    payload: Mapping[str, Any],
    api_key: str,
    secrets: Sequence[str],
    timeout: float,
    retries: int,
    *,
    api_base: str,
    session_id: str,
    max_tries: int | None = None,
) -> dict[str, Any]:
    """POST /chat/completions; повторы только для сети, 429 и 5xx."""
    url = chat_completions_url(api_base)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
        SESSION_HEADER: session_id,
    }
    attempts_limit = 1 + max(0, int(retries))
    if max_tries is not None:
        attempts_limit = min(attempts_limit, max(1, int(max_tries)))
    attempts = 0
    total_time = 0.0
    while True:
        attempts += 1
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        started = time.perf_counter()
        result: dict[str, Any]
        retryable = False
        retry_after: str | None = None
        resp_headers: Any = None
        try:
            with _urlopen(req, timeout) as resp:
                raw = resp.read()
                status = getattr(resp, "status", None) or resp.getcode()
                resp_headers = getattr(resp, "headers", None)
            total_time += time.perf_counter() - started
            status_int = int(status) if status is not None else 200
            if status_int != 200:
                result = {
                    "ok": False,
                    "http_status": status_int,
                    "obj": None,
                    "error": f"HTTP {status_int}: неожиданный статус ответа",
                    "attempts": attempts,
                    "latency_s": total_time,
                }
                retry_after = _retry_after_from_headers(resp_headers)
                retryable = status_int == 429 or 500 <= status_int <= 599
            else:
                try:
                    obj = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    result = {
                        "ok": False,
                        "http_status": status_int,
                        "obj": None,
                        "error": short_text(redact(f"не удалось разобрать JSON ответа: {exc}", secrets)),
                        "attempts": attempts,
                        "latency_s": total_time,
                    }
                    retryable = True
                else:
                    if not isinstance(obj, dict):
                        result = {
                            "ok": False,
                            "http_status": status_int,
                            "obj": None,
                            "error": "неожиданный формат JSON ответа (ожидается объект)",
                            "attempts": attempts,
                            "latency_s": total_time,
                        }
                    else:
                        return {
                            "ok": True,
                            "http_status": status_int,
                            "obj": obj,
                            "error": None,
                            "attempts": attempts,
                            "latency_s": total_time,
                        }
        except urllib.error.HTTPError as exc:
            total_time += time.perf_counter() - started
            try:
                raw_error = exc.read()
            except Exception:  # noqa: BLE001 - тело ошибки может отсутствовать
                raw_error = b""
            finally:
                try:
                    exc.close()
                except Exception:  # noqa: BLE001
                    pass
            status_int = int(exc.code)
            body_text = short_text(
                redact(raw_error.decode("utf-8", "replace") if raw_error else str(exc.reason or ""), secrets)
            )
            error = f"HTTP {status_int}: {body_text}" if body_text else f"HTTP {status_int}"
            result = {
                "ok": False,
                "http_status": status_int,
                "obj": None,
                "error": error,
                "attempts": attempts,
                "latency_s": total_time,
            }
            retryable = status_int == 429 or 500 <= status_int <= 599
            retry_after = _retry_after_from_headers(getattr(exc, "headers", None)) or _retry_after_from_headers(
                resp_headers
            )
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            total_time += time.perf_counter() - started
            reason = getattr(exc, "reason", None) or exc
            error = short_text(redact(f"{type(exc).__name__}: {reason}", secrets))
            result = {
                "ok": False,
                "http_status": None,
                "obj": None,
                "error": error,
                "attempts": attempts,
                "latency_s": total_time,
            }
            retryable = True
        if retryable and attempts < attempts_limit:
            time.sleep(_retry_delay(attempts, retry_after))
            continue
        return result


# --------------------------------------------------------------------------- #
#  Разбор ответа модели
# --------------------------------------------------------------------------- #


def _as_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def extract_chat_content(obj: Mapping[str, Any]) -> tuple[str | None, str | None]:
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices:
        return None, "в ответе нет choices"
    choice = choices[0]
    if not isinstance(choice, dict):
        return None, "неожиданный формат choice"
    finish_reason = choice.get("finish_reason")
    message = choice.get("message")
    if not isinstance(message, dict):
        return None, "в ответе нет message"
    content = message.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(str(part["text"]))
        content = "".join(parts)
    if not isinstance(content, str) or not content.strip():
        return None, f"пустой content (finish_reason={finish_reason})"
    return content, None


def extract_usage(obj: Mapping[str, Any]) -> dict[str, Any] | None:
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        return None
    prompt_tokens = _as_int(usage.get("prompt_tokens"))
    completion_tokens = _as_int(usage.get("completion_tokens"))
    total_tokens = _as_int(usage.get("total_tokens")) or (prompt_tokens + completion_tokens)
    details = usage.get("completion_tokens_details")
    reasoning_tokens = 0
    if isinstance(details, dict):
        reasoning_tokens = _as_int(details.get("reasoning_tokens"))
    if not reasoning_tokens:
        reasoning_tokens = _as_int(usage.get("reasoning_tokens"))
    cost = _as_float(usage.get("cost"))
    if cost is None:
        cost = _as_float(obj.get("cost"))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cost": cost,
    }


def _decode_json_items(value: Any) -> list[Any] | None:
    if isinstance(value, list):
        items: list[Any] = []
        for element in value:
            if isinstance(element, str):
                items.append(element)
            elif isinstance(element, dict) and isinstance(element.get("text"), str):
                items.append(str(element["text"]))
            else:
                items.append(element)
        return items
    if isinstance(value, dict):
        for key in ("phrases", "items", "texts", "lines", "results"):
            if key in value:
                return _decode_json_items(value[key])
        return None
    if isinstance(value, str):
        return [value]
    return None


def _decode_jsonl_items(text: str) -> list[Any] | None:
    items: list[Any] = []
    for raw_line in text.splitlines():
        line = raw_line.strip().rstrip(",").strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            return None
        if isinstance(value, str):
            items.append(value)
        elif isinstance(value, dict) and isinstance(value.get("text"), str):
            items.append(str(value["text"]))
        else:
            items.append(value)
    return items or None


def _candidate_payloads(content: str) -> list[str]:
    payloads: list[str] = []
    seen: set[str] = set()

    def add(candidate: str) -> None:
        stripped = candidate.strip()
        if stripped and stripped not in seen:
            seen.add(stripped)
            payloads.append(stripped)

    add(content)
    for match in re.finditer(r"```(?:json)?\s*(.*?)```", content, flags=re.DOTALL | re.IGNORECASE):
        add(match.group(1))
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start = content.find(open_ch)
        end = content.rfind(close_ch)
        if start != -1 and end > start:
            add(content[start : end + 1])
    return payloads


def parse_phrase_content(content: str) -> tuple[list[Any] | None, str | None]:
    """Разбирает content модели: JSON-массив/объект/JSONL/```-fenced."""
    if not isinstance(content, str) or not content.strip():
        return None, "пустой content"
    payloads = _candidate_payloads(content.lstrip("\ufeff"))
    for payload in payloads:
        for variant in (payload, re.sub(r",(\s*[\]}])", r"\1", payload)):
            try:
                value = json.loads(variant)
            except json.JSONDecodeError:
                continue
            items = _decode_json_items(value)
            if items is not None:
                if not items:
                    return None, "пустой список фраз"
                return items, None
    for payload in payloads:
        items = _decode_jsonl_items(payload)
        if items is not None:
            return items, None
    # Последний шанс: построчный список (в т.ч. с маркерами «- » / «1. »),
    # но только строки, похожие на самостоятельные реплики.
    lines: list[str] = []
    for raw_line in payloads[0].splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", raw_line).strip().strip('",')
        line = _strip_outer_quotes(line)
        if not line or line.endswith(":"):
            continue
        cleaned, reason = validate_phrase_text(line)
        if reason is None and cleaned is not None:
            lines.append(cleaned)
    if lines:
        return lines, None
    return None, "не удалось разобрать JSON-массив/JSONL с фразами"


# --------------------------------------------------------------------------- #
#  Выбор итогового пула и отчёт
# --------------------------------------------------------------------------- #


def select_final(
    pools: Mapping[str, Sequence[Mapping[str, Any]]],
    accepted_targets: Mapping[str, int],
    count: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    selected: list[dict[str, Any]] = []
    picked_seqs: set[int] = set()
    shortfalls: dict[str, int] = {}
    for band in BANDS:
        need = int(accepted_targets.get(band, 0))
        available = [dict(item) for item in pools.get(band, ())]
        if len(available) < need:
            shortfalls[band] = need - len(available)
        target_here = min(need, len(available))
        if target_here <= 0:
            continue
        by_style: dict[str, list[dict[str, Any]]] = {style: [] for style in STYLES}
        for item in available:
            style = str(item.get("style", "statement"))
            by_style.setdefault(style, []).append(item)
        joint = apportion(need, STYLE_WEIGHTS, STYLES)
        picks: list[dict[str, Any]] = []
        picked_local: set[int] = set()
        for style in STYLES:
            quota = joint.get(style, 0)
            for item in by_style.get(style, [])[:quota]:
                seq = int(item.get("seq", 0))
                if seq in picked_local:
                    continue
                picks.append(item)
                picked_local.add(seq)
                if len(picks) >= target_here:
                    break
            if len(picks) >= target_here:
                break
        if len(picks) < target_here:
            for item in available:
                seq = int(item.get("seq", 0))
                if seq in picked_local:
                    continue
                picks.append(item)
                picked_local.add(seq)
                if len(picks) >= target_here:
                    break
        for item in picks[:target_here]:
            seq = int(item.get("seq", 0))
            if seq in picked_seqs:
                continue
            selected.append(item)
            picked_seqs.add(seq)
    if len(selected) < count:
        for band in BANDS:
            for item in pools.get(band, ()):
                if len(selected) >= count:
                    break
                seq = int(item.get("seq", 0))
                if seq in picked_seqs:
                    continue
                selected.append(dict(item))
                picked_seqs.add(seq)
            if len(selected) >= count:
                break
    selected.sort(key=lambda item: int(item.get("seq", 0)))
    random.Random(seed).shuffle(selected)
    return selected[:count], shortfalls


def _char_histogram(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    bins = [(20, 29), (30, 39), (40, 49), (50, 59), (60, 69), (70, 79), (80, 89), (90, 99), (100, 109), (110, 115)]
    return {f"{low}-{high}": sum(1 for row in rows if low <= int(row["chars"]) <= high) for low, high in bins}


def _word_histogram(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {
        str(words): sum(1 for row in rows if int(row["words"]) == words) for words in range(MIN_WORDS, MAX_WORDS + 1)
    }


def _stats_summary(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"min": None, "max": None, "median": None, "mean": None}
    return {
        "min": min(values),
        "max": max(values),
        "median": round(float(statistics.median(values)), 1),
        "mean": round(sum(values) / len(values), 1),
    }


def build_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    chars = [int(row["chars"]) for row in rows]
    words = [int(row["words"]) for row in rows]
    sentences = [int(row["sentences"]) for row in rows]
    style_mix = {style: sum(1 for row in rows if row["style"] == style) for style in STYLES}
    length_bands = {BAND_LABELS[band]: sum(1 for row in rows if row["band"] == band) for band in BANDS}
    texts = [str(row["text"]) for row in rows]
    return {
        "stats": {
            "chars": _stats_summary(chars),
            "words": _stats_summary(words),
            "sentences": _stats_summary(sentences),
        },
        "char_histogram": _char_histogram(rows),
        "word_histogram": _word_histogram(rows),
        "length_bands": length_bands,
        "style_mix": style_mix,
        "punctuation_mix": {
            **style_mix,
            "with_comma": sum(1 for text in texts if "," in text),
            "with_dash": sum(1 for text in texts if "—" in text or "–" in text),
            "with_colon": sum(1 for text in texts if ":" in text),
            "with_semicolon": sum(1 for text in texts if ";" in text),
        },
    }


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mita.distil.generate_phrases",
        description=(
            "Генерация длинного пула уникальных русских фраз Миты через "
            "OpenAI-совместимый chat API: валидация, дедуп, исключение eval, "
            "JSONL для prepare_data --source + отчёт. Только stdlib."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "API key: --api-key, env CHAT_API_KEY, .env CHAT_API_KEY, env API_KEY или .env API_KEY.\n"
            "API base: --api-base, env CHAT_API_BASE, .env CHAT_API_BASE, env API_BASE или .env API_BASE.\n"
            "CHAT_* имеет приоритет; generic API_KEY/API_BASE используется как fallback.\n"
            "Session: --session-id > env/.env CHAT_SESSION_ID > авто ses_<uuid4hex>; заголовок\n"
            "  x-opencode-session (нужен OpenCode Go, другие провайдеры его игнорируют).\n"
            "Ключ никогда не выводится и не пишется в файлы; --model зависит от провайдера.\n"
            "Примеры:\n"
            "  python -m mita.distil.generate_phrases --dry-run\n"
            "  python -m mita.distil.generate_phrases --count 500\n"
            "  python -m mita.distil.generate_phrases --count 20 --out /tmp/phrases.jsonl\n"
        ),
    )
    parser.add_argument(
        "--out",
        default=OUT_DEFAULT,
        metavar="PATH",
        help=f"Выходной JSONL с id/text/chars, по умолчанию {OUT_DEFAULT}",
    )
    parser.add_argument(
        "--report",
        default=None,
        metavar="PATH",
        help="JSON-отчёт (по умолчанию generation_report.json рядом с --out)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=DEFAULT_COUNT,
        metavar="N",
        help=f"Сколько валидных уникальных фраз записать, по умолчанию {DEFAULT_COUNT}",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        metavar="N",
        help=f"Реплик в одном запросе к модели, по умолчанию {DEFAULT_BATCH_SIZE}",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        metavar="ID",
        help=f"Chat-модель API (зависит от провайдера), по умолчанию {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=DEFAULT_REASONING_EFFORT,
        metavar="LEVEL",
        help=(
            "reasoning_effort для модели (none отключает лишние reasoning-токены; "
            f"пустая строка — не передавать; по умолчанию {DEFAULT_REASONING_EFFORT})"
        ),
    )
    parser.add_argument(
        "--session-id",
        default=None,
        metavar="ID",
        help=(
            "ID сессии для заголовка x-opencode-session (OpenCode Go требует/ожидает; "
            "другие API игнорируют); приоритетнее env/.env CHAT_SESSION_ID; "
            "иначе авто ses_<uuid4hex>; допустимы [A-Za-z0-9_.:-]+"
        ),
    )
    parser.add_argument(
        "--eval",
        default=EVAL_DEFAULT,
        metavar="PATH",
        help=f"JSONL eval-фраз для исключения, по умолчанию {EVAL_DEFAULT}",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=None,
        metavar="PATH",
        help=(
            "Дополнительные JSONL-источники текстов для исключения (можно несколько); "
            f"по умолчанию {', '.join(DEFAULT_EXCLUDES)}"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        metavar="N",
        help=f"Seed выбора тем/порядка и запросов, по умолчанию {DEFAULT_SEED}",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        metavar="KEY",
        help=("Ключ: --api-key > env/.env CHAT_API_KEY > env/.env API_KEY (fallback); значение нигде не выводится."),
    )
    parser.add_argument(
        "--api-base",
        default=None,
        metavar="URL",
        help=("Базовый URL: --api-base > env/.env CHAT_API_BASE > env/.env API_BASE (fallback); нужен http/https."),
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=DEFAULT_MAX_ATTEMPTS,
        metavar="N",
        help=f"Потолок суммарных HTTP-попыток (батчи+ретраи), по умолчанию {DEFAULT_MAX_ATTEMPTS}",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        metavar="N",
        help=f"Повторов на запрос при сети/429/5xx (не 401/402), по умолчанию {DEFAULT_RETRIES}",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        metavar="SEC",
        help=f"Таймаут HTTP-запроса, сек, по умолчанию {DEFAULT_TIMEOUT:g}",
    )
    parser.add_argument(
        "--max-cost-rub",
        type=float,
        default=DEFAULT_MAX_COST_RUB,
        metavar="RUB",
        help=(
            "Потолок расхода по usage.cost, RUB; при отсутствии числового cost — "
            f"предупреждение и остановка, по умолчанию {DEFAULT_MAX_COST_RUB:g}"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Показать план без сети и записи файлов (ключ скрыт).",
    )
    return parser


def format_rub(value: float | None) -> str:
    if value is None:
        return "—"
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def _format_bands(targets: Mapping[str, int]) -> str:
    return ", ".join(f"{band}={int(targets.get(band, 0))}" for band in BANDS)


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.count < 1:
        parser.error("--count должен быть >= 1")
    if args.batch_size < 1:
        parser.error("--batch-size должен быть >= 1")
    if args.max_attempts < 1:
        parser.error("--max-attempts должен быть >= 1")
    if args.retries < 0:
        parser.error("--retries должен быть >= 0")
    if args.timeout <= 0:
        parser.error("--timeout должен быть > 0")
    if args.max_cost_rub <= 0:
        parser.error("--max-cost-rub должен быть > 0")

    count = int(args.count)
    batch_size = int(args.batch_size)
    model = str(args.model)
    seed = int(args.seed)
    max_attempts = int(args.max_attempts)
    retries = int(args.retries)
    timeout = float(args.timeout)
    max_cost_rub = float(args.max_cost_rub)
    reasoning_effort = str(args.reasoning_effort or "").strip()
    if reasoning_effort and re.fullmatch(r"[A-Za-z0-9_-]+", reasoning_effort) is None:
        parser.error("--reasoning-effort должен быть пустым или соответствовать [A-Za-z0-9_-]+")

    out_path = resolve_repo_path(args.out)
    report_path = resolve_repo_path(args.report) if args.report else out_path.parent / REPORT_NAME_DEFAULT
    eval_path = resolve_repo_path(args.eval)
    exclude_raw = args.exclude if args.exclude else list(DEFAULT_EXCLUDES)
    exclude_paths = [resolve_repo_path(item) for item in exclude_raw]

    accepted_targets, raw_targets, raw_total = compute_targets(count)

    try:
        eval_norm, eval_sources = load_exclusion_texts([eval_path])
        exclude_norm, exclude_sources = load_exclusion_texts(exclude_paths)
    except GenerateError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    excluded_all = eval_norm | exclude_norm

    if args.dry_run:
        try:
            plan_base, plan_base_source = resolve_api_base(args.api_base)
            _, plan_key_source = resolve_api_key(args.api_key)
            plan_session_id, plan_session_source = resolve_session_id(args.session_id)
        except GenerateError as exc:
            print(f"ОШИБКА: {exc}", file=sys.stderr)
            return 1
        base_text = plan_base if plan_base else "<не задан>"
        if plan_base and plan_base_source:
            base_text += f" ({plan_base_source})"
        key_text = f"задан ({plan_key_source})" if plan_key_source else "<не задан>"
        sources_summary = eval_sources + exclude_sources
        print("=== DRY RUN: сеть не используется, файлы не создаются ===")
        print(
            f"Модель: {model} (провайдер-специфична); reasoning_effort: {reasoning_effort or '—'}; "
            f"endpoint: {chat_completions_url(plan_base or '<CHAT_API_BASE>')}"
        )
        print(f"Цель: {count} уникальных валидных фраз; базовый запас кандидатов: {raw_total} ({SURPLUS_RATIO:.0%})")
        print(f"Цели по бэндам: {_format_bands(accepted_targets)}")
        print(f"Базовые сырые цели по бэндам: {_format_bands(raw_targets)}")
        print(
            f"Batch size: {batch_size}; max attempts: {max_attempts}; retries: {retries}; "
            f"timeout: {timeout:g} с; temperature: {DEFAULT_TEMPERATURE:g}"
        )
        print(
            f"Потолок стоимости: {max_cost_rub:g} RUB (по usage.cost; "
            "при отсутствии числового cost — предупреждение и остановка)"
        )
        print(
            f"API base (CHAT_API_BASE → API_BASE): {base_text}; "
            f"API key (CHAT_API_KEY → API_KEY): {key_text} (значение скрыто)"
        )
        print(f"Session id (x-opencode-session): {plan_session_id} ({plan_session_source})")
        print(
            "Исключения: "
            + ", ".join(f"{item['path']} ({item['rows']} строк)" for item in sources_summary)
            + f"; всего уникальных нормализованных текстов: {len(excluded_all)} "
            f"(eval: {len(eval_norm)})"
        )
        print("Стили (цель): утверждения 50%, вопросы 25%, восклицания 15%, многоточие 10%")
        print(
            "Диапазоны: 20–115 символов (short 20–34, main 35–80, long 81–115); "
            f"{MIN_WORDS}–{MAX_WORDS} слов; 1–{MAX_SENTENCES} предложения; только кириллица"
        )
        id_width = max(3, len(str(count)))
        print(
            f"Выход: {repo_relative_posix(out_path)}; id long_{1:0{id_width}d}.."
            f"long_{count:0{id_width}d} (id, text, chars, ...)"
        )
        print(f"Отчёт: {repo_relative_posix(report_path)}")
        print("DRY RUN завершён; ничего не записано.")
        return 0

    api_key, key_source = resolve_api_key(args.api_key)
    if not api_key:
        print(
            "ОШИБКА: не задан API-ключ (CHAT_API_KEY или API_KEY).\n"
            "Укажите --api-key, env CHAT_API_KEY/API_KEY или CHAT_API_KEY/API_KEY=... "
            "в репозиторном .env.\n"
            "Без сети и секретов: python -m mita.distil.generate_phrases --dry-run.",
            file=sys.stderr,
        )
        return 1
    try:
        resolved_base, api_base_source = resolve_api_base(args.api_base)
    except GenerateError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    if not resolved_base:
        print(
            "ОШИБКА: не задан API base (CHAT_API_BASE или API_BASE).\n"
            "Укажите --api-base https://host/api/v1, env CHAT_API_BASE/API_BASE или "
            "CHAT_API_BASE/API_BASE=https://host/api/v1 в репозиторном .env.",
            file=sys.stderr,
        )
        return 1
    try:
        session_id, session_source = resolve_session_id(args.session_id)
    except GenerateError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    api_base: str = resolved_base
    secrets: tuple[str, ...] = (api_key,)

    started_at = utc_now_iso()
    pool = PhrasePool(excluded_norm=excluded_all, eval_norm=eval_norm)
    recent_texts: deque[str] = deque(maxlen=RECENT_LIMIT)
    errors: list[str] = []
    warnings: list[str] = []
    band_raw_requested: Counter[str] = Counter()
    usage_totals = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
    }
    cost_values: list[float] = []
    batches_with_cost = 0
    batches_without_cost = 0
    batch_requests = 0
    http_attempts = 0
    parse_failures = 0
    fatal_reason: str | None = None
    cost_warning_emitted = False

    print("=== Генерация фраз Миты (chat API) ===")
    print(f"Endpoint: POST {chat_completions_url(api_base)}")
    print(f"API base: {api_base} ({api_base_source or 'unknown'})")
    print(f"Модель: {model}; reasoning_effort: {reasoning_effort or '—'}")
    print(f"API key: {key_source} (значение скрыто)")
    print(f"Session id: {session_id} ({session_source}) -> {SESSION_HEADER}")
    print(
        f"Цель: {count}; банды: {_format_bands(accepted_targets)}; "
        f"сырой базовый план: {raw_total} ({_format_bands(raw_targets)})"
    )
    print(
        f"Batch size: {batch_size}; max attempts: {max_attempts}; retries: {retries}; "
        f"timeout: {timeout:g} с; потолок: {max_cost_rub:g} RUB"
    )
    print(f"Исключения: eval={len(eval_norm)}, всего норм.={len(excluded_all)}")

    def cost_so_far() -> float | None:
        return round(sum(cost_values), 6) if cost_values else None

    def next_style_counts(n: int) -> dict[str, int]:
        current: Counter[str] = Counter()
        for band in BANDS:
            for record in pool.pools[band]:
                current[str(record["style"])] += 1
        desired_total = pool.valid_total + n
        desired = apportion(desired_total, STYLE_WEIGHTS, STYLES)
        deficits = {style: max(0, desired[style] - current.get(style, 0)) for style in STYLES}
        deficit_sum = sum(deficits.values())
        if deficit_sum <= 0:
            return apportion(n, STYLE_WEIGHTS, STYLES)
        weights = {style: deficits[style] / deficit_sum for style in STYLES}
        return apportion(n, weights, STYLES)

    def run_batch(band: str, n: int) -> None:
        nonlocal batch_requests, http_attempts, parse_failures, fatal_reason
        nonlocal batches_with_cost, batches_without_cost, cost_warning_emitted
        if fatal_reason is not None:
            return
        if http_attempts >= max_attempts:
            fatal_reason = "max_attempts"
            print(f"ОСТАНОВКА: исчерпан --max-attempts={max_attempts}")
            return
        current_cost = cost_so_far()
        if current_cost is not None and current_cost >= max_cost_rub:
            fatal_reason = "cost_cap"
            print(f"ОСТАНОВКА: расход {format_rub(current_cost)} RUB достиг потолка --max-cost-rub={max_cost_rub:g}")
            return
        batch_requests += 1
        theme = THEMES[(seed + batch_requests - 1) % len(THEMES)]
        user_prompt = build_user_prompt(
            band=band,
            n=n,
            theme=theme,
            recent_texts=list(recent_texts),
            style_counts=next_style_counts(n),
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        payload = build_payload(
            model,
            messages,
            n=n,
            seed=seed + batch_requests,
            reasoning_effort=reasoning_effort or None,
        )
        tries_left = max_attempts - http_attempts
        result = request_chat(
            payload,
            api_key,
            secrets,
            timeout,
            retries,
            api_base=api_base,
            session_id=session_id,
            max_tries=tries_left,
        )
        http_attempts += int(result.get("attempts") or 1)
        latency = float(result.get("latency_s") or 0.0)
        if not result["ok"]:
            status = result.get("http_status")
            error = redact(str(result.get("error") or "неизвестная ошибка"), secrets)
            errors.append(f"batch {batch_requests} ({band}, n={n}): {error}")
            del errors[:-50]
            status_txt = f"HTTP {status}" if status is not None else "network"
            print(f"[{batch_requests}] band={band} n={n} ERROR {status_txt}: {short_text(error, 200)}")
            if status in (401, 402):
                fatal_reason = f"http_{status}"
                print(
                    f"ОСТАНОВКА: HTTP {status} — "
                    + ("ключ не принят API." if status == 401 else "недостаточно средств API.")
                )
            else:
                fatal_reason = f"http_{status}" if status is not None else "network_error"
            return

        obj = result["obj"]
        usage = extract_usage(obj if isinstance(obj, dict) else {})
        cost_now: float | None = None
        if usage is not None:
            for key in usage_totals:
                usage_totals[key] += int(usage.get(key) or 0)
            cost_now = usage.get("cost")
            if cost_now is not None:
                cost_values.append(float(cost_now))
                batches_with_cost += 1
            else:
                batches_without_cost += 1
        else:
            batches_without_cost += 1
        if cost_now is None:
            if not cost_warning_emitted:
                cost_warning_emitted = True
                warning = (
                    "API не вернул числовой usage.cost: контроль --max-cost-rub невозможен; "
                    "новые запросы остановлены (stop_reason=cost_unavailable)."
                )
                warnings.append(warning)
                print(f"ПРЕДУПРЕЖДЕНИЕ: {warning}", file=sys.stderr)
            if fatal_reason is None:
                fatal_reason = "cost_unavailable"

        content, content_error = extract_chat_content(obj if isinstance(obj, dict) else {})
        if content_error is not None or content is None:
            parse_failures += 1
            error = redact(content_error or "пустой ответ", secrets)
            errors.append(f"batch {batch_requests} ({band}, n={n}): {error}")
            del errors[:-50]
            print(f"[{batch_requests}] band={band} n={n} PARSE ERROR: {short_text(error, 200)}")
            return

        items, parse_error = parse_phrase_content(content)
        if parse_error is not None or items is None:
            parse_failures += 1
            error = redact(
                f"{parse_error or 'ошибка разбора'}; content={short_text(content, 160)}",
                secrets,
            )
            errors.append(f"batch {batch_requests} ({band}, n={n}): {error}")
            del errors[:-50]
            print(f"[{batch_requests}] band={band} n={n} PARSE ERROR: {short_text(error, 200)}")
            return

        band_raw_requested[band] += len(items)
        rejections_before = sum(pool.rejections.values())
        valid_before = pool.valid_total
        for item in items:
            record, _reason = pool.add(item)
            if record is not None:
                recent_texts.append(str(record["text"]))
        rejected_now = sum(pool.rejections.values()) - rejections_before
        added_band = pool.valid_total - valid_before
        tokens_now = int(usage.get("total_tokens") or 0) if usage is not None else 0
        print(
            f"[{batch_requests}] band={band} n={n} parsed={len(items)} valid+={added_band} "
            f"rejected={rejected_now} tokens={tokens_now} cost={format_rub(cost_now)} RUB "
            f"latency={latency:.1f}s"
        )

    interrupted = False
    try:
        # Фаза 1: базовый сырой план по бэндам.
        for band in BANDS:
            remaining = int(raw_targets.get(band, 0))
            while remaining > 0 and fatal_reason is None:
                n = min(batch_size, remaining)
                run_batch(band, n)
                remaining -= n

        # Фаза 2: добираем дефицит валидных фраз по бэндам (если модель отбраковалась).
        while fatal_reason is None and any(
            len(pool.pools[band]) < int(accepted_targets.get(band, 0)) for band in BANDS
        ):
            deficits = {band: int(accepted_targets.get(band, 0)) - len(pool.pools[band]) for band in BANDS}
            band = max(TOPUP_ORDER, key=lambda name: deficits.get(name, 0))
            deficit = deficits.get(band, 0)
            if deficit <= 0:
                break
            raw_b = band_raw_requested.get(band, 0)
            valid_b = len(pool.pools[band])
            rate = valid_b / raw_b if raw_b > 0 else 0.65
            rate = max(0.35, min(0.95, rate))
            n = min(batch_size, max(1, math.ceil(deficit / rate)))
            run_batch(band, n)
    except KeyboardInterrupt:
        interrupted = True
        if fatal_reason is None:
            fatal_reason = "interrupted"
        print(
            "\nПрервано пользователем (Ctrl+C): новые запросы не запускаются; сохраняю отчёт с достигнутым прогрессом.",
            file=sys.stderr,
        )

    selected, shortfalls = select_final(pool.pools, accepted_targets, count, seed)
    finished_at = utc_now_iso()
    enough = len(selected) == count
    style_targets = apportion(count, STYLE_WEIGHTS, STYLES)
    pool_valid_by_band = {band: len(pool.pools[band]) for band in BANDS}
    if interrupted:
        stop_reason = "interrupted"
    elif enough:
        stop_reason = "ok"
    else:
        stop_reason = fatal_reason or "insufficient_phrases"

    cost_total = cost_so_far()
    summary = build_summary(selected)
    accepted_by_band = {band: sum(1 for row in selected if row["band"] == band) for band in BANDS}
    config = {
        "out": repo_relative_posix(out_path),
        "report": repo_relative_posix(report_path),
        "eval": repo_relative_posix(eval_path),
        "exclude": [repo_relative_posix(path) for path in exclude_paths],
        "count": count,
        "batch_size": batch_size,
        "seed": seed,
        "model": model,
        "reasoning_effort": reasoning_effort or None,
        "api_base": api_base,
        "api_base_source": api_base_source,
        "api_key_source": key_source,
        "session_id": session_id,
        "session_id_source": session_source,
        "session_header": SESSION_HEADER,
        "max_attempts": max_attempts,
        "retries": retries,
        "timeout_s": timeout,
        "max_cost_rub": max_cost_rub,
        "temperature": DEFAULT_TEMPERATURE,
        "surplus_ratio": SURPLUS_RATIO,
        "candidate_target": raw_total,
        "excluded_sources": eval_sources + exclude_sources,
    }
    report: dict[str, Any] = {
        "started_at": started_at,
        "finished_at": finished_at,
        "model": model,
        "session_id": session_id,
        "stop_reason": stop_reason,
        "config": config,
        "counts": {
            "raw_generated": pool.raw_total,
            "valid_unique": pool.valid_total,
            "accepted": len(selected),
            "rejected": sum(pool.rejections.values()),
            "unused_valid": max(0, pool.valid_total - len(selected)),
            "batch_requests": batch_requests,
            "http_attempts": http_attempts,
            "parse_failures": parse_failures,
            "target_by_band": accepted_targets,
            "accepted_by_band": accepted_by_band,
            "pool_valid_by_band": pool_valid_by_band,
            "style_targets": style_targets,
        },
        "rejections": dict(sorted(pool.rejections.items())),
        "band_shortfall": {band: value for band, value in shortfalls.items() if value > 0},
        "stats": summary["stats"],
        "char_histogram": summary["char_histogram"],
        "word_histogram": summary["word_histogram"],
        "length_bands": summary["length_bands"],
        "style_mix": summary["style_mix"],
        "punctuation_mix": summary["punctuation_mix"],
        "usage": {
            **usage_totals,
            "cost_rub": cost_total,
            "cost_available": cost_total is not None,
            "cost_complete": batches_without_cost == 0,
            "batches_with_cost": batches_with_cost,
            "batches_without_cost": batches_without_cost,
            "max_cost_rub": max_cost_rub,
        },
        "cost_rub": cost_total,
        "errors": errors,
        "warnings": warnings,
        "source_file": None,
        "source_sha256": None,
        "source_bytes": None,
    }

    rows: list[dict[str, Any]] = []
    if enough:
        width = max(3, len(str(count)))
        rows = [
            {
                "id": f"long_{index:0{width}d}",
                "text": row["text"],
                "chars": row["chars"],
                "words": row["words"],
                "sentences": row["sentences"],
                "style": row["style"],
                "band": row["band"],
            }
            for index, row in enumerate(selected, start=1)
        ]
        content_text = jsonl_text(rows)
        content_bytes = content_text.encode("utf-8")
        try:
            atomic_write_bytes(out_path, content_bytes)
        except OSError as exc:
            print(f"ОШИБКА: не удалось записать {out_path}: {exc}", file=sys.stderr)
            return 1
        report["source_file"] = repo_relative_posix(out_path)
        report["source_sha256"] = sha256_bytes(content_bytes)
        report["source_bytes"] = len(content_bytes)

    try:
        atomic_write_text(report_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    except OSError as exc:
        print(f"ОШИБКА: не удалось записать отчёт {report_path}: {exc}", file=sys.stderr)
        return 1

    print("")
    print("=== Итог ===")
    summary_rows = [
        ("model", model),
        ("reasoning_effort", reasoning_effort or "—"),
        ("session_id", session_id),
        ("api_key_source", key_source),
        ("api_base_source", api_base_source or "—"),
        ("status", stop_reason),
        ("accepted / target", f"{len(selected)} / {count}"),
        ("raw candidates", str(pool.raw_total)),
        ("valid unique", str(pool.valid_total)),
        ("rejected", str(sum(pool.rejections.values()))),
        ("unused valid", str(max(0, pool.valid_total - len(selected)))),
        ("by band", ", ".join(f"{b}={accepted_by_band[b]}" for b in BANDS)),
        ("targets by band", _format_bands(accepted_targets)),
        ("bands shortfall", _format_bands(shortfalls) if shortfalls else "—"),
        ("batches / http attempts", f"{batch_requests} / {http_attempts}"),
        ("parse failures", str(parse_failures)),
        (
            "tokens (prompt/completion/total)",
            f"{usage_totals['prompt_tokens']}/{usage_totals['completion_tokens']}/{usage_totals['total_tokens']}",
        ),
        ("cost_rub", format_rub(cost_total)),
        ("max_cost_rub", f"{max_cost_rub:g}"),
        (
            "chars min/median/max",
            f"{summary['stats']['chars']['min']}/{summary['stats']['chars']['median']}/{summary['stats']['chars']['max']}",
        ),
        (
            "words min/median/max",
            f"{summary['stats']['words']['min']}/{summary['stats']['words']['median']}/{summary['stats']['words']['max']}",
        ),
        ("styles", ", ".join(f"{k}={v}" for k, v in summary["style_mix"].items())),
        ("source", report["source_file"] or "—"),
        ("sha256", report["source_sha256"] or "—"),
        ("report", repo_relative_posix(report_path)),
        ("started_at", started_at),
        ("finished_at", finished_at),
    ]
    width = max(len(name) for name, _ in summary_rows)
    for name, value in summary_rows:
        print(f"{name:<{width}}  {value}")

    if not enough:
        print(
            f"ОШИБКА: недостаточно валидных уникальных фраз: {len(selected)} < {count} (stop_reason={stop_reason}).",
            file=sys.stderr,
        )
        if fatal_reason in ("http_401", "http_402"):
            return 2
        if interrupted or fatal_reason == "interrupted":
            return 130
        return 1
    if interrupted:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
