"""Text-only linguistic statistics (raw metrics) and their threshold evaluation."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any

from mita.audit.config import TEXT_ALGO_VERSION
from mita.audit.schema import make_check, make_error, make_flag

COMBINING_ACUTE = "\u0301"

# Homographs from docs/omnivoice-mita-v2-data-quality.md section 4.2.
HOMOGRAPH_READINGS: dict[str, list[dict[str, str]]] = {
    "дорогой": [
        {"stress": "дорого́й", "gloss": "dear or expensive"},
        {"stress": "доро́гой", "gloss": "by road (instrumental of дорога)"},
    ],
    "замок": [
        {"stress": "за́мок", "gloss": "castle"},
        {"stress": "замо́к", "gloss": "lock"},
    ],
    "мука": [
        {"stress": "мука́", "gloss": "flour"},
        {"stress": "му́ка", "gloss": "torment"},
    ],
    "стоит": [
        {"stress": "стои́т", "gloss": "stands/costs (3sg of стоять)"},
        {"stress": "сто́ит", "gloss": "is worth (3sg of стоить)"},
    ],
    "плачу": [
        {"stress": "пла́чу", "gloss": "I cry"},
        {"stress": "плачу́", "gloss": "I pay"},
    ],
    "уже": [
        {"stress": "уже́", "gloss": "already"},
        {"stress": "у́же", "gloss": "narrower"},
    ],
    "руки": [
        {"stress": "ру́ки", "gloss": "hands (nominative plural)"},
        {"stress": "руки́", "gloss": "hand (genitive singular)"},
    ],
    "атлас": [
        {"stress": "а́тлас", "gloss": "atlas"},
        {"stress": "атла́с", "gloss": "satin"},
    ],
    "стрелки": [
        {"stress": "стре́лки", "gloss": "arrows / clock hands"},
        {"stress": "стрелки́", "gloss": "shooters (genitive singular or plural)"},
    ],
    "пропасть": [
        {"stress": "про́пасть", "gloss": "abyss"},
        {"stress": "пропа́сть", "gloss": "to vanish"},
    ],
}
DOROGOY_SENSE_KEYS = ("address", "cost", "path", "unknown")

NAME_DICT = frozenset({
    "александр", "алексей", "анастасия", "андрей", "анна", "антон", "аня", "артем", "артём",
    "борис", "вадим", "валентина", "валерий", "ваня", "василий", "вера", "виктор", "виктория",
    "владимир", "владислав", "вова", "галина", "дарья", "даша", "денис", "дима", "дмитрий",
    "евгений", "екатерина", "елена", "елизавета", "жанна", "иван", "игорь", "илья", "инна",
    "ирина", "катя", "кирилл", "коля", "константин", "ксения", "лариса", "лена", "леонид",
    "людмила", "максим", "марина", "мария", "марк", "маша", "мита", "михаил", "миша",
    "надежда", "настя", "наталья", "никита", "николай", "олег", "ольга", "оля", "павел",
    "петр", "пётр", "полина", "роман", "саша", "светлана", "сергей", "софия", "станислав",
    "степан", "татьяна", "тимур", "юлия", "юрий", "яна", "ярослав",
})

_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё\u0301]+(?:[-'][0-9A-Za-zА-Яа-яЁё\u0301]+)*")
_DOTTED_ABBR_RE = re.compile(r"(?:[A-Za-zА-Яа-яЁё]\.){2,}")
_UPPER_ABBR_RE = re.compile(r"[A-ZА-ЯЁ]{2,}")

_ADDRESS_WORDS = frozenset({"мой", "моя", "милый", "милая", "родной", "родная", "любимый", "любимая"})
_COST_WORDS = frozenset({
    "подарок", "подарки", "стоит", "стоят", "слишком", "цена", "цены", "дорого", "купил",
    "купила", "купили", "деньги", "рублей", "долларов", "евро", "дешево", "дешёвый",
})
_PATH_WORDS = frozenset({
    "шёл", "шел", "шла", "шли", "пришёл", "пришел", "пришла", "пришли", "идти", "иду",
    "ехать", "ехали", "дорога", "дороге", "дорогу", "лесной", "короткой", "длинной",
    "прямой", "путь", "пути", "улицей", "тропой", "шоссе",
})


def strip_accents(text: str) -> str:
    return unicodedata.normalize("NFC", text).replace(COMBINING_ACUTE, "")


def _comparison_key(token: str) -> str:
    return strip_accents(token).lower().replace("ё", "е")


def _classify_dorogoy(context: list[str], index: int) -> str:
    window = [context[i] for i in range(max(0, index - 2), min(len(context), index + 3)) if i != index]
    matches: list[str] = []
    if any(word in _ADDRESS_WORDS for word in window):
        matches.append("address")
    if any(word in _COST_WORDS for word in window):
        matches.append("cost")
    if any(word in _PATH_WORDS for word in window):
        matches.append("path")
    if len(matches) == 1:
        return matches[0]
    return "unknown"


def tokenize_words(text: str) -> list[str]:
    """Lowercased word forms preserving ё and combining acute stress marks."""
    result: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        token = match.group(0)
        if any(ch.isalpha() for ch in token):
            result.append(token.lower())
    return result


def _is_sentence_start(text: str, start: int) -> bool:
    before = text[:start].rstrip(" \t\r\n\"'«»()[]")
    if not before:
        return True
    return before[-1] in ".!?…\n:—–-"


def analyze_text(text: str) -> dict[str, Any]:
    """Compute threshold-independent text metrics; preserves ё and U+0301."""
    char_count = len(text)
    letter_count = sum(1 for ch in text if ch.isalpha())
    nonspace_char_count = sum(1 for ch in text if not ch.isspace())
    yo_count = sum(1 for ch in text if ch in ("ё", "Ё"))
    acute_count = text.count(COMBINING_ACUTE)

    matches = list(_TOKEN_RE.finditer(text))
    tokens = [match.group(0) for match in matches]
    lower_tokens = [token.lower() for token in tokens]
    word_tokens = [token for token in tokens if any(ch.isalpha() for ch in token)]
    word_lower = [token.lower() for token in word_tokens]

    number_tokens: list[str] = []
    for token in tokens:
        if any(ch.isdigit() for ch in token):
            number_tokens.append(token)

    upper_abbrs = [token for token in tokens if _UPPER_ABBR_RE.fullmatch(strip_accents(token))]
    dotted_abbrs = [match.group(0) for match in _DOTTED_ABBR_RE.finditer(text)]
    abbreviations = upper_abbrs + dotted_abbrs

    sentence_starts = [_is_sentence_start(text, match.start()) for match in matches]
    names: list[str] = []
    for token, _lower, sentence_start in zip(tokens, lower_tokens, sentence_starts, strict=True):
        if not any(ch.isalpha() for ch in token):
            continue
        base = _comparison_key(token)
        if base in NAME_DICT:
            names.append(base)
            continue
        if (
            not sentence_start
            and token[:1].isupper()
            and not _UPPER_ABBR_RE.fullmatch(strip_accents(token))
            and not any(ch.isdigit() for ch in token)
        ):
            names.append(base)

    # Adjacent repeated words (run length >= 2).
    repeated: list[dict[str, Any]] = []
    comparison_words = [_comparison_key(token) for token in word_tokens]
    index = 0
    while index < len(comparison_words):
        run_end = index + 1
        while run_end < len(comparison_words) and comparison_words[run_end] == comparison_words[index]:
            run_end += 1
        run_length = run_end - index
        if run_length >= 2 and len(word_lower[index]) >= 2:
            repeated.append({
                "word": word_lower[index],
                "word_index": index,
                "count": run_length,
            })
        index = run_end

    # Homographs with explicit stress or context heuristics; unknown is explicit.
    homograph_senses: dict[str, Counter[str]] = {
        word: Counter() for word in HOMOGRAPH_READINGS
    }
    comparison_words_lower = [_comparison_key(token) for token in word_tokens]
    for pos, token in enumerate(word_lower):
        base = _comparison_key(token)
        if base not in HOMOGRAPH_READINGS:
            continue
        if base == "дорогой":
            sense = _classify_dorogoy(comparison_words_lower, pos)
            if sense == "unknown" and COMBINING_ACUTE in token:
                normalized_token = unicodedata.normalize("NFC", token).lower()
                path_stress = next(
                    reading["stress"]
                    for reading in HOMOGRAPH_READINGS[base]
                    if reading["gloss"].startswith("by road")
                )
                if unicodedata.normalize("NFC", path_stress).lower() == normalized_token:
                    sense = "path"
            homograph_senses[base][sense] += 1
            continue
        sense = "unknown"
        if COMBINING_ACUTE in token:
            normalized_token = unicodedata.normalize("NFC", token).lower()
            for reading in HOMOGRAPH_READINGS[base]:
                if unicodedata.normalize("NFC", reading["stress"]).lower() == normalized_token:
                    sense = reading["stress"]
                    break
        homograph_senses[base][sense] += 1

    homographs: list[dict[str, Any]] = []
    for word in sorted(homograph_senses):
        senses = homograph_senses[word]
        if senses:
            homographs.append({
                "word": word,
                "count": int(sum(senses.values())),
                "senses": dict(sorted(senses.items())),
            })

    odd_counts: Counter[str] = Counter()
    for ch in text:
        category = unicodedata.category(ch)
        if category in {"Cc", "Cf", "Cs", "Co", "Cn"} and ch not in ("\t", "\n", "\r"):
            odd_counts[f"U+{ord(ch):04X}"] += 1

    is_question = "?" in text
    ends_with_question = bool(re.search(r"\?\s*[»\"')\]]*\s*$", text))
    exclamation_count = text.count("!")
    ellipsis_count = text.count("…") + len(re.findall(r"\.\.\.", text))

    word_count = len(word_tokens)
    if is_question:
        utterance_type = "question"
    elif word_count <= 4:
        utterance_type = "short_answer"
    else:
        utterance_type = "narrative"

    latin_token_count = sum(1 for token in tokens if re.search(r"[A-Za-z]", token))

    return {
        "algo_version": TEXT_ALGO_VERSION,
        "char_count": char_count,
        "letter_count": letter_count,
        "nonspace_char_count": nonspace_char_count,
        "word_count": word_count,
        "unique_word_count": len(set(word_lower)),
        "yo_count": yo_count,
        "has_yo": yo_count > 0,
        "combining_acute_count": acute_count,
        "has_combining_acute": acute_count > 0,
        "number_token_count": len(number_tokens),
        "numbers": number_tokens[:20],
        "abbreviation_count": len(abbreviations),
        "abbreviations": abbreviations[:20],
        "is_question": is_question,
        "ends_with_question": ends_with_question,
        "exclamation_count": exclamation_count,
        "ellipsis_count": ellipsis_count,
        "utterance_type": utterance_type,
        "names": names,
        "homographs": homographs,
        "repeated_words": repeated,
        "odd_chars": [
            {"codepoint": codepoint, "count": count} for codepoint, count in sorted(odd_counts.items())
        ],
        "latin_token_count": latin_token_count,
        "speech_rate_cps": None,
    }


def empty_text_metrics() -> dict[str, Any]:
    metrics = analyze_text("")
    metrics["word_count"] = None
    return metrics


def attach_speech_rate(text_metrics: dict[str, Any], duration_s: float | None) -> float | None:
    """Compute chars/second from text metrics and clip duration; None if unavailable."""
    if duration_s is None or duration_s <= 0:
        text_metrics["speech_rate_cps"] = None
        return None
    nonspace = text_metrics.get("nonspace_char_count")
    if not isinstance(nonspace, (int, float)) or nonspace <= 0:
        text_metrics["speech_rate_cps"] = None
        return None
    rate = round(float(nonspace) / float(duration_s), 3)
    text_metrics["speech_rate_cps"] = rate
    return rate


def evaluate_text(
    clip: dict[str, Any],
    metrics: dict[str, Any] | None,
    thresholds: dict[str, float],
    duration_s: float | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, str]]]:
    """Evaluate text metrics and thresholds; returns (check, flags, errors)."""
    flags: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    text = clip.get("text")
    if not isinstance(text, str) or not text.strip():
        errors.append(make_error("empty_text", "clip text is missing or empty", "text"))
        return make_check("error", reason="clip text is missing or empty", metrics=metrics), flags, errors
    if metrics is None:
        errors.append(make_error("no_text_metrics", "text metrics are unavailable", "text"))
        return make_check("error", reason="text metrics are unavailable", metrics=metrics), flags, errors

    duration = duration_s if duration_s is not None and duration_s > 0 else 0.0
    span_start, span_end = 0.0, round(float(duration or clip.get("duration_manifest_s") or 0.0), 6)

    min_repeat = int(thresholds["repeated_word_adjacent"])
    for item in metrics.get("repeated_words") or []:
        count = int(item.get("count", 0))
        if count < min_repeat:
            continue
        flags.append(make_flag(
            check="text",
            code="repeated_word_adjacent",
            severity="medium",
            start_s=span_start,
            end_s=span_end,
            metric="repeated_word_run",
            value=float(count),
            unit="occurrences",
            threshold_id="repeated_word_adjacent",
            threshold_value=float(min_repeat),
            reason=f"adjacent word repetition: {item.get('word')!r} x{count}",
            details={"word": item.get("word"), "word_index": item.get("word_index"), "count": count},
        ))

    odd_chars = metrics.get("odd_chars") or []
    if odd_chars:
        total = sum(int(item.get("count", 0)) for item in odd_chars)
        flags.append(make_flag(
            check="text",
            code="odd_character",
            severity="low",
            start_s=span_start,
            end_s=span_end,
            metric="odd_char_count",
            value=float(total),
            unit="chars",
            reason="text contains control/format/unusual characters",
            details={"codepoints": odd_chars[:10]},
        ))

    char_count = int(metrics.get("char_count") or 0)
    if char_count > int(thresholds["text_long_chars"]):
        flags.append(make_flag(
            check="text",
            code="text_too_long",
            severity="low",
            start_s=span_start,
            end_s=span_end,
            metric="char_count",
            value=float(char_count),
            unit="chars",
            threshold_id="text_long_chars",
            threshold_value=float(thresholds["text_long_chars"]),
            reason=f"text length {char_count} chars exceeds {int(thresholds['text_long_chars'])}",
        ))

    if flags:
        return make_check("suspect", reason="; ".join(item["code"] for item in flags), metrics=metrics), flags, errors
    return make_check("ok", reason=None, metrics=metrics), flags, errors


def aggregate_text_statistics(
    clips: list[dict[str, Any]],
    text_metrics_by_clip: dict[str, dict[str, Any] | None],
) -> dict[str, Any]:
    """Aggregate linguistic coverage statistics for report.md."""
    word_counter: Counter[str] = Counter()
    utterance_types: Counter[str] = Counter()
    names: Counter[str] = Counter()
    homographs: dict[str, Counter[str]] = {word: Counter() for word in HOMOGRAPH_READINGS}
    totals = {
        "clips_with_text": 0,
        "word_tokens": 0,
        "clips_with_yo": 0,
        "yo_occurrences": 0,
        "clips_with_combining_acute": 0,
        "combining_acute_occurrences": 0,
        "number_tokens": 0,
        "abbreviation_tokens": 0,
        "questions": 0,
        "clips_with_odd_chars": 0,
        "clips_with_repeated_words": 0,
        "latin_tokens": 0,
    }
    for clip in clips:
        text = clip.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        totals["clips_with_text"] += 1
        for form in tokenize_words(text):
            word_counter[form] += 1
        metrics = text_metrics_by_clip.get(clip["clip_id"])
        if not metrics:
            continue
        totals["word_tokens"] += int(metrics.get("word_count") or 0)
        if metrics.get("has_yo"):
            totals["clips_with_yo"] += 1
        totals["yo_occurrences"] += int(metrics.get("yo_count") or 0)
        if metrics.get("has_combining_acute"):
            totals["clips_with_combining_acute"] += 1
        totals["combining_acute_occurrences"] += int(metrics.get("combining_acute_count") or 0)
        totals["number_tokens"] += int(metrics.get("number_token_count") or 0)
        totals["abbreviation_tokens"] += int(metrics.get("abbreviation_count") or 0)
        if metrics.get("is_question"):
            totals["questions"] += 1
        if metrics.get("odd_chars"):
            totals["clips_with_odd_chars"] += 1
        if metrics.get("repeated_words"):
            totals["clips_with_repeated_words"] += 1
        totals["latin_tokens"] += int(metrics.get("latin_token_count") or 0)
        utterance_types[str(metrics.get("utterance_type"))] += 1
        for name in metrics.get("names") or []:
            names[name] += 1
        for entry in metrics.get("homographs") or []:
            word = entry.get("word")
            if word in homographs:
                for sense, count in (entry.get("senses") or {}).items():
                    homographs[word][sense] += int(count)

    dorogoy = homographs.get("дорогой", Counter())
    return {
        "totals": totals,
        "unique_word_forms": len(word_counter),
        "top_word_forms": [[form, count] for form, count in word_counter.most_common(25)],
        "utterance_types": dict(sorted(utterance_types.items())),
        "names": dict(names.most_common(30)),
        "homographs": {
            word: {
                "count": int(sum(senses.values())),
                "senses": dict(sorted(senses.items())),
            }
            for word, senses in sorted(homographs.items())
            if senses
        },
        "dorogoy_senses": {key: int(dorogoy.get(key, 0)) for key in DOROGOY_SENSE_KEYS},
    }
