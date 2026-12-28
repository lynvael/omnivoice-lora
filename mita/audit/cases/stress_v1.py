"""Version 1 stress dataset: homograph pairs, dictionary stress and markup formats A-E.

The cases are hand-written drafts (``manual_draft`` / ``manually_verified: false``) and
independent of the frozen ``eval/`` assets. All stress marks use Unicode U+0301 placed
right after the stressed vowel. A word with two or more vowels carries exactly one
stress marker (either U+0301 or a written ``ё``); monosyllables carry none.

Markup formats (hypotheses, not claimed model support, see the V2 data-quality plan §4.3):

    A  plain text (no stress markup)
    B  Unicode U+0301 after the stressed vowel of the target word
    C  ``+`` right before the stressed vowel of the target word
    D  uppercase stressed vowel of the target word
    E  full accentuation (``text_stressed``: every multisyllabic word marked)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DATASET_ID = "stress-v1"
ACUTE = "\u0301"
FORMATS = ("A", "B", "C", "D", "E")
FORMAT_DESCRIPTIONS = {
    "A": "plain",
    "B": "unicode_acute_after_vowel",
    "C": "plus_before_vowel",
    "D": "uppercase_stressed_vowel",
    "E": "full_accentuation",
}
VOWELS = "аеёиоуыэюя"
_WORD_RE = re.compile(r"[А-Яа-яЁёA-Za-z]+")
_WORD_EDGE_PUNCT = ".,!?;:—–-«»\"'()…"


def _case(
    case_id: str,
    pool: str,
    text: str,
    text_stressed: str,
    target_word: str,
    target_sense: str,
    expected_stress: str,
    *,
    pair_id: str | None = None,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "pool": pool,
        "pair_id": pair_id,
        "text": text,
        "text_stressed": text_stressed,
        "target_word": target_word,
        "target_occurrence": 1,
        "target_sense": target_sense,
        "expected_stress": expected_stress,
        "annotation_source": "manual_draft",
        "manually_verified": False,
    }


# --------------------------------------------------------------------------- #
#  Built-in draft cases (all manually_verified: false — owner must confirm)
# --------------------------------------------------------------------------- #

def builtin_cases() -> list[dict[str, Any]]:
    """Return fresh copies of the versioned stress-v1 case list."""
    cases: list[dict[str, Any]] = [
        # --- 10 contrastive homograph pairs (§4.2) ---
        _case(
            "hom_dorogoy_a", "homographs", "Мой дорогой друг", "Мой дорого́й друг",
            "дорогой", "обращение, милый", "дорого́й", pair_id="dorogoy",
        ),
        _case(
            "hom_dorogoy_b", "homographs", "Мы шли лесной дорогой", "Мы шли лесно́й доро́гой",
            "дорогой", "путь, творительный падеж от «дорога»", "доро́гой", pair_id="dorogoy",
        ),
        _case(
            "hom_zamok_a", "homographs", "Старинный замок", "Стари́нный за́мок",
            "замок", "строение, крепость", "за́мок", pair_id="zamok",
        ),
        _case(
            "hom_zamok_b", "homographs", "Закрытый замок", "Закры́тый замо́к",
            "замок", "запор, устройство", "замо́к", pair_id="zamok",
        ),
        _case(
            "hom_muka_a", "homographs", "Пшеничная мука", "Пшени́чная мука́",
            "мука", "продукт, порошок из зерна", "мука́", pair_id="muka",
        ),
        _case(
            "hom_muka_b", "homographs", "Какая же это мука", "Кака́я же э́то му́ка",
            "мука", "страдание, мучение", "му́ка", pair_id="muka",
        ),
        _case(
            "hom_stoit_a", "homographs", "Он стоит у окна", "Он стои́т у окна́",
            "стоит", "находится, стоит", "стои́т", pair_id="stoit",
        ),
        _case(
            "hom_stoit_b", "homographs", "Сколько это стоит?", "Ско́лько э́то сто́ит?",
            "стоит", "цена, стоимость", "сто́ит", pair_id="stoit",
        ),
        _case(
            "hom_plachu_a", "homographs", "Я плачу от счастья", "Я пла́чу от сча́стья",
            "плачу", "плакать", "пла́чу", pair_id="plachu",
        ),
        _case(
            "hom_plachu_b", "homographs", "Я плачу за покупки", "Я плачу́ за поку́пки",
            "плачу", "платить", "плачу́", pair_id="plachu",
        ),
        _case(
            "hom_uzhe_a", "homographs", "Я уже дома", "Я уже́ до́ма",
            "уже", "наречие «уже»", "уже́", pair_id="uzhe",
        ),
        _case(
            "hom_uzhe_b", "homographs", "Коридор стал уже", "Коридо́р стал у́же",
            "уже", "сравнительная степень «узкий»", "у́же", pair_id="uzhe",
        ),
        _case(
            "hom_ruki_a", "homographs", "Мои руки", "Мои́ ру́ки",
            "руки", "кисти рук, именительный падеж мн.", "ру́ки", pair_id="ruki",
        ),
        _case(
            "hom_ruki_b", "homographs", "Не хватает руки", "Не хвата́ет руки́",
            "руки", "родительный падеж ед. от «рука»", "руки́", pair_id="ruki",
        ),
        _case(
            "hom_atlas_a", "homographs", "Географический атлас", "Географи́ческий а́тлас",
            "атлас", "сборник карт", "а́тлас", pair_id="atlas",
        ),
        _case(
            "hom_atlas_b", "homographs", "Шёлковый атлас", "Шёлковый атла́с",
            "атлас", "ткань", "атла́с", pair_id="atlas",
        ),
        _case(
            "hom_strelki_a", "homographs", "Часовые стрелки", "Часовы́е стре́лки",
            "стрелки", "стрелки часов, именительный падеж мн.", "стре́лки", pair_id="strelki",
        ),
        _case(
            "hom_strelki_b", "homographs", "Опытные стрелки", "О́пытные стрелки́",
            "стрелки", "стрелки-люди, именительный падеж мн.", "стрелки́", pair_id="strelki",
        ),
        _case(
            "hom_propast_a", "homographs", "Глубокая пропасть", "Глубо́кая про́пасть",
            "пропасть", "обрыв, бездна", "про́пасть", pair_id="propast",
        ),
        _case(
            "hom_propast_b", "homographs", "Может пропасть", "Мо́жет пропа́сть",
            "пропасть", "исчезнуть", "пропа́сть", pair_id="propast",
        ),
        # --- «дорогой» by sense (§7, additional contexts) ---
        _case(
            "hom_dorogoy_c", "homographs", "Ну что, дорогой, соскучился?", "Ну что, дорого́й, соску́чился?",
            "дорогой", "обращение", "дорого́й", pair_id="dorogoy",
        ),
        _case(
            "hom_dorogoy_d", "homographs", "Это слишком дорогой подарок", "Э́то сли́шком дорого́й пода́рок",
            "дорогой", "высокая цена, стоимость", "дорого́й", pair_id="dorogoy",
        ),
        _case(
            "hom_dorogoy_e", "homographs", "Ты какой дорогой сюда пришёл?", "Ты како́й доро́гой сюда́ пришёл?",
            "дорогой", "путь, творительный падеж от «дорога»", "доро́гой", pair_id="dorogoy",
        ),
        _case(
            "hom_dorogoy_f", "homographs", "Давай вернёмся короткой дорогой", "Дава́й вернёмся коро́ткой доро́гой",
            "дорогой", "путь, творительный падеж от «дорога»", "доро́гой", pair_id="dorogoy",
        ),
        # --- dictionary stress (§4.2 task 1) ---
        _case(
            "dic_krasivee", "stress", "Этот вид ещё красивее", "Э́тот вид ещё краси́вее",
            "красивее", "сравнительная степень «красивый»", "краси́вее",
        ),
        _case(
            "dic_zvonit", "stress", "Он звонит каждое утро", "Он звони́т ка́ждое у́тро",
            "звонит", "глагол «звонить»", "звони́т",
        ),
        _case(
            "dic_balovat", "stress", "Не надо баловать ребёнка", "Не на́до балова́ть ребёнка",
            "баловать", "глагол «баловать»", "балова́ть",
        ),
        _case(
            "dic_dogovor", "stress", "Мы подписали договор", "Мы подписа́ли догово́р",
            "договор", "документ, соглашение", "догово́р",
        ),
        _case(
            "dic_katalog", "stress", "Открой каталог товаров", "Откро́й катало́г това́ров",
            "каталог", "перечень, справочник", "катало́г",
        ),
        _case(
            "dic_oblegchit", "stress", "Это поможет облегчить боль", "Э́то помо́жет облегчи́ть боль",
            "облегчить", "глагол «облегчить»", "облегчи́ть",
        ),
        _case(
            "dic_torty", "stress", "Мама любит торты", "Ма́ма лю́бит то́рты",
            "торты", "множественное число «торт»", "то́рты",
        ),
        _case(
            "dic_kvartal", "stress", "Новый квартал города", "Но́вый кварта́л го́рода",
            "квартал", "часть города", "кварта́л",
        ),
        _case(
            "dic_obespechenie", "stress", "Полное обеспечение безопасности", "По́лное обеспе́чение безопа́сности",
            "обеспечение", "снабжение, поддержка", "обеспе́чение",
        ),
        _case(
            "dic_sredstva", "stress", "Все средства уже потрачены", "Все сре́дства уже́ потра́чены",
            "средства", "деньги, ресурсы, мн. ч.", "сре́дства",
        ),
        _case(
            "dic_shchavel", "stress", "Сорвали щавель на грядке", "Сорва́ли щаве́ль на гря́дке",
            "щавель", "растение", "щаве́ль",
        ),
        _case(
            "dic_zhalyuzi", "stress", "Повесили новые жалюзи", "Пове́сили но́вые жалюзи́",
            "жалюзи", "оконные шторы", "жалюзи́",
        ),
    ]
    return cases


REQUIRED_CASE_FIELDS = (
    "case_id",
    "pool",
    "text",
    "text_stressed",
    "target_word",
    "target_sense",
    "expected_stress",
)


# --------------------------------------------------------------------------- #
#  Stress helpers
# --------------------------------------------------------------------------- #

def _is_vowel(char: str) -> bool:
    return char.lower() in VOWELS


def _strip_accents(text: str) -> str:
    return text.replace(ACUTE, "")


def analyze_expected_stress(expected_stress: str) -> dict[str, Any]:
    """Locate the stressed vowel inside ``expected_stress``.

    Returns ``{"plain", "stressed_char_index", "vowel_index", "stressed_vowel", "mode"}``.
    ``stressed_char_index`` is an index into ``plain``; ``vowel_index`` is the 0-based
    ordinal among vowels of ``plain``. Raises ``ValueError`` if the mark is invalid.
    """
    if not isinstance(expected_stress, str) or not expected_stress:
        raise ValueError("expected_stress must be a non-empty string")
    plain_chars: list[str] = []
    stressed_index: int | None = None
    acute_count = expected_stress.count(ACUTE)
    for char in expected_stress:
        if char == ACUTE:
            if not plain_chars or stressed_index is not None:
                raise ValueError(f"invalid stress mark placement in {expected_stress!r}")
            stressed_index = len(plain_chars) - 1
        else:
            plain_chars.append(char)
    if acute_count > 1:
        raise ValueError(f"multiple stress marks in {expected_stress!r}")
    plain = "".join(plain_chars)
    mode = "acute"
    if stressed_index is None:
        yo_indexes = [index for index, char in enumerate(plain) if char.lower() == "ё"]
        if len(yo_indexes) == 1:
            stressed_index = yo_indexes[0]
            mode = "yo"
        else:
            raise ValueError(f"expected_stress has no stress mark: {expected_stress!r}")
    stressed_vowel = plain[stressed_index]
    if not _is_vowel(stressed_vowel):
        raise ValueError(f"stress mark is not on a vowel in {expected_stress!r}")
    vowel_index = sum(1 for char in plain[:stressed_index] if _is_vowel(char))
    return {
        "plain": plain,
        "stressed_char_index": stressed_index,
        "vowel_index": vowel_index,
        "stressed_vowel": stressed_vowel.lower(),
        "mode": mode,
    }


def validate_text_stress(text: str, text_stressed: str) -> None:
    """Check that ``text_stressed`` accents every multisyllabic word of ``text`` exactly once."""
    if _strip_accents(text_stressed) != text:
        raise ValueError("text_stressed must equal text with U+0301 marks added")
    words = [token for token in text.split() if _WORD_RE.search(token)]
    stressed_words = [token for token in text_stressed.split() if _WORD_RE.search(token)]
    if len(words) != len(stressed_words):
        raise ValueError("text_stressed token count differs from text")
    for plain_token, marked_token in zip(words, stressed_words, strict=True):
        plain_clean = _strip_accents(plain_token).strip(_WORD_EDGE_PUNCT)
        marked_clean = marked_token.strip(_WORD_EDGE_PUNCT)
        if _strip_accents(marked_clean) != plain_clean:
            raise ValueError(f"word mismatch in text_stressed: {plain_token!r} vs {marked_token!r}")
        vowel_count = sum(1 for char in plain_clean if _is_vowel(char))
        acute_count = marked_clean.count(ACUTE)
        yo_count = sum(1 for char in _strip_accents(marked_clean) if char.lower() == "ё")
        if acute_count > 1:
            raise ValueError(f"multiple accent marks in word {marked_token!r}")
        if vowel_count >= 2:
            if acute_count + yo_count != 1:
                raise ValueError(
                    f"word {marked_token!r} must carry exactly one stress marker "
                    f"(acute or ё), got acute={acute_count}, yo={yo_count}"
                )
            # an acute mark must directly follow a vowel
            for index, char in enumerate(marked_token):
                if char == ACUTE and (index == 0 or not _is_vowel(marked_token[index - 1])):
                    raise ValueError(f"accent mark does not follow a vowel in {marked_token!r}")
        elif acute_count != 0:
            raise ValueError(f"monosyllable {marked_token!r} must not carry an acute mark")


def _find_target_span(case: dict[str, Any]) -> re.Match[str]:
    target = case["target_word"]
    occurrence = int(case.get("target_occurrence", 1))
    if occurrence < 1:
        raise ValueError(f"{case['case_id']}: target_occurrence must be >= 1")
    matches = [
        match for match in _WORD_RE.finditer(case["text"])
        if match.group(0).casefold() == target.casefold()
    ]
    if len(matches) < occurrence:
        raise ValueError(f"{case['case_id']}: target word {target!r} not found ({occurrence} occurrence)")
    return matches[occurrence - 1]


def validate_case(case: dict[str, Any]) -> None:
    """Validate one stress case; raises ``ValueError`` with a readable reason."""
    if not isinstance(case, dict):
        raise ValueError("case must be a JSON object")
    for field in REQUIRED_CASE_FIELDS:
        if not isinstance(case.get(field), str) or not case[field].strip():
            raise ValueError(f"case field {field!r} must be a non-empty string: {case.get('case_id')!r}")
    if case["pool"] not in ("homographs", "stress"):
        raise ValueError(f"{case['case_id']}: invalid pool {case['pool']!r}")
    if not isinstance(case.get("manually_verified"), bool):
        raise ValueError(f"{case['case_id']}: manually_verified must be a boolean")
    if not isinstance(case.get("annotation_source"), str) or not case["annotation_source"].strip():
        raise ValueError(f"{case['case_id']}: annotation_source must be a non-empty string")
    analysis = analyze_expected_stress(case["expected_stress"])
    if analysis["plain"].casefold() != case["target_word"].casefold():
        raise ValueError(
            f"{case['case_id']}: expected_stress plain form {analysis['plain']!r} "
            f"does not match target_word {case['target_word']!r}"
        )
    validate_text_stress(case["text"], case["text_stressed"])
    _find_target_span(case)
    build_formats(case)


def validate_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    for case in cases:
        validate_case(case)
        case_id = case["case_id"]
        if case_id in seen:
            raise ValueError(f"duplicate case_id: {case_id}")
        seen.add(case_id)
    if not cases:
        raise ValueError("case list is empty")
    return cases


def build_formats(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the A-E markup format variants for one validated case."""
    match = _find_target_span(case)
    analysis = analyze_expected_stress(case["expected_stress"])
    word = match.group(0)
    if word.casefold() != analysis["plain"].casefold():
        raise ValueError(f"{case['case_id']}: target word mismatch for format generation")
    stressed_word_index: int | None = None
    vowel_ordinal = 0
    for index, char in enumerate(word):
        if _is_vowel(char):
            if vowel_ordinal == analysis["vowel_index"]:
                stressed_word_index = index
                break
            vowel_ordinal += 1
    if stressed_word_index is None:
        raise ValueError(f"{case['case_id']}: stressed vowel index out of range")
    absolute_index = match.start() + stressed_word_index
    text = case["text"]

    inputs: dict[str, str] = {
        "A": text,
        "B": text[: absolute_index + 1] + ACUTE + text[absolute_index + 1 :],
        "C": text[:absolute_index] + "+" + text[absolute_index:],
        "D": text[:absolute_index] + text[absolute_index].upper() + text[absolute_index + 1 :],
        "E": case["text_stressed"],
    }
    formats = []
    for fmt in FORMATS:
        api_input = inputs[fmt]
        formats.append(
            {
                "format": fmt,
                "description": FORMAT_DESCRIPTIONS[fmt],
                # Expected effective text at the model text path (no normalization is applied
                # by the server: model.generate(normalize_text=False) leaves input verbatim).
                "annotated_text": api_input,
                "api_input": api_input,
            }
        )
    return formats


def expand_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return case rows with ``formats`` attached, for ``cases.jsonl``."""
    expanded = []
    for case in cases:
        row = dict(case)
        row["formats"] = build_formats(case)
        expanded.append(row)
    return expanded


def load_cases_file(path: str | Path) -> list[dict[str, Any]]:
    """Load case rows from a JSONL file (accepts canonical and §7-ish field names)."""
    cases: list[dict[str, Any]] = []
    source = Path(path)
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read cases file {source}: {exc}") from exc
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{source}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"{source}:{line_no}: expected a JSON object")
        case = {
            "case_id": raw.get("case_id", raw.get("phrase_id")),
            "pool": raw.get("pool", "stress"),
            "pair_id": raw.get("pair_id"),
            "text": raw.get("text"),
            "text_stressed": raw.get("text_stressed", raw.get("full_stress")),
            "target_word": raw.get("target_word"),
            "target_occurrence": raw.get("target_occurrence", 1),
            "target_sense": raw.get("target_sense"),
            "expected_stress": raw.get("expected_stress", raw.get("target_stress")),
            "annotation_source": raw.get("annotation_source", "manual_draft"),
            "manually_verified": raw.get("manually_verified", raw.get("stress_verified", False)),
        }
        validate_case(case)
        cases.append(case)
    if not cases:
        raise ValueError(f"cases file has no rows: {source}")
    return validate_cases(cases)


# --------------------------------------------------------------------------- #
#  RUAccent comparison (manual expectation stays authoritative)
# --------------------------------------------------------------------------- #

_RUACCENT_TOKEN_RE = re.compile(r"[А-Яа-яЁёA-Za-z+]+")


def _fold(word: str) -> str:
    return word.casefold().replace("ё", "е")


def _stress_mark_after(plain: str, char_index: int) -> str:
    return plain[: char_index + 1] + ACUTE + plain[char_index + 1 :]


def compare_ruaccent_output(
    annotated: Any,
    text: str,
    target_word: str,
    expected_stress: str,
    target_occurrence: int = 1,
) -> dict[str, Any]:
    """Compare RUAccent ``+``-marked output against the manual expected stress.

    Returns ``{"status", "matched", "reason", "expected", "observed", "observed_stress"}``
    where ``status`` is one of ``matched``, ``mismatch``, ``unmarked``, ``not_found``,
    ``invalid``.
    """
    expected = analyze_expected_stress(expected_stress)
    result: dict[str, Any] = {
        "status": "not_found",
        "matched": None,
        "reason": None,
        "expected": {
            "stress": expected_stress,
            "stressed_vowel": expected["stressed_vowel"],
            "vowel_index": expected["vowel_index"],
        },
        "observed": None,
        "observed_stress": None,
    }
    if not isinstance(annotated, str):
        result["status"] = "invalid"
        result["reason"] = "annotated output is not a string"
        return result
    tokens = [m.group(0) for m in _RUACCENT_TOKEN_RE.finditer(annotated)]
    matching = [token for token in tokens if _fold(token.replace("+", "")) == _fold(target_word)]
    # Prefer the token matching the requested occurrence in the plain text.
    plain_matching = [
        m.group(0) for m in _WORD_RE.finditer(text)
        if _fold(m.group(0)) == _fold(target_word)
    ]
    if len(plain_matching) < target_occurrence:
        result["status"] = "invalid"
        result["reason"] = "target occurrence missing in source text"
        return result
    if len(matching) < target_occurrence:
        result["reason"] = "target token not present in annotated output"
        return result
    token = matching[target_occurrence - 1]
    if token.count("+") == 0:
        plain = token
        result["status"] = "unmarked"
        result["reason"] = "no '+' stress marker on target token"
        result["observed"] = {
            "token": token,
            "stressed_vowel": None,
            "vowel_index": None,
        }
        return result
    if token.count("+") > 1:
        result["status"] = "invalid"
        result["reason"] = "multiple '+' markers on target token"
        return result
    plain_chars: list[str] = []
    stressed_index: int | None = None
    pending = False
    for char in token:
        if char == "+":
            if pending:
                result["status"] = "invalid"
                result["reason"] = "duplicate '+' before a character"
                return result
            pending = True
            continue
        if pending:
            stressed_index = len(plain_chars)
            pending = False
        plain_chars.append(char)
    if pending or stressed_index is None:
        result["status"] = "invalid"
        result["reason"] = "'+' is not followed by a character"
        return result
    plain = "".join(plain_chars)
    if not _is_vowel(plain[stressed_index]):
        result["status"] = "invalid"
        result["reason"] = "'+' is not placed before a vowel"
        return result
    vowel_index = sum(1 for char in plain[:stressed_index] if _is_vowel(char))
    observed_stress = _stress_mark_after(plain, stressed_index)
    result["observed"] = {
        "token": token,
        "stressed_vowel": plain[stressed_index].lower(),
        "vowel_index": vowel_index,
    }
    result["observed_stress"] = observed_stress
    matched = vowel_index == expected["vowel_index"] and (
        plain[stressed_index].lower() == expected["stressed_vowel"]
    )
    result["status"] = "matched" if matched else "mismatch"
    result["matched"] = matched
    if not matched:
        result["reason"] = "observed stress differs from expected_stress"
    return result
