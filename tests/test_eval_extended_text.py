"""Characterization tests for the extended evaluation text helpers."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from mita.eval import extended


@pytest.mark.parametrize(
    ("ref_tokens", "hyp_tokens", "expected"),
    [
        ([], [], []),
        ([], ["а", "б"], ["I", "I"]),
        (["а", "б"], [], ["D", "D"]),
        (["а", "б", "в"], ["а", "б", "в"], ["=", "=", "="]),
        (["а", "б", "в"], ["а", "и", "в"], ["=", "S", "="]),
        (["а", "б", "в"], ["а", "в"], ["=", "D", "="]),
        (["а", "б"], ["а", "в", "б"], ["=", "I", "="]),
        (["а", "б"], ["б", "а"], ["S", "S"]),
        (["а", "б", "а"], ["б", "а", "б"], ["I", "=", "=", "D"]),
        (["а", "б", "а", "б"], ["а", "а"], ["=", "D", "=", "D"]),
    ],
)
def test_word_align_ops(ref_tokens: list[str], hyp_tokens: list[str], expected: list[str]) -> None:
    assert extended._word_align(ref_tokens, hyp_tokens) == expected


def test_word_align_is_deterministic_and_does_not_mutate_inputs() -> None:
    ref = ["один", "два", "три"]
    hyp = ["один", "четыре"]
    ref_copy = list(ref)
    hyp_copy = list(hyp)
    first = extended._word_align(ref, hyp)
    second = extended._word_align(ref, hyp)
    assert first == second
    assert ref == ref_copy
    assert hyp == hyp_copy
    assert all(op in {"=", "S", "D", "I"} for op in first)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("", "", 0),
        ("", "абв", 3),
        ("абв", "", 3),
        ("абв", "абв", 0),
        ("абв", "абг", 1),
        ("kitten", "sitting", 3),
        ("ab", "ba", 2),
        ("A", "a", 1),
        ("а б", "аб", 1),
        ("😀", "а", 1),
        ("е\u0301", "ё", 2),
        ("привет", "привет", 0),
        ("привет", "превет", 1),
    ],
)
def test_char_levenshtein_base_cases(a: str, b: str, expected: int) -> None:
    assert extended._char_levenshtein(a, b) == expected


def test_char_levenshtein_is_symmetric_on_sample_pairs() -> None:
    pairs = [
        ("", "abc"),
        ("привет", "превет"),
        ("kitten", "sitting"),
        ("один два", "один"),
        ("ab", "ba"),
    ]
    for a, b in pairs:
        assert extended._char_levenshtein(a, b) == extended._char_levenshtein(b, a)


def test_cer_counts_strips_all_whitespace_and_preserves_shape() -> None:
    counts = extended._cer_counts("  Привет\tмир\n", "привет мир")
    assert counts == {"edits": 1, "ref_chars": 9, "hyp_chars": 9}
    assert list(counts.keys()) == ["edits", "ref_chars", "hyp_chars"]
    assert all(isinstance(value, int) for value in counts.values())

    spaced = extended._cer_counts("а  б", "аб")
    assert spaced == {"edits": 0, "ref_chars": 2, "hyp_chars": 2}

    unicode_space = extended._cer_counts("а\u00a0б", "аб")
    assert unicode_space == {"edits": 0, "ref_chars": 2, "hyp_chars": 2}

    empty = extended._cer_counts("", "")
    assert empty == {"edits": 0, "ref_chars": 0, "hyp_chars": 0}

    only_ref = extended._cer_counts("аб в", "")
    assert only_ref == {"edits": 3, "ref_chars": 3, "hyp_chars": 0}

    only_hyp = extended._cer_counts("", "аб в")
    assert only_hyp == {"edits": 3, "ref_chars": 0, "hyp_chars": 3}


def test_text_flags_empty_and_identical_inputs() -> None:
    assert extended._text_flags("", "", []) == []
    assert extended._text_flags("да да", "да да", []) == []
    assert extended._text_flags("да да да", "да да да", []) == []


def test_text_flags_extra_repetition_exact_shape_and_sorted_words() -> None:
    flags = extended._text_flags("да да", "да да да", [])
    assert flags == [
        {
            "code": "extra_repetition",
            "words": ["да"],
            "hyp_adjacent_repeats": {"да": 2},
            "ref_adjacent_repeats": {"да": 1},
        }
    ]

    flags = extended._text_flags("а а", "б б я я б б", [])
    assert flags == [
        {
            "code": "extra_repetition",
            "words": ["б", "я"],
            "hyp_adjacent_repeats": {"б": 2, "я": 1},
            "ref_adjacent_repeats": {"б": 0, "я": 0},
        }
    ]
    assert list(flags[0]["hyp_adjacent_repeats"]) == ["б", "я"]


def test_text_flags_reference_repeats_do_not_trigger_extra_repetition() -> None:
    assert extended._text_flags("да да да", "да да", []) == []
    flags = extended._text_flags("один два три", "один два", [])
    assert flags == [
        {
            "code": "truncation",
            "reason": "trailing_reference_words_missing",
            "deleted_tail": ["три"],
            "ref_words": 3,
            "hyp_words": 2,
        }
    ]


def test_text_flags_truncation_requires_trailing_deletions() -> None:
    assert extended._text_flags("один два три", "один три", []) == []
    assert extended._text_flags("один два", "один два три", []) == []
    assert extended._text_flags("", "а", []) == []
    assert extended._text_flags("а", "", []) == [
        {
            "code": "truncation",
            "reason": "trailing_reference_words_missing",
            "deleted_tail": ["а"],
            "ref_words": 1,
            "hyp_words": 0,
        }
    ]

    flags = extended._text_flags("а б в г", "а в", [])
    assert flags == [
        {
            "code": "truncation",
            "reason": "trailing_reference_words_missing",
            "deleted_tail": ["г"],
            "ref_words": 4,
            "hyp_words": 2,
        }
    ]


def test_text_flags_generation_flags_filtering_and_order() -> None:
    generation_flags = ["too_fast", "other", "too_short", "too_fast"]
    original = list(generation_flags)
    flags = extended._text_flags("один два", "один два", generation_flags)
    assert generation_flags == original
    assert flags == [
        {"code": "truncation", "reason": "generation_flag:too_fast", "generation_flag": "too_fast"},
        {"code": "truncation", "reason": "generation_flag:too_short", "generation_flag": "too_short"},
        {"code": "truncation", "reason": "generation_flag:too_fast", "generation_flag": "too_fast"},
    ]


def test_text_flags_combined_flag_order() -> None:
    flags = extended._text_flags("а б а б", "а а", ["too_short", "ignored"])
    assert flags == [
        {
            "code": "extra_repetition",
            "words": ["а"],
            "hyp_adjacent_repeats": {"а": 1},
            "ref_adjacent_repeats": {"а": 0},
        },
        {
            "code": "truncation",
            "reason": "trailing_reference_words_missing",
            "deleted_tail": ["б"],
            "ref_words": 4,
            "hyp_words": 2,
        },
        {
            "code": "truncation",
            "reason": "generation_flag:too_short",
            "generation_flag": "too_short",
        },
    ]


def test_text_flags_whitespace_tokenization() -> None:
    flags = extended._text_flags("  один\tдва  ", "один   два", [])
    assert flags == []
    flags = extended._text_flags("один два", "один\nдва\nдва", [])
    assert flags == [
        {
            "code": "extra_repetition",
            "words": ["два"],
            "hyp_adjacent_repeats": {"два": 1},
            "ref_adjacent_repeats": {"два": 0},
        }
    ]


def test_extended_text_reexports_are_identical_to_facade() -> None:
    from mita.eval import extended_text

    assert extended._word_align is extended_text._word_align
    assert extended._text_flags is extended_text._text_flags
    assert extended._char_levenshtein is extended_text._char_levenshtein
    assert extended._cer_counts is extended_text._cer_counts


def test_extended_text_is_stdlib_only_and_independent_of_facade() -> None:
    from mita.eval import extended_text

    source = Path(extended_text.__file__).read_text(encoding="utf-8")
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            if node.module:
                imported.add(node.module.split(".", 1)[0])
    assert imported == {"__future__", "typing"}

    repo_root = Path(__file__).resolve().parents[1]
    script = (
        "import sys; "
        "import mita.eval.extended_text; "
        "assert 'mita.eval.extended' not in sys.modules; "
        "assert 'numpy' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
