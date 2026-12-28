"""Text metrics and flags for extended evaluation."""

from __future__ import annotations

from typing import Any


def _word_align(ref_tokens: list[str], hyp_tokens: list[str]) -> list[str]:
    """Single deterministic word alignment; returns ops '=' / 'S' / 'D' / 'I'."""
    m, n = len(ref_tokens), len(hyp_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        ref_i = ref_tokens[i - 1]
        for j in range(1, n + 1):
            if ref_i == hyp_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j - 1], dp[i - 1][j], dp[i][j - 1])
    ops: list[str] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref_tokens[i - 1] == hyp_tokens[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops.append("=")
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append("S")
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append("D")
            i -= 1
        else:
            ops.append("I")
            j -= 1
    ops.reverse()
    return ops


def _text_flags(ref: str, hyp: str, generation_flags: list[str]) -> list[dict[str, Any]]:
    flags: list[dict[str, Any]] = []
    ref_tokens = ref.split()
    hyp_tokens = hyp.split()

    def _adjacent_counts(tokens: list[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for idx in range(len(tokens) - 1):
            if tokens[idx] == tokens[idx + 1]:
                counts[tokens[idx]] = counts.get(tokens[idx], 0) + 1
        return counts

    ref_rep = _adjacent_counts(ref_tokens)
    hyp_rep = _adjacent_counts(hyp_tokens)
    extra_words = sorted(word for word, count in hyp_rep.items() if count > ref_rep.get(word, 0))
    if extra_words:
        flags.append(
            {
                "code": "extra_repetition",
                "words": extra_words,
                "hyp_adjacent_repeats": {w: hyp_rep[w] for w in extra_words},
                "ref_adjacent_repeats": {w: ref_rep.get(w, 0) for w in extra_words},
            }
        )

    if ref_tokens and len(hyp_tokens) < len(ref_tokens):
        ops = _word_align(ref_tokens, hyp_tokens)
        trailing_deletions = 0
        for op in reversed(ops):
            if op != "D":
                break
            trailing_deletions += 1
        if trailing_deletions > 0:
            flags.append(
                {
                    "code": "truncation",
                    "reason": "trailing_reference_words_missing",
                    "deleted_tail": ref_tokens[len(ref_tokens) - trailing_deletions :],
                    "ref_words": len(ref_tokens),
                    "hyp_words": len(hyp_tokens),
                }
            )

    for gen_flag in generation_flags:
        if gen_flag in ("too_fast", "too_short"):
            flags.append(
                {
                    "code": "truncation",
                    "reason": f"generation_flag:{gen_flag}",
                    "generation_flag": gen_flag,
                }
            )
    return flags


def _char_levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def _cer_counts(ref: str, hyp: str) -> dict[str, int]:
    ref_nospace = "".join(ref.split())
    hyp_nospace = "".join(hyp.split())
    return {
        "edits": _char_levenshtein(ref_nospace, hyp_nospace),
        "ref_chars": len(ref_nospace),
        "hyp_chars": len(hyp_nospace),
    }
