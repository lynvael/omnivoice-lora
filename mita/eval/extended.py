r"""Extended additive evaluation CLI (measure + compare) for eval V2 runs.

Everything here is additive: the frozen eval assets and the existing run_eval
pipeline are read-only inputs.  Both commands are dry-run by default; `--write`
creates a brand new output directory outside the frozen/data trees.

    python -m mita.eval.extended measure \
        --audio-dir artifacts/runs/eval/audio/<variant> --result artifacts/runs/eval/results/<variant>.json \
        --phrases eval/phrases.jsonl --out artifacts/runs/eval/<name> [--write]

    python -m mita.eval.extended compare \
        --runs artifacts/runs/eval/<run> [artifacts/runs/eval/<run> ...] \
        --baseline <variant> --out artifacts/runs/eval/<comparison> [--write]

Measure validates one variant/seed render (generation_meta.json + <id>.wav +
wer.per_phrase / sim.per_phrase from run_eval), computes CER micro (no spaces
over the normalized ref/hyp), WER parts, repetition/truncation flags, SIM p05,
optional audio metrics/embeddings from mita.eval.extended_audio.AudioMetrics,
and optional V2 dev profile centroids (source=game / source=teacher kept
separately).  Compare requires strictly comparable sets (identical phrase ids,
seeds, measurement configuration and profile inputs) and reports paired deltas,
per-metric summaries, seed variability, normalized-embedding cosine
consistency, profile distances and timestamp problems.  There is no single
ranking/score; missing values stay N/A (null), never 0.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import numbers
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mita import paths  # noqa: E402
from mita.eval import identity as eval_identity  # noqa: E402

SCHEMA_VERSION = 1
MEASURE_KIND = "eval_extended_measure"
COMPARE_KIND = "eval_extended_compare"
PROFILES_KIND = "eval_extended_profiles"
ROOT = paths.repo_root()
FROZEN_ROOTS = (paths.eval_root(), paths.inputs_root())
ALLOWED_PROFILE_SOURCES = ("game", "teacher")
PROFILE_SPLIT = "dev"
TIMESTAMP_KEYS = ("start_s", "end_s", "time_s")
DURATION_KEYS = ("duration_s", "audio_duration_s", "dur_s", "duration")
CORE_PHRASE_METRICS = (
    "wer_pct",
    "cer_pct",
    "sim_best",
    "sim_centroid",
    "speech_rate_wps",
    "speech_rate_hyp_wps",
    "speech_rate_cps",
)
STATUS_KINDS = ("unavailable", "error", "not_applicable")
DEFAULT_BASE_MODEL_ID = "k2-fsa/OmniVoice"
DEFAULT_PRECISION = 6


class ExtendedError(RuntimeError):
    """Invalid input, failed validation, or refused output target."""


# ---------------------------------------------------------------------------
# small utilities


def _reject_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant {token!r}")


def _read_json(path: Path, label: str) -> Any:
    if not path.is_file():
        raise ExtendedError(f"{label} not found: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ExtendedError(f"cannot read {label} {path}: {exc}") from exc
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ExtendedError(f"{label} is not valid JSON ({path}): {exc}") from exc


def _read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ExtendedError(f"{label} not found: {path}")
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ExtendedError(f"cannot read {label} {path}: {exc}") from exc
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line, parse_constant=_reject_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ExtendedError(f"{label} {path} line {lineno}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ExtendedError(f"{label} {path} line {lineno}: expected a JSON object")
        rows.append(obj)
    return rows


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(_json_safe(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, numbers.Real):
        return True
    item = getattr(value, "item", None)
    if callable(item):
        try:
            scalar = item()
        except Exception:
            return False
        return isinstance(scalar, numbers.Real) and not isinstance(scalar, bool)
    return False


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _round_or_none(value: Any, digits: int = DEFAULT_PRECISION) -> float | None:
    if not _is_number(value):
        return None
    fval = float(value)
    if not math.isfinite(fval):
        return None
    return round(fval, digits)


def _pct_or_none(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return _round_or_none(100.0 * numerator / denominator)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _json_safe(item())
        except Exception:
            pass
    return str(value)


def _json_dumps(obj: Any) -> str:
    return json.dumps(_json_safe(obj), ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _jsonl_dumps(rows: list[dict[str, Any]]) -> str:
    lines = [json.dumps(_json_safe(row), ensure_ascii=False, separators=(",", ":"), allow_nan=False) for row in rows]
    return "\n".join(lines) + "\n"


def _now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _ensure_new_out_dir(out: Path) -> Path:
    resolved = out.resolve()
    for root in FROZEN_ROOTS:
        root_resolved = Path(root).resolve()
        if resolved == root_resolved or root_resolved in resolved.parents:
            raise ExtendedError(f"refusing output directory inside frozen/data tree: {out}")
    if out.exists():
        raise ExtendedError(f"output directory must be new (already exists): {out}")
    return out


def _write_outputs(out: Path, files: dict[str, bytes]) -> None:
    _ensure_new_out_dir(out)
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ExtendedError(f"output directory must be new (already exists): {out}") from exc
    for name, data in files.items():
        (out / name).write_bytes(data)


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("percentile of empty list")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _stats(values: list[Any], digits: int = DEFAULT_PRECISION) -> dict[str, Any]:
    clean = [float(v) for v in values if _is_number(v) and math.isfinite(float(v))]
    missing = len(values) - len(clean)
    if not clean:
        return {
            "n": 0,
            "missing": missing,
            "mean": None,
            "p05": None,
            "p50": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    ordered = sorted(clean)
    return {
        "n": len(clean),
        "missing": missing,
        "mean": round(sum(clean) / len(clean), digits),
        "p05": round(_percentile(ordered, 5.0), digits),
        "p50": round(_percentile(ordered, 50.0), digits),
        "p95": round(_percentile(ordered, 95.0), digits),
        "min": round(ordered[0], digits),
        "max": round(ordered[-1], digits),
    }


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


# ---------------------------------------------------------------------------
# text metrics and flags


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


# ---------------------------------------------------------------------------
# audio measurement wrapper


def _load_audio_metrics_class() -> Any:
    try:
        from mita.eval.extended_audio import AudioMetrics
    except Exception as exc:
        raise ExtendedError(
            f"cannot import mita.eval.extended_audio.AudioMetrics: {type(exc).__name__}: {exc}"
        ) from exc
    if not callable(AudioMetrics):
        raise ExtendedError("mita.eval.extended_audio.AudioMetrics is not callable")
    return AudioMetrics


def _optional_path(value: str | None) -> Path | None:
    return Path(value) if value else None


def _audio_metadata(metrics_obj: Any) -> dict[str, Any]:
    try:
        metadata = metrics_obj.metadata()
    except Exception as exc:
        raise ExtendedError(f"AudioMetrics.metadata() failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ExtendedError("AudioMetrics.metadata() must return a dict")
    return _json_safe(metadata)


def _measure_audio_file(
    metrics_obj: Any, path: Path
) -> tuple[dict[str, float | None], list[dict], list[str], list[float] | None]:
    try:
        raw = metrics_obj.measure(path)
    except Exception as exc:
        return {}, [], [f"measure_exception: {type(exc).__name__}: {exc}"], None
    if not isinstance(raw, tuple) or len(raw) != 4:
        return {}, [], [f"measure_contract_error: expected 4-tuple, got {type(raw).__name__}"], None
    metrics_raw, flags_raw, errors_raw, embedding_raw = raw
    errors: list[str] = []
    metrics: dict[str, float | None] = {}
    if not isinstance(metrics_raw, dict):
        errors.append("measure_contract_error: metrics is not a dict")
    else:
        for key, value in metrics_raw.items():
            if not isinstance(key, str):
                errors.append(f"invalid_metric_key: {key!r}")
                continue
            if value is None:
                metrics[key] = None
            elif _is_number(value):
                fval = float(value)
                if math.isfinite(fval):
                    metrics[key] = fval
                else:
                    metrics[key] = None
                    errors.append(f"non_finite_metric: {key}")
            else:
                metrics[key] = None
                errors.append(f"invalid_metric_value: {key}")
    flags: list[dict] = []
    if not isinstance(flags_raw, list):
        errors.append("measure_contract_error: flags is not a list")
    else:
        for idx, flag in enumerate(flags_raw):
            if not isinstance(flag, dict):
                errors.append(f"invalid_flag[{idx}]: not a dict")
                continue
            flags.append(_json_safe(flag))
    if isinstance(errors_raw, list):
        errors.extend(str(item) for item in errors_raw)
    else:
        errors.append("measure_contract_error: errors is not a list")
    embedding: list[float] | None = None
    if embedding_raw is not None:
        if not isinstance(embedding_raw, (list, tuple)):
            errors.append("invalid_embedding: not a list")
        else:
            try:
                values = [float(x) for x in embedding_raw]
            except (TypeError, ValueError):
                values = None
                errors.append("invalid_embedding: non-numeric")
            if values is not None:
                if not values:
                    errors.append("invalid_embedding: empty")
                elif not all(math.isfinite(x) for x in values):
                    errors.append("invalid_embedding: non-finite")
                else:
                    norm = math.sqrt(sum(x * x for x in values))
                    if norm <= 0.0:
                        errors.append("invalid_embedding: zero_norm")
                    else:
                        embedding = [x / norm for x in values]
    return metrics, flags, errors, embedding


def _metric_duration(metrics: dict[str, Any]) -> float | None:
    for key in DURATION_KEYS:
        value = metrics.get(key)
        if _is_number(value) and math.isfinite(float(value)) and float(value) > 0:
            return float(value)
    for key, value in metrics.items():
        if "duration" in key and _is_number(value) and math.isfinite(float(value)) and float(value) > 0:
            return float(value)
    return None


def _words_per_second(words: int, duration_s: float | None) -> float | None:
    if duration_s is None or not math.isfinite(duration_s) or duration_s <= 0.0:
        return None
    return _round_or_none(float(words) / float(duration_s))


def _error_kinds(errors: list[Any]) -> dict[str, int]:
    kinds = {kind: 0 for kind in STATUS_KINDS}
    kinds["other"] = 0
    for item in errors:
        prefix = item.split(":", 1)[0] if isinstance(item, str) else ""
        if prefix in STATUS_KINDS:
            kinds[prefix] += 1
        else:
            kinds["other"] += 1
    return kinds


def _sum_error_kinds(rows: list[dict[str, Any]]) -> dict[str, int]:
    totals = {kind: 0 for kind in STATUS_KINDS}
    totals["other"] = 0
    for row in rows:
        kinds = row.get("error_kinds")
        if not isinstance(kinds, dict):
            kinds = _error_kinds(row.get("errors", []))
        for key in totals:
            value = kinds.get(key, 0)
            if _is_int(value):
                totals[key] += value
    return totals


def _entry_duration(metrics: dict[str, Any], wer_entry: dict[str, Any]) -> float | None:
    duration = _metric_duration(metrics)
    if duration is not None:
        return duration
    fallback = wer_entry.get("duration_s")
    if _is_number(fallback) and math.isfinite(float(fallback)) and float(fallback) > 0:
        return float(fallback)
    return None


def _validate_flag_timestamps(flags: list[dict], duration_s: float | None) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for idx, flag in enumerate(flags):
        if not isinstance(flag, dict):
            continue
        code = flag.get("code") or flag.get("name") or flag.get("type")
        for key in TIMESTAMP_KEYS:
            if key not in flag or flag[key] is None:
                continue
            raw = flag[key]
            if not _is_number(raw) or not math.isfinite(float(raw)):
                issues.append(
                    {
                        "flag_index": idx,
                        "flag_code": code,
                        "field": key,
                        "reason": "not_finite_number",
                        "value": _json_safe(raw),
                    }
                )
                continue
            value = float(raw)
            if value < 0.0:
                issues.append(
                    {
                        "flag_index": idx,
                        "flag_code": code,
                        "field": key,
                        "reason": "negative_timestamp",
                        "value": round(value, 6),
                    }
                )
            if duration_s is not None and value > duration_s + 0.05:
                issues.append(
                    {
                        "flag_index": idx,
                        "flag_code": code,
                        "field": key,
                        "reason": "beyond_duration",
                        "value": round(value, 6),
                        "duration_s": round(duration_s, 6),
                    }
                )
        start_raw, end_raw = flag.get("start_s"), flag.get("end_s")
        if (
            _is_number(start_raw)
            and _is_number(end_raw)
            and math.isfinite(float(start_raw))
            and math.isfinite(float(end_raw))
            and float(end_raw) < float(start_raw)
        ):
            issues.append(
                {
                    "flag_index": idx,
                    "flag_code": code,
                    "field": "end_s",
                    "reason": "end_before_start",
                    "start_s": round(float(start_raw), 6),
                    "end_s": round(float(end_raw), 6),
                }
            )
    return issues


# ---------------------------------------------------------------------------
# measure input validation


def _validate_result_identity(result: dict[str, Any], result_path: Path) -> dict[str, Any] | None:
    if "evaluation_identity" not in result:
        return None
    identity = result["evaluation_identity"]
    problems = eval_identity.validate_identity_block(identity)
    if problems:
        raise ExtendedError(
            f"result JSON evaluation_identity is invalid ({result_path}): " + "; ".join(problems)
        )
    generation = result.get("generation")
    if not isinstance(generation, dict):
        raise ExtendedError(
            f"result JSON evaluation_identity cannot be verified ({result_path}): "
            "result.generation must be an object"
        )
    try:
        generation_problems = eval_identity.validate_identity_against_generation(identity, generation)
    except eval_identity.IdentityError as exc:
        generation_problems = [str(exc)]
    if generation_problems:
        raise ExtendedError(
            f"result JSON evaluation_identity contradicts result.generation ({result_path}): "
            + "; ".join(generation_problems)
        )
    return identity


def _validate_measure_inputs(args: argparse.Namespace) -> dict[str, Any]:
    audio_dir = Path(args.audio_dir)
    if not audio_dir.is_dir():
        raise ExtendedError(f"audio dir not found: {audio_dir}")
    result_path = Path(args.result)
    result = _read_json(result_path, "result JSON")
    if not isinstance(result, dict):
        raise ExtendedError(f"result JSON must be an object: {result_path}")
    evaluation_identity = _validate_result_identity(result, result_path)
    meta_path = audio_dir / "generation_meta.json"
    meta = _read_json(meta_path, "generation_meta.json")
    if not isinstance(meta, dict):
        raise ExtendedError(f"generation_meta.json must be an object: {meta_path}")

    phrases_path = Path(args.phrases)
    phrase_rows = _read_jsonl(phrases_path, "phrases JSONL")
    if not phrase_rows:
        raise ExtendedError(f"phrases JSONL has no rows: {phrases_path}")
    all_ids: list[str] = []
    seen_all: set[str] = set()
    for lineno, row in enumerate(phrase_rows, start=1):
        pid = row.get("id")
        if not isinstance(pid, str) or not pid:
            raise ExtendedError(f"phrases row {lineno}: missing/invalid id")
        if pid in seen_all:
            raise ExtendedError(f"phrases row {lineno}: duplicate id {pid!r}")
        seen_all.add(pid)
        all_ids.append(pid)
    phrases_sha = _sha256_file(phrases_path)

    variant = result.get("variant")
    if not isinstance(variant, str) or not variant:
        raise ExtendedError("result JSON: missing/invalid variant")
    seed_base = result.get("seed")
    if not _is_int(seed_base) or seed_base < 0:
        raise ExtendedError("result JSON: missing/invalid seed")
    limit = result.get("limit")
    if limit is not None:
        if not _is_int(limit) or limit < 0:
            raise ExtendedError("result JSON: invalid limit")
    if isinstance(limit, int) and limit > 0:
        if limit > len(phrase_rows):
            raise ExtendedError(f"result limit {limit} exceeds phrases count {len(phrase_rows)}")
        expected_ids = all_ids[:limit]
    else:
        expected_ids = all_ids
    if not expected_ids:
        raise ExtendedError("no phrases to measure")

    meta_seed = meta.get("seed")
    if not _is_int(meta_seed) or meta_seed != seed_base:
        raise ExtendedError(f"seed mismatch: generation_meta.seed={meta_seed!r} result.seed={seed_base!r}")
    meta_sha = meta.get("phrases_sha256")
    if meta_sha != phrases_sha:
        raise ExtendedError(f"phrases sha mismatch in generation_meta: {meta_sha!r} != {phrases_sha!r}")
    result_sha = result.get("phrases_sha256")
    if result_sha != phrases_sha:
        raise ExtendedError(f"phrases sha mismatch in result: {result_sha!r} != {phrases_sha!r}")

    n_phrases = result.get("n_phrases")
    if not _is_int(n_phrases) or n_phrases != len(expected_ids):
        raise ExtendedError(f"result n_phrases={n_phrases!r} != expected {len(expected_ids)}")
    if "n_phrases" in meta and meta.get("n_phrases") != len(expected_ids):
        raise ExtendedError(f"generation_meta n_phrases={meta.get('n_phrases')!r} != {len(expected_ids)}")

    result_instruct = result.get("instruct")
    meta_instruct = meta.get("instruct")
    if not isinstance(meta_instruct, str) or not meta_instruct:
        raise ExtendedError("generation_meta.instruct missing/invalid")
    if result_instruct != meta_instruct:
        raise ExtendedError(f"instruct mismatch: result={result_instruct!r} meta={meta_instruct!r}")
    for key in ("lora_adapter", "model", "base_model"):
        if key in result and result.get(key) != meta.get(key):
            raise ExtendedError(f"{key} mismatch: result={result.get(key)!r} meta={meta.get(key)!r}")
    params = meta.get("params")
    if not isinstance(params, dict):
        raise ExtendedError("generation_meta.params missing/invalid")
    if not _is_int(params.get("num_step")) or params.get("num_step") <= 0:
        raise ExtendedError("generation_meta.params.num_step missing/invalid")
    for key in ("guidance_scale", "t_shift"):
        if not _is_number(params.get(key)):
            raise ExtendedError(f"generation_meta.params.{key} missing/invalid")
    if "sampling_rate" in meta and (not _is_int(meta.get("sampling_rate")) or meta.get("sampling_rate") <= 0):
        raise ExtendedError("generation_meta.sampling_rate missing/invalid")

    meta_per_phrase = meta.get("per_phrase")
    if not isinstance(meta_per_phrase, list):
        raise ExtendedError("generation_meta.per_phrase missing/invalid")
    meta_by_id: dict[str, dict] = {}
    for entry in meta_per_phrase:
        if not isinstance(entry, dict):
            raise ExtendedError("generation_meta.per_phrase entry is not an object")
        pid = entry.get("id")
        if not isinstance(pid, str) or not pid:
            raise ExtendedError("generation_meta.per_phrase entry missing id")
        if pid in meta_by_id:
            raise ExtendedError(f"generation_meta.per_phrase duplicate id {pid!r}")
        meta_by_id[pid] = entry
    if set(meta_by_id) != set(expected_ids):
        missing = sorted(set(expected_ids) - set(meta_by_id))
        extra = sorted(set(meta_by_id) - set(expected_ids))
        raise ExtendedError(f"generation_meta id set mismatch: missing={missing} extra={extra}")

    expected_seeds: dict[str, int] = {}
    wav_sha: dict[str, str] = {}
    wav_ids = {p.stem for p in audio_dir.glob("*.wav") if p.is_file()}
    missing_wavs = sorted(set(expected_ids) - wav_ids)
    extra_wavs = sorted(wav_ids - set(expected_ids))
    if missing_wavs or extra_wavs:
        raise ExtendedError(f"wav set mismatch in {audio_dir}: missing={missing_wavs} extra={extra_wavs}")
    for idx, pid in enumerate(expected_ids):
        entry = meta_by_id[pid]
        expected_seed = seed_base * 1000 + idx
        entry_seed = entry.get("seed")
        if not _is_int(entry_seed) or entry_seed != expected_seed:
            raise ExtendedError(f"seed mismatch for {pid}: meta {entry_seed!r} != expected {expected_seed}")
        expected_seeds[pid] = expected_seed
        recorded_sha = entry.get("wav_sha256")
        if not isinstance(recorded_sha, str) or not recorded_sha:
            raise ExtendedError(f"generation_meta.per_phrase[{pid}] missing wav_sha256")
        wav_path = audio_dir / f"{pid}.wav"
        actual_sha = _sha256_file(wav_path)
        if actual_sha != recorded_sha:
            raise ExtendedError(f"wav sha mismatch for {pid}: meta {recorded_sha!r} != disk {actual_sha!r}")
        recorded_bytes = entry.get("wav_bytes")
        if recorded_bytes is not None and recorded_bytes != wav_path.stat().st_size:
            disk_bytes = wav_path.stat().st_size
            raise ExtendedError(f"wav bytes mismatch for {pid}: meta {recorded_bytes!r} != disk {disk_bytes}")
        wav_sha[pid] = actual_sha

    generation = result.get("generation")
    if generation is not None:
        if not isinstance(generation, dict):
            raise ExtendedError("result.generation must be an object")
        generation_keys = (
            "seed",
            "phrases_sha256",
            "instruct",
            "lora_adapter",
            "model",
            "base_model",
            "params",
            "sampling_rate",
            "adapter_sha256",
            "adapter_path_resolved",
            "adapter_bytes",
            "model_sha256",
            "model_bytes",
            "base_model_sha256",
            "base_model_bytes",
        )
        for key in generation_keys:
            if key in generation or key in meta:
                if generation.get(key) != meta.get(key):
                    raise ExtendedError(f"result.generation.{key} mismatch with generation_meta.json")
        gen_per = generation.get("per_phrase")
        if gen_per is not None:
            if not isinstance(gen_per, list):
                raise ExtendedError("result.generation.per_phrase must be a list")
            gen_by_id = {p.get("id"): p for p in gen_per if isinstance(p, dict)}
            if set(gen_by_id) != set(expected_ids):
                raise ExtendedError("result.generation.per_phrase id set mismatch")
            for pid in expected_ids:
                if gen_by_id[pid].get("seed") != expected_seeds[pid]:
                    raise ExtendedError(f"result.generation seed mismatch for {pid}")
                if gen_by_id[pid].get("wav_sha256") != wav_sha[pid]:
                    raise ExtendedError(f"result.generation wav_sha256 mismatch for {pid}")

    def _per_phrase_map(container: Any, label: str, validate) -> dict[str, dict]:
        if not isinstance(container, dict):
            raise ExtendedError(f"result.{label} missing/invalid")
        if "phrases_sha256" in container and container.get("phrases_sha256") != phrases_sha:
            raise ExtendedError(f"result.{label}.phrases_sha256 mismatch")
        if "variant" in container and container.get("variant") != variant:
            raise ExtendedError(f"result.{label}.variant mismatch")
        rows = container.get("per_phrase")
        if not isinstance(rows, list):
            raise ExtendedError(f"result.{label}.per_phrase missing/invalid")
        mapping: dict[str, dict] = {}
        for entry in rows:
            if not isinstance(entry, dict):
                raise ExtendedError(f"result.{label}.per_phrase entry is not an object")
            pid = entry.get("id")
            if not isinstance(pid, str) or not pid:
                raise ExtendedError(f"result.{label}.per_phrase entry missing id")
            if pid in mapping:
                raise ExtendedError(f"result.{label}.per_phrase duplicate id {pid!r}")
            validate(entry, label)
            mapping[pid] = entry
        if set(mapping) != set(expected_ids):
            missing = sorted(set(expected_ids) - set(mapping))
            extra = sorted(set(mapping) - set(expected_ids))
            raise ExtendedError(f"result.{label}.per_phrase id set mismatch: missing={missing} extra={extra}")
        return mapping

    def _validate_wer_row(entry: dict, label: str) -> None:
        for field in ("ref", "hyp"):
            if not isinstance(entry.get(field), str):
                raise ExtendedError(f"result.{label} entry {entry.get('id')!r}: {field} must be a string")
        for field in ("S", "D", "I", "ref_words"):
            if not _is_int(entry.get(field)) or entry.get(field) < 0:
                raise ExtendedError(f"result.{label} entry {entry.get('id')!r}: invalid {field}")
        if "wer_pct" in entry and entry["wer_pct"] is not None and not _is_number(entry["wer_pct"]):
            raise ExtendedError(f"result.{label} entry {entry.get('id')!r}: invalid wer_pct")
        if "duration_s" in entry and entry["duration_s"] is not None and not _is_number(entry["duration_s"]):
            raise ExtendedError(f"result.{label} entry {entry.get('id')!r}: invalid duration_s")

    def _validate_sim_row(entry: dict, label: str) -> None:
        for field in ("sim_best", "sim_centroid"):
            value = entry.get(field)
            if value is not None and not _is_number(value):
                raise ExtendedError(f"result.{label} entry {entry.get('id')!r}: invalid {field}")

    wer_by_id = _per_phrase_map(result.get("wer"), "wer", _validate_wer_row)
    sim_by_id = _per_phrase_map(result.get("sim"), "sim", _validate_sim_row)
    sim_refs_recorded = _recorded_sim_refs(result)

    refs_info: dict[str, Any] | None = None
    if args.refs:
        refs_info = _validate_refs(Path(args.refs), result)

    warnings: list[str] = []
    if "sampling_rate" not in meta:
        warnings.append("legacy generation_meta without sampling_rate; recorded as null (not assumed)")
    if refs_info:
        warnings.extend(refs_info.get("warnings", []))

    return {
        "audio_dir": audio_dir,
        "result_path": result_path,
        "result_sha": _sha256_file(result_path),
        "result": result,
        "evaluation_identity": evaluation_identity,
        "meta": meta,
        "meta_path": meta_path,
        "phrases_path": phrases_path,
        "phrases_sha": phrases_sha,
        "phrase_rows": phrase_rows,
        "expected_ids": expected_ids,
        "expected_seeds": expected_seeds,
        "wav_sha": wav_sha,
        "variant": variant,
        "seed": seed_base,
        "wer_by_id": wer_by_id,
        "sim_by_id": sim_by_id,
        "sim_refs_recorded": sim_refs_recorded,
        "refs_info": refs_info,
        "warnings": warnings,
    }


def _recorded_sim_refs(result: dict) -> dict[str, Any] | None:
    sim = result.get("sim")
    if not isinstance(sim, dict):
        return None
    refs = sim.get("refs")
    if refs is None:
        return None
    if not isinstance(refs, dict):
        raise ExtendedError("result.sim.refs must be an object")
    n = refs.get("n")
    if n is not None and (not _is_int(n) or n < 0):
        raise ExtendedError("result.sim.refs.n must be a non-negative integer")
    refs_sha = refs.get("refs_sha256")
    sim_refs_sha = refs.get("sim_refs_sha256")
    for key, value in (("refs_sha256", refs_sha), ("sim_refs_sha256", sim_refs_sha)):
        if value is not None and (not isinstance(value, str) or not value):
            raise ExtendedError(f"result.sim.refs.{key} must be a non-empty string when present")
    return {"n": n, "refs_sha256": refs_sha, "sim_refs_sha256": sim_refs_sha}


def _validate_refs(refs_path: Path, result: dict) -> dict[str, Any]:
    if not refs_path.is_file():
        raise ExtendedError(f"refs JSON not found: {refs_path}")
    refs_doc = _read_json(refs_path, "refs JSON")
    if not isinstance(refs_doc, dict):
        raise ExtendedError(f"refs JSON must be an object: {refs_path}")
    file_sha = _sha256_file(refs_path)
    sim = result.get("sim")
    recorded = sim.get("refs") if isinstance(sim, dict) else None
    if not isinstance(recorded, dict):
        raise ExtendedError("--refs given but result has no sim.refs block to verify against")
    rec_file = recorded.get("sim_refs_sha256")
    rec_content = recorded.get("refs_sha256")
    if rec_file is None and rec_content is None:
        raise ExtendedError("result sim.refs has no refs hash to verify")
    warnings: list[str] = []
    if rec_file is not None and rec_file != file_sha:
        raise ExtendedError(f"refs file sha256 mismatch: result {rec_file!r} != disk {file_sha!r}")
    content_verified: bool | None = None
    if rec_content is not None:
        refs_list = refs_doc.get("refs")
        if not isinstance(refs_list, list):
            warnings.append("refs content sha not verified: refs JSON has no refs list")
        else:
            entries: list[tuple[str, Path]] = []
            available = True
            for item in refs_list:
                audio_path = item.get("audio_path") if isinstance(item, dict) else None
                if not isinstance(audio_path, str) or not audio_path:
                    available = False
                    break
                path_obj = paths.resolve_artifact_file(audio_path)
                if not path_obj.is_file():
                    available = False
                    break
                entries.append((audio_path, path_obj))
            if not available or not entries:
                warnings.append("refs content sha not verified: reference audio files unavailable")
            else:
                h = hashlib.sha256()
                for audio_path, path_obj in sorted(entries, key=lambda pair: pair[0]):
                    fsha = _sha256_file(path_obj)
                    h.update(f"{audio_path}\n{fsha}\n".encode())
                computed = h.hexdigest()
                if computed != rec_content:
                    raise ExtendedError(
                        f"refs content sha256 mismatch: result {rec_content!r} != computed {computed!r}"
                    )
                content_verified = True
    return {
        "path": str(refs_path),
        "sha256": file_sha,
        "sim_refs_sha256_recorded": rec_file,
        "refs_sha256_recorded": rec_content,
        "file_verified": rec_file is not None,
        "content_verified": content_verified,
        "warnings": warnings,
    }


def _find_sha_field(row: dict[str, Any], label: str) -> str:
    for key in ("wav_sha256", "audio_sha256", "sha256"):
        value = row.get(key)
        if isinstance(value, str) and value:
            return value
    raise ExtendedError(f"{label}: missing sha field (wav_sha256/audio_sha256/sha256)")


def _validate_profile_inputs(manifest_paths: list[str], audio_root_arg: str) -> dict[str, Any]:
    audio_root = Path(audio_root_arg)
    if not audio_root.is_dir():
        raise ExtendedError(f"audio-root not found: {audio_root}")
    root_resolved = audio_root.resolve()
    all_rows: list[dict[str, Any]] = []
    inputs_info: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for manifest_str in manifest_paths:
        manifest_path = Path(manifest_str)
        rows = _read_jsonl(manifest_path, "profile manifest JSONL")
        manifest_sha = _sha256_file(manifest_path)
        dev_rows = 0
        train_skipped = 0
        for lineno, row in enumerate(rows, start=1):
            label = f"{manifest_path} line {lineno}"
            split = row.get("split")
            if split == "train":
                # train rows are skipped before any path/sha/text access and never measured
                train_skipped += 1
                continue
            if split != PROFILE_SPLIT:
                raise ExtendedError(f"{label}: unknown split {split!r}; expected 'train' or {PROFILE_SPLIT!r}")
            clip_id = row.get("clip_id") or row.get("id")
            if not isinstance(clip_id, str) or not clip_id:
                raise ExtendedError(f"{label}: missing/invalid clip_id")
            if clip_id in seen_ids:
                raise ExtendedError(f"{label}: duplicate clip_id {clip_id!r}")
            seen_ids.add(clip_id)
            source = row.get("source")
            if source not in ALLOWED_PROFILE_SOURCES:
                raise ExtendedError(f"{label}: source must be one of {ALLOWED_PROFILE_SOURCES}, got {source!r}")
            audio_value = row.get("audio") or row.get("audio_path")
            if not isinstance(audio_value, str) or not audio_value:
                raise ExtendedError(f"{label}: missing/invalid audio path")
            audio_rel = Path(audio_value)
            candidate = audio_rel if audio_rel.is_absolute() else audio_root / audio_rel
            candidate_resolved = candidate.resolve()
            if not _is_within(candidate_resolved, root_resolved):
                raise ExtendedError(f"{label}: audio path escapes audio-root: {audio_value!r}")
            if not candidate_resolved.is_file():
                raise ExtendedError(f"{label}: audio file not found: {candidate_resolved}")
            recorded_sha = _find_sha_field(row, label)
            actual_sha = _sha256_file(candidate_resolved)
            if actual_sha != recorded_sha:
                raise ExtendedError(
                    f"{label}: sha256 mismatch for {clip_id}: manifest {recorded_sha!r} != disk {actual_sha!r}"
                )
            text = row.get("text") if isinstance(row.get("text"), str) else None
            all_rows.append(
                {
                    "clip_id": clip_id,
                    "source": source,
                    "split": split,
                    "audio": str(candidate_resolved),
                    "sha256": actual_sha,
                    "text": text,
                }
            )
            dev_rows += 1
        inputs_info.append(
            {
                "path": str(manifest_path),
                "sha256": manifest_sha,
                "rows": len(rows),
                "dev_rows": dev_rows,
                "train_skipped": train_skipped,
            }
        )
    if not all_rows:
        raise ExtendedError("profile manifests contain no dev rows")
    return {"rows": all_rows, "inputs": inputs_info, "audio_root": str(audio_root)}


# ---------------------------------------------------------------------------
# measure execution


def _profile_signature(profile_data: dict[str, Any], profile_metadata: dict[str, Any]) -> str:
    payload = {
        "rows": sorted(
            [
                {
                    "clip_id": row["clip_id"],
                    "source": row["source"],
                    "split": row["split"],
                    "sha256": row["sha256"],
                    "text": row.get("text"),
                }
                for row in profile_data["rows"]
            ],
            key=lambda item: (item["source"], item["clip_id"]),
        ),
        "audio_metrics": profile_metadata,
    }
    return _canonical_sha256(payload)


def _normalize_vector(values: list[float]) -> list[float] | None:
    if not values or not all(_is_number(v) and math.isfinite(float(v)) for v in values):
        return None
    vals = [float(v) for v in values]
    norm = math.sqrt(sum(v * v for v in vals))
    if norm <= 0.0:
        return None
    return [v / norm for v in vals]


def _normalize_wer_text(text: str) -> str:
    try:
        from mita.eval.wer import normalize as wer_normalize
    except Exception as exc:
        raise ExtendedError(
            f"cannot import mita.eval.wer.normalize for comparable text normalization: {type(exc).__name__}: {exc}"
        ) from exc
    return wer_normalize(text)


def _profile_text_rates(text: str | None, duration_s: float | None) -> dict[str, float | None]:
    if not isinstance(text, str):
        return {
            "text_word_count": None,
            "text_nonspace_chars": None,
            "speech_rate_wps": None,
            "speech_rate_cps": None,
        }
    normalized = _normalize_wer_text(text)
    words = normalized.split()
    chars = "".join(words)
    return {
        "text_word_count": float(len(words)),
        "text_nonspace_chars": float(len(chars)),
        "speech_rate_wps": _words_per_second(len(words), duration_s),
        "speech_rate_cps": _words_per_second(len(chars), duration_s),
    }


def _profile_group_status(metric_clips: list[dict[str, Any]], src_rows: list[dict[str, Any]], errors: list[str]) -> str:
    if not src_rows:
        return "empty"
    available = 0
    for metrics in metric_clips:
        if any(_is_number(v) and math.isfinite(float(v)) for v in metrics.values()):
            available += 1
    if available == len(src_rows):
        return "ok"
    if available > 0:
        return "partial"
    if errors and all(err.startswith("error:") for err in errors):
        return "error"
    return "unavailable"


def _embedding_group_status(
    src_count: int, vector_count: int, centroid: list[float] | None, errors: list[str]
) -> str:
    if src_count == 0:
        return "empty"
    if not vector_count:
        return "error" if any(err.startswith("error:") for err in errors) else "unavailable"
    if any("embedding dimension mismatch" in err or "zero centroid" in err for err in errors):
        return "error"
    if vector_count == src_count and centroid is not None:
        return "ok"
    return "partial"


def _profiles_content_signature(profiles_doc: dict[str, Any]) -> str | None:
    groups = profiles_doc.get("groups")
    if not isinstance(groups, dict) or not groups:
        return None
    payload: dict[str, Any] = {}
    for source in sorted(groups):
        group = groups[source]
        if not isinstance(group, dict):
            payload[source] = {"invalid": True}
            continue
        clips_payload = []
        for clip in group.get("clips", []) if isinstance(group.get("clips"), list) else []:
            if not isinstance(clip, dict):
                continue
            clips_payload.append(
                {
                    "clip_id": clip.get("clip_id"),
                    "audio_sha256": clip.get("audio_sha256"),
                    "duration_s": clip.get("duration_s"),
                    "speech_rate_wps": clip.get("speech_rate_wps"),
                    "speech_rate_cps": clip.get("speech_rate_cps"),
                    "embedding_present": clip.get("embedding_present"),
                }
            )
        payload[source] = {
            "status": group.get("status"),
            "embedding_status": group.get("embedding_status"),
            "count": group.get("count"),
            "embedded": group.get("embedded"),
            "embedding_dim": group.get("embedding_dim"),
            "clip_ids": group.get("clip_ids"),
            "clips": clips_payload,
            "centroid": group.get("centroid"),
            "metrics": group.get("metrics"),
            "derived_metrics": group.get("derived_metrics"),
            "flags_count": group.get("flags_count"),
        }
    return _canonical_sha256(payload)


def _build_profiles_doc(
    profile_data: dict[str, Any] | None,
    AudioMetrics: Any,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if profile_data is None:
        return (
            {
                "schema_version": SCHEMA_VERSION,
                "kind": PROFILES_KIND,
                "status": "not_provided",
                "embedding_status": "not_provided",
                "inputs": [],
                "audio_root": None,
                "groups": {},
                "signature": None,
                "content_signature": None,
                "audio_metrics": None,
                "notes": ["no --manifest/--audio-root provided; profile distances are unavailable"],
            },
            {
                "included": False,
                "path": "profiles.json",
                "signature": None,
                "content_signature": None,
                "status": "not_provided",
                "embedding_status": "not_provided",
                "groups": {},
            },
        )
    profile_metrics = AudioMetrics(
        f0=bool(args.f0),
        speaker_dir=_optional_path(args.speaker_dir),
        nisqa_dir=None,
    )
    profile_metadata = _audio_metadata(profile_metrics)
    signature = _profile_signature(profile_data, profile_metadata)
    declared_metric_keys = profile_metadata.get("metric_keys")
    declared_keys = (
        [key for key in declared_metric_keys if isinstance(key, str)] if isinstance(declared_metric_keys, list) else []
    )
    groups: dict[str, Any] = {}
    for source in ALLOWED_PROFILE_SOURCES:
        src_rows = [row for row in profile_data["rows"] if row["source"] == source]
        if not src_rows:
            groups[source] = {
                "status": "empty",
                "embedding_status": "empty",
                "count": 0,
                "embedded": 0,
                "clip_ids": [],
                "embedding_dim": None,
                "centroid": None,
                "metrics": {},
                "derived_metrics": {},
                "flags_count": 0,
                "errors": [],
                "clips": [],
            }
            continue
        vectors: list[list[float]] = []
        clips: list[dict[str, Any]] = []
        errors: list[str] = []
        raw_errors: list[str] = []
        clip_metrics: list[dict[str, Any]] = []
        derived_values: dict[str, list[float | None]] = {
            "text_word_count": [],
            "text_nonspace_chars": [],
            "speech_rate_wps": [],
            "speech_rate_cps": [],
        }
        flags_count = 0
        for row in src_rows:
            metrics, flags, clip_errors, embedding = _measure_audio_file(profile_metrics, Path(row["audio"]))
            clip_metrics.append(metrics)
            flags_count += len(flags)
            duration_s = _metric_duration(metrics)
            derived = _profile_text_rates(row.get("text"), duration_s)
            for key, value in derived.items():
                derived_values[key].append(value)
            clips.append(
                {
                    "clip_id": row["clip_id"],
                    "audio_sha256": row["sha256"],
                    "duration_s": _round_or_none(duration_s),
                    "speech_rate_wps": derived["speech_rate_wps"],
                    "speech_rate_cps": derived["speech_rate_cps"],
                    "embedding_present": embedding is not None,
                    "errors": clip_errors,
                }
            )
            errors.extend(f"{row['clip_id']}: {err}" for err in clip_errors)
            raw_errors.extend(clip_errors)
            if embedding is not None:
                vectors.append(embedding)
        metric_keys = sorted({key for metrics in clip_metrics for key in metrics} | set(declared_keys))
        metrics_stats = {key: _stats([metrics.get(key) for metrics in clip_metrics]) for key in metric_keys}
        derived_stats = {key: _stats(values) for key, values in derived_values.items()}
        centroid: list[float] | None = None
        embedding_dim: int | None = None
        dims = {len(vec) for vec in vectors}
        if vectors:
            if len(dims) != 1:
                message = f"embedding dimension mismatch within {source}: {sorted(dims)}"
                errors.append(message)
                raw_errors.append(message)
            else:
                embedding_dim = len(vectors[0])
                mean_vec = [sum(vec[i] for vec in vectors) / len(vectors) for i in range(embedding_dim)]
                centroid = _normalize_vector(mean_vec)
                if centroid is None:
                    message = f"zero centroid for {source}"
                    errors.append(message)
                    raw_errors.append(message)
        status = _profile_group_status(clip_metrics, src_rows, raw_errors)
        embedding_status = _embedding_group_status(len(src_rows), len(vectors), centroid, raw_errors)
        groups[source] = {
            "status": status,
            "embedding_status": embedding_status,
            "count": len(src_rows),
            "embedded": len(vectors),
            "clip_ids": [row["clip_id"] for row in src_rows],
            "embedding_dim": embedding_dim,
            "centroid": centroid,
            "metrics": metrics_stats,
            "derived_metrics": derived_stats,
            "flags_count": flags_count,
            "errors": errors,
            "clips": clips,
        }
    statuses = [groups[source]["status"] for source in ALLOWED_PROFILE_SOURCES]
    embedding_statuses = [groups[source]["embedding_status"] for source in ALLOWED_PROFILE_SOURCES]
    if any(status in ("partial", "error") for status in statuses):
        overall_status = "partial"
    elif all(status in ("ok", "empty") for status in statuses):
        overall_status = "ok"
    else:
        overall_status = "unavailable"
    if any(status in ("partial", "error") for status in embedding_statuses):
        overall_embedding_status = "partial"
    elif all(status in ("ok", "empty") for status in embedding_statuses):
        overall_embedding_status = "ok"
    else:
        overall_embedding_status = "unavailable"
    content_signature = _profiles_content_signature({"groups": groups})
    doc = {
        "schema_version": SCHEMA_VERSION,
        "kind": PROFILES_KIND,
        "status": overall_status,
        "embedding_status": overall_embedding_status,
        "inputs": profile_data["inputs"],
        "audio_root": profile_data["audio_root"],
        "groups": groups,
        "signature": signature,
        "content_signature": content_signature,
        "audio_metrics": profile_metadata,
        "notes": [
            "source=game and source=teacher profiles are kept separately; only dev rows are selected and measured",
            "metrics are flat acoustic distributions per source group (F0 when --f0, pause_ratio, energy, technical)",
            "derived_metrics are normalized text speech rates (wer.py normalization, same as phrases) / duration_s",
            "centroid is the L2-normalized mean of L2-normalized clip embeddings; absent without speaker embeddings",
            "compare compares actual profile content (path-independent content_signature) across runs",
        ],
    }
    summary = {
        "included": True,
        "path": "profiles.json",
        "signature": signature,
        "content_signature": content_signature,
        "status": overall_status,
        "embedding_status": overall_embedding_status,
        "groups": {
            source: {
                "status": group["status"],
                "embedding_status": group["embedding_status"],
                "count": group["count"],
                "embedded": group["embedded"],
                "embedding_dim": group["embedding_dim"],
                "centroid_available": group["centroid"] is not None,
                "metric_keys_available": sorted(
                    key for key, stats in group["metrics"].items() if isinstance(stats, dict) and stats.get("n", 0) > 0
                ),
            }
            for source, group in groups.items()
        },
    }
    return doc, summary


def _build_measurement_rows(
    inputs: dict[str, Any],
    AudioMetrics: Any,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[tuple[str, list[float]]], dict[str, Any]]:
    audio = AudioMetrics(
        f0=bool(args.f0),
        speaker_dir=_optional_path(args.speaker_dir),
        nisqa_dir=_optional_path(args.nisqa_dir),
    )
    audio_metadata = _audio_metadata(audio)
    meta = inputs["meta"]
    meta_by_id = {entry["id"]: entry for entry in meta["per_phrase"]}
    rows: list[dict[str, Any]] = []
    embedding_pairs: list[tuple[str, list[float]]] = []
    for pid in inputs["expected_ids"]:
        wer_entry = inputs["wer_by_id"][pid]
        sim_entry = inputs["sim_by_id"][pid]
        ref = wer_entry["ref"]
        hyp = wer_entry["hyp"]
        cer = _cer_counts(ref, hyp)
        cer_pct = _pct_or_none(cer["edits"], cer["ref_chars"])
        gen_flags = meta_by_id[pid].get("flags")
        gen_flag_list = [str(item) for item in gen_flags] if isinstance(gen_flags, list) else []
        text_flags = _text_flags(ref, hyp, gen_flag_list)
        wav_path = inputs["audio_dir"] / f"{pid}.wav"
        metrics, flags, errors, embedding = _measure_audio_file(audio, wav_path)
        duration = _entry_duration(metrics, wer_entry)
        timestamp_issues = _validate_flag_timestamps(flags, duration)
        speech_rate_wps = _words_per_second(len(ref.split()), duration)
        speech_rate_hyp_wps = _words_per_second(len(hyp.split()), duration)
        speech_rate_cps = _words_per_second(cer["ref_chars"], duration)
        if embedding is not None:
            embedding_pairs.append((pid, embedding))
        rows.append(
            {
                "id": pid,
                "seed": inputs["expected_seeds"][pid],
                "wav": f"{pid}.wav",
                "wav_sha256": inputs["wav_sha"][pid],
                "ref": ref,
                "hyp": hyp,
                "wer": {
                    "S": wer_entry["S"],
                    "D": wer_entry["D"],
                    "I": wer_entry["I"],
                    "ref_words": wer_entry["ref_words"],
                    "wer_pct": _round_or_none(wer_entry.get("wer_pct")),
                },
                "cer": {
                    "edits": cer["edits"],
                    "ref_chars": cer["ref_chars"],
                    "hyp_chars": cer["hyp_chars"],
                    "cer_pct": cer_pct,
                },
                "sim": {
                    "sim_best": _round_or_none(sim_entry.get("sim_best")),
                    "sim_centroid": _round_or_none(sim_entry.get("sim_centroid")),
                },
                "speech_rate_wps": speech_rate_wps,
                "speech_rate_hyp_wps": speech_rate_hyp_wps,
                "speech_rate_cps": speech_rate_cps,
                "metrics": metrics,
                "flags": flags,
                "errors": errors,
                "error_kinds": _error_kinds(errors),
                "text_flags": text_flags,
                "timestamp_issues": timestamp_issues,
                "embedding_present": embedding is not None,
            }
        )
    return rows, embedding_pairs, audio_metadata


def _summarize_measure_rows(
    rows: list[dict[str, Any]], declared_metric_keys: list[str] | None = None
) -> dict[str, Any]:
    total_s = sum(row["wer"]["S"] for row in rows)
    total_d = sum(row["wer"]["D"] for row in rows)
    total_i = sum(row["wer"]["I"] for row in rows)
    total_ref_words = sum(row["wer"]["ref_words"] for row in rows)
    total_edits = sum(row["cer"]["edits"] for row in rows)
    total_ref_chars = sum(row["cer"]["ref_chars"] for row in rows)
    sim_best_stats = _stats([row["sim"].get("sim_best") for row in rows])
    sim_centroid_stats = _stats([row["sim"].get("sim_centroid") for row in rows])
    speech_stats = _stats([row.get("speech_rate_wps") for row in rows])
    speech_hyp_stats = _stats([row.get("speech_rate_hyp_wps") for row in rows])
    speech_cps_stats = _stats([row.get("speech_rate_cps") for row in rows])
    metric_key_set = {key for row in rows for key in row.get("metrics", {}) if isinstance(key, str)}
    if declared_metric_keys:
        metric_key_set.update(key for key in declared_metric_keys if isinstance(key, str))
    metric_keys = sorted(metric_key_set)
    audio_metrics: dict[str, Any] = {}
    for key in metric_keys:
        stats = _stats([row.get("metrics", {}).get(key) for row in rows])
        audio_metrics[key] = stats
    text_flag_counts: dict[str, int] = {}
    text_flag_phrases: list[dict[str, Any]] = []
    timestamp_phrases: list[dict[str, Any]] = []
    for row in rows:
        for flag in row.get("text_flags", []):
            code = str(flag.get("code") or "unknown")
            text_flag_counts[code] = text_flag_counts.get(code, 0) + 1
        if row.get("text_flags"):
            text_flag_phrases.append({"id": row["id"], "flags": row["text_flags"]})
        if row.get("timestamp_issues"):
            timestamp_phrases.append({"id": row["id"], "issues": row["timestamp_issues"]})
    return {
        "n_phrases": len(rows),
        "wer": {
            "S": total_s,
            "D": total_d,
            "I": total_i,
            "ref_words": total_ref_words,
            "micro_pct": _pct_or_none(total_s + total_d + total_i, total_ref_words),
        },
        "cer": {
            "edits": total_edits,
            "ref_chars": total_ref_chars,
            "micro_pct": _pct_or_none(total_edits, total_ref_chars),
        },
        "sim": {
            "n": sim_best_stats["n"],
            "missing": sim_best_stats["missing"],
            "best_mean": sim_best_stats["mean"],
            "best_p05": sim_best_stats["p05"],
            "best_min": sim_best_stats["min"],
            "best_max": sim_best_stats["max"],
            "centroid_mean": sim_centroid_stats["mean"],
            "centroid_p05": sim_centroid_stats["p05"],
            "centroid_min": sim_centroid_stats["min"],
            "centroid_max": sim_centroid_stats["max"],
        },
        "speech_rate": {
            "wps": speech_stats,
            "hyp_wps": speech_hyp_stats,
            "cps": speech_cps_stats,
            "note": (
                "wps uses reference words, hyp_wps normalized ASR hypothesis words, cps reference non-space "
                "characters; duration_s from audio metrics with wer duration fallback"
            ),
        },
        "text_flags": {
            "count": sum(len(row.get("text_flags", [])) for row in rows),
            "counts": dict(sorted(text_flag_counts.items())),
            "phrases": text_flag_phrases,
        },
        "audio": {
            "metrics": audio_metrics,
            "flags_count": sum(len(row.get("flags", [])) for row in rows),
            "errors_count": sum(len(row.get("errors", [])) for row in rows),
            "errors_by_kind": _sum_error_kinds(rows),
        },
        "timestamp_issues": {
            "count": sum(len(row.get("timestamp_issues", [])) for row in rows),
            "phrases": timestamp_phrases,
        },
    }


def _encode_embeddings(pairs: list[tuple[str, list[float]]]) -> bytes | None:
    if not pairs:
        return None
    try:
        import numpy as np
    except Exception as exc:
        raise ExtendedError(f"numpy is required to write embeddings.npy: {type(exc).__name__}: {exc}") from exc
    dims = {len(vec) for _, vec in pairs}
    if len(dims) != 1:
        raise ExtendedError(f"embedding dimension mismatch across phrases: {sorted(dims)}")
    array = np.asarray([vec for _, vec in pairs], dtype=np.float32)
    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    return buf.getvalue()


def run_measure(args: argparse.Namespace) -> int:
    if bool(args.manifest) != bool(args.audio_root):
        raise ExtendedError("--manifest and --audio-root must be provided together")
    out_dir = Path(args.out)
    _ensure_new_out_dir(out_dir)
    inputs = _validate_measure_inputs(args)
    profile_data = None
    if args.manifest:
        profile_data = _validate_profile_inputs(list(args.manifest), str(args.audio_root))
    if not args.write:
        print(
            f"[dry-run] measure variant={inputs['variant']} seed={inputs['seed']} "
            f"phrases={len(inputs['expected_ids'])}"
        )
        print(
            f"[dry-run] validated: phrases_sha256={inputs['phrases_sha']} "
            f"result={inputs['result_path']} wavs={len(inputs['expected_ids'])}"
        )
        if inputs["refs_info"]:
            print(f"[dry-run] refs verified: {inputs['refs_info']['path']}")
        if profile_data:
            counts = {
                source: sum(1 for row in profile_data["rows"] if row["source"] == source)
                for source in ALLOWED_PROFILE_SOURCES
            }
            print(f"[dry-run] profiles validated: game={counts['game']} teacher={counts['teacher']}")
        else:
            print("[dry-run] profiles not provided")
        print(
            f"[dry-run] would write {out_dir}/run.json, measurements.jsonl, profiles.json "
            "and embeddings.npy if AudioMetrics embedding is available"
        )
        print(f"[dry-run] no files written; pass --write to create {out_dir}")
        return 0

    AudioMetrics = _load_audio_metrics_class()
    rows, embedding_pairs, audio_metadata = _build_measurement_rows(inputs, AudioMetrics, args)
    declared_keys = audio_metadata.get("metric_keys") if isinstance(audio_metadata.get("metric_keys"), list) else None
    summary = _summarize_measure_rows(rows, declared_keys)
    profiles_doc, profiles_summary = _build_profiles_doc(profile_data, AudioMetrics, args)
    embeddings_bytes = _encode_embeddings(embedding_pairs)
    embedding_ids = [pid for pid, _ in embedding_pairs]
    embeddings_meta: dict[str, Any] = {
        "present": embeddings_bytes is not None,
        "file": "embeddings.npy" if embeddings_bytes is not None else None,
        "ids": embedding_ids,
        "dim": len(embedding_pairs[0][1]) if embedding_pairs else None,
        "normalized": True,
    }
    outputs = ["run.json", "measurements.jsonl", "profiles.json"]
    if embeddings_bytes is not None:
        outputs.append("embeddings.npy")
    warnings = list(inputs["warnings"])
    run_doc = {
        "schema_version": SCHEMA_VERSION,
        "kind": MEASURE_KIND,
        "created": _now_utc(),
        "variant": inputs["variant"],
        "seed": inputs["seed"],
        "n_phrases": len(inputs["expected_ids"]),
        "phrases": inputs["expected_ids"],
        "phrases_sha256": inputs["phrases_sha"],
        "audio_dir": str(inputs["audio_dir"]),
        "inputs": {
            "result": {"path": str(inputs["result_path"]), "sha256": inputs["result_sha"]},
            "phrases": {"path": str(inputs["phrases_path"]), "sha256": inputs["phrases_sha"]},
            "sim_refs_recorded": inputs["sim_refs_recorded"],
            "refs": inputs["refs_info"],
            "profiles": (
                {
                    "manifests": profile_data["inputs"],
                    "audio_root": profile_data["audio_root"],
                }
                if profile_data
                else None
            ),
        },
        "generation": {
            "instruct": inputs["meta"].get("instruct"),
            "lora_adapter": inputs["meta"].get("lora_adapter"),
            "model": inputs["meta"].get("model"),
            "base_model": inputs["meta"].get("base_model"),
            "params": inputs["meta"].get("params"),
            "sampling_rate": inputs["meta"].get("sampling_rate"),
            "adapter_sha256": inputs["meta"].get("adapter_sha256"),
            "adapter_path_resolved": inputs["meta"].get("adapter_path_resolved"),
            "adapter_bytes": inputs["meta"].get("adapter_bytes"),
            "model_sha256": inputs["meta"].get("model_sha256"),
            "model_bytes": inputs["meta"].get("model_bytes"),
            "base_model_sha256": inputs["meta"].get("base_model_sha256"),
            "base_model_bytes": inputs["meta"].get("base_model_bytes"),
            "per_phrase_seeds": {pid: inputs["expected_seeds"][pid] for pid in inputs["expected_ids"]},
            "wav_sha256": {pid: inputs["wav_sha"][pid] for pid in inputs["expected_ids"]},
        },
        "audio_metrics": audio_metadata,
        "summary": summary,
        "profiles": profiles_summary,
        "embeddings": embeddings_meta,
        "outputs": outputs,
        "warnings": warnings,
        "notes": [
            "CER micro is computed over normalized ref/hyp from wer.per_phrase with all whitespace removed",
            "WER parts (S/D/I/ref_words) come from the existing run_eval result",
            "missing values are null (N/A), never 0",
        ],
    }
    if inputs["evaluation_identity"] is not None:
        run_doc["evaluation_identity"] = inputs["evaluation_identity"]
    files: dict[str, bytes] = {
        "run.json": _json_dumps(run_doc).encode("utf-8"),
        "measurements.jsonl": _jsonl_dumps(rows).encode("utf-8"),
        "profiles.json": _json_dumps(profiles_doc).encode("utf-8"),
    }
    if embeddings_bytes is not None:
        files["embeddings.npy"] = embeddings_bytes
    _write_outputs(out_dir, files)
    print(
        f"[write] {inputs['variant']} seed={inputs['seed']} phrases={len(rows)} -> {out_dir} "
        f"({', '.join(files)})"
    )
    print(
        f"[summary] WER micro {summary['wer']['micro_pct']}% CER micro {summary['cer']['micro_pct']}% "
        f"SIM best mean {summary['sim']['best_mean']} p05 {summary['sim']['best_p05']}"
    )
    return 0


# ---------------------------------------------------------------------------
# compare loading and comparability


def _load_embedding_vectors(run_dir: Path, run_json: dict[str, Any], ids: list[str]) -> dict[str, list[float]]:
    emb_meta = run_json.get("embeddings")
    if not isinstance(emb_meta, dict):
        raise ExtendedError(f"{run_dir}: run.json missing embeddings block")
    present = emb_meta.get("present")
    if present is not True:
        if present is False:
            return {}
        raise ExtendedError(f"{run_dir}: run.json embeddings.present must be boolean")
    emb_path = run_dir / "embeddings.npy"
    if not emb_path.is_file():
        raise ExtendedError(f"{run_dir}: embeddings.npy missing but run.json says present")
    try:
        import numpy as np
    except Exception as exc:
        raise ExtendedError(f"numpy is required to read embeddings.npy: {type(exc).__name__}: {exc}") from exc
    try:
        array = np.load(emb_path, allow_pickle=False)
    except Exception as exc:
        raise ExtendedError(f"{run_dir}: cannot load embeddings.npy: {exc}") from exc
    if array.ndim != 2:
        raise ExtendedError(f"{run_dir}: embeddings.npy must be 2-D, got shape {array.shape}")
    emb_ids = emb_meta.get("ids")
    if not isinstance(emb_ids, list) or not all(isinstance(x, str) for x in emb_ids):
        raise ExtendedError(f"{run_dir}: run.json embeddings.ids invalid")
    if len(emb_ids) != array.shape[0]:
        raise ExtendedError(f"{run_dir}: embeddings ids count {len(emb_ids)} != rows {array.shape[0]}")
    if len(set(emb_ids)) != len(emb_ids):
        raise ExtendedError(f"{run_dir}: embeddings.ids contains duplicates")
    if not set(emb_ids) <= set(ids):
        raise ExtendedError(f"{run_dir}: embeddings.ids not subset of phrase ids")
    ordered_expected = [pid for pid in ids if pid in set(emb_ids)]
    if emb_ids != ordered_expected:
        raise ExtendedError(f"{run_dir}: embeddings.ids order does not match measurements order")
    vectors: dict[str, list[float]] = {}
    for row_idx, pid in enumerate(emb_ids):
        raw = [float(x) for x in array[row_idx].tolist()]
        if not all(math.isfinite(x) for x in raw):
            raise ExtendedError(f"{run_dir}: embeddings.npy contains non-finite values for {pid}")
        normed = _normalize_vector(raw)
        if normed is None:
            raise ExtendedError(f"{run_dir}: embeddings.npy has zero-norm row for {pid}")
        vectors[pid] = normed
    return vectors


GLOBAL_SYNTHESIS_KEYS = ("instruct", "params", "sampling_rate")
MODEL_IDENTITY_KEYS = (
    "lora_adapter",
    "model",
    "base_model",
    "adapter_sha256",
    "adapter_path_resolved",
    "adapter_bytes",
    "model_sha256",
    "model_bytes",
    "base_model_sha256",
    "base_model_bytes",
)
SYNTHESIS_CONFIG_KEYS = (*GLOBAL_SYNTHESIS_KEYS, *MODEL_IDENTITY_KEYS)


def _synthesis_config(run_json: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    generation = run_json.get("generation")
    if not isinstance(generation, dict):
        raise ExtendedError(f"{run_dir}: run.json missing generation metadata")
    if not isinstance(generation.get("instruct"), str):
        raise ExtendedError(f"{run_dir}: run.json generation.instruct missing/invalid")
    if not isinstance(generation.get("params"), dict):
        raise ExtendedError(f"{run_dir}: run.json generation.params missing/invalid")
    if generation.get("sampling_rate") is not None and not _is_int(generation.get("sampling_rate")):
        raise ExtendedError(f"{run_dir}: run.json generation.sampling_rate invalid")
    return {key: generation.get(key) for key in SYNTHESIS_CONFIG_KEYS}


def _global_synthesis_config(config: dict[str, Any]) -> dict[str, Any]:
    return {key: config.get(key) for key in GLOBAL_SYNTHESIS_KEYS}


def _model_identity(config: dict[str, Any]) -> dict[str, Any]:
    return {key: config.get(key) for key in MODEL_IDENTITY_KEYS}


def _sim_refs_signature(recorded: Any) -> str | None:
    if recorded is None:
        return None
    if not isinstance(recorded, dict):
        raise ExtendedError("run.json inputs.sim_refs_recorded must be an object or null")
    normalized = {
        "n": recorded.get("n"),
        "refs_sha256": recorded.get("refs_sha256"),
        "sim_refs_sha256": recorded.get("sim_refs_sha256"),
    }
    if normalized["n"] is not None and not _is_int(normalized["n"]):
        raise ExtendedError("run.json inputs.sim_refs_recorded.n must be an integer or null")
    for key in ("refs_sha256", "sim_refs_sha256"):
        value = normalized[key]
        if value is not None and (not isinstance(value, str) or not value):
            raise ExtendedError(f"run.json inputs.sim_refs_recorded.{key} must be a string or null")
    return _canonical_sha256(normalized)


def _load_compare_run(run_dir_arg: str) -> dict[str, Any]:
    run_dir = Path(run_dir_arg)
    if not run_dir.is_dir():
        raise ExtendedError(f"run dir not found: {run_dir}")
    run_json = _read_json(run_dir / "run.json", "run.json")
    if not isinstance(run_json, dict):
        raise ExtendedError(f"{run_dir}: run.json must be an object")
    if run_json.get("kind") != MEASURE_KIND or run_json.get("schema_version") != SCHEMA_VERSION:
        raise ExtendedError(f"{run_dir}: run.json is not a {MEASURE_KIND} v{SCHEMA_VERSION} document")
    synthesis_config = _synthesis_config(run_json, run_dir)
    inputs_block = run_json.get("inputs")
    if not isinstance(inputs_block, dict):
        raise ExtendedError(f"{run_dir}: run.json missing inputs block")
    sim_refs_recorded = inputs_block.get("sim_refs_recorded")
    if sim_refs_recorded is not None and not isinstance(sim_refs_recorded, dict):
        raise ExtendedError(f"{run_dir}: run.json inputs.sim_refs_recorded must be an object or null")
    variant = run_json.get("variant")
    if not isinstance(variant, str) or not variant:
        raise ExtendedError(f"{run_dir}: invalid variant in run.json")
    seed_base = run_json.get("seed")
    if not _is_int(seed_base) or seed_base < 0:
        raise ExtendedError(f"{run_dir}: invalid seed in run.json")
    phrases_sha = run_json.get("phrases_sha256")
    if not isinstance(phrases_sha, str) or not phrases_sha:
        raise ExtendedError(f"{run_dir}: invalid phrases_sha256 in run.json")
    ids = run_json.get("phrases")
    if not isinstance(ids, list) or not ids or not all(isinstance(x, str) and x for x in ids):
        raise ExtendedError(f"{run_dir}: invalid phrases list in run.json")
    if len(set(ids)) != len(ids):
        raise ExtendedError(f"{run_dir}: duplicate phrase ids in run.json")
    audio_metrics = run_json.get("audio_metrics")
    if not isinstance(audio_metrics, dict):
        raise ExtendedError(f"{run_dir}: run.json missing audio_metrics metadata")
    profiles_meta = run_json.get("profiles")
    if not isinstance(profiles_meta, dict) or "signature" not in profiles_meta:
        raise ExtendedError(f"{run_dir}: run.json missing profiles block/signature")

    rows = _read_jsonl(run_dir / "measurements.jsonl", "measurements.jsonl")
    if [row.get("id") for row in rows] != ids:
        raise ExtendedError(f"{run_dir}: measurements.jsonl ids do not match run.json phrases")
    for idx, row in enumerate(rows):
        pid = row["id"]
        row_seed = row.get("seed")
        if not _is_int(row_seed) or row_seed != seed_base * 1000 + idx:
            raise ExtendedError(f"{run_dir}: seed mismatch for {pid}: {row_seed!r} != {seed_base * 1000 + idx}")
        if not isinstance(row.get("ref"), str) or not isinstance(row.get("hyp"), str):
            raise ExtendedError(f"{run_dir}: row {pid}: ref/hyp must be strings")
        wer = row.get("wer")
        if not isinstance(wer, dict):
            raise ExtendedError(f"{run_dir}: row {pid}: missing wer block")
        for field in ("S", "D", "I", "ref_words"):
            if not _is_int(wer.get(field)) or wer.get(field) < 0:
                raise ExtendedError(f"{run_dir}: row {pid}: invalid wer.{field}")
        if wer.get("wer_pct") is not None and not _is_number(wer.get("wer_pct")):
            raise ExtendedError(f"{run_dir}: row {pid}: invalid wer.wer_pct")
        cer = row.get("cer")
        if not isinstance(cer, dict):
            raise ExtendedError(f"{run_dir}: row {pid}: missing cer block")
        for field in ("edits", "ref_chars", "hyp_chars"):
            if not _is_int(cer.get(field)) or cer.get(field) < 0:
                raise ExtendedError(f"{run_dir}: row {pid}: invalid cer.{field}")
        if cer.get("cer_pct") is not None and not _is_number(cer.get("cer_pct")):
            raise ExtendedError(f"{run_dir}: row {pid}: invalid cer.cer_pct")
        sim = row.get("sim")
        if not isinstance(sim, dict):
            raise ExtendedError(f"{run_dir}: row {pid}: missing sim block")
        for field in ("sim_best", "sim_centroid"):
            if sim.get(field) is not None and not _is_number(sim.get(field)):
                raise ExtendedError(f"{run_dir}: row {pid}: invalid sim.{field}")
        for field in ("speech_rate_wps", "speech_rate_hyp_wps", "speech_rate_cps"):
            if row.get(field) is not None and not _is_number(row.get(field)):
                raise ExtendedError(f"{run_dir}: row {pid}: invalid {field}")
        if "error_kinds" in row and row["error_kinds"] is not None and not isinstance(row["error_kinds"], dict):
            raise ExtendedError(f"{run_dir}: row {pid}: error_kinds must be an object")
        metrics = row.get("metrics")
        if not isinstance(metrics, dict):
            raise ExtendedError(f"{run_dir}: row {pid}: metrics must be an object")
        for key, value in metrics.items():
            if not isinstance(key, str) or (value is not None and not _is_number(value)):
                raise ExtendedError(f"{run_dir}: row {pid}: invalid metric {key!r}")
        if not isinstance(row.get("flags"), list) or not isinstance(row.get("errors"), list):
            raise ExtendedError(f"{run_dir}: row {pid}: flags/errors must be lists")
        if not isinstance(row.get("text_flags"), list) or not isinstance(row.get("timestamp_issues"), list):
            raise ExtendedError(f"{run_dir}: row {pid}: text_flags/timestamp_issues must be lists")

    profiles_path = run_dir / "profiles.json"
    profiles_doc = _read_json(profiles_path, "profiles.json")
    if not isinstance(profiles_doc, dict) or profiles_doc.get("kind") != PROFILES_KIND:
        raise ExtendedError(f"{run_dir}: profiles.json is not a {PROFILES_KIND} document")
    if profiles_doc.get("signature") != profiles_meta.get("signature"):
        raise ExtendedError(f"{run_dir}: profiles signature mismatch between run.json and profiles.json")
    if not isinstance(profiles_doc.get("groups"), dict):
        raise ExtendedError(f"{run_dir}: profiles.json groups must be an object")
    profiles_content_sha = profiles_doc.get("content_signature")
    if profiles_content_sha is None:
        profiles_content_sha = _profiles_content_signature(profiles_doc)
    if profiles_content_sha != profiles_meta.get("content_signature"):
        if "content_signature" in profiles_meta or profiles_content_sha is not None:
            raise ExtendedError(f"{run_dir}: profiles content_signature mismatch between run.json and profiles.json")

    vectors = _load_embedding_vectors(run_dir, run_json, ids)
    global_config = _global_synthesis_config(synthesis_config)
    model_identity = _model_identity(synthesis_config)
    return {
        "dir": str(run_dir),
        "run_json": run_json,
        "evaluation_identity": run_json.get("evaluation_identity"),
        "evaluation_generation": run_json.get("generation"),
        "variant": variant,
        "seed": seed_base,
        "phrases": list(ids),
        "phrases_sha256": phrases_sha,
        "rows": rows,
        "rows_by_id": {row["id"]: row for row in rows},
        "audio_metrics": audio_metrics,
        "audio_metrics_sha": _canonical_sha256(audio_metrics),
        "profiles": profiles_doc,
        "profiles_signature": profiles_meta.get("signature"),
        "profiles_content_sha": profiles_content_sha,
        "embeddings": vectors,
        "synthesis_config": synthesis_config,
        "global_config": global_config,
        "global_config_sha": _canonical_sha256(global_config),
        "model_identity": model_identity,
        "model_identity_sha": _canonical_sha256(model_identity),
        "sim_refs_recorded": sim_refs_recorded,
        "sim_refs_signature": _sim_refs_signature(sim_refs_recorded),
    }


def _sha256_state(value: Any) -> str:
    if value is None:
        return "missing"
    if not isinstance(value, str) or len(value) != 64:
        return "invalid"
    if any(char not in "0123456789abcdefABCDEF" for char in value):
        return "invalid"
    return "ok"


def _sim_refs_issues(run: dict[str, Any]) -> list[dict[str, str]]:
    recorded = run["sim_refs_recorded"]
    issues: list[dict[str, str]] = []
    if recorded is None:
        return [
            {
                "code": "missing_sim_refs_recorded",
                "detail": "result.sim.refs is absent; refs_sha256 and sim_refs_sha256 are missing",
            }
        ]
    for key in ("refs_sha256", "sim_refs_sha256"):
        state = _sha256_state(recorded.get(key))
        if state == "missing":
            issues.append(
                {
                    "code": f"missing_{key}",
                    "detail": f"recorded SIM refs hash {key} is missing (only name/count available)",
                }
            )
        elif state == "invalid":
            issues.append(
                {
                    "code": f"invalid_{key}",
                    "detail": f"recorded SIM refs hash {key} is not a valid sha256 string",
                }
            )
    return issues


def _model_identity_issues(run: dict[str, Any]) -> list[dict[str, str]]:
    identity = run["model_identity"]
    issues: list[dict[str, str]] = []
    lora = identity.get("lora_adapter")
    model = identity.get("model")
    base_model = identity.get("base_model")
    if lora not in (None, ""):
        state = _sha256_state(identity.get("adapter_sha256"))
        if state != "ok":
            issues.append(
                {
                    "code": "missing_adapter_sha256" if state == "missing" else "invalid_adapter_sha256",
                    "detail": f"LoRA adapter {lora!r} has no valid adapter_sha256 content identity (path-only)",
                }
            )
        if base_model is not None:
            state = _sha256_state(identity.get("base_model_sha256"))
            if state != "ok":
                issues.append(
                    {
                        "code": "missing_base_model_sha256" if state == "missing" else "invalid_base_model_sha256",
                        "detail": f"explicit base_model {base_model!r} has no valid base_model_sha256 content identity",
                    }
                )
    else:
        if not isinstance(model, str) or not model:
            issues.append({"code": "missing_model", "detail": "model identity is missing"})
        elif model != DEFAULT_BASE_MODEL_ID:
            state = _sha256_state(identity.get("model_sha256"))
            if state != "ok":
                issues.append(
                    {
                        "code": "missing_model_sha256" if state == "missing" else "invalid_model_sha256",
                        "detail": (
                            f"merged/standalone model {model!r} has no valid model_sha256 content identity (path-only)"
                        ),
                    }
                )
    return issues


def _check_identity_linkage(variants: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    linkage_by_variant: dict[str, Any] = {}
    for variant in sorted(variants):
        seed_map = variants[variant]
        records: list[dict[str, Any]] = []
        run_entries: list[dict[str, Any]] = []
        for seed in sorted(seed_map):
            run = seed_map[seed]
            identity = run.get("evaluation_identity")
            records.append(
                {
                    "identity": identity,
                    "generation": run.get("evaluation_generation"),
                    "variant": variant,
                    "seed": seed,
                    "dir": run["dir"],
                }
            )
            run_entries.append(
                {
                    "seed": seed,
                    "dir": run["dir"],
                    "evaluation_identity": identity,
                }
            )
        try:
            result = eval_identity.check_identity_consistency(records)
        except eval_identity.IdentityError as exc:
            raise ExtendedError(
                f"evaluation identity linkage check failed for variant {variant!r}: {exc}"
            ) from exc
        if result["conflicts"]:
            details = "; ".join(f"[{issue['code']}] {issue['detail']}" for issue in result["conflicts"])
            raise ExtendedError(
                f"evaluation identity conflict within variant {variant!r} across seeds: {details}"
            )
        linkage_by_variant[variant] = {
            "status": result["status"],
            "available": result["available"],
            "complete": result["complete"],
            "consistent": result["consistent"],
            "weights_consistent": result["weights_consistent"],
            "conflicts": result["conflicts"],
            "linkage_drift": result["linkage_drift"],
            "missing": result["missing"],
            "n_runs": result["n_runs"],
            "runs": run_entries,
        }
    statuses = [info["status"] for info in linkage_by_variant.values()]
    if any(status == "drift" for status in statuses):
        overall = "drift"
    elif statuses and all(status == "unavailable" for status in statuses):
        overall = "unavailable"
    elif statuses and all(status == "ok" for status in statuses):
        overall = "ok"
    elif not statuses:
        overall = "unavailable"
    else:
        overall = "partial"
    return {
        "status": overall,
        "available": any(info["available"] for info in linkage_by_variant.values()),
        "complete": bool(linkage_by_variant) and all(info["complete"] for info in linkage_by_variant.values()),
        "consistent": all(info["consistent"] for info in linkage_by_variant.values()),
        "weights_consistent": all(info["weights_consistent"] for info in linkage_by_variant.values()),
        "variants": linkage_by_variant,
    }


def _check_comparability(runs: list[dict[str, Any]], baseline: str) -> dict[str, Any]:
    variants: dict[str, dict[int, dict[str, Any]]] = {}
    for run in runs:
        variant = run["variant"]
        seed = run["seed"]
        if variant in variants and seed in variants[variant]:
            raise ExtendedError(f"duplicate run for variant {variant!r} seed {seed}: {variants[variant][seed]['dir']}")
        variants.setdefault(variant, {})[seed] = run
    if baseline not in variants:
        raise ExtendedError(f"baseline variant {baseline!r} not found in runs ({sorted(variants)})")
    identity_linkage = _check_identity_linkage(variants)
    ref_run = runs[0]
    for run in runs:
        if run["phrases_sha256"] != ref_run["phrases_sha256"]:
            raise ExtendedError(
                f"strict comparability failed: phrases_sha256 differs ({run['dir']}: "
                f"{run['phrases_sha256']} vs {ref_run['phrases_sha256']})"
            )
        if run["phrases"] != ref_run["phrases"]:
            raise ExtendedError(f"strict comparability failed: phrase id sets differ ({run['dir']})")
        if run["audio_metrics_sha"] != ref_run["audio_metrics_sha"]:
            raise ExtendedError(f"strict comparability failed: audio_metrics metadata differs ({run['dir']})")
        if run["profiles_content_sha"] != ref_run["profiles_content_sha"]:
            if (run["profiles_content_sha"] is None) != (ref_run["profiles_content_sha"] is None):
                raise ExtendedError(
                    f"strict comparability failed: actual profile content differs "
                    f"(profiles provided in some runs but not others) ({run['dir']})"
                )
            raise ExtendedError(f"strict comparability failed: actual profile content differs ({run['dir']})")
        if run["global_config_sha"] != ref_run["global_config_sha"]:
            ref_cfg = ref_run["global_config"]
            run_cfg = run["global_config"]
            if run_cfg.get("instruct") != ref_cfg.get("instruct"):
                raise ExtendedError(
                    f"strict comparability failed: instruct differs ({run['dir']}: "
                    f"{run_cfg.get('instruct')!r} vs {ref_cfg.get('instruct')!r})"
                )
            if _canonical_sha256(run_cfg.get("params")) != _canonical_sha256(ref_cfg.get("params")):
                raise ExtendedError(
                    f"strict comparability failed: synthesis params differ ({run['dir']}: "
                    f"{run_cfg.get('params')!r} vs {ref_cfg.get('params')!r})"
                )
            if run_cfg.get("sampling_rate") != ref_cfg.get("sampling_rate"):
                raise ExtendedError(
                    f"strict comparability failed: sampling_rate differs ({run['dir']}: "
                    f"{run_cfg.get('sampling_rate')!r} vs {ref_cfg.get('sampling_rate')!r})"
                )
            raise ExtendedError(f"strict comparability failed: global synthesis conditions differ ({run['dir']})")
    for key in ("refs_sha256", "sim_refs_sha256"):
        known: dict[str, list[str]] = {}
        for run in runs:
            recorded = run["sim_refs_recorded"]
            if isinstance(recorded, dict):
                value = recorded.get(key)
                if _sha256_state(value) == "ok":
                    known.setdefault(str(value), []).append(run["dir"])
        if len(known) > 1:
            raise ExtendedError(
                f"strict comparability failed: recorded SIM refs hashes differ ({key}: {sorted(known)})"
            )
    seed_sets = {variant: sorted(seeds) for variant, seeds in variants.items()}
    ref_seeds = next(iter(seed_sets.values()))
    for variant, seeds in seed_sets.items():
        if seeds != ref_seeds:
            raise ExtendedError(
                f"strict comparability failed: seed sets differ ({variant}: {seeds} vs {ref_seeds})"
            )
    path_identity_keys = ("lora_adapter", "model", "base_model", "adapter_path_resolved")
    content_identity_keys = (
        "adapter_sha256",
        "model_sha256",
        "base_model_sha256",
        "adapter_bytes",
        "model_bytes",
        "base_model_bytes",
    )
    for variant, seed_map in variants.items():
        for key in path_identity_keys:
            values = {seed_map[seed]["model_identity"].get(key) for seed in seed_map}
            if len(values) > 1:
                detail = sorted(seed_map[seed]["dir"] for seed in seed_map)
                raise ExtendedError(
                    f"strict comparability failed: model/adapter identity differs within variant {variant!r} "
                    f"across seeds: {key} differs ({detail})"
                )
        for key in content_identity_keys:
            known: dict[str, list[int]] = {}
            for seed in seed_map:
                value = seed_map[seed]["model_identity"].get(key)
                if value is not None:
                    known.setdefault(str(value), []).append(seed)
            if len(known) > 1:
                raise ExtendedError(
                    f"strict comparability failed: model/adapter identity differs within variant {variant!r} "
                    f"across seeds: {key} differs for the same model path ({sorted(known)})"
                )
    ids = ref_run["phrases"]
    for seed in ref_seeds:
        base_row = variants[baseline][seed]["rows_by_id"]
        for variant, seeds in variants.items():
            run = seeds[seed]
            for idx, pid in enumerate(ids):
                expected_seed = seed * 1000 + idx
                if run["rows_by_id"][pid]["seed"] != expected_seed or base_row[pid]["seed"] != expected_seed:
                    raise ExtendedError(f"strict comparability failed: per-phrase seed mismatch {variant}/{pid}")

    not_strict_reasons: list[dict[str, Any]] = []
    for run in runs:
        for issue in _sim_refs_issues(run):
            not_strict_reasons.append(
                {
                    "code": issue["code"],
                    "detail": issue["detail"],
                    "variant": run["variant"],
                    "seed": run["seed"],
                    "dir": run["dir"],
                }
            )
    for variant, seed_map in variants.items():
        for seed in sorted(seed_map):
            run = seed_map[seed]
            for issue in _model_identity_issues(run):
                not_strict_reasons.append(
                    {
                        "code": issue["code"],
                        "detail": issue["detail"],
                        "variant": variant,
                        "seed": seed,
                        "dir": run["dir"],
                    }
                )
    sim_refs_codes = ("refs_sha256", "sim_refs_sha256", "sim_refs_recorded")
    sim_refs_ok = not any(item["code"].endswith(sim_refs_codes) for item in not_strict_reasons)
    identity_ok = not any(
        item["code"].endswith(("adapter_sha256", "model_sha256", "base_model_sha256"))
        or item["code"] in ("missing_model",)
        for item in not_strict_reasons
    )
    profiles_status = "verified" if ref_run["profiles_content_sha"] is not None else "not_provided"
    checks = [
        {"name": "phrases_and_ids", "status": "verified"},
        {"name": "paired_seeds", "status": "verified"},
        {"name": "global_synthesis_conditions", "status": "verified"},
        {"name": "model_adapter_identity_within_variant", "status": "verified" if identity_ok else "not_strict"},
        {"name": "sim_refs_content_hashes", "status": "verified" if sim_refs_ok else "not_strict"},
        {"name": "profiles_actual_content", "status": profiles_status},
        {"name": "audio_metrics_metadata", "status": "verified"},
        {"name": "unique_variant_seed_runs", "status": "verified"},
    ]
    return {
        "variants": variants,
        "seed_sets": seed_sets,
        "seeds": ref_seeds,
        "ids": ids,
        "phrases_sha256": ref_run["phrases_sha256"],
        "audio_metrics_sha": ref_run["audio_metrics_sha"],
        "profiles_signature": ref_run["profiles_signature"],
        "profiles_content_sha": ref_run["profiles_content_sha"],
        "global_config_sha": ref_run["global_config_sha"],
        "global_config": ref_run["global_config"],
        "sim_refs_signature": ref_run["sim_refs_signature"],
        "model_identities": {
            variant: seed_map[ref_seeds[0]]["model_identity"] for variant, seed_map in variants.items()
        },
        "status": "not_strict" if not_strict_reasons else "ok",
        "strict": not not_strict_reasons,
        "not_strict_reasons": not_strict_reasons,
        "checks": checks,
        "identity_linkage": identity_linkage,
    }


# ---------------------------------------------------------------------------
# compare computations


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _run_profile_maps(run: dict[str, Any]) -> dict[str, dict[str, Any]]:
    groups = run["profiles"].get("groups")
    if not isinstance(groups, dict):
        return {}
    output: dict[str, dict[str, Any]] = {}
    for source, group in groups.items():
        if not isinstance(group, dict):
            output[source] = {"status": "invalid", "cosine": {pid: None for pid in run["phrases"]}}
            continue
        centroid_raw = group.get("centroid")
        centroid = None
        if isinstance(centroid_raw, list):
            centroid = _normalize_vector(centroid_raw)
        status = group.get("status") if isinstance(group.get("status"), str) else "unknown"
        cosine: dict[str, float | None] = {}
        for pid in run["phrases"]:
            emb = run["embeddings"].get(pid)
            if centroid is not None and emb is not None and len(emb) == len(centroid):
                cosine[pid] = _dot(emb, centroid)
            else:
                cosine[pid] = None
        if centroid is None and status != "empty":
            status = "unavailable"
        output[source] = {"status": status, "cosine": cosine}
    return output


def _phrase_metrics_for_run(run: dict[str, Any], profile_maps: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in run["rows"]:
        pid = row["id"]
        metrics: dict[str, Any] = {
            "wer_pct": _round_or_none(row["wer"].get("wer_pct")),
            "wer_S": row["wer"]["S"],
            "wer_D": row["wer"]["D"],
            "wer_I": row["wer"]["I"],
            "cer_pct": _round_or_none(row["cer"].get("cer_pct")),
            "sim_best": _round_or_none(row["sim"].get("sim_best")),
            "sim_centroid": _round_or_none(row["sim"].get("sim_centroid")),
            "speech_rate_wps": _round_or_none(row.get("speech_rate_wps")),
            "speech_rate_hyp_wps": _round_or_none(row.get("speech_rate_hyp_wps")),
            "speech_rate_cps": _round_or_none(row.get("speech_rate_cps")),
        }
        for key, value in row.get("metrics", {}).items():
            metrics[f"audio.{key}"] = _round_or_none(value)
        for source, info in profile_maps.items():
            cos = info["cosine"].get(pid)
            metrics[f"profile_cosine.{source}"] = _round_or_none(cos)
            metrics[f"profile_distance.{source}"] = _round_or_none(None if cos is None else 1.0 - cos)
        result[pid] = metrics
    return result


def _run_embedding_consistency(run: dict[str, Any]) -> dict[str, Any]:
    vectors = run["embeddings"]
    ids = [pid for pid in run["phrases"] if pid in vectors]
    cosines: list[float] = []
    for i in range(len(ids)):
        vi = vectors[ids[i]]
        for j in range(i + 1, len(ids)):
            cosines.append(_dot(vi, vectors[ids[j]]))
    stats = _stats(cosines)
    if not vectors:
        status = "not_available"
    elif len(cosines) == 0:
        status = "insufficient"
    else:
        status = "ok"
    return {
        "status": status,
        "n_vectors": len(ids),
        "n_pairs": len(cosines),
        "mean": stats["mean"],
        "p05": stats["p05"],
        "min": stats["min"],
        "max": stats["max"],
    }


def _pairwise_seed_consistency(variant_runs: dict[int, dict[str, Any]], ids: list[str]) -> dict[str, Any]:
    seeds = sorted(variant_runs)
    per_phrase: dict[str, dict[str, Any]] = {}
    all_cosines: list[float] = []
    has_any_embedding = any(bool(run["embeddings"]) for run in variant_runs.values())
    if len(seeds) < 2:
        for pid in ids:
            per_phrase[pid] = {"n_pairs": 0, "mean": None, "min": None, "max": None}
        status = "not_available" if not has_any_embedding else "insufficient"
        return {
            "status": status,
            "n_seeds": len(seeds),
            "n_phrases_multi": 0,
            "n_pairs": 0,
            "mean": None,
            "p05": None,
            "min": None,
            "max": None,
            "per_phrase": per_phrase,
        }
    multi_count = 0
    for pid in ids:
        cosines: list[float] = []
        available = [
            (seed, variant_runs[seed]["embeddings"][pid])
            for seed in seeds
            if pid in variant_runs[seed]["embeddings"]
        ]
        if len(available) >= 2:
            multi_count += 1
        for i in range(len(available)):
            for j in range(i + 1, len(available)):
                cosines.append(_dot(available[i][1], available[j][1]))
        all_cosines.extend(cosines)
        stats = _stats(cosines)
        per_phrase[pid] = {"n_pairs": len(cosines), "mean": stats["mean"], "min": stats["min"], "max": stats["max"]}
    stats = _stats(all_cosines)
    if not has_any_embedding:
        status = "not_available"
    elif not all_cosines:
        status = "insufficient"
    else:
        status = "ok"
    return {
        "status": status,
        "n_seeds": len(seeds),
        "n_phrases_multi": multi_count,
        "n_pairs": len(all_cosines),
        "mean": stats["mean"],
        "p05": stats["p05"],
        "min": stats["min"],
        "max": stats["max"],
        "per_phrase": per_phrase,
    }


def _profile_metric_difference(
    variant_values: list[Any], profile_stats: dict[str, Any]
) -> dict[str, Any]:
    profile_mean = _round_or_none(profile_stats.get("mean"))
    values = [float(v) for v in variant_values if _is_number(v) and math.isfinite(float(v))]
    abs_diffs = [abs(v - float(profile_mean)) for v in values] if profile_mean is not None else []
    variant_mean = _round_or_none(sum(values) / len(values)) if values else None
    difference = (
        _round_or_none(variant_mean - profile_mean)
        if variant_mean is not None and profile_mean is not None
        else None
    )
    return {
        "profile_n": profile_stats.get("n") if _is_int(profile_stats.get("n")) else 0,
        "profile_missing": profile_stats.get("missing") if _is_int(profile_stats.get("missing")) else None,
        "profile_mean": profile_mean,
        "profile_p05": _round_or_none(profile_stats.get("p05")),
        "profile_p50": _round_or_none(profile_stats.get("p50")),
        "profile_p95": _round_or_none(profile_stats.get("p95")),
        "variant_n": len(values),
        "variant_mean": variant_mean,
        "difference": difference,
        "abs_difference": _round_or_none(abs(difference)) if difference is not None else None,
        "mean_abs_phrase_difference": _round_or_none(sum(abs_diffs) / len(abs_diffs)) if abs_diffs else None,
    }


PROFILE_REPORT_ENERGY_METRICS = (
    "rms_dbfs",
    "peak_dbfs",
    "peak_abs",
    "lufs_integrated",
    "frame_rms_p50_dbfs",
    "frame_rms_p90_dbfs",
    "dc_offset",
)


def _is_profile_report_metric(key: str) -> bool:
    return (
        key.startswith("f0_")
        or key == "pause_ratio"
        or key in PROFILE_REPORT_ENERGY_METRICS
        or key in ("duration_s", "leading_silence_s", "trailing_silence_s", "longest_internal_silence_s")
    )


def _profile_distributions_doc(run: dict[str, Any]) -> dict[str, Any]:
    groups = run["profiles"].get("groups")
    if not isinstance(groups, dict):
        return {}
    output: dict[str, Any] = {}
    for source, group in groups.items():
        if not isinstance(group, dict):
            continue
        output[source] = {
            "status": group.get("status"),
            "embedding_status": group.get("embedding_status"),
            "count": group.get("count"),
            "embedded": group.get("embedded"),
            "metrics": group.get("metrics") if isinstance(group.get("metrics"), dict) else {},
            "derived_metrics": group.get("derived_metrics") if isinstance(group.get("derived_metrics"), dict) else {},
        }
    return output


def _profile_acoustic_differences(run: dict[str, Any]) -> dict[str, Any]:
    groups = run["profiles"].get("groups")
    if not isinstance(groups, dict) or not groups:
        return {}
    output: dict[str, Any] = {}
    for source, group in groups.items():
        if not isinstance(group, dict):
            continue
        metrics_stats = group.get("metrics") if isinstance(group.get("metrics"), dict) else {}
        derived_stats = group.get("derived_metrics") if isinstance(group.get("derived_metrics"), dict) else {}
        metric_rows: dict[str, Any] = {}
        for key, profile_stats in metrics_stats.items():
            if not isinstance(profile_stats, dict):
                continue
            comparison = _profile_metric_difference(
                [row.get("metrics", {}).get(key) for row in run["rows"]], profile_stats
            )
            if comparison["profile_n"] == 0 and comparison["variant_n"] == 0:
                continue
            metric_rows[key] = comparison
        derived_rows: dict[str, Any] = {}
        for key in ("speech_rate_wps", "speech_rate_cps"):
            profile_stats = derived_stats.get(key) if isinstance(derived_stats.get(key), dict) else {}
            comparison = _profile_metric_difference([row.get(key) for row in run["rows"]], profile_stats)
            if comparison["profile_n"] == 0 and comparison["variant_n"] == 0:
                continue
            derived_rows[key] = comparison
        status = "ok" if (metric_rows or derived_rows) else "not_available"
        output[source] = {
            "status": status,
            "embedding_status": group.get("embedding_status"),
            "metrics": metric_rows,
            "derived_metrics": derived_rows,
        }
    return output


def _run_summary(run: dict[str, Any], profile_maps: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = run["rows"]
    total_s = sum(row["wer"]["S"] for row in rows)
    total_d = sum(row["wer"]["D"] for row in rows)
    total_i = sum(row["wer"]["I"] for row in rows)
    total_ref_words = sum(row["wer"]["ref_words"] for row in rows)
    total_edits = sum(row["cer"]["edits"] for row in rows)
    total_ref_chars = sum(row["cer"]["ref_chars"] for row in rows)
    sim_best_stats = _stats([row["sim"].get("sim_best") for row in rows])
    sim_centroid_stats = _stats([row["sim"].get("sim_centroid") for row in rows])
    speech_stats = _stats([row.get("speech_rate_wps") for row in rows])
    speech_hyp_stats = _stats([row.get("speech_rate_hyp_wps") for row in rows])
    speech_cps_stats = _stats([row.get("speech_rate_cps") for row in rows])
    metric_keys = sorted({key for row in rows for key in row.get("metrics", {})})
    audio_metrics: dict[str, Any] = {}
    for key in metric_keys:
        audio_metrics[key] = _stats([row.get("metrics", {}).get(key) for row in rows])
    profile_summaries: dict[str, Any] = {}
    for source, info in profile_maps.items():
        cos_vals = [info["cosine"].get(pid) for pid in run["phrases"]]
        cos_stats = _stats(cos_vals)
        dist_vals = [None if v is None else 1.0 - float(v) for v in cos_vals]
        dist_stats = _stats(dist_vals)
        centroid_ok = any(v is not None for v in cos_vals)
        if not run["embeddings"]:
            status = "not_available"
        elif centroid_ok:
            status = "ok"
        else:
            status = info["status"] if info["status"] != "ok" else "unavailable"
        profile_summaries[source] = {
            "status": status,
            "n": cos_stats["n"],
            "missing": cos_stats["missing"],
            "mean_cosine": cos_stats["mean"],
            "p05_cosine": cos_stats["p05"],
            "min_cosine": cos_stats["min"],
            "max_cosine": cos_stats["max"],
            "mean_distance": dist_stats["mean"],
            "p05_distance": dist_stats["p05"],
            "min_distance": dist_stats["min"],
            "max_distance": dist_stats["max"],
        }
    return {
        "n_phrases": len(rows),
        "wer": {
            "S": total_s,
            "D": total_d,
            "I": total_i,
            "ref_words": total_ref_words,
            "micro_pct": _pct_or_none(total_s + total_d + total_i, total_ref_words),
        },
        "cer": {
            "edits": total_edits,
            "ref_chars": total_ref_chars,
            "micro_pct": _pct_or_none(total_edits, total_ref_chars),
        },
        "sim": {
            "n": sim_best_stats["n"],
            "missing": sim_best_stats["missing"],
            "best_mean": sim_best_stats["mean"],
            "best_p05": sim_best_stats["p05"],
            "best_min": sim_best_stats["min"],
            "best_max": sim_best_stats["max"],
            "centroid_mean": sim_centroid_stats["mean"],
            "centroid_p05": sim_centroid_stats["p05"],
            "centroid_min": sim_centroid_stats["min"],
            "centroid_max": sim_centroid_stats["max"],
        },
        "speech_rate": {
            "wps": speech_stats,
            "hyp_wps": speech_hyp_stats,
            "cps": speech_cps_stats,
        },
        "audio": {
            "metrics": audio_metrics,
            "flags_count": sum(len(row.get("flags", [])) for row in rows),
            "errors_count": sum(len(row.get("errors", [])) for row in rows),
            "errors_by_kind": _sum_error_kinds(rows),
        },
        "text_flags": {
            "count": sum(len(row.get("text_flags", [])) for row in rows),
            "counts": _text_flag_counts(rows),
        },
        "timestamp_issues": _timestamp_issue_rows(rows),
        "profile_distances": profile_summaries,
        "profile_acoustic": _profile_acoustic_differences(run),
    }


def _text_flag_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        for flag in row.get("text_flags", []):
            code = str(flag.get("code") or "unknown")
            counts[code] = counts.get(code, 0) + 1
    return dict(sorted(counts.items()))


def _timestamp_issue_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in rows:
        issues = row.get("timestamp_issues")
        if not isinstance(issues, list):
            duration = _metric_duration(row.get("metrics", {}))
            issues = _validate_flag_timestamps(row.get("flags", []), duration)
        if issues:
            result.append({"id": row["id"], "issues": issues})
    return result


def _flatten_summary(summary: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {
        "wer_micro_pct": summary["wer"].get("micro_pct"),
        "cer_micro_pct": summary["cer"].get("micro_pct"),
    }
    sim_keys = (
        "best_mean",
        "best_p05",
        "best_min",
        "best_max",
        "centroid_mean",
        "centroid_p05",
        "centroid_min",
        "centroid_max",
    )
    for key in sim_keys:
        flat[f"sim_{key}"] = summary["sim"].get(key)
    for prefix, stats_key in (
        ("speech_rate_wps", "wps"),
        ("speech_rate_hyp_wps", "hyp_wps"),
        ("speech_rate_cps", "cps"),
    ):
        speech = summary.get("speech_rate", {}).get(stats_key, {})
        for stat_key in ("mean", "p05", "min", "max"):
            flat[f"{prefix}_{stat_key}"] = speech.get(stat_key)
    for source, block in summary.get("profile_acoustic", {}).items():
        if not isinstance(block, dict):
            continue
        for key, comparison in block.get("metrics", {}).items():
            for field in ("difference", "abs_difference", "mean_abs_phrase_difference"):
                flat[f"profile_acoustic.{source}.{key}.{field}"] = comparison.get(field)
        for key, comparison in block.get("derived_metrics", {}).items():
            for field in ("difference", "abs_difference", "mean_abs_phrase_difference"):
                flat[f"profile_acoustic.{source}.{key}.{field}"] = comparison.get(field)
    for metric_key, stats in summary["audio"]["metrics"].items():
        for stat_key in ("mean", "p05", "min", "max"):
            flat[f"audio.{metric_key}.{stat_key}"] = stats.get(stat_key)
    for source, stats in summary.get("profile_distances", {}).items():
        for stat_key in ("mean_cosine", "mean_distance", "p05_cosine", "p05_distance"):
            flat[f"profile.{source}.{stat_key}"] = stats.get(stat_key)
    flat["audio_flags_count"] = summary["audio"].get("flags_count")
    flat["audio_errors_count"] = summary["audio"].get("errors_count")
    for kind in STATUS_KINDS:
        flat[f"audio_errors_{kind}_count"] = summary["audio"].get("errors_by_kind", {}).get(kind)
    flat["text_flags_count"] = summary["text_flags"].get("count")
    flat["timestamp_issues_count"] = sum(len(item.get("issues", [])) for item in summary.get("timestamp_issues", []))
    return flat


def _seed_variability(
    variant_runs: dict[int, dict[str, Any]], scalar_by_seed: dict[int, dict[str, Any]], ids: list[str]
) -> dict[str, Any]:
    seeds = sorted(variant_runs)
    all_keys = sorted({key for scalars in scalar_by_seed.values() for key in scalars})
    metrics: dict[str, Any] = {}
    for key in all_keys:
        values_by_seed = {str(seed): _round_or_none(scalar_by_seed[seed].get(key)) for seed in seeds}
        numeric = [v for v in values_by_seed.values() if _is_number(v)]
        stats = _stats(numeric)
        std = None
        value_range = None
        if len(numeric) >= 2:
            mean_val = sum(float(v) for v in numeric) / len(numeric)
            variance = sum((float(v) - mean_val) ** 2 for v in numeric) / (len(numeric) - 1)
            std = _round_or_none(math.sqrt(variance))
            value_range = _round_or_none(max(numeric) - min(numeric))
        metrics[key] = {
            "n_seeds": len(seeds),
            "n_values": len(numeric),
            "mean": stats["mean"],
            "std": std,
            "min": stats["min"],
            "max": stats["max"],
            "range": value_range,
            "values": values_by_seed,
        }
    phrase_variability: dict[str, Any] = {}
    for metric_name in CORE_PHRASE_METRICS:
        per_phrase: dict[str, Any] = {}
        for pid in ids:
            values_by_seed: dict[str, Any] = {}
            numeric: list[float] = []
            for seed in seeds:
                row = variant_runs[seed]["rows_by_id"][pid]
                if metric_name == "wer_pct":
                    value = row["wer"].get("wer_pct")
                elif metric_name == "cer_pct":
                    value = row["cer"].get("cer_pct")
                elif metric_name in ("speech_rate_wps", "speech_rate_hyp_wps", "speech_rate_cps"):
                    value = row.get(metric_name)
                else:
                    value = row["sim"].get(metric_name)
                rounded = _round_or_none(value)
                values_by_seed[str(seed)] = rounded
                if rounded is not None:
                    numeric.append(rounded)
            stats = _stats(numeric)
            std = None
            if len(numeric) >= 2:
                mean_val = sum(numeric) / len(numeric)
                variance = sum((v - mean_val) ** 2 for v in numeric) / (len(numeric) - 1)
                std = _round_or_none(math.sqrt(variance))
            per_phrase[pid] = {
                "n_seeds": len(seeds),
                "n_values": len(numeric),
                "mean": stats["mean"],
                "std": std,
                "min": stats["min"],
                "max": stats["max"],
                "values": values_by_seed,
            }
        phrase_variability[metric_name] = per_phrase
    return {
        "n_seeds": len(seeds),
        "status": "ok" if len(seeds) >= 2 else "insufficient",
        "note": "std uses sample std (ddof=1) and is N/A when fewer than 2 seeds have a value; missing values are N/A",
        "metrics": metrics,
        "per_phrase": phrase_variability,
    }


def _paired_comparison(
    baseline_runs: dict[int, dict[str, Any]],
    variant_runs: dict[int, dict[str, Any]],
    seeds: list[int],
    ids: list[str],
    baseline_scalars: dict[int, dict[str, Any]],
    variant_scalars: dict[int, dict[str, Any]],
    baseline_phrase_metrics: dict[int, dict[str, dict[str, Any]]],
    variant_phrase_metrics: dict[int, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    per_phrase: list[dict[str, Any]] = []
    deltas_by_metric: dict[str, list[float]] = {}
    base_values_by_metric: dict[str, list[float]] = {}
    var_values_by_metric: dict[str, list[float]] = {}
    missing_by_metric: dict[str, int] = {}
    total_pairs = 0
    for seed in seeds:
        base_run = baseline_runs[seed]
        var_run = variant_runs[seed]
        for idx, pid in enumerate(ids):
            base_seed = base_run["rows_by_id"][pid]["seed"]
            var_seed = var_run["rows_by_id"][pid]["seed"]
            expected_seed = seed * 1000 + idx
            if base_seed != expected_seed or var_seed != expected_seed:
                raise ExtendedError(f"paired seed mismatch for {pid} seed_base={seed}")
            base_m = baseline_phrase_metrics[seed][pid]
            var_m = variant_phrase_metrics[seed][pid]
            keys = sorted(set(base_m) | set(var_m))
            entry_metrics: dict[str, Any] = {}
            for key in keys:
                bval = _round_or_none(base_m.get(key))
                vval = _round_or_none(var_m.get(key))
                if bval is not None and vval is not None:
                    delta = _round_or_none(vval - bval)
                    deltas_by_metric.setdefault(key, []).append(float(delta))
                    base_values_by_metric.setdefault(key, []).append(float(bval))
                    var_values_by_metric.setdefault(key, []).append(float(vval))
                else:
                    delta = None
                    missing_by_metric[key] = missing_by_metric.get(key, 0) + 1
                    deltas_by_metric.setdefault(key, [])
                    base_values_by_metric.setdefault(key, [])
                    var_values_by_metric.setdefault(key, [])
                entry_metrics[key] = {"baseline": bval, "variant": vval, "delta": delta}
            per_phrase.append(
                {
                    "id": pid,
                    "seed_base": seed,
                    "seed": base_seed,
                    "metrics": entry_metrics,
                }
            )
            total_pairs += 1
    metric_summary: dict[str, Any] = {}
    all_keys = sorted(set(deltas_by_metric) | set(missing_by_metric))
    for key in all_keys:
        deltas = deltas_by_metric.get(key, [])
        base_vals = base_values_by_metric.get(key, [])
        var_vals = var_values_by_metric.get(key, [])
        n = len(deltas)
        if n > 0:
            ordered = sorted(deltas)
            mid = len(ordered) // 2
            median = ordered[mid] if len(ordered) % 2 == 1 else (ordered[mid - 1] + ordered[mid]) / 2.0
            summary = {
                "n": n,
                "missing": total_pairs - n,
                "baseline_mean": _round_or_none(sum(base_vals) / n),
                "variant_mean": _round_or_none(sum(var_vals) / n),
                "delta_mean": _round_or_none(sum(deltas) / n),
                "delta_median": _round_or_none(median),
                "delta_min": _round_or_none(min(deltas)),
                "delta_max": _round_or_none(max(deltas)),
            }
        else:
            summary = {
                "n": 0,
                "missing": total_pairs,
                "baseline_mean": None,
                "variant_mean": None,
                "delta_mean": None,
                "delta_median": None,
                "delta_min": None,
                "delta_max": None,
            }
        metric_summary[key] = summary
    summary_deltas: dict[str, Any] = {}
    for seed in seeds:
        b_scalars = baseline_scalars[seed]
        v_scalars = variant_scalars[seed]
        keys = sorted(set(b_scalars) | set(v_scalars))
        seed_out: dict[str, Any] = {}
        for key in keys:
            bval = _round_or_none(b_scalars.get(key))
            vval = _round_or_none(v_scalars.get(key))
            delta = _round_or_none(vval - bval) if bval is not None and vval is not None else None
            seed_out[key] = {"baseline": bval, "variant": vval, "delta": delta}
        summary_deltas[str(seed)] = seed_out

    def _flag_signature(flag: dict[str, Any]) -> str:
        def _round_ts(value: Any) -> Any:
            return round(float(value), 3) if _is_number(value) and math.isfinite(float(value)) else value

        normalized = {
            "code": flag.get("code") or flag.get("name") or flag.get("type"),
            "start_s": _round_ts(flag.get("start_s")),
            "end_s": _round_ts(flag.get("end_s")),
            "time_s": _round_ts(flag.get("time_s")),
        }
        return json.dumps(normalized, sort_keys=True, ensure_ascii=False)

    new_flags: list[dict[str, Any]] = []
    for seed in seeds:
        base_run = baseline_runs[seed]
        var_run = variant_runs[seed]
        for pid in ids:
            base_sigs = {
                _flag_signature(flag)
                for flag in base_run["rows_by_id"][pid].get("flags", [])
                if isinstance(flag, dict)
            }
            for flag in var_run["rows_by_id"][pid].get("flags", []):
                if not isinstance(flag, dict):
                    continue
                if _flag_signature(flag) in base_sigs:
                    continue
                timestamps = {key: _json_safe(flag[key]) for key in TIMESTAMP_KEYS if key in flag}
                new_flags.append(
                    {
                        "seed_base": seed,
                        "id": pid,
                        "flag": flag,
                        "timestamps": timestamps,
                    }
                )
    return {
        "n_pairs": total_pairs,
        "metrics": metric_summary,
        "per_phrase": per_phrase,
        "summary_deltas": summary_deltas,
        "new_flags": new_flags,
    }


def _md_escape(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _fmt_num(value: Any, digits: int = 4) -> str:
    if not _is_number(value) or not math.isfinite(float(value)):
        return "N/A"
    return f"{float(value):.{digits}f}"


def _fmt_count(value: Any) -> str:
    if not _is_int(value):
        return "N/A"
    return str(value)


def _render_report(doc: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Extended eval comparison")
    lines.append("")
    lines.append(f"- Baseline variant: `{doc['baseline']}`")
    lines.append(f"- Generated (UTC): {doc['created']}")
    lines.append(
        "- No single score or ranking is computed: every metric is reported separately; decide per metric."
    )
    lines.append("- Missing values are `N/A` (JSON `null`), never `0`.")
    comp = doc["comparability"]
    if comp.get("status") == "ok":
        lines.append("- Comparability: strict — all required conditions and content identities verified.")
    else:
        lines.append("- Comparability: NOT STRICT — required content identity is missing upstream (see reasons).")
    lines.append(
        f"- Sets: {comp['n_phrases']} phrases, phrases_sha256 `{comp['phrases_sha256']}`, "
        f"seed bases {comp['seeds']}"
    )
    checks = comp.get("checks", [])
    verified = [item["name"] for item in checks if isinstance(item, dict) and item.get("status") == "verified"]
    not_verified = [
        f"{item['name']}={item.get('status')}"
        for item in checks
        if isinstance(item, dict) and item.get("status") != "verified"
    ]
    lines.append(f"- Verified conditions: {', '.join(verified) if verified else 'none'}")
    if not_verified:
        lines.append(f"- Not verified / not applicable conditions: {', '.join(not_verified)}")
    for reason in comp.get("not_strict_reasons", []):
        lines.append(
            f"  - NOT STRICT [{reason.get('code')}] variant `{reason.get('variant')}` seed {reason.get('seed')}: "
            f"{reason.get('detail')} ({reason.get('dir')})"
        )
    lines.append("")
    lines.append("## Variants and seeds")
    lines.append("")
    lines.append("| variant | seeds | run dirs |")
    lines.append("|---|---|---|")
    for variant, info in doc["variants"].items():
        seed_txt = ", ".join(str(seed) for seed in info["seeds"])
        dirs = ", ".join(f"`{_md_escape(info['run_dirs'][str(seed)])}`" for seed in info["seeds"])
        lines.append(f"| {_md_escape(variant)} | {seed_txt} | {dirs} |")
    lines.append("")
    lines.append("## Provenance")
    lines.append("")
    provenance = doc.get("provenance", {})
    global_cfg = provenance.get("global_synthesis_config", {})
    params_json = json.dumps(global_cfg.get("params"), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    lines.append(
        f"- Global synthesis conditions: instruct `{global_cfg.get('instruct')}`, "
        f"sampling_rate {global_cfg.get('sampling_rate')}, params `{params_json}`"
    )
    lines.append(f"- Recorded SIM refs: `{json.dumps(provenance.get('sim_refs_recorded'), ensure_ascii=False)}`")
    lines.append("")
    lines.append(
        "| variant | model | model_sha256 | lora_adapter | adapter_sha256 | base_model | base_model_sha256 |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for variant, prov in provenance.get("variants", {}).items():
        ident = prov.get("model_identity", {})
        lines.append(
            f"| {_md_escape(variant)} | {_md_escape(ident.get('model'))} | {_md_escape(ident.get('model_sha256'))} | "
            f"{_md_escape(ident.get('lora_adapter'))} | {_md_escape(ident.get('adapter_sha256'))} | "
            f"{_md_escape(ident.get('base_model'))} | {_md_escape(ident.get('base_model_sha256'))} |"
        )
    lines.append("")
    lines.append("## Evaluation identity linkage")
    lines.append("")
    linkage = doc.get("identity_linkage") or {}
    lines.append(
        "- Identity linkage is checked within each variant across seeds; different variants are "
        "not required to share build/checkpoint identity."
    )
    lines.append(f"- Overall linkage status: `{linkage.get('status', 'unavailable')}`")
    lines.append("")
    lines.append("| variant | status | n runs | available | complete | consistent | weights consistent |")
    lines.append("|---|---|---|---|---|---|---|")
    for variant, info in (linkage.get("variants") or {}).items():
        lines.append(
            f"| {_md_escape(variant)} | {info.get('status')} | {_fmt_count(info.get('n_runs'))} | "
            f"{info.get('available')} | {info.get('complete')} | {info.get('consistent')} | "
            f"{info.get('weights_consistent')} |"
        )
    lines.append("")
    for variant, info in (linkage.get("variants") or {}).items():
        for run in info.get("runs", []):
            ident = run.get("evaluation_identity")
            seed = run.get("seed")
            if ident is None:
                lines.append(
                    f"- Variant `{_md_escape(variant)}` seed {seed}: evaluation identity unavailable "
                    "(legacy or missing)"
                )
            elif ident.get("kind") == "build":
                lines.append(
                    f"- Variant `{_md_escape(variant)}` seed {seed}: build `{ident.get('build_id')}` "
                    f"manifest `{ident.get('build_manifest_sha256')}` status `{ident.get('build_status')}` "
                    f"payload `{json.dumps(ident.get('payload'), ensure_ascii=False, sort_keys=True)}`"
                )
            elif ident.get("kind") == "checkpoint":
                adapter = ident.get("adapter") or {}
                lines.append(
                    f"- Variant `{_md_escape(variant)}` seed {seed}: checkpoint adapter "
                    f"`{adapter.get('sha256')}` bytes {_fmt_count(adapter.get('bytes'))}"
                )
            else:
                lines.append(
                    f"- Variant `{_md_escape(variant)}` seed {seed}: {ident.get('kind')} identity "
                    f"`{json.dumps(ident.get('payload'), ensure_ascii=False, sort_keys=True)}`"
                )
        for issue in info.get("linkage_drift", []):
            lines.append(
                f"- LINKAGE DRIFT variant `{_md_escape(variant)}` [{issue.get('code')}]: {issue.get('detail')}"
            )
        for issue in info.get("conflicts", []):
            lines.append(
                f"- CONFLICT variant `{_md_escape(variant)}` [{issue.get('code')}]: {issue.get('detail')}"
            )
        for ref in info.get("missing", []):
            lines.append(
                f"- identity missing for variant `{_md_escape(variant)}` seed {ref.get('seed')} "
                f"dir `{_md_escape(ref.get('dir'))}`"
            )
    lines.append("")
    lines.append("## Summary by seed")
    lines.append("")
    lines.append(
        "| variant | seed | WER micro % | CER micro % | SIM best mean | SIM best p05 | SIM centroid mean | "
        "SIM centroid p05 | speech WPS | speech WPS hyp | audio flags | audio errors | text flags | timestamp issues |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for variant, info in doc["variants"].items():
        for seed in info["seeds"]:
            summary = info["summary_by_seed"][str(seed)]
            timestamp_count = sum(len(item.get("issues", [])) for item in summary.get("timestamp_issues", []))
            speech = summary.get("speech_rate", {})
            lines.append(
                f"| {_md_escape(variant)} | {seed} | {_fmt_num(summary['wer']['micro_pct'])} | "
                f"{_fmt_num(summary['cer']['micro_pct'])} | {_fmt_num(summary['sim']['best_mean'])} | "
                f"{_fmt_num(summary['sim']['best_p05'])} | {_fmt_num(summary['sim']['centroid_mean'])} | "
                f"{_fmt_num(summary['sim']['centroid_p05'])} | "
                f"{_fmt_num(speech.get('wps', {}).get('mean'))} | "
                f"{_fmt_num(speech.get('hyp_wps', {}).get('mean'))} | "
                f"{_fmt_count(summary['audio']['flags_count'])} | "
                f"{_fmt_count(summary['audio']['errors_count'])} | {_fmt_count(summary['text_flags']['count'])} | "
                f"{_fmt_count(timestamp_count)} |"
            )
    lines.append("")
    lines.append("### Audio status counts by seed (error string prefixes)")
    lines.append("")
    lines.append("| variant | seed | unavailable | error | not_applicable | other |")
    lines.append("|---|---|---|---|---|---|")
    for variant, info in doc["variants"].items():
        for seed in info["seeds"]:
            kinds = info["summary_by_seed"][str(seed)].get("audio", {}).get("errors_by_kind", {})
            lines.append(
                f"| {_md_escape(variant)} | {seed} | {_fmt_count(kinds.get('unavailable'))} | "
                f"{_fmt_count(kinds.get('error'))} | {_fmt_count(kinds.get('not_applicable'))} | "
                f"{_fmt_count(kinds.get('other'))} |"
            )
    lines.append("")
    lines.append("## Audio metric aggregates by seed")
    lines.append("")
    lines.append("| variant | seed | metric | n | missing | mean | p05 | min | max |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    have_audio_rows = False
    for variant, info in doc["variants"].items():
        for seed in info["seeds"]:
            audio_metrics = info["summary_by_seed"][str(seed)]["audio"]["metrics"]
            for metric, stats in audio_metrics.items():
                have_audio_rows = True
                lines.append(
                    f"| {_md_escape(variant)} | {seed} | {_md_escape(metric)} | {_fmt_count(stats['n'])} | "
                    f"{_fmt_count(stats['missing'])} | {_fmt_num(stats['mean'])} | {_fmt_num(stats['p05'])} | "
                    f"{_fmt_num(stats['min'])} | {_fmt_num(stats['max'])} |"
                )
    if not have_audio_rows:
        lines.append("| N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
    lines.append("")
    lines.append("## Paired deltas vs baseline")
    lines.append("")
    lines.append(
        "Paired by identical phrase id and actual seed; delta = variant - baseline. "
        "Rows with a missing side are counted under `missing` and contribute no delta."
    )
    lines.append("")
    if not doc["comparisons"]:
        lines.append("N/A (no non-baseline variants in this comparison)")
        lines.append("")
    for variant, comp_info in doc["comparisons"].items():
        lines.append(f"### {variant} vs {doc['baseline']}")
        lines.append("")
        lines.append(
            "| metric | n | missing | baseline mean | variant mean | delta mean | delta median "
            "| delta min | delta max |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for metric, stats in comp_info["paired"]["metrics"].items():
            lines.append(
                f"| {_md_escape(metric)} | {_fmt_count(stats['n'])} | {_fmt_count(stats['missing'])} | "
                f"{_fmt_num(stats['baseline_mean'])} | {_fmt_num(stats['variant_mean'])} | "
                f"{_fmt_num(stats['delta_mean'])} | {_fmt_num(stats['delta_median'])} | "
                f"{_fmt_num(stats['delta_min'])} | {_fmt_num(stats['delta_max'])} |"
            )
        lines.append("")
        lines.append("Run-level summary deltas by seed (micro/mean/p05 metrics):")
        lines.append("")
        lines.append("| seed | metric | baseline | variant | delta |")
        lines.append("|---|---|---|---|---|")
        for seed, seed_metrics in comp_info["paired"]["summary_deltas"].items():
            for metric, values in seed_metrics.items():
                if metric.startswith(
                    (
                        "wer_micro",
                        "cer_micro",
                        "sim_",
                        "speech_rate",
                        "profile.",
                        "audio_flags",
                        "audio_errors",
                        "text_flags",
                        "timestamp",
                    )
                ):
                    lines.append(
                        f"| {seed} | {_md_escape(metric)} | {_fmt_num(values['baseline'])} | "
                        f"{_fmt_num(values['variant'])} | {_fmt_num(values['delta'])} |"
                    )
        lines.append("")
    lines.append("## Seed variability")
    lines.append("")
    lines.append("| variant | metric | n seeds | n values | mean | std | min | max | range |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for variant, info in doc["variants"].items():
        variability = info["seed_variability"]
        for metric, stats in variability["metrics"].items():
            keep_prefixes = ("wer_micro", "cer_micro", "sim_", "speech_rate", "profile.")
            if stats["mean"] is None and not metric.startswith(keep_prefixes):
                continue
            lines.append(
                f"| {_md_escape(variant)} | {_md_escape(metric)} | {_fmt_count(stats['n_seeds'])} | "
                f"{_fmt_count(stats['n_values'])} | {_fmt_num(stats['mean'])} | {_fmt_num(stats['std'])} | "
                f"{_fmt_num(stats['min'])} | {_fmt_num(stats['max'])} | {_fmt_num(stats['range'])} |"
            )
    lines.append("")
    lines.append("## Embedding cosine consistency (L2-normalized embeddings)")
    lines.append("")
    lines.append("### Between different phrases (per run/seed)")
    lines.append("")
    lines.append("| variant | seed | status | n vectors | n pairs | mean cosine | p05 | min | max |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for variant, info in doc["variants"].items():
        for seed in info["seeds"]:
            stats = info["embedding_consistency"]["between_phrases"]["per_seed"][str(seed)]
            lines.append(
                f"| {_md_escape(variant)} | {seed} | {stats['status']} | {_fmt_count(stats['n_vectors'])} | "
                f"{_fmt_count(stats['n_pairs'])} | {_fmt_num(stats['mean'])} | {_fmt_num(stats['p05'])} | "
                f"{_fmt_num(stats['min'])} | {_fmt_num(stats['max'])} |"
            )
    lines.append("")
    lines.append("### Between seeds of the same phrase")
    lines.append("")
    lines.append("| variant | status | n seeds | phrases with >=2 seeds | n pairs | mean cosine | p05 | min | max |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for variant, info in doc["variants"].items():
        stats = info["embedding_consistency"]["between_seeds"]
        lines.append(
            f"| {_md_escape(variant)} | {stats['status']} | {_fmt_count(stats['n_seeds'])} | "
            f"{_fmt_count(stats['n_phrases_multi'])} | {_fmt_count(stats['n_pairs'])} | "
            f"{_fmt_num(stats['mean'])} | {_fmt_num(stats['p05'])} | {_fmt_num(stats['min'])} | "
            f"{_fmt_num(stats['max'])} |"
        )
    lines.append("")
    lines.append("## Profile distributions (source=game / source=teacher, split=dev only)")
    lines.append("")
    lines.append("| source | metric | n | missing | mean | p05 | p50 | p95 | min | max |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    profile_dist_rows = 0
    for source, group in doc.get("profile_distributions", {}).items():
        if not isinstance(group, dict):
            continue
        for metric, stats in group.get("metrics", {}).items():
            if not _is_profile_report_metric(metric) or not isinstance(stats, dict) or not stats.get("n"):
                continue
            profile_dist_rows += 1
            lines.append(
                f"| {_md_escape(source)} | {_md_escape(metric)} | {_fmt_count(stats['n'])} | "
                f"{_fmt_count(stats['missing'])} | {_fmt_num(stats['mean'])} | {_fmt_num(stats['p05'])} | "
                f"{_fmt_num(stats['p50'])} | {_fmt_num(stats['p95'])} | {_fmt_num(stats['min'])} | "
                f"{_fmt_num(stats['max'])} |"
            )
        for metric, stats in group.get("derived_metrics", {}).items():
            if metric not in ("speech_rate_wps", "speech_rate_cps"):
                continue
            if not isinstance(stats, dict) or not stats.get("n"):
                continue
            profile_dist_rows += 1
            lines.append(
                f"| {_md_escape(source)} | text.{_md_escape(metric)} | {_fmt_count(stats['n'])} | "
                f"{_fmt_count(stats['missing'])} | {_fmt_num(stats['mean'])} | {_fmt_num(stats['p05'])} | "
                f"{_fmt_num(stats['p50'])} | {_fmt_num(stats['p95'])} | {_fmt_num(stats['min'])} | "
                f"{_fmt_num(stats['max'])} |"
            )
    if not profile_dist_rows:
        lines.append("| N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
    lines.append("")
    lines.append("## Acoustic differences to profiles (per variant/seed/source, works without speaker)")
    lines.append("")
    lines.append(
        "| variant | seed | source | metric | profile_n | profile_mean | variant_n | variant_mean | "
        "difference | abs_difference | mean_abs_phrase_difference |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    acoustic_rows = 0
    for variant, info in doc["variants"].items():
        for seed in info["seeds"]:
            acoustic = info["summary_by_seed"][str(seed)].get("profile_acoustic", {})
            for source, block in acoustic.items():
                if not isinstance(block, dict):
                    continue
                entries: list[tuple[str, dict[str, Any]]] = []
                for metric, comparison in block.get("metrics", {}).items():
                    if _is_profile_report_metric(metric):
                        entries.append((metric, comparison))
                for metric, comparison in block.get("derived_metrics", {}).items():
                    entries.append((f"text.{metric}", comparison))
                for metric, comparison in sorted(entries):
                    if comparison.get("profile_mean") is None and comparison.get("variant_mean") is None:
                        continue
                    acoustic_rows += 1
                    lines.append(
                        f"| {_md_escape(variant)} | {seed} | {_md_escape(source)} | {_md_escape(metric)} | "
                        f"{_fmt_count(comparison.get('profile_n'))} | {_fmt_num(comparison.get('profile_mean'))} | "
                        f"{_fmt_count(comparison.get('variant_n'))} | {_fmt_num(comparison.get('variant_mean'))} | "
                        f"{_fmt_num(comparison.get('difference'))} | {_fmt_num(comparison.get('abs_difference'))} | "
                        f"{_fmt_num(comparison.get('mean_abs_phrase_difference'))} |"
                    )
    if not acoustic_rows:
        lines.append("| N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
    lines.append("")
    lines.append("## Distances to V2 profiles (source=game / source=teacher, split=dev, separate)")
    lines.append("")
    lines.append(
        "| variant | seed | source | status | n | missing | mean cosine | mean distance | p05 cosine | p05 distance |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    profile_rows = 0
    for variant, info in doc["variants"].items():
        for seed in info["seeds"]:
            profile_summary = info["summary_by_seed"][str(seed)].get("profile_distances", {})
            for source, stats in profile_summary.items():
                profile_rows += 1
                lines.append(
                    f"| {_md_escape(variant)} | {seed} | {_md_escape(source)} | {stats['status']} | "
                    f"{_fmt_count(stats['n'])} | {_fmt_count(stats['missing'])} | {_fmt_num(stats['mean_cosine'])} | "
                    f"{_fmt_num(stats['mean_distance'])} | {_fmt_num(stats['p05_cosine'])} | "
                    f"{_fmt_num(stats['p05_distance'])} |"
                )
    if not profile_rows:
        lines.append("| N/A | N/A | N/A | not_provided | N/A | N/A | N/A | N/A | N/A | N/A |")
    lines.append("")
    lines.append("## Timestamp problems")
    lines.append("")
    for variant, info in doc["variants"].items():
        timestamp_info = info["timestamp_problems"]
        lines.append(
            f"- `{variant}`: invalid flag timestamp issues = {timestamp_info['count']}, "
            f"timed flags = {timestamp_info['timed_flags_count']}"
        )
        for item in timestamp_info["invalid_flag_timestamps"]:
            issues_json = json.dumps(item["issues"], ensure_ascii=False)
            lines.append(f"  - seed {item['seed_base']} `{item['id']}`: {issues_json}")
    lines.append("")
    lines.append("### New flags vs baseline (with timestamps when present)")
    lines.append("")
    lines.append("| variant | seed | id | flag code | timestamps | raw flag |")
    lines.append("|---|---|---|---|---|---|")
    new_flag_rows = 0
    for variant, comp_info in doc["comparisons"].items():
        for item in comp_info["paired"]["new_flags"]:
            new_flag_rows += 1
            flag = item["flag"]
            code = flag.get("code") or flag.get("name") or flag.get("type")
            ts = json.dumps(item["timestamps"], ensure_ascii=False)
            raw = json.dumps(flag, ensure_ascii=False)
            lines.append(
                f"| {_md_escape(variant)} | {item['seed_base']} | {_md_escape(item['id'])} | "
                f"{_md_escape(code if code is not None else 'N/A')} | {_md_escape(ts)} | {_md_escape(raw)} |"
            )
    if not new_flag_rows:
        lines.append("| N/A | N/A | N/A | N/A | N/A | N/A |")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- No single score, rating or ranking is produced; all metrics are separate.")
    lines.append("- `N/A` means the value is unavailable; it is never replaced by `0`.")
    lines.append("- Cosine consistency uses L2-normalized embeddings (cosine == dot product).")
    lines.append("- Distances to profiles are `1 - cosine` against per-source dev profile centroids.")
    lines.append("")
    return "\n".join(lines)


def _variant_timestamp_problems(variant_runs: dict[int, dict[str, Any]], ids: list[str]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    timed_flags = 0
    total_issues = 0
    for seed in sorted(variant_runs):
        run = variant_runs[seed]
        for pid in ids:
            row = run["rows_by_id"][pid]
            flags = [flag for flag in row.get("flags", []) if isinstance(flag, dict)]
            for flag in flags:
                if any(key in flag for key in TIMESTAMP_KEYS):
                    timed_flags += 1
            issues = row.get("timestamp_issues")
            if not isinstance(issues, list):
                issues = _validate_flag_timestamps(flags, _metric_duration(row.get("metrics", {})))
            if issues:
                total_issues += len(issues)
                entries.append({"seed_base": seed, "id": pid, "issues": _json_safe(issues)})
    return {
        "count": total_issues,
        "timed_flags_count": timed_flags,
        "invalid_flag_timestamps": entries,
    }


def _compare_runs(runs: list[dict[str, Any]], baseline: str) -> dict[str, Any]:
    comp = _check_comparability(runs, baseline)
    variants: dict[str, dict[int, dict[str, Any]]] = comp["variants"]
    seeds: list[int] = comp["seeds"]
    ids: list[str] = comp["ids"]

    phrase_metrics_by_variant: dict[str, dict[int, dict[str, dict[str, Any]]]] = {}
    summaries_by_variant: dict[str, dict[int, dict[str, Any]]] = {}
    scalars_by_variant: dict[str, dict[int, dict[str, Any]]] = {}
    profile_maps_by_run: dict[str, dict[int, dict[str, dict[str, Any]]]] = {}
    embedding_between_by_run: dict[str, dict[int, dict[str, Any]]] = {}

    for variant, seed_map in variants.items():
        phrase_metrics_by_variant[variant] = {}
        summaries_by_variant[variant] = {}
        scalars_by_variant[variant] = {}
        profile_maps_by_run[variant] = {}
        embedding_between_by_run[variant] = {}
        for seed in seeds:
            run = seed_map[seed]
            profile_maps = _run_profile_maps(run)
            profile_maps_by_run[variant][seed] = profile_maps
            phrase_metrics = _phrase_metrics_for_run(run, profile_maps)
            phrase_metrics_by_variant[variant][seed] = phrase_metrics
            summary = _run_summary(run, profile_maps)
            summaries_by_variant[variant][seed] = summary
            scalars_by_variant[variant][seed] = _flatten_summary(summary)
            embedding_between_by_run[variant][seed] = _run_embedding_consistency(run)

    variants_doc: dict[str, Any] = {}
    for variant, seed_map in variants.items():
        seed_summaries = {str(seed): summaries_by_variant[variant][seed] for seed in seeds}
        between_phrases = {
            "per_seed": {str(seed): embedding_between_by_run[variant][seed] for seed in seeds},
            "overall": _aggregate_between_phrase_overall(seed_map, seeds),
        }
        variants_doc[variant] = {
            "is_baseline": variant == baseline,
            "seeds": seeds,
            "run_dirs": {str(seed): seed_map[seed]["dir"] for seed in seeds},
            "provenance": {
                "model_identity": seed_map[seeds[0]]["model_identity"],
                "model_identity_sha256": seed_map[seeds[0]]["model_identity_sha"],
            },
            "summary_by_seed": seed_summaries,
            "seed_variability": _seed_variability(seed_map, scalars_by_variant[variant], ids),
            "embedding_consistency": {
                "between_phrases": between_phrases,
                "between_seeds": _pairwise_seed_consistency(seed_map, ids),
            },
            "timestamp_problems": _variant_timestamp_problems(seed_map, ids),
            "identity_linkage": comp["identity_linkage"]["variants"][variant],
        }

    comparisons: dict[str, Any] = {}
    for variant in sorted(variants):
        if variant == baseline:
            continue
        comparisons[variant] = {
            "baseline": baseline,
            "seeds": seeds,
            "paired": _paired_comparison(
                variants[baseline],
                variants[variant],
                seeds,
                ids,
                scalars_by_variant[baseline],
                scalars_by_variant[variant],
                phrase_metrics_by_variant[baseline],
                phrase_metrics_by_variant[variant],
            ),
        }

    baseline_run = variants[baseline][seeds[0]]
    doc = {
        "schema_version": SCHEMA_VERSION,
        "kind": COMPARE_KIND,
        "created": _now_utc(),
        "baseline": baseline,
        "no_single_rating": True,
        "notes": [
            "No aggregate score, rating or ranking is produced; metrics are reported separately.",
            "Missing values are null/N/A and never replaced by 0.",
            "Cosine consistency uses L2-normalized embeddings.",
            "Profile distances are cosine distance (1 - cosine) to source-separated dev profiles.",
            "status=not_strict means required content hashes are absent upstream; "
            "conflicting known hashes are rejected.",
        ],
        "inputs": {
            "runs": [
                {
                    "dir": run["dir"],
                    "variant": run["variant"],
                    "seed": run["seed"],
                    "phrases_sha256": run["phrases_sha256"],
                    "audio_metrics_sha256": run["audio_metrics_sha"],
                    "profiles_signature": run["profiles_signature"],
                    "profiles_content_signature": run["profiles_content_sha"],
                    "global_synthesis_config_sha256": run["global_config_sha"],
                    "model_identity_sha256": run["model_identity_sha"],
                    "sim_refs_signature": run["sim_refs_signature"],
                }
                for run in runs
            ]
        },
        "comparability": {
            "status": comp["status"],
            "strict": comp["strict"],
            "not_strict_reasons": comp["not_strict_reasons"],
            "n_phrases": len(ids),
            "phrases": ids,
            "phrases_sha256": comp["phrases_sha256"],
            "seeds": seeds,
            "audio_metrics_sha256": comp["audio_metrics_sha"],
            "profiles_signature": comp["profiles_signature"],
            "profiles_content_signature": comp["profiles_content_sha"],
            "global_synthesis_config_sha256": comp["global_config_sha"],
            "global_synthesis_config": comp["global_config"],
            "sim_refs_signature": comp["sim_refs_signature"],
            "variant_model_identities": {
                variant: {
                    "model_identity_sha256": seed_map[seeds[0]]["model_identity_sha"],
                    "model_identity": seed_map[seeds[0]]["model_identity"],
                }
                for variant, seed_map in variants.items()
            },
            "baseline_audio_metrics": baseline_run["audio_metrics"],
            "baseline_sim_refs_recorded": baseline_run["sim_refs_recorded"],
            "checks": comp["checks"],
        },
        "provenance": {
            "global_synthesis_config": comp["global_config"],
            "global_synthesis_config_sha256": comp["global_config_sha"],
            "sim_refs_recorded": baseline_run["sim_refs_recorded"],
            "sim_refs_signature": comp["sim_refs_signature"],
            "profiles_content_signature": comp["profiles_content_sha"],
            "variants": {
                variant: {
                    "model_identity": seed_map[seeds[0]]["model_identity"],
                    "model_identity_sha256": seed_map[seeds[0]]["model_identity_sha"],
                    "runs": [
                        {
                            "seed": seed,
                            "dir": seed_map[seed]["dir"],
                            "model_identity_sha256": seed_map[seed]["model_identity_sha"],
                        }
                        for seed in seeds
                    ],
                }
                for variant, seed_map in variants.items()
            },
        },
        "identity_linkage": comp["identity_linkage"],
        "profile_distributions": _profile_distributions_doc(baseline_run),
        "variants": variants_doc,
        "comparisons": comparisons,
    }
    return doc


def _aggregate_between_phrase_overall(seed_map: dict[int, dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    cosines: list[float] = []
    n_vectors = 0
    any_embeddings = any(bool(seed_map[seed]["embeddings"]) for seed in seeds)
    for seed in seeds:
        run = seed_map[seed]
        vectors = run["embeddings"]
        ids = [pid for pid in run["phrases"] if pid in vectors]
        n_vectors += len(ids)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                cosines.append(_dot(vectors[ids[i]], vectors[ids[j]]))
    stats = _stats(cosines)
    if not any_embeddings:
        status = "not_available"
    elif not cosines:
        status = "insufficient"
    else:
        status = "ok"
    return {
        "status": status,
        "n_vectors": n_vectors,
        "n_pairs": len(cosines),
        "mean": stats["mean"],
        "p05": stats["p05"],
        "min": stats["min"],
        "max": stats["max"],
    }


def run_compare(args: argparse.Namespace) -> int:
    run_dirs: list[str] = []
    for group in args.runs:
        if isinstance(group, list):
            run_dirs.extend(group)
        else:
            run_dirs.append(group)
    if not run_dirs:
        raise ExtendedError("--runs requires at least one run directory")
    out_dir = Path(args.out)
    _ensure_new_out_dir(out_dir)
    baseline = args.baseline
    if not isinstance(baseline, str) or not baseline:
        raise ExtendedError("--baseline must be a non-empty variant name")
    runs = [_load_compare_run(run_dir) for run_dir in run_dirs]
    doc = _compare_runs(runs, baseline)
    report = _render_report(doc)
    variant_names = sorted(doc["variants"])
    print(
        f"[{'write' if args.write else 'dry-run'}] compare baseline={baseline} "
        f"variants={variant_names} seeds={doc['comparability']['seeds']} "
        f"phrases={doc['comparability']['n_phrases']}"
    )
    print(f"[{'write' if args.write else 'dry-run'}] comparisons={sorted(doc['comparisons'])} -> {out_dir}")
    if not args.write:
        print(f"[dry-run] no files written; pass --write to create {out_dir}")
        return 0
    files = {
        "comparison.json": _json_dumps(doc).encode("utf-8"),
        "report.md": report.encode("utf-8"),
    }
    _write_outputs(out_dir, files)
    print(f"[write] {out_dir}/comparison.json, {out_dir}/report.md")
    return 0


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    measure = sub.add_parser("measure", help="measure one variant/seed render (dry-run by default)")
    measure.add_argument("--audio-dir", required=True, help="dir with generation_meta.json and <id>.wav")
    measure.add_argument("--result", required=True, help="existing run_eval result JSON (wer/sim per_phrase)")
    measure.add_argument("--phrases", required=True, help="phrases JSONL")
    measure.add_argument("--refs", default=None, help="sim refs JSON to verify recorded hashes against")
    measure.add_argument("--manifest", action="append", default=None, help="V2 profile manifest JSONL (repeatable)")
    measure.add_argument("--audio-root", default=None, help="audio root for V2 profile manifest paths")
    measure.add_argument("--out", required=True, help="new output directory")
    measure.add_argument("--write", action="store_true", help="write outputs (default: dry-run)")
    measure.add_argument("--f0", action="store_true", help="enable F0 metrics in AudioMetrics")
    measure.add_argument("--speaker-dir", default=None, help="speaker embedding model dir for AudioMetrics")
    measure.add_argument("--nisqa-dir", default=None, help="NISQA model dir for AudioMetrics")

    compare = sub.add_parser("compare", help="compare measured runs against a baseline (dry-run by default)")
    compare.add_argument("--runs", action="extend", nargs="+", required=True, help="measure run directories")
    compare.add_argument("--baseline", required=True, help="baseline variant name")
    compare.add_argument("--out", required=True, help="new output directory")
    compare.add_argument("--write", action="store_true", help="write outputs (default: dry-run)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    try:
        if args.command == "measure":
            return run_measure(args)
        if args.command == "compare":
            return run_compare(args)
        raise ExtendedError(f"unknown command: {args.command}")
    except ExtendedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
