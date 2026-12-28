#!/usr/bin/env python3
"""Build per-model training views from the canonical dataset.

Reads ``artifacts/inputs/dataset/manifest.jsonl`` (canonical utterances + audio),
validates it strictly, then writes:

* ``artifacts/derived/omni/manifest_{train,dev}.jsonl`` — OmniVoice view with absolute POSIX
  ``audio_path`` values pointing at ``artifacts/inputs/dataset/audio/<clip_id>.wav``.
* ``artifacts/derived/piper/metadata_{train,val}.csv`` — Piper ``filename|text`` view
  (``val`` is the canonical ``dev`` split; audio stays in ``artifacts/inputs/dataset/audio``).
* ``artifacts/derived/piper/report.json`` — deterministic build/validation report.

Dry-run by default (validates and prints the plan, writes nothing); pass
``--yes`` to write the view files. Only the known view files are replaced;
unrelated files in the target directories are left untouched.

Run with the project Python (stdlib only):
  python -m mita.data.build_views
  python -m mita.data.build_views --yes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import unicodedata
import wave
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mita import paths  # noqa: E402

ROOT = paths.repo_root()

DEFAULT_DATASET_DIR = str(paths.inputs_root() / "dataset")
DEFAULT_OMNI_DIR = str(paths.derived_root() / "omni")
DEFAULT_PIPER_DIR = str(paths.derived_root() / "piper")
DEFAULT_EVAL = str(paths.eval_root() / "phrases.jsonl")

CANONICAL_FIELDS = (
    "clip_id",
    "phrase_id",
    "take",
    "split",
    "pool",
    "source",
    "text",
    "audio",
    "duration_s",
    "sample_rate",
    "wav_sha256",
)
POOLS = ("short", "long", "long2", "real")
SPLITS = ("train", "dev")
SOURCES = ("teacher", "game")
EXPECTED_SAMPLE_RATE = 22050
WAV_CHANNELS = 1
WAV_SAMPWIDTH_BYTES = 2  # 16-bit PCM
WAV_DURATION_TOLERANCE_S = 0.05

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_WHITESPACE_RE = re.compile(r"\s+")


class BuildViewsError(Exception):
    """Fatal input/validation/build error."""


# --------------------------------------------------------------------------- #
#  Paths, text, hashing
# --------------------------------------------------------------------------- #


def resolve_repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def display_path(path: Path) -> str:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def normalize_text_key(text: str) -> str:
    """Normalized text key: NFC, collapsed whitespace, casefold."""
    normalized = unicodedata.normalize("NFC", text)
    return _WHITESPACE_RE.sub(" ", normalized).strip().casefold()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
#  Loading and validation
# --------------------------------------------------------------------------- #


def load_jsonl_objects(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise BuildViewsError(f"{label} not found: {path}")
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise BuildViewsError(f"cannot read {label} {path}: {exc}") from exc
    rows: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            obj = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise BuildViewsError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise BuildViewsError(f"{path}:{line_no}: expected a JSON object")
        rows.append(obj)
    if not rows:
        raise BuildViewsError(f"{label} is empty: {path}")
    return rows


def load_eval_texts(path: Path) -> set[str]:
    rows = load_jsonl_objects(path, "eval phrases")
    keys: set[str] = set()
    for index, obj in enumerate(rows, start=1):
        found = False
        for field in ("text", "text_ref"):
            value = obj.get(field)
            if isinstance(value, str) and value.strip():
                keys.add(normalize_text_key(value))
                found = True
        if not found:
            raise BuildViewsError(f"{path}: row {index}: no non-empty string field text/text_ref")
    return keys


def _require_str(row: dict[str, Any], field: str, label: str) -> str:
    value = row[field]
    if not isinstance(value, str):
        raise BuildViewsError(f"{label}: {field} must be a string")
    return value


def verify_wav_header(audio_path: Path, duration_s: float, label: str) -> None:
    """Check WAV is 16-bit mono PCM at 22050 Hz with duration matching ``duration_s``."""
    try:
        with wave.open(str(audio_path), "rb") as wav:
            channels = wav.getnchannels()
            sampwidth = wav.getsampwidth()
            framerate = wav.getframerate()
            nframes = wav.getnframes()
            comptype = wav.getcomptype()
    except (wave.Error, EOFError, OSError) as exc:
        raise BuildViewsError(f"{label}: invalid WAV {audio_path}: {exc}") from exc
    if channels != WAV_CHANNELS:
        raise BuildViewsError(f"{label}: WAV must be mono ({WAV_CHANNELS} channel), got {channels} ({audio_path})")
    if sampwidth != WAV_SAMPWIDTH_BYTES:
        raise BuildViewsError(
            f"{label}: WAV sample width must be {WAV_SAMPWIDTH_BYTES} bytes (16-bit PCM), "
            f"got {sampwidth} ({audio_path})"
        )
    if comptype != "NONE":
        raise BuildViewsError(
            f"{label}: WAV must be uncompressed PCM, got compression {comptype!r} ({audio_path})"
        )
    if framerate != EXPECTED_SAMPLE_RATE:
        raise BuildViewsError(
            f"{label}: WAV sample rate must be {EXPECTED_SAMPLE_RATE}, got {framerate} ({audio_path})"
        )
    actual_duration = nframes / framerate
    if abs(actual_duration - duration_s) > WAV_DURATION_TOLERANCE_S:
        raise BuildViewsError(
            f"{label}: WAV duration {actual_duration:.3f}s inconsistent with duration_s {duration_s:.3f}s "
            f"(tolerance {WAV_DURATION_TOLERANCE_S}s; {audio_path})"
        )


def validate_dataset(
    rows: Sequence[dict[str, Any]],
    *,
    dataset_dir: Path,
    eval_path: Path,
) -> dict[str, Any]:
    """Validate canonical manifest rows, audio hashes, split and eval leakage."""
    seen_clip_ids: set[str] = set()
    split_counts: Counter[str] = Counter()
    pool_counts: Counter[str] = Counter()
    durations: dict[str, float] = {"train": 0.0, "dev": 0.0}
    split_phrase_ids: dict[str, set[str]] = {"train": set(), "dev": set()}
    split_texts: dict[str, dict[str, str]] = {"train": {}, "dev": {}}
    hash_cache: dict[Path, str] = {}
    verified_audio = 0

    for index, row in enumerate(rows, start=1):
        label = f"manifest row {index}"
        missing = [field for field in CANONICAL_FIELDS if field not in row]
        if missing:
            raise BuildViewsError(f"{label}: missing field(s): {', '.join(missing)}")
        extra = sorted(set(row) - set(CANONICAL_FIELDS))
        if extra:
            raise BuildViewsError(f"{label}: unexpected field(s): {', '.join(extra)}")

        clip_id = _require_str(row, "clip_id", label)
        if not _ID_RE.fullmatch(clip_id):
            raise BuildViewsError(f"{label}: invalid clip_id {clip_id!r}")
        label = f"{label} ({clip_id})"
        if clip_id in seen_clip_ids:
            raise BuildViewsError(f"{label}: duplicate clip_id {clip_id!r}")
        seen_clip_ids.add(clip_id)

        phrase_id = _require_str(row, "phrase_id", label)
        if not _ID_RE.fullmatch(phrase_id):
            raise BuildViewsError(f"{label}: invalid phrase_id {phrase_id!r}")

        take = row["take"]
        if not isinstance(take, int) or isinstance(take, bool) or take < 1:
            raise BuildViewsError(f"{label}: take must be an integer >= 1")

        split = _require_str(row, "split", label)
        if split not in SPLITS:
            raise BuildViewsError(f"{label}: split must be one of {SPLITS}, got {split!r}")

        pool = _require_str(row, "pool", label)
        if pool not in POOLS:
            raise BuildViewsError(f"{label}: pool must be one of {POOLS}, got {pool!r}")

        source = _require_str(row, "source", label)
        if source not in SOURCES:
            raise BuildViewsError(f"{label}: source must be one of {SOURCES}, got {source!r}")
        expected_source = "game" if pool == "real" else "teacher"
        if source != expected_source:
            raise BuildViewsError(
                f"{label}: pool/source mismatch: pool={pool!r} requires source={expected_source!r}, got {source!r}"
            )

        text = _require_str(row, "text", label)
        if not text.strip():
            raise BuildViewsError(f"{label}: empty text")
        if "|" in text or "\n" in text or "\r" in text:
            raise BuildViewsError(f"{label}: text contains unsupported '|' or newline character")

        audio = _require_str(row, "audio", label)
        expected_audio = f"audio/{clip_id}.wav"
        if audio != expected_audio:
            raise BuildViewsError(f"{label}: audio must be {expected_audio!r}, got {audio!r}")

        duration_s = row["duration_s"]
        if (
            not isinstance(duration_s, (int, float))
            or isinstance(duration_s, bool)
            or not math.isfinite(duration_s)
            or duration_s <= 0
        ):
            raise BuildViewsError(f"{label}: duration_s must be a finite number > 0")

        sample_rate = row["sample_rate"]
        if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate != EXPECTED_SAMPLE_RATE:
            raise BuildViewsError(f"{label}: sample_rate must be {EXPECTED_SAMPLE_RATE}, got {sample_rate!r}")

        wav_sha256 = _require_str(row, "wav_sha256", label)
        if not _SHA256_RE.fullmatch(wav_sha256):
            raise BuildViewsError(f"{label}: wav_sha256 must be 64 lowercase hex characters")

        audio_path = dataset_dir / audio
        if not audio_path.is_file():
            raise BuildViewsError(f"{label}: audio file missing: {audio_path}")
        try:
            if audio_path.stat().st_size <= 0:
                raise BuildViewsError(f"{label}: empty audio file: {audio_path}")
        except OSError as exc:
            raise BuildViewsError(f"{label}: cannot stat audio {audio_path}: {exc}") from exc
        if audio_path not in hash_cache:
            try:
                hash_cache[audio_path] = sha256_file(audio_path)
            except OSError as exc:
                raise BuildViewsError(f"{label}: cannot hash audio {audio_path}: {exc}") from exc
        actual_sha = hash_cache[audio_path]
        if actual_sha != wav_sha256:
            raise BuildViewsError(
                f"{label}: wav_sha256 mismatch: manifest {wav_sha256}, actual {actual_sha} ({audio_path})"
            )
        verify_wav_header(audio_path, float(duration_s), label)
        verified_audio += 1

        split_counts[split] += 1
        pool_counts[pool] += 1
        durations[split] += float(duration_s)
        split_phrase_ids[split].add(phrase_id)
        text_key = normalize_text_key(text)
        split_texts[split].setdefault(text_key, clip_id)

    phrase_overlap = sorted(split_phrase_ids["train"] & split_phrase_ids["dev"])
    if phrase_overlap:
        sample = ", ".join(phrase_overlap[:5])
        raise BuildViewsError(f"split leakage: phrase_id on both train and dev ({len(phrase_overlap)}): {sample}")

    text_overlap = sorted(set(split_texts["train"]) & set(split_texts["dev"]))
    if text_overlap:
        sample = ", ".join(repr(item) for item in text_overlap[:3])
        raise BuildViewsError(f"split leakage: normalized text on both train and dev ({len(text_overlap)}): {sample}")

    eval_keys = load_eval_texts(eval_path)
    eval_overlap = sorted(
        (clip_id, text_key)
        for split in SPLITS
        for text_key, clip_id in split_texts[split].items()
        if text_key in eval_keys
    )
    if eval_overlap:
        sample = ", ".join(f"{clip_id}={text_key!r}" for clip_id, text_key in eval_overlap[:3])
        raise BuildViewsError(
            f"eval leakage: {len(eval_overlap)} clip(s) match eval phrases after normalization: {sample}"
        )

    return {
        "rows": len(rows),
        "split_counts": {split: split_counts.get(split, 0) for split in SPLITS},
        "split_phrases": {split: len(split_phrase_ids[split]) for split in SPLITS},
        "durations_s": {
            "train": round(durations["train"], 6),
            "dev": round(durations["dev"], 6),
            "total": round(durations["train"] + durations["dev"], 6),
        },
        "pools": dict(sorted(pool_counts.items())),
        "verified_audio": verified_audio,
        "eval_texts_checked": len(eval_keys),
    }


# --------------------------------------------------------------------------- #
#  Rendering outputs
# --------------------------------------------------------------------------- #


def _omni_row(row: dict[str, Any], dataset_dir: Path) -> dict[str, Any]:
    audio_path = (dataset_dir / row["audio"]).resolve().as_posix()
    return {
        "id": row["clip_id"],
        "audio_path": audio_path,
        "text": row["text"],
        "language_id": "ru",
        "instruct": "mita",
    }


def render_omni_manifest(rows: Sequence[dict[str, Any]], split: str, dataset_dir: Path) -> bytes:
    selected = [_omni_row(row, dataset_dir) for row in rows if row["split"] == split]
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected)
    return text.encode("utf-8")


def render_piper_csv(rows: Sequence[dict[str, Any]], split: str) -> bytes:
    lines = [f"{row['clip_id']}.wav|{row['text']}" for row in rows if row["split"] == split]
    text = "\n".join(lines) + ("\n" if lines else "")
    return text.encode("utf-8")


def render_views(
    rows: Sequence[dict[str, Any]],
    stats: dict[str, Any],
    *,
    dataset_dir: Path,
    manifest_path: Path,
    eval_path: Path,
    omni_dir: Path,
    piper_dir: Path,
) -> dict[Path, bytes]:
    """Return {output path: payload bytes} for all view files including report."""
    omni_train_path = omni_dir / "manifest_train.jsonl"
    omni_dev_path = omni_dir / "manifest_dev.jsonl"
    piper_train_path = piper_dir / "metadata_train.csv"
    piper_val_path = piper_dir / "metadata_val.csv"
    piper_report_path = piper_dir / "report.json"

    outputs: dict[Path, bytes] = {
        omni_train_path: render_omni_manifest(rows, "train", dataset_dir),
        omni_dev_path: render_omni_manifest(rows, "dev", dataset_dir),
        piper_train_path: render_piper_csv(rows, "train"),
        piper_val_path: render_piper_csv(rows, "dev"),
    }

    def entry(path: Path, payload: bytes, row_count: int) -> dict[str, Any]:
        return {
            "path": display_path(path),
            "rows": row_count,
            "bytes": len(payload),
            "sha256": sha256_bytes(payload),
        }

    report: dict[str, Any] = {
        "schema_version": 1,
        "source": {
            "dataset_dir": display_path(dataset_dir),
            "audio_dir": display_path(dataset_dir / "audio"),
            "manifest": display_path(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "eval": display_path(eval_path),
        },
        "counts": {
            "clips": {
                "train": stats["split_counts"]["train"],
                "dev": stats["split_counts"]["dev"],
                "total": stats["rows"],
            },
            "phrases": {
                "train": stats["split_phrases"]["train"],
                "dev": stats["split_phrases"]["dev"],
                "total": stats["split_phrases"]["train"] + stats["split_phrases"]["dev"],
            },
        },
        "durations_s": stats["durations_s"],
        "pools": stats["pools"],
        "outputs": {
            "omni": {
                "manifest_train": entry(omni_train_path, outputs[omni_train_path], stats["split_counts"]["train"]),
                "manifest_dev": entry(omni_dev_path, outputs[omni_dev_path], stats["split_counts"]["dev"]),
            },
            "piper": {
                "metadata_train": entry(piper_train_path, outputs[piper_train_path], stats["split_counts"]["train"]),
                "metadata_val": entry(piper_val_path, outputs[piper_val_path], stats["split_counts"]["dev"]),
            },
        },
        "checks": {
            "schema_valid": True,
            "unique_clip_ids": True,
            "audio_verified_clips": stats["verified_audio"],
            "wav_sha256_mismatches": 0,
            "split_phrase_leakage": 0,
            "split_text_leakage": 0,
            "eval_texts_checked": stats["eval_texts_checked"],
            "eval_overlap": 0,
        },
    }
    report_bytes = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    outputs[piper_report_path] = report_bytes
    return outputs


# --------------------------------------------------------------------------- #
#  Writing
# --------------------------------------------------------------------------- #


def write_views(outputs: dict[Path, bytes]) -> None:
    """Stage every view file as a temp file, then swap them into place.

    All temp files are written and fsynced before any target is replaced, so a
    staging failure leaves every existing target untouched. The report
    (``report.json``) is replaced last, after all data files. Temp files are
    removed on any failure.
    """
    for path in outputs:
        if path.exists() and path.is_dir():
            raise BuildViewsError(f"output path is a directory: {path}")

    ordered = [item for item in outputs.items() if item[0].name != "report.json"]
    ordered += [item for item in outputs.items() if item[0].name == "report.json"]

    staged: list[tuple[Path, Path]] = []
    try:
        for path, data in ordered:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_name(f".{path.name}.tmp-{os.getpid()}")
            staged.append((tmp_path, path))
            with open(tmp_path, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        for tmp_path, path in staged:
            os.replace(tmp_path, path)
    finally:
        for tmp_path, _ in staged:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mita.data.build_views",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m mita.data.build_views\n"
            "  python -m mita.data.build_views --yes\n"
        ),
    )
    parser.add_argument(
        "--dataset-dir",
        default=DEFAULT_DATASET_DIR,
        metavar="DIR",
        help=f"canonical dataset dir with manifest.jsonl and audio/ (default: {DEFAULT_DATASET_DIR})",
    )
    parser.add_argument(
        "--omni-dir",
        default=DEFAULT_OMNI_DIR,
        metavar="DIR",
        help=f"OmniVoice view output dir (default: {DEFAULT_OMNI_DIR})",
    )
    parser.add_argument(
        "--piper-dir",
        default=DEFAULT_PIPER_DIR,
        metavar="DIR",
        help=f"Piper view output dir (default: {DEFAULT_PIPER_DIR})",
    )
    parser.add_argument(
        "--eval",
        default=DEFAULT_EVAL,
        metavar="FILE",
        help=f"frozen eval phrases JSONL for leakage check (default: {DEFAULT_EVAL})",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="write the view files (default is a dry-run that validates and prints the plan)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="explicit dry-run (default; cannot be combined with --yes)",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    if args.yes and args.dry_run:
        raise BuildViewsError("--yes and --dry-run are mutually exclusive")
    dataset_dir = resolve_repo_path(args.dataset_dir)
    omni_dir = resolve_repo_path(args.omni_dir)
    piper_dir = resolve_repo_path(args.piper_dir)
    eval_path = resolve_repo_path(args.eval)
    manifest_path = dataset_dir / "manifest.jsonl"

    rows = load_jsonl_objects(manifest_path, "canonical manifest")
    stats = validate_dataset(rows, dataset_dir=dataset_dir, eval_path=eval_path)
    outputs = render_views(
        rows,
        stats,
        dataset_dir=dataset_dir,
        manifest_path=manifest_path,
        eval_path=eval_path,
        omni_dir=omni_dir,
        piper_dir=piper_dir,
    )

    print(f"Canonical manifest: {display_path(manifest_path)} ({stats['rows']} clips)")
    print(
        f"  train {stats['split_counts']['train']} / dev {stats['split_counts']['dev']} clips; "
        f"{stats['durations_s']['total']:.3f} s total; pools {stats['pools']}"
    )
    print(
        f"  audio verified: {stats['verified_audio']}; eval phrases checked: "
        f"{stats['eval_texts_checked']} (overlap 0)"
    )
    print(f"OmniVoice view: {display_path(omni_dir)} (manifest_train.jsonl, manifest_dev.jsonl)")
    print(f"Piper view: {display_path(piper_dir)} (metadata_train.csv, metadata_val.csv, report.json)")

    if not args.yes:
        print("DRY RUN: nothing written. Re-run with --yes to build views.")
        return 0

    write_views(outputs)
    for path in outputs:
        print(f"  wrote {display_path(path)}")
    print(f"Wrote {len(outputs)} view files.")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except BuildViewsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
