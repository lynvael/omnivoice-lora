#!/usr/bin/env python3
"""Сборка Piper-датасета из teacher-манифеста пилота (mp3 -> WAV + CSV).

Что делает
----------
1) Читает манифест ``artifacts/inputs/distil/manifests/teacher_audio.jsonl`` (поля
   ``clip_id``, ``phrase_id``, ``take``, ``text``/``text_clean``, ``audio_path``,
   ``sha256``), проверяет уникальность ``clip_id``, наличие/непустоту аудио и
   sha256 (по умолчанию проверяется), а также отсутствие eval-утечек по
   нормализованному тексту (``eval/phrases.jsonl``).
2) Детерминированно делит фразы на train/val (seed, по умолчанию 90/10).
   Единица split — фраза (нормализованный текст фразы), НЕ клип: все take
   одной фразы попадают в один split.
3) Конвертирует mp3 -> WAV mono 16-bit PCM (``pcm_s16le``) с частотой
   ``--sample-rate`` (по умолчанию 22 050 Гц) через ffmpeg во временный файл с
   атомарной заменой. Валидные существующие WAV переиспользуются (resume-safe);
   ``--force`` переконвертирует всё.
4) Пишет в ``--out-dir`` (по умолчанию ``artifacts/derived/piper``):
   ``wavs/<clip_id>.wav``, ``metadata_train.csv``, ``metadata_val.csv``
   (формат Piper ``filename|text``, filename относительный к ``wavs``),
   ``split.json``, ``manifest_split.jsonl`` и ``dataset_report.json``.

Важно про Piper-тренер (проверено по upstream OHF-Voice/piper1-gpl):
  * ``piper_tts.train fit --data.csv_path ... --data.audio_dir ...`` принимает
    ОДИН CSV; отдельного ``val_csv_path`` в апстриме нет (внутри Lightning
    сам делает случайный ``--data.validation_split`` из train CSV).
  * ``metadata_val.csv`` здесь — внешний held-out по фразам для нашей
    собственной оценки; в ``piper_tts.train fit`` он НЕ передаётся.
  * Текст в CSV — только чистый Piper-транскрипт (``text_clean``, если поле
    есть, иначе ``text``); теги/угловая разметка в Piper-транскрипт не
    допускаются (ошибка сборки, чтобы espeak не читал слово «whisper»).

Только стандартная библиотека Python (ffmpeg вызывается как subprocess).

Примеры:
  python -m mita.distil.build_piper_dataset --dry-run
  python -m mita.distil.build_piper_dataset
  python -m mita.distil.build_piper_dataset --force
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import unicodedata
import uuid
import wave
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mita import paths

from .prepare_data import atomic_write_text, resolve_repo_path, sha256_file, utc_now_iso

ROOT = paths.repo_root()

DEFAULT_MANIFEST = str(paths.inputs_root() / "distil" / "manifests" / "teacher_audio.jsonl")
DEFAULT_EVAL = str(paths.eval_root() / "phrases.jsonl")
DEFAULT_OUT_DIR = str(paths.derived_root() / "piper")
DEFAULT_SAMPLE_RATE = 22050
DEFAULT_VAL_FRACTION = 0.1
DEFAULT_SEED = 42
DEFAULT_FFMPEG = "ffmpeg"
SCHEMA_VERSION = 1
FFMPEG_TIMEOUT_S = 120.0

_CLIP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_TAG_RE = re.compile(r"<[^<>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


class BuildError(Exception):
    """Фатальная ошибка входных данных/настроек/конвертации."""


# --------------------------------------------------------------------------- #
#  Текст и пути
# --------------------------------------------------------------------------- #


def normalize_text_key(text: str) -> str:
    """Ключ сравнения текстов: NFC, схлопнутые пробелы, casefold."""
    normalized = unicodedata.normalize("NFC", text)
    return _WHITESPACE_RE.sub(" ", normalized).strip().casefold()


def extract_piper_text(row: Mapping[str, Any], *, line_label: str) -> str:
    """Чистый Piper-транскрипт: ``text_clean`` при наличии, иначе ``text``.

    Угловая разметка (теги teacher-пула) и ``|`` запрещены: CSV Piper не
    экранируется, а теги сломали бы произношение.
    """
    if "text_clean" in row:
        raw = row.get("text_clean")
        if not isinstance(raw, str) or not raw.strip():
            raise BuildError(f"{line_label}: поле text_clean должно быть непустой строкой")
    else:
        raw = row.get("text")
        if not isinstance(raw, str) or not raw.strip():
            raise BuildError(f"{line_label}: нет непустого строкового поля text")
    if _TAG_RE.search(raw):
        raise BuildError(
            f"{line_label}: в Piper-транскрипте найдена угловая разметка/тег ({raw!r}); нужен text_clean без тегов"
        )
    text = _WHITESPACE_RE.sub(" ", raw).strip()
    if "|" in text:
        raise BuildError(f"{line_label}: символ '|' в тексте недопустим для CSV Piper: {text!r}")
    if not text:
        raise BuildError(f"{line_label}: пустой Piper-транскрипт")
    return text


def display_path(path: Path) -> str:
    """POSIX-путь относительно корня репозитория (иначе абсолютный POSIX)."""
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def read_jsonl_objects(path: Path, label: str) -> list[tuple[int, dict[str, Any]]]:
    if not path.is_file():
        raise BuildError(f"{label} не найден: {path}")
    try:
        content = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise BuildError(f"Не удалось прочитать {label} {path}: {exc}") from exc
    rows: list[tuple[int, dict[str, Any]]] = []
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise BuildError(f"{path}:{line_no}: некорректный JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise BuildError(f"{path}:{line_no}: ожидается JSON-объект")
        rows.append((line_no, obj))
    return rows


# --------------------------------------------------------------------------- #
#  Манифест и eval
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Clip:
    clip_id: str
    phrase_id: str
    take: int | None
    text: str
    text_key: str
    source_audio_path: str
    audio_path: Path
    audio_bytes: int
    sha256: str


def load_manifest(path: Path, *, verify_sha256: bool) -> list[Clip]:
    raw_rows = read_jsonl_objects(path, "манифест")
    if not raw_rows:
        raise BuildError(f"Манифест пуст: {path}")
    seen_clip_ids: set[str] = set()
    phrase_texts: dict[str, str] = {}
    hash_cache: dict[Path, str] = {}
    clips: list[Clip] = []

    for line_no, obj in raw_rows:
        label = f"{path}:{line_no}"

        clip_id = obj.get("clip_id")
        if not isinstance(clip_id, str) or not clip_id:
            raise BuildError(f"{label}: нет непустого строкового поля clip_id")
        if not _CLIP_ID_RE.fullmatch(clip_id) or clip_id in (".", ".."):
            raise BuildError(f"{label}: недопустимый clip_id {clip_id!r} (только [A-Za-z0-9._-])")
        if clip_id in seen_clip_ids:
            raise BuildError(f"{label}: дублирующийся clip_id {clip_id!r}")
        seen_clip_ids.add(clip_id)

        phrase_id = obj.get("phrase_id")
        if not isinstance(phrase_id, str) or not phrase_id.strip():
            raise BuildError(f"{label}: нет непустого строкового поля phrase_id")
        if phrase_id != phrase_id.strip():
            raise BuildError(f"{label}: phrase_id содержит пробелы по краям: {phrase_id!r}")

        take = obj.get("take")
        if take is not None:
            if isinstance(take, bool) or not isinstance(take, int) or take < 1:
                raise BuildError(f"{label}: take должен быть целым >= 1, получено {take!r}")

        text = extract_piper_text(obj, line_label=label)
        previous_text = phrase_texts.get(phrase_id)
        if previous_text is not None and previous_text != text:
            raise BuildError(f"{label}: у phrase_id {phrase_id!r} разные тексты: {previous_text!r} и {text!r}")
        phrase_texts[phrase_id] = text

        source_audio_path = obj.get("audio_path")
        if not isinstance(source_audio_path, str) or not source_audio_path.strip():
            raise BuildError(f"{label}: нет непустого строкового поля audio_path")
        audio_path = resolve_repo_path(source_audio_path)
        if not audio_path.is_file():
            raise BuildError(f"{label}: аудиофайл не найден: {audio_path}")
        try:
            audio_bytes = audio_path.stat().st_size
        except OSError as exc:
            raise BuildError(f"{label}: не удалось прочитать размер {audio_path}: {exc}") from exc
        if audio_bytes <= 0:
            raise BuildError(f"{label}: пустой аудиофайл ({audio_bytes} байт): {audio_path}")

        sha_value = ""
        if verify_sha256:
            expected_sha = obj.get("sha256")
            if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha):
                raise BuildError(f"{label}: нет корректного sha256 (64 hex) для {clip_id!r}")
            if audio_path not in hash_cache:
                try:
                    hash_cache[audio_path] = sha256_file(audio_path)
                except OSError as exc:
                    raise BuildError(f"{label}: не удалось посчитать sha256 {audio_path}: {exc}") from exc
            actual_sha = hash_cache[audio_path]
            if actual_sha.lower() != expected_sha.lower():
                raise BuildError(
                    f"{label}: sha256 не совпадает для {clip_id!r} ({audio_path}): "
                    f"в манифесте {expected_sha.lower()}, фактически {actual_sha}"
                )
            sha_value = expected_sha.lower()
        else:
            raw_sha = obj.get("sha256")
            sha_value = raw_sha.lower() if isinstance(raw_sha, str) else ""

        clips.append(
            Clip(
                clip_id=clip_id,
                phrase_id=phrase_id,
                take=take,
                text=text,
                text_key=normalize_text_key(text),
                source_audio_path=source_audio_path,
                audio_path=audio_path,
                audio_bytes=audio_bytes,
                sha256=sha_value,
            )
        )
    return clips


def load_eval_texts(path: Path) -> set[str]:
    rows = read_jsonl_objects(path, "eval-фразы")
    keys: set[str] = set()
    for line_no, obj in rows:
        found = False
        for field in ("text", "text_ref"):
            value = obj.get(field)
            if isinstance(value, str) and value.strip():
                keys.add(normalize_text_key(value))
                found = True
        if not found:
            raise BuildError(f"{path}:{line_no}: нет непустого строкового поля text/text_ref")
    if not keys:
        raise BuildError(f"Eval-файл не содержит текстов: {path}")
    return keys


def check_eval_overlap(clips: Sequence[Clip], eval_keys: set[str]) -> None:
    for clip in clips:
        if clip.text_key in eval_keys:
            raise BuildError(
                f"Утечка eval: текст фразы {clip.phrase_id} (клип {clip.clip_id}) "
                f"совпадает с eval-фразой после нормализации: {clip.text!r}"
            )


# --------------------------------------------------------------------------- #
#  Split по фразе
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SplitPlan:
    train_phrases: tuple[str, ...]
    val_phrases: tuple[str, ...]
    train_groups: tuple[str, ...]
    val_groups: tuple[str, ...]
    target_val_phrases: int
    val_fraction: float | None
    val_phrases_requested: int | None
    seed: int


def compute_split(
    phrase_text_keys: Mapping[str, str],
    *,
    val_fraction: float | None = None,
    val_phrases: int | None = None,
    seed: int = DEFAULT_SEED,
) -> SplitPlan:
    """Детерминированный split фраз; все варианты одного текста — вместе."""
    if not phrase_text_keys:
        raise BuildError("Нет фраз для split.")
    if val_fraction is not None and val_phrases is not None:
        raise BuildError("Нельзя задавать одновременно --val-fraction и --val-phrases.")
    n_phrases = len(phrase_text_keys)
    if n_phrases < 2:
        raise BuildError(f"Для split нужно минимум 2 фразы, получено {n_phrases}.")

    groups: dict[str, list[str]] = {}
    for phrase_id in sorted(phrase_text_keys):
        groups.setdefault(phrase_text_keys[phrase_id], []).append(phrase_id)
    if len(groups) < 2:
        raise BuildError("Все фразы имеют одинаковый нормализованный текст: split невозможен.")

    effective_fraction: float | None = None
    if val_phrases is not None:
        if isinstance(val_phrases, bool) or val_phrases < 1:
            raise BuildError(f"--val-phrases должен быть >= 1, получено {val_phrases!r}")
        if val_phrases >= n_phrases:
            raise BuildError(f"--val-phrases ({val_phrases}) должен быть меньше числа фраз ({n_phrases})")
        target = val_phrases
    else:
        effective_fraction = DEFAULT_VAL_FRACTION if val_fraction is None else float(val_fraction)
        if not (0.0 < effective_fraction < 1.0):
            raise BuildError(f"--val-fraction должен быть в (0, 1), получено {effective_fraction!r}")
        target = int(n_phrases * effective_fraction + 0.5)
        target = max(1, min(n_phrases - 1, target))

    group_keys = sorted(groups)
    rng = random.Random(seed)
    shuffled = list(group_keys)
    rng.shuffle(shuffled)

    val_groups: list[str] = []
    val_count = 0
    remaining_groups = len(shuffled)
    for key in shuffled:
        if val_count >= target or remaining_groups <= 1:
            break
        val_groups.append(key)
        val_count += len(groups[key])
        remaining_groups -= 1

    val_set = set(val_groups)
    train_groups = tuple(sorted(k for k in group_keys if k not in val_set))
    sorted_val_groups = tuple(sorted(val_groups))
    if not train_groups or not sorted_val_groups:
        raise BuildError("Не удалось получить непустые train и val split.")

    val_ids = {pid for key in val_groups for pid in groups[key]}
    train_ids = {pid for pid in phrase_text_keys if pid not in val_ids}
    return SplitPlan(
        train_phrases=tuple(sorted(train_ids)),
        val_phrases=tuple(sorted(val_ids)),
        train_groups=train_groups,
        val_groups=sorted_val_groups,
        target_val_phrases=target,
        val_fraction=effective_fraction,
        val_phrases_requested=val_phrases,
        seed=seed,
    )


# --------------------------------------------------------------------------- #
#  WAV
# --------------------------------------------------------------------------- #


def probe_wav(path: Path, sample_rate: int) -> tuple[bool, float, str | None]:
    """Проверяет WAV: mono, PCM s16le, нужная частота, непустой и не усечён."""
    try:
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            sampwidth = wav.getsampwidth()
            framerate = wav.getframerate()
            nframes = wav.getnframes()
            comptype = wav.getcomptype()
            if channels != 1:
                return False, 0.0, f"каналов {channels}, ожидается 1 (mono)"
            if sampwidth != 2:
                return False, 0.0, f"ширина сэмпла {sampwidth} байт, ожидается 2 (PCM s16le)"
            if framerate != sample_rate:
                return False, 0.0, f"частота {framerate} Гц, ожидается {sample_rate}"
            if comptype != "NONE":
                return False, 0.0, f"тип сжатия {comptype}, ожидается PCM"
            if nframes <= 0:
                return False, 0.0, "0 аудиокадров"
            frames = wav.readframes(nframes)
            expected_bytes = nframes * channels * sampwidth
            if len(frames) != expected_bytes:
                return False, 0.0, f"усечённые данные: {len(frames)} из {expected_bytes} байт"
            return True, nframes / framerate, None
    except (wave.Error, EOFError, OSError) as exc:
        return False, 0.0, f"не читается как WAV: {exc}"


def find_ffmpeg(value: str) -> str | None:
    raw = value.strip()
    if not raw:
        return None
    candidate = Path(raw)
    if candidate.is_file():
        return str(candidate)
    repo_candidate = resolve_repo_path(raw)
    if repo_candidate.is_file():
        return str(repo_candidate)
    return shutil.which(raw)


def convert_to_wav(ffmpeg_exe: str, src: Path, dest: Path, sample_rate: int) -> float:
    """mp3 -> WAV mono PCM s16le; временный файл + атомарный os.replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.parent / f".{dest.stem}.tmp-{os.getpid()}-{uuid.uuid4().hex}.wav"
    cmd = [
        ffmpeg_exe,
        "-nostdin",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(tmp_path),
    ]
    try:
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=FFMPEG_TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise BuildError(f"ffmpeg превысил таймаут {FFMPEG_TIMEOUT_S:g} с на {src}") from exc
        except OSError as exc:
            raise BuildError(f"Не удалось запустить ffmpeg ({ffmpeg_exe}): {exc}") from exc
        if proc.returncode != 0:
            snippet = " ".join((proc.stderr or "").split())[:500]
            raise BuildError(
                f"ffmpeg не смог сконвертировать {src} (код {proc.returncode}): {snippet or 'без сообщения'}"
            )
        valid, duration, reason = probe_wav(tmp_path, sample_rate)
        if not valid:
            raise BuildError(f"ffmpeg создал некорректный WAV для {src}: {reason}")
        try:
            os.replace(tmp_path, dest)
        except OSError as exc:
            raise BuildError(f"Не удалось атомарно записать {dest}: {exc}") from exc
        return duration
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


# --------------------------------------------------------------------------- #
#  Вывод
# --------------------------------------------------------------------------- #


def _json_text(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2) + "\n"


def _jsonl_text(rows: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _metadata_csv(records: Sequence[Mapping[str, Any]]) -> str:
    return "".join(f"{rec['wav_name']}|{rec['text']}\n" for rec in records)


def verify_converted_wavs(records: Sequence[Mapping[str, Any]], sample_rate: int) -> dict[str, float]:
    durations: dict[str, float] = {}
    for rec in records:
        wav_path = rec["wav_path_obj"]
        valid, duration, reason = probe_wav(wav_path, sample_rate)
        if not valid:
            raise BuildError(f"Итоговый WAV не прошёл проверку ({rec['clip_id']}): {wav_path}: {reason}")
        durations[str(rec["clip_id"])] = duration
    return durations


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mita.distil.build_piper_dataset",
        description=(
            "Сборка Piper-датасета: mp3 -> WAV mono s16le, metadata_train/val.csv, "
            "split по фразе, отчёт. Только stdlib + ffmpeg."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Piper-тренер принимает только metadata_train.csv (внутри сам делит "
            "train CSV на train/val/test); metadata_val.csv — внешний held-out "
            "для нашей оценки.\n"
            "Примеры:\n"
            "  python -m mita.distil.build_piper_dataset --dry-run\n"
            "  python -m mita.distil.build_piper_dataset\n"
            "  python -m mita.distil.build_piper_dataset --force\n"
        ),
    )
    parser.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST,
        metavar="PATH",
        help=f"Манифест teacher-аудио (JSONL), по умолчанию {DEFAULT_MANIFEST}",
    )
    parser.add_argument(
        "--eval",
        default=DEFAULT_EVAL,
        metavar="PATH",
        help=f"JSONL eval-фраз для запрета утечек, по умолчанию {DEFAULT_EVAL}",
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        metavar="DIR",
        help=f"Каталог Piper-датасета, по умолчанию {DEFAULT_OUT_DIR}",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        metavar="HZ",
        help=f"Частота WAV, Гц, по умолчанию {DEFAULT_SAMPLE_RATE}",
    )
    split_group = parser.add_mutually_exclusive_group()
    split_group.add_argument(
        "--val-fraction",
        type=float,
        default=None,
        metavar="F",
        help=f"Доля val-фраз (0..1), по умолчанию {DEFAULT_VAL_FRACTION}",
    )
    split_group.add_argument(
        "--val-phrases",
        type=int,
        default=None,
        metavar="N",
        help="Абсолютное число val-фраз (взаимоисключимо с --val-fraction)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        metavar="N",
        help=f"Seed детерминированного split, по умолчанию {DEFAULT_SEED}",
    )
    parser.add_argument(
        "--ffmpeg",
        default=DEFAULT_FFMPEG,
        metavar="BIN",
        help=f"Исполняемый файл ffmpeg (PATH или путь), по умолчанию {DEFAULT_FFMPEG}",
    )
    parser.add_argument(
        "--verify-sha256",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Проверять sha256 аудио из манифеста (по умолчанию да; --no-verify-sha256 отключает)",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--force",
        action="store_true",
        help="Переконвертировать все WAV заново и перезаписать выходные файлы.",
    )
    mode_group.add_argument(
        "--resume",
        action="store_true",
        help="Продолжить/переиспользовать валидные WAV (это же поведение по умолчанию).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Показать план без вызова ffmpeg и без записи файлов.",
    )
    return parser


def _print_dry_run_plan(
    *,
    manifest_path: Path,
    eval_path: Path,
    out_dir: Path,
    sample_rate: int,
    plan: SplitPlan,
    records: Sequence[Mapping[str, Any]],
    pending_count: int,
    reused_count: int,
    force: bool,
    ffmpeg_value: str,
) -> None:
    train_clips = sum(1 for r in records if r["split"] == "train")
    val_clips = sum(1 for r in records if r["split"] == "val")
    print("=== DRY RUN: ffmpeg не вызывается, файлы не создаются ===")
    print(f"Манифест: {display_path(manifest_path)}; eval: {display_path(eval_path)}")
    print(f"Клипов: {len(records)}; фраз: {len(plan.train_phrases) + len(plan.val_phrases)}")
    print(
        f"Split (seed={plan.seed}): train {len(plan.train_phrases)} фраз / {train_clips} клипов; "
        f"val {len(plan.val_phrases)} фраз / {val_clips} клипов"
    )
    print(f"WAV: mono PCM s16le, {sample_rate} Гц; каталог {display_path(out_dir / 'wavs')}")
    print(
        f"WAV готово (reuse): {reused_count}; к конвертации: {pending_count}"
        + (" (--force: все заново)" if force else "")
    )
    print(f"ffmpeg: {ffmpeg_value}")
    print(f"metadata_train.csv: {display_path(out_dir / 'metadata_train.csv')}")
    print(f"metadata_val.csv: {display_path(out_dir / 'metadata_val.csv')}")
    print(f"split.json: {display_path(out_dir / 'split.json')}")
    print(f"manifest_split.jsonl: {display_path(out_dir / 'manifest_split.jsonl')}")
    print(f"dataset_report.json: {display_path(out_dir / 'dataset_report.json')}")
    print("DRY RUN завершён; ничего не записано.")


def run_build(args: argparse.Namespace) -> int:
    if args.sample_rate < 1:
        raise BuildError("--sample-rate должен быть >= 1")
    if args.val_phrases is not None and args.val_phrases < 1:
        raise BuildError("--val-phrases должен быть >= 1")
    if args.val_fraction is not None and not (0.0 < args.val_fraction < 1.0):
        raise BuildError("--val-fraction должен быть в (0, 1)")

    manifest_path = resolve_repo_path(args.manifest)
    eval_path = resolve_repo_path(args.eval)
    out_dir = resolve_repo_path(args.out_dir)

    clips = load_manifest(manifest_path, verify_sha256=bool(args.verify_sha256))
    eval_keys = load_eval_texts(eval_path)
    check_eval_overlap(clips, eval_keys)

    phrase_text_keys: dict[str, str] = {}
    for clip in clips:
        phrase_text_keys[clip.phrase_id] = clip.text_key
    plan = compute_split(
        phrase_text_keys,
        val_fraction=args.val_fraction,
        val_phrases=args.val_phrases,
        seed=int(args.seed),
    )
    phrase_split = {pid: "train" for pid in plan.train_phrases}
    phrase_split.update({pid: "val" for pid in plan.val_phrases})

    wavs_dir = out_dir / "wavs"
    records: list[dict[str, Any]] = []
    for clip in sorted(clips, key=lambda c: c.clip_id):
        split = phrase_split[clip.phrase_id]
        wav_name = f"{clip.clip_id}.wav"
        wav_path = wavs_dir / wav_name
        records.append(
            {
                "clip_id": clip.clip_id,
                "phrase_id": clip.phrase_id,
                "take": clip.take,
                "split": split,
                "text": clip.text,
                "wav_name": wav_name,
                "wav_path_obj": wav_path,
                "wav_path": display_path(wav_path),
                "source_audio_path": clip.source_audio_path,
                "audio_path_obj": clip.audio_path,
                "sha256": clip.sha256,
            }
        )
    if not records:
        raise BuildError("Нет клипов для сборки датасета.")

    pending: list[dict[str, Any]] = []
    reused_count = 0
    for rec in records:
        wav_path = rec["wav_path_obj"]
        if not args.force:
            valid, _, _reason = probe_wav(wav_path, args.sample_rate)
            if valid:
                reused_count += 1
                continue
        pending.append(rec)

    if args.dry_run:
        ffmpeg_display = find_ffmpeg(args.ffmpeg) or f"{args.ffmpeg} (не найден)"
        _print_dry_run_plan(
            manifest_path=manifest_path,
            eval_path=eval_path,
            out_dir=out_dir,
            sample_rate=args.sample_rate,
            plan=plan,
            records=records,
            pending_count=len(pending),
            reused_count=reused_count,
            force=bool(args.force),
            ffmpeg_value=ffmpeg_display,
        )
        return 0

    ffmpeg_exe: str | None = None
    if pending:
        ffmpeg_exe = find_ffmpeg(args.ffmpeg)
        if not ffmpeg_exe:
            raise BuildError(
                f"ffmpeg не найден ({args.ffmpeg!r}); нужен ffmpeg в PATH или --ffmpeg PATH "
                f"для конвертации {len(pending)} клипов."
            )
        wavs_dir.mkdir(parents=True, exist_ok=True)
        for index, rec in enumerate(pending, start=1):
            print(
                f"[{index}/{len(pending)}] {rec['clip_id']}: {rec['source_audio_path']} -> "
                f"{rec['wav_name']} ({args.sample_rate} Hz, mono, s16le)",
                flush=True,
            )
            convert_to_wav(ffmpeg_exe, rec["audio_path_obj"], rec["wav_path_obj"], args.sample_rate)
    else:
        print(f"Все WAV уже валидны ({reused_count}); конвертация не требуется.")

    durations = verify_converted_wavs(records, args.sample_rate)

    train_records = [rec for rec in records if rec["split"] == "train"]
    val_records = [rec for rec in records if rec["split"] == "val"]
    if not train_records or not val_records:
        raise BuildError("Пустой train или val split после распределения клипов.")

    metadata_train = out_dir / "metadata_train.csv"
    metadata_val = out_dir / "metadata_val.csv"
    split_json = out_dir / "split.json"
    manifest_split = out_dir / "manifest_split.jsonl"
    report_file = out_dir / "dataset_report.json"

    duration_train = sum(durations[str(rec["clip_id"])] for rec in train_records)
    duration_val = sum(durations[str(rec["clip_id"])] for rec in val_records)
    duration_total = duration_train + duration_val

    split_doc = {
        "schema_version": SCHEMA_VERSION,
        "seed": plan.seed,
        "split_unit": "phrase_text_key",
        "val_fraction": plan.val_fraction,
        "val_phrases_requested": plan.val_phrases_requested,
        "target_val_phrases": plan.target_val_phrases,
        "counts": {
            "phrases": {
                "train": len(plan.train_phrases),
                "val": len(plan.val_phrases),
                "total": len(plan.train_phrases) + len(plan.val_phrases),
            },
            "clips": {
                "train": len(train_records),
                "val": len(val_records),
                "total": len(records),
            },
        },
        "train_phrases": list(plan.train_phrases),
        "val_phrases": list(plan.val_phrases),
    }

    manifest_rows = [
        {
            "clip_id": rec["clip_id"],
            "phrase_id": rec["phrase_id"],
            "take": rec["take"],
            "split": rec["split"],
            "text": rec["text"],
            "wav_name": rec["wav_name"],
            "wav_path": rec["wav_path"],
            "duration_s": round(durations[str(rec["clip_id"])], 6),
            "sample_rate": args.sample_rate,
            "source_audio_path": rec["source_audio_path"],
            "sha256": rec["sha256"],
        }
        for rec in records
    ]

    report = {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now_iso(),
        "sample_rate": args.sample_rate,
        "config": {
            "manifest": display_path(manifest_path),
            "eval": display_path(eval_path),
            "out_dir": display_path(out_dir),
            "sample_rate": args.sample_rate,
            "val_fraction": plan.val_fraction,
            "val_phrases_requested": plan.val_phrases_requested,
            "target_val_phrases": plan.target_val_phrases,
            "seed": plan.seed,
            "verify_sha256": bool(args.verify_sha256),
            "ffmpeg": str(args.ffmpeg),
            "ffmpeg_resolved": ffmpeg_exe,
            "force": bool(args.force),
            "resume": bool(args.resume),
        },
        "counts": {
            "phrases": {
                "train": len(plan.train_phrases),
                "val": len(plan.val_phrases),
                "total": len(plan.train_phrases) + len(plan.val_phrases),
            },
            "clips": {
                "train": len(train_records),
                "val": len(val_records),
                "total": len(records),
            },
        },
        "durations_s": {
            "train": round(duration_train, 6),
            "val": round(duration_val, 6),
            "total": round(duration_total, 6),
        },
        "run": {
            "converted": len(pending),
            "reused": reused_count,
            "total": len(records),
        },
        "checks": {
            "manifest_valid": True,
            "unique_clip_ids": True,
            "sha256_checked": bool(args.verify_sha256),
            "sha256_verified_clips": len(records) if args.verify_sha256 else 0,
            "eval_overlap": False,
            "eval_texts_checked": len(eval_keys),
            "split_by_phrase": True,
            "wav_format": f"mono pcm_s16le {args.sample_rate} Hz",
            "wavs_verified": len(records),
            "piper_tags_absent": True,
        },
        "files": {
            "wavs_dir": display_path(wavs_dir),
            "metadata_train": display_path(metadata_train),
            "metadata_val": display_path(metadata_val),
            "split": display_path(split_json),
            "manifest_split": display_path(manifest_split),
            "report": display_path(report_file),
        },
    }

    try:
        atomic_write_text(metadata_train, _metadata_csv(train_records))
        atomic_write_text(metadata_val, _metadata_csv(val_records))
        atomic_write_text(split_json, _json_text(split_doc))
        atomic_write_text(manifest_split, _jsonl_text(manifest_rows))
        atomic_write_text(report_file, _json_text(report))
    except OSError as exc:
        raise BuildError(f"Не удалось записать выходные файлы в {out_dir}: {exc}") from exc

    print("=== Piper-датасет собран ===")
    print(
        f"Фраз: train {len(plan.train_phrases)}, val {len(plan.val_phrases)}; "
        f"клипов: train {len(train_records)}, val {len(val_records)}"
    )
    print(
        f"Длительность: train {duration_train:.2f} с, val {duration_val:.2f} с, "
        f"всего {duration_total:.2f} с ({duration_total / 60:.2f} мин)"
    )
    print(
        f"WAV: конвертировано {len(pending)}, переиспользовано {reused_count}; "
        f"формат mono pcm_s16le {args.sample_rate} Гц"
    )
    print(f"Метаданные: {display_path(metadata_train)} / {display_path(metadata_val)}")
    print(f"Split: {display_path(split_json)}; manifest: {display_path(manifest_split)}")
    print(f"Отчёт: {display_path(report_file)}")
    print("Напоминание: metadata_val.csv — внешний eval; piper_tts.train fit получает только metadata_train.csv.")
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
        return run_build(args)
    except BuildError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
