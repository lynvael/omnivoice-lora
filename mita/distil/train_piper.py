#!/usr/bin/env python3
"""Запуск обучения Piper (piper_tts.train fit) для smoke-пилота дистилляции.

Что делает
----------
1) Проверяет Piper-представление из ``build_views.py``: наличие
   ``metadata_train.csv`` и ``metadata_val.csv`` в ``--dataset-dir``
   (по умолчанию ``artifacts/derived/piper``), WAV-файлов в ``--audio-dir`` (по умолчанию
   ``artifacts/inputs/dataset/audio``), целостность строк CSV и отсутствие пересечений
   train/val по файлам и текстам.
2) Локализует отдельный Python тренера (по умолчанию
   ``vendor/piper/.venv/Scripts/python.exe`` на Windows или
   ``vendor/piper/.venv/bin/python`` на POSIX; ``--piper-python`` для
   переопределения). В реальном запуске проверяет ``import piper_tts.train``.
   Тяжёлые зависимости (torch/lightning/piper_tts) в ``.venv`` проекта НЕ
   ставятся — только в отдельное окружение ``vendor/piper/.venv``.
3) Собирает команду (флаги сверены с upstream OHF-Voice/piper1-gpl,
   ``docs/TRAINING.md`` и ``src/piper_tts/train``):

       python -m piper_tts.train fit \\
         --data.voice_name <voice> \\
         --data.csv_path <dataset>/metadata_train.csv \\
         --data.audio_dir <audio_dir> \\
         --model.sample_rate 22050 \\
         --data.espeak_voice ru \\
         --data.cache_dir <run>/cache \\
         --data.config_path <run>/config.json \\
         --data.batch_size 16 \\
         --trainer.max_epochs 2000 \\
         --trainer.default_root_dir <run> \\
         [--model.warmstart_ckpt <ckpt> | --ckpt_path <last.ckpt>]

   * ``--model.warmstart_ckpt`` — fine-tune с Piper checkpoint (medium; свежий
     оптимизатор/расписание с эпохи 0), рекомендуется вместо scratch.
   * ``--ckpt_path`` — продолжить свой прогон (эпоха/оптимизатор/расписание
     из чекпоинта; model.* из чекпоинта перекрывают флаги). Не смешивать с
     warmstart.
   * Апстрим принимает ОДИН CSV и сам случайно делит его на
     train/val/test (``--data.validation_split``, ``--data.num_test_examples``);
     ``metadata_val.csv`` — внешний held-out для нашей оценки и в команду
     тренера не передаётся.
4) В реальном режиме создаёт каталог прогона, пишет ``run_config.json``
   (команда/аргументы/пути/статус), стримит stdout/stderr тренера в консоль и
   ``run.log``, возвращает код выхода. ``--resume`` находит самый свежий
   ``*.ckpt`` в каталоге прогона и передаёт ``--ckpt_path``. ``--export-onnx``
   после успешного обучения запускает ``python -m piper_tts.train.export_onnx
   --checkpoint <ckpt> --output-file <onnx>`` (и по возможности копирует
   ``config.json`` рядом как ``<onnx>.json``, т.е. ``voice.onnx.json``).

Только стандартная библиотека Python. ``--dry-run`` ничего не создаёт и не
требует установленного окружения Piper.

Примеры:
  python -m mita.distil.train_piper --dry-run
  python -m mita.distil.train_piper --warmstart-ckpt vendor/piper/medium.ckpt --max-epochs 2
  python -m mita.distil.train_piper --resume
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mita import paths

from .prepare_data import atomic_write_text, resolve_repo_path, utc_now_iso

ROOT = paths.repo_root()

DEFAULT_DATASET_DIR = str(paths.derived_root() / "piper")
DEFAULT_AUDIO_DIR = str(paths.inputs_root() / "dataset" / "audio")
DEFAULT_RUN_DIR = str(paths.runs_root() / "distil_piper")
DEFAULT_VOICE_NAME = "mita-distil"
DEFAULT_ESPEAK_VOICE = "ru"
DEFAULT_SAMPLE_RATE = 22050
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_EPOCHS = 2000
SCHEMA_VERSION = 1
IMPORT_CHECK_TIMEOUT_S = 180.0

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_WHITESPACE_RE = re.compile(r"\s+")

PIPER_SETUP_HINT = (
    "Отдельное окружение Piper (НЕ .venv проекта):\n"
    "  git clone https://github.com/OHF-Voice/piper1-gpl.git vendor/piper\n"
    "  cd vendor/piper && python -m venv .venv\n"
    '  Windows: .venv/Scripts/python.exe -m pip install -e ".[train]"\n'
    '  Linux:   .venv/bin/python -m pip install -e ".[train]"\n'
    "  bash ./build_monotonic_align.sh   # и python setup.py build_ext --inplace при запуске из репо\n"
    "Тяжёлые зависимости (torch/lightning/piper_tts) в .venv проекта не ставить."
)


class TrainError(Exception):
    """Фатальная ошибка настроек/окружения/запуска тренера."""


# --------------------------------------------------------------------------- #
#  Пути и утилиты
# --------------------------------------------------------------------------- #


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


def path_or_none(path: Path | None) -> str | None:
    return display_path(path) if path is not None else None


def normalize_text_key(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text)
    return _WHITESPACE_RE.sub(" ", normalized).strip().casefold()


def format_command(cmd: Sequence[str]) -> str:
    return shlex.join([str(part) for part in cmd])


def default_piper_python(root: Path = ROOT, os_name: str = os.name) -> Path:
    venv = root / "vendor" / "piper" / ".venv"
    if os_name == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def validate_run_id(run_id: str) -> str:
    if not run_id or not _RUN_ID_RE.fullmatch(run_id) or run_id in (".", ".."):
        raise TrainError(f"Недопустимый --run-id/--run-name {run_id!r}: только [A-Za-z0-9._-]")
    return run_id


def safe_filename_stem(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return stem or "voice"


# --------------------------------------------------------------------------- #
#  Проверка датасета
# --------------------------------------------------------------------------- #


def _read_piper_metadata_csv(path: Path, audio_dir: Path, label: str) -> list[tuple[str, str]]:
    if not path.is_file():
        raise TrainError(f"{label} не найден: {path}")
    try:
        content = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise TrainError(f"Не удалось прочитать {label} {path}: {exc}") from exc
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        if not raw_line.strip():
            continue
        parts = raw_line.split("|")
        if len(parts) != 2:
            raise TrainError(
                f"{path}:{line_no}: ожидается формат filename|text без лишних '|', получено {len(parts)} колонок"
            )
        filename = parts[0].strip()
        text = parts[1].strip()
        if not filename:
            raise TrainError(f"{path}:{line_no}: пустой filename")
        if "/" in filename or "\\" in filename or filename in (".", ".."):
            raise TrainError(f"{path}:{line_no}: filename не должен содержать путь: {filename!r}")
        if not text:
            raise TrainError(f"{path}:{line_no}: пустой текст для {filename}")
        if filename in seen:
            raise TrainError(f"{path}:{line_no}: дублирующийся filename {filename!r}")
        seen.add(filename)
        audio_path = audio_dir / filename
        if not audio_path.is_file():
            raise TrainError(f"{path}:{line_no}: аудиофайл не найден: {audio_path}")
        try:
            size = audio_path.stat().st_size
        except OSError as exc:
            raise TrainError(f"{path}:{line_no}: не удалось прочитать размер {audio_path}: {exc}") from exc
        if size <= 0:
            raise TrainError(f"{path}:{line_no}: пустой аудиофайл: {audio_path}")
        rows.append((filename, text))
    if not rows:
        raise TrainError(f"{label} пуст: {path}")
    return rows


def validate_dataset(dataset_dir: Path, audio_dir: Path) -> dict[str, Any]:
    if not dataset_dir.is_dir():
        raise TrainError(
            f"Каталог датасета не найден: {dataset_dir}. Сначала соберите представление: "
            "python -m mita.data.build_views --yes"
        )
    if not audio_dir.is_dir():
        raise TrainError(f"Каталог аудио не найден: {audio_dir}")
    train_csv = dataset_dir / "metadata_train.csv"
    val_csv = dataset_dir / "metadata_val.csv"
    train_rows = _read_piper_metadata_csv(train_csv, audio_dir, "metadata_train.csv")
    val_rows = _read_piper_metadata_csv(val_csv, audio_dir, "metadata_val.csv")

    train_files = {filename for filename, _ in train_rows}
    val_files = {filename for filename, _ in val_rows}
    file_overlap = sorted(train_files & val_files)
    if file_overlap:
        sample = ", ".join(file_overlap[:5])
        raise TrainError(f"Утечка train/val по файлам ({len(file_overlap)}): {sample}")

    train_texts = {normalize_text_key(text) for _, text in train_rows}
    val_texts = {normalize_text_key(text) for _, text in val_rows}
    text_overlap = sorted(train_texts & val_texts)
    if text_overlap:
        sample = ", ".join(repr(item) for item in text_overlap[:3])
        raise TrainError(f"Утечка train/val по текстам ({len(text_overlap)}): {sample}")

    return {
        "dataset_dir": dataset_dir,
        "train_csv": train_csv,
        "val_csv": val_csv,
        "audio_dir": audio_dir,
        "train_clips": len(train_rows),
        "val_clips": len(val_rows),
    }


# --------------------------------------------------------------------------- #
#  Чекпоинты и команды
# --------------------------------------------------------------------------- #


def find_latest_checkpoint(run_dir: Path) -> Path | None:
    """Самый свежий .ckpt под run_dir (по mtime; при равенстве — last.ckpt)."""
    if not run_dir.is_dir():
        return None
    try:
        candidates = [path for path in run_dir.rglob("*.ckpt") if path.is_file()]
    except OSError:
        return None
    if not candidates:
        return None

    def sort_key(path: Path) -> tuple[int, int, str]:
        try:
            mtime_ns = path.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        return (mtime_ns, 1 if path.name == "last.ckpt" else 0, path.as_posix())

    return max(candidates, key=sort_key)


def run_dir_has_existing(run_dir: Path) -> bool:
    if not run_dir.exists():
        return False
    if not run_dir.is_dir():
        return True
    try:
        return next(run_dir.iterdir(), None) is not None
    except OSError:
        return True


def build_train_command(
    *,
    piper_python: Path,
    dataset_dir: Path,
    audio_dir: Path,
    run_dir: Path,
    voice_name: str,
    espeak_voice: str,
    sample_rate: int,
    batch_size: int,
    max_epochs: int,
    cache_dir: Path,
    config_path: Path,
    warmstart_ckpt: Path | None = None,
    resume_ckpt: Path | None = None,
) -> list[str]:
    if warmstart_ckpt is not None and resume_ckpt is not None:
        raise TrainError("Нельзя смешивать --model.warmstart_ckpt и --ckpt_path (--resume).")
    cmd = [
        str(piper_python),
        "-m",
        "piper_tts.train",
        "fit",
        "--data.voice_name",
        str(voice_name),
        "--data.csv_path",
        str(dataset_dir / "metadata_train.csv"),
        "--data.audio_dir",
        str(audio_dir),
        "--model.sample_rate",
        str(sample_rate),
        "--data.espeak_voice",
        str(espeak_voice),
        "--data.cache_dir",
        str(cache_dir),
        "--data.config_path",
        str(config_path),
        "--data.batch_size",
        str(batch_size),
        "--trainer.max_epochs",
        str(max_epochs),
        "--trainer.default_root_dir",
        str(run_dir),
    ]
    if resume_ckpt is not None:
        cmd.extend(["--ckpt_path", str(resume_ckpt)])
    elif warmstart_ckpt is not None:
        cmd.extend(["--model.warmstart_ckpt", str(warmstart_ckpt)])
    return cmd


def build_export_command(*, piper_python: Path, checkpoint: Path, output_file: Path) -> list[str]:
    return [
        str(piper_python),
        "-m",
        "piper_tts.train.export_onnx",
        "--checkpoint",
        str(checkpoint),
        "--output-file",
        str(output_file),
    ]


# --------------------------------------------------------------------------- #
#  Запуск subprocess
# --------------------------------------------------------------------------- #


def check_trainer_python(piper_python: Path, timeout: float = IMPORT_CHECK_TIMEOUT_S) -> None:
    if not piper_python.is_file():
        raise TrainError(f"Не найден Python тренера Piper: {piper_python}.\n{PIPER_SETUP_HINT}")
    cmd = [str(piper_python), "-c", "import piper_tts.train"]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TrainError(f"Проверка импорта piper_tts.train превысила таймаут {timeout:g} с: {piper_python}") from exc
    except OSError as exc:
        raise TrainError(f"Не удалось запустить Python тренера {piper_python}: {exc}\n{PIPER_SETUP_HINT}") from exc
    if proc.returncode != 0:
        detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        if len(detail) > 800:
            detail = detail[-800:]
        raise TrainError(
            f"Python тренера {piper_python} не может импортировать piper_tts.train "
            f"(код {proc.returncode}).\n{detail}\n{PIPER_SETUP_HINT}"
        )


def run_logged(
    cmd: Sequence[str],
    log_path: Path,
    *,
    append: bool,
    cwd: Path = ROOT,
) -> int:
    """Запускает команду, дублирует stdout/stderr в консоль и run.log."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise TrainError(f"Не удалось создать каталог лога {log_path.parent}: {exc}") from exc
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    mode = "a" if append else "w"
    try:
        with open(log_path, mode, encoding="utf-8", newline="\n") as log:
            log.write(f"$ {format_command(cmd)}\n")
            log.flush()
            try:
                proc = subprocess.Popen(
                    [str(part) for part in cmd],
                    cwd=str(cwd),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
            except OSError as exc:
                raise TrainError(f"Не удалось запустить {cmd[0]!r}: {exc}") from exc
            assert proc.stdout is not None
            return_code = 1
            try:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    sys.stdout.write(line)
                    sys.stdout.flush()
            except KeyboardInterrupt:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait()
                log.write("=== INTERRUPTED ===\n")
                log.flush()
                raise
            finally:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
                return_code = proc.wait()
            log.write(f"=== EXIT {return_code} ===\n")
            log.flush()
            return return_code
    except TrainError:
        raise
    except OSError as exc:
        raise TrainError(f"Ошибка записи лога {log_path}: {exc}") from exc


def write_run_config(config_path: Path, config: dict[str, Any]) -> None:
    config["updated_at"] = utc_now_iso()
    try:
        atomic_write_text(config_path, json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    except OSError as exc:
        raise TrainError(f"Не удалось записать run_config.json {config_path}: {exc}") from exc


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mita.distil.train_piper",
        description=(
            "Запуск/резюм/экспорт обучения Piper (piper_tts.train fit) в отдельном "
            "окружении vendor/piper/.venv. Только stdlib."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Окружение Piper ставится отдельно (vendor/piper/.venv), НЕ в .venv проекта.\n"
            "metadata_train.csv передаётся в --data.csv_path; metadata_val.csv — внешний "
            "held-out для нашей оценки (апстрим сам делит train CSV).\n"
            "Примеры:\n"
            "  python -m mita.distil.train_piper --dry-run\n"
            "  python -m mita.distil.train_piper --warmstart-ckpt PATH --max-epochs 2\n"
            "  python -m mita.distil.train_piper --resume\n"
        ),
    )
    parser.add_argument(
        "--dataset-dir",
        default=DEFAULT_DATASET_DIR,
        metavar="DIR",
        help=f"Каталог Piper-датасета, по умолчанию {DEFAULT_DATASET_DIR}",
    )
    parser.add_argument(
        "--audio-dir",
        default=DEFAULT_AUDIO_DIR,
        metavar="DIR",
        help=f"Каталог WAV-аудио для --data.audio_dir, по умолчанию {DEFAULT_AUDIO_DIR}",
    )
    parser.add_argument(
        "--run-dir",
        default=DEFAULT_RUN_DIR,
        metavar="DIR",
        help=f"Базовый каталог прогонов, по умолчанию {DEFAULT_RUN_DIR}",
    )
    parser.add_argument(
        "--run-id",
        "--run-name",
        dest="run_id",
        default=None,
        metavar="NAME",
        help="Подкаталог прогона внутри --run-dir (алиас --run-name); только [A-Za-z0-9._-]",
    )
    parser.add_argument(
        "--piper-python",
        default=None,
        metavar="PATH",
        help=(
            "Python тренера Piper; по умолчанию auto: "
            "vendor/piper/.venv/Scripts/python.exe (Windows) / vendor/piper/.venv/bin/python (POSIX)"
        ),
    )
    parser.add_argument(
        "--voice-name",
        default=DEFAULT_VOICE_NAME,
        metavar="NAME",
        help=f"--data.voice_name, по умолчанию {DEFAULT_VOICE_NAME}",
    )
    parser.add_argument(
        "--espeak-voice",
        default=DEFAULT_ESPEAK_VOICE,
        metavar="VOICE",
        help=f"--data.espeak_voice (ru для русского), по умолчанию {DEFAULT_ESPEAK_VOICE}",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        metavar="HZ",
        help=f"--model.sample_rate, по умолчанию {DEFAULT_SAMPLE_RATE}",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        metavar="N",
        help=f"--data.batch_size, по умолчанию {DEFAULT_BATCH_SIZE}",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=DEFAULT_MAX_EPOCHS,
        metavar="N",
        help=(f"--trainer.max_epochs, по умолчанию {DEFAULT_MAX_EPOCHS} (fine-tune <5 ч аудио; для smoke можно 2)"),
    )
    parser.add_argument(
        "--warmstart-ckpt",
        default=None,
        metavar="PATH",
        help="Piper checkpoint (medium) для --model.warmstart_ckpt; рекомендуется для fine-tune",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Продолжить прогон: найти самый свежий .ckpt в --run-dir и передать --ckpt_path",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Разрешить запуск в непустой --run-dir без --resume "
            "(run_config/run.log перезапишутся; старые чекпоинты/кэш не чистятся)"
        ),
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        metavar="DIR",
        help="--data.cache_dir; по умолчанию <run-dir>/cache",
    )
    parser.add_argument(
        "--config-path",
        default=None,
        metavar="PATH",
        help="--data.config_path; по умолчанию <run-dir>/config.json",
    )
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help="После успешного обучения запустить piper_tts.train.export_onnx",
    )
    parser.add_argument(
        "--onnx-output",
        default=None,
        metavar="PATH",
        help="Куда писать ONNX при --export-onnx; по умолчанию <run-dir>/<voice-name>.onnx",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Показать план и команду без проверки импорта тренера, запуска и записи файлов",
    )
    return parser


def _print_dry_run(
    *,
    dataset_dir: Path,
    dataset_info: Mapping[str, Any],
    run_dir: Path,
    piper_python: Path,
    voice_name: str,
    espeak_voice: str,
    sample_rate: int,
    batch_size: int,
    max_epochs: int,
    cache_dir: Path,
    config_path: Path,
    warmstart_ckpt: Path | None,
    resume_ckpt: Path | None,
    argv: Sequence[str],
    export_onnx: bool,
    onnx_output: Path | None,
    log_path: Path,
) -> None:
    mode = "resume" if resume_ckpt is not None else ("warmstart" if warmstart_ckpt is not None else "scratch")
    print("=== DRY RUN: тренер Piper не запускается, файлы не создаются ===")
    print(
        f"Dataset: {display_path(dataset_dir)} "
        f"(train {dataset_info['train_clips']} клипов, val {dataset_info['val_clips']} клипов); "
        f"audio: {display_path(dataset_info['audio_dir'])}"
    )
    print("Прогрев: " + (f"warmstart {display_path(warmstart_ckpt)}" if warmstart_ckpt else "нет (scratch)"))
    print("Режим: " + mode)
    if resume_ckpt is not None:
        print(f"Resume checkpoint: {display_path(resume_ckpt)}")
    elif warmstart_ckpt is None:
        print(
            "ВНИМАНИЕ: --warmstart-ckpt не задан; обучение с нуля (scratch) для 13-минутного "
            "пилота не рекомендуется — лучше medium checkpoint через --model.warmstart_ckpt."
        )
    print(f"Python тренера: {piper_python} ({'найден' if piper_python.is_file() else 'не найден'})")
    print(
        f"Голос: {voice_name}; espeak: {espeak_voice}; sample_rate: {sample_rate}; "
        f"batch_size: {batch_size}; max_epochs: {max_epochs}"
    )
    print(f"Run dir: {display_path(run_dir)}")
    print(f"Cache: {display_path(cache_dir)}; config: {display_path(config_path)}; log: {display_path(log_path)}")
    print("Команда:")
    print("  " + format_command(argv))
    if export_onnx and onnx_output is not None:
        print("Экспорт ONNX после обучения:")
        print(
            "  "
            + format_command(
                [
                    str(piper_python),
                    "-m",
                    "piper_tts.train.export_onnx",
                    "--checkpoint",
                    "<latest.ckpt>",
                    "--output-file",
                    str(onnx_output),
                ]
            )
        )
    print("DRY RUN завершён; ничего не записано.")


def run_train(args: argparse.Namespace) -> int:
    if args.sample_rate < 1:
        raise TrainError("--sample-rate должен быть >= 1")
    if args.batch_size < 1:
        raise TrainError("--batch-size должен быть >= 1")
    if args.max_epochs < 1:
        raise TrainError("--max-epochs должен быть >= 1")
    if not args.voice_name or not args.voice_name.strip():
        raise TrainError("--voice-name не может быть пустым")
    if not args.espeak_voice or not args.espeak_voice.strip():
        raise TrainError("--espeak-voice не может быть пустым")
    if args.onnx_output is not None and not args.export_onnx:
        raise TrainError("--onnx-output используется только вместе с --export-onnx")
    if args.resume and args.force:
        raise TrainError("--resume и --force взаимоисключимы")
    if args.resume and args.warmstart_ckpt is not None:
        raise TrainError("Нельзя смешивать --resume (--ckpt_path) и --warmstart-ckpt (--model.warmstart_ckpt).")

    dataset_dir = resolve_repo_path(args.dataset_dir)
    audio_dir = resolve_repo_path(args.audio_dir)
    run_base_dir = resolve_repo_path(args.run_dir)
    run_dir = run_base_dir / validate_run_id(args.run_id) if args.run_id is not None else run_base_dir
    if args.piper_python is not None:
        piper_python = resolve_repo_path(args.piper_python)
    else:
        piper_python = default_piper_python()
    cache_dir = resolve_repo_path(args.cache_dir) if args.cache_dir is not None else run_dir / "cache"
    config_path = resolve_repo_path(args.config_path) if args.config_path is not None else run_dir / "config.json"
    log_path = run_dir / "run.log"
    run_config_path = run_dir / "run_config.json"
    onnx_output: Path | None = None
    if args.export_onnx:
        if args.onnx_output is not None:
            onnx_output = resolve_repo_path(args.onnx_output)
        else:
            onnx_output = run_dir / f"{safe_filename_stem(args.voice_name)}.onnx"

    dataset_info = validate_dataset(dataset_dir, audio_dir)

    warmstart_ckpt: Path | None = None
    if args.warmstart_ckpt is not None:
        warmstart_ckpt = resolve_repo_path(args.warmstart_ckpt)
        if not warmstart_ckpt.is_file():
            raise TrainError(f"Warmstart checkpoint не найден: {warmstart_ckpt}")
        if warmstart_ckpt.stat().st_size <= 0:
            raise TrainError(f"Warmstart checkpoint пустой: {warmstart_ckpt}")

    resume_ckpt: Path | None = None
    if args.resume:
        resume_ckpt = find_latest_checkpoint(run_dir)
        if resume_ckpt is None:
            raise TrainError(f"--resume: чекпоинт *.ckpt не найден в {run_dir}")

    if not args.dry_run and not args.resume and not args.force and run_dir_has_existing(run_dir):
        raise TrainError(
            f"Каталог прогона уже существует и не пуст: {run_dir}. "
            "Используйте --resume для продолжения, --force для перезаписи run_config/лога "
            "или другой --run-id/--run-dir."
        )

    argv = build_train_command(
        piper_python=piper_python,
        dataset_dir=dataset_dir,
        audio_dir=audio_dir,
        run_dir=run_dir,
        voice_name=str(args.voice_name),
        espeak_voice=str(args.espeak_voice),
        sample_rate=int(args.sample_rate),
        batch_size=int(args.batch_size),
        max_epochs=int(args.max_epochs),
        cache_dir=cache_dir,
        config_path=config_path,
        warmstart_ckpt=warmstart_ckpt,
        resume_ckpt=resume_ckpt,
    )

    if args.dry_run:
        _print_dry_run(
            dataset_dir=dataset_dir,
            dataset_info=dataset_info,
            run_dir=run_dir,
            piper_python=piper_python,
            voice_name=str(args.voice_name),
            espeak_voice=str(args.espeak_voice),
            sample_rate=int(args.sample_rate),
            batch_size=int(args.batch_size),
            max_epochs=int(args.max_epochs),
            cache_dir=cache_dir,
            config_path=config_path,
            warmstart_ckpt=warmstart_ckpt,
            resume_ckpt=resume_ckpt,
            argv=argv,
            export_onnx=bool(args.export_onnx),
            onnx_output=onnx_output,
            log_path=log_path,
        )
        return 0

    if warmstart_ckpt is None and resume_ckpt is None:
        print(
            "ВНИМАНИЕ: --warmstart-ckpt не задан; обучение с нуля (scratch) для "
            "13-минутного пилота не рекомендуется — лучше medium checkpoint.",
            file=sys.stderr,
        )

    check_trainer_python(piper_python)

    try:
        run_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise TrainError(f"Не удалось создать каталог прогона {run_dir}: {exc}") from exc

    mode = "resume" if args.resume else ("force" if args.force else "fresh")
    started_at = utc_now_iso()
    config: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at": started_at,
        "updated_at": started_at,
        "status": "prepared",
        "mode": mode,
        "dataset_dir": display_path(dataset_dir),
        "metadata_train": display_path(dataset_info["train_csv"]),
        "metadata_val": display_path(dataset_info["val_csv"]),
        "audio_dir": display_path(dataset_info["audio_dir"]),
        "dataset_counts": {
            "train_clips": dataset_info["train_clips"],
            "val_clips": dataset_info["val_clips"],
        },
        "run_dir": display_path(run_dir),
        "voice_name": str(args.voice_name),
        "espeak_voice": str(args.espeak_voice),
        "sample_rate": int(args.sample_rate),
        "batch_size": int(args.batch_size),
        "max_epochs": int(args.max_epochs),
        "warmstart_ckpt": path_or_none(warmstart_ckpt),
        "resume_ckpt": path_or_none(resume_ckpt),
        "piper_python": display_path(piper_python),
        "cache_dir": display_path(cache_dir),
        "config_path": display_path(config_path),
        "log_path": display_path(log_path),
        "argv": argv,
        "command": format_command(argv),
        "export_onnx": bool(args.export_onnx),
        "onnx_output": path_or_none(onnx_output),
        "train_exit_code": None,
        "export_exit_code": None,
        "export_argv": None,
        "export_command": None,
        "exported_onnx": None,
        "exported_config": None,
        "error": None,
        "started_at": started_at,
        "finished_at": None,
    }
    write_run_config(run_config_path, config)

    print("=== Запуск обучения Piper ===")
    print(f"Режим: {mode}; run dir: {display_path(run_dir)}")
    print(f"Команда: {format_command(argv)}")
    print(f"Лог: {display_path(log_path)}")
    sys.stdout.flush()

    try:
        train_rc = run_logged(argv, log_path, append=bool(args.resume))
    except TrainError as exc:
        config["status"] = "launch_failed"
        config["error"] = str(exc)
        config["finished_at"] = utc_now_iso()
        write_run_config(run_config_path, config)
        raise
    config["train_exit_code"] = train_rc
    if train_rc != 0:
        config["status"] = "train_failed"
        config["error"] = f"piper_tts.train fit завершился с кодом {train_rc}"
        config["finished_at"] = utc_now_iso()
        write_run_config(run_config_path, config)
        print(f"ОШИБКА: тренер Piper завершился с кодом {train_rc}; см. {display_path(log_path)}", file=sys.stderr)
        return train_rc if train_rc > 0 else 1

    if not args.export_onnx:
        config["status"] = "completed"
        config["finished_at"] = utc_now_iso()
        write_run_config(run_config_path, config)
        print(f"Обучение завершено; run_config: {display_path(run_config_path)}; лог: {display_path(log_path)}")
        return 0

    assert onnx_output is not None
    export_ckpt = find_latest_checkpoint(run_dir)
    if export_ckpt is None:
        config["status"] = "export_failed"
        config["error"] = f"после обучения не найден *.ckpt в {run_dir}"
        config["finished_at"] = utc_now_iso()
        write_run_config(run_config_path, config)
        print(f"ОШИБКА: {config['error']}", file=sys.stderr)
        return 1
    export_argv = build_export_command(piper_python=piper_python, checkpoint=export_ckpt, output_file=onnx_output)
    config["status"] = "exporting"
    config["export_argv"] = export_argv
    config["export_command"] = format_command(export_argv)
    write_run_config(run_config_path, config)
    print(f"Экспорт ONNX: {format_command(export_argv)}")
    sys.stdout.flush()
    try:
        export_rc = run_logged(export_argv, log_path, append=True)
    except TrainError as exc:
        config["status"] = "export_failed"
        config["error"] = str(exc)
        config["finished_at"] = utc_now_iso()
        write_run_config(run_config_path, config)
        raise
    config["export_exit_code"] = export_rc
    if export_rc != 0:
        config["status"] = "export_failed"
        config["error"] = f"экспорт ONNX завершился с кодом {export_rc}"
        config["finished_at"] = utc_now_iso()
        write_run_config(run_config_path, config)
        print(f"ОШИБКА: {config['error']}; см. {display_path(log_path)}", file=sys.stderr)
        return export_rc if export_rc > 0 else 1
    try:
        onnx_size = onnx_output.stat().st_size if onnx_output.is_file() else 0
    except OSError:
        onnx_size = 0
    if onnx_size <= 0:
        config["status"] = "export_failed"
        config["error"] = f"ONNX не создан или пуст: {onnx_output}"
        config["finished_at"] = utc_now_iso()
        write_run_config(run_config_path, config)
        print(f"ОШИБКА: {config['error']}", file=sys.stderr)
        return 1
    config["exported_onnx"] = display_path(onnx_output)

    config_copy = onnx_output.with_name(onnx_output.name + ".json")
    if config_path.is_file():
        try:
            if config_copy.resolve() != config_path.resolve():
                atomic_write_text(config_copy, config_path.read_text(encoding="utf-8"))
            config["exported_config"] = display_path(config_copy)
        except (OSError, UnicodeDecodeError) as exc:
            print(f"ВНИМАНИЕ: не удалось скопировать config рядом с ONNX ({config_copy}): {exc}", file=sys.stderr)
    else:
        print(f"ВНИМАНИЕ: config.json тренера не найден: {config_path}", file=sys.stderr)

    config["status"] = "completed"
    config["finished_at"] = utc_now_iso()
    write_run_config(run_config_path, config)
    print(
        f"Готово: ONNX {display_path(onnx_output)}; run_config {display_path(run_config_path)}; "
        f"лог {display_path(log_path)}"
    )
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
        return run_train(args)
    except TrainError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
