"""Offline tests for Piper smoke pipeline: dataset builder and trainer launcher.

No network, no real Piper training, no installation. ffmpeg is used locally to
create tiny mp3 fixtures and convert them; tests that need ffmpeg skip cleanly
when it is unavailable. Trainer execution is monkeypatched.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import pytest

from mita import paths
from mita.distil import build_piper_dataset as bd
from mita.distil import train_piper as tp

# --------------------------------------------------------------------------- #
#  Fixtures / helpers
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="session")
def tiny_mp3(tmp_path_factory: pytest.TempPathFactory) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not available")
    out_dir = tmp_path_factory.mktemp("tiny_audio")
    path = out_dir / "tiny.mp3"
    proc = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.25",
            "-ac",
            "1",
            "-ar",
            "22050",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "64k",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0 or not path.is_file() or path.stat().st_size <= 0:
        pytest.skip(f"ffmpeg cannot create mp3 fixture: {proc.stderr}")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _manifest_rows(audio_path: Path, phrase_texts: dict[str, str], *, takes: int = 1) -> list[dict[str, Any]]:
    sha = _sha256(audio_path)
    rows: list[dict[str, Any]] = []
    for phrase_id, text in phrase_texts.items():
        for take in range(1, takes + 1):
            rows.append(
                {
                    "clip_id": f"{phrase_id}_{take:02d}",
                    "phrase_id": phrase_id,
                    "take": take,
                    "text": text,
                    "audio_path": audio_path.as_posix(),
                    "sha256": sha,
                    "audio_bytes": audio_path.stat().st_size,
                }
            )
    return rows


def _write_fixture(
    tmp_path: Path,
    audio_path: Path,
    phrase_texts: dict[str, str],
    *,
    takes: int = 1,
    eval_text: str = "Совершенно другой текст для eval",
) -> tuple[Path, Path]:
    manifest = tmp_path / "manifest.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    _write_jsonl(manifest, _manifest_rows(audio_path, phrase_texts, takes=takes))
    _write_jsonl(eval_path, [{"id": "e1", "text": eval_text, "text_ref": eval_text}])
    return manifest, eval_path


def _build_args(manifest: Path, eval_path: Path, out_dir: Path, *extra: str) -> list[str]:
    return [
        "--manifest",
        str(manifest),
        "--eval",
        str(eval_path),
        "--out-dir",
        str(out_dir),
        *extra,
    ]


def _read_csv_rows(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        assert line.count("|") == 1
        filename, text = line.split("|")
        rows.append((filename, text))
    return rows


# --------------------------------------------------------------------------- #
#  build_piper_dataset: pure helpers
# --------------------------------------------------------------------------- #


def test_extract_piper_text_prefers_clean_and_rejects_tags_and_pipe() -> None:
    row = {"text": "<whisper>Привет</whisper>", "text_clean": "  Привет   мир "}
    assert bd.extract_piper_text(row, line_label="x") == "Привет мир"
    with pytest.raises(bd.BuildError):
        bd.extract_piper_text({"text": "<whisper>Привет</whisper>"}, line_label="x")
    with pytest.raises(bd.BuildError):
        bd.extract_piper_text({"text": "a|b"}, line_label="x")
    with pytest.raises(bd.BuildError):
        bd.extract_piper_text({"text": "   "}, line_label="x")
    assert bd.normalize_text_key("  Привет   МИР ") == "привет мир"


def test_compute_split_by_phrase_deterministic_and_groups_same_text() -> None:
    texts = {f"p{i:03d}": f"Текст номер {i}" for i in range(1, 11)}
    plan = bd.compute_split(texts, seed=42)
    assert len(plan.train_phrases) == 9
    assert len(plan.val_phrases) == 1
    assert plan.val_fraction == 0.1
    assert plan.target_val_phrases == 1

    reversed_plan = bd.compute_split(dict(reversed(list(texts.items()))), seed=42)
    assert reversed_plan.train_phrases == plan.train_phrases
    assert reversed_plan.val_phrases == plan.val_phrases

    fixed = bd.compute_split(texts, val_phrases=3, seed=7)
    assert len(fixed.val_phrases) == 3
    assert len(fixed.train_phrases) == 7
    assert fixed.val_fraction is None
    assert fixed.val_phrases_requested == 3

    with pytest.raises(bd.BuildError):
        bd.compute_split(texts, val_fraction=0.5, val_phrases=2)
    with pytest.raises(bd.BuildError):
        bd.compute_split(texts, val_phrases=10)
    with pytest.raises(bd.BuildError):
        bd.compute_split({"p1": "a", "p2": "a", "p3": "a"}, seed=1)

    grouped = {
        "p1": bd.normalize_text_key("Привет мир"),
        "p2": bd.normalize_text_key("привет   мир"),
        "p3": bd.normalize_text_key("Другой текст"),
        "p4": bd.normalize_text_key("Третий текст"),
    }
    for seed in range(8):
        grouped_plan = bd.compute_split(grouped, val_fraction=0.25, seed=seed)
        assert ("p1" in grouped_plan.val_phrases) == ("p2" in grouped_plan.val_phrases)


# --------------------------------------------------------------------------- #
#  build_piper_dataset: integration
# --------------------------------------------------------------------------- #


def test_build_split_wav_csv_and_report(tmp_path: Path, tiny_mp3: Path) -> None:
    texts = {
        "p001": "Первая фраза",
        "p002": "Вторая фраза",
        "p003": "Третья фраза",
        "p004": "Четвёртая фраза",
    }
    manifest, eval_path = _write_fixture(tmp_path, tiny_mp3, texts, takes=2)
    out_dir = tmp_path / "out"

    rc = bd.main(_build_args(manifest, eval_path, out_dir, "--val-fraction", "0.5", "--seed", "42"))
    assert rc == 0

    split = json.loads((out_dir / "split.json").read_text(encoding="utf-8"))
    assert split["seed"] == 42
    assert split["split_unit"] == "phrase_text_key"
    assert split["counts"]["phrases"] == {"train": 2, "val": 2, "total": 4}
    assert split["counts"]["clips"] == {"train": 4, "val": 4, "total": 8}
    train_phrases = set(split["train_phrases"])
    val_phrases = set(split["val_phrases"])
    assert train_phrases.isdisjoint(val_phrases)
    assert train_phrases | val_phrases == set(texts)

    for csv_name, expected_phrases in (
        ("metadata_train.csv", train_phrases),
        ("metadata_val.csv", val_phrases),
    ):
        rows = _read_csv_rows(out_dir / csv_name)
        assert len(rows) == 4
        phrase_ids_seen: set[str] = set()
        for filename, text in rows:
            assert filename.endswith(".wav")
            phrase_id = filename.removesuffix(".wav").rsplit("_", 1)[0]
            phrase_ids_seen.add(phrase_id)
            assert phrase_id in expected_phrases
            assert text == texts[phrase_id]
            wav_path = out_dir / "wavs" / filename
            with wave.open(str(wav_path), "rb") as wav:
                assert wav.getnchannels() == 1
                assert wav.getsampwidth() == 2
                assert wav.getframerate() == 22050
                assert wav.getcomptype() == "NONE"
                assert wav.getnframes() > 0
        assert phrase_ids_seen == expected_phrases

    manifest_rows = [
        json.loads(line)
        for line in (out_dir / "manifest_split.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(manifest_rows) == 8
    for row in manifest_rows:
        assert row["split"] in ("train", "val")
        assert row["text"] == texts[row["phrase_id"]]
        assert row["sample_rate"] == 22050
        assert row["duration_s"] > 0
        wav_path = Path(row["wav_path"])
        if not wav_path.is_absolute():
            wav_path = bd.ROOT / wav_path
        assert wav_path.is_file()
        assert row["wav_name"].endswith(".wav")
    val_counts = {row["phrase_id"] for row in manifest_rows if row["split"] == "val"}
    train_counts = {row["phrase_id"] for row in manifest_rows if row["split"] == "train"}
    assert val_counts == val_phrases
    assert train_counts == train_phrases
    # Both takes of every phrase stayed together on one side.
    takes_by_phrase: dict[str, set[str]] = {}
    for row in manifest_rows:
        takes_by_phrase.setdefault(row["phrase_id"], set()).add(row["split"])
    assert all(len(sides) == 1 for sides in takes_by_phrase.values())

    report = json.loads((out_dir / "dataset_report.json").read_text(encoding="utf-8"))
    assert report["sample_rate"] == 22050
    assert report["counts"]["phrases"] == {"train": 2, "val": 2, "total": 4}
    assert report["counts"]["clips"] == {"train": 4, "val": 4, "total": 8}
    assert report["run"] == {"converted": 8, "reused": 0, "total": 8}
    assert report["durations_s"]["total"] > 0
    assert report["durations_s"]["total"] == pytest.approx(
        report["durations_s"]["train"] + report["durations_s"]["val"], abs=1e-5
    )
    checks = report["checks"]
    assert checks["manifest_valid"] is True
    assert checks["unique_clip_ids"] is True
    assert checks["sha256_checked"] is True
    assert checks["sha256_verified_clips"] == 8
    assert checks["eval_overlap"] is False
    assert checks["split_by_phrase"] is True
    assert checks["wavs_verified"] == 8
    assert checks["piper_tags_absent"] is True
    assert report["files"]["metadata_train"].endswith("metadata_train.csv")
    assert report["files"]["metadata_val"].endswith("metadata_val.csv")


def test_build_dry_run_no_writes_and_no_ffmpeg(tmp_path: Path, capsys: Any) -> None:
    fake_audio = tmp_path / "fake.mp3"
    fake_audio.write_bytes(b"ID3fake-audio-bytes")
    manifest, eval_path = _write_fixture(tmp_path, fake_audio, {"p001": "Один", "p002": "Два"}, takes=2)
    out_dir = tmp_path / "out"
    rc = bd.main(
        _build_args(
            manifest,
            eval_path,
            out_dir,
            "--dry-run",
            "--val-fraction",
            "0.5",
            "--ffmpeg",
            str(tmp_path / "no-such-ffmpeg"),
        )
    )
    assert rc == 0
    assert not out_dir.exists()
    output = capsys.readouterr().out
    assert "DRY RUN" in output
    assert "train 1 фраз / 2 клипов" in output
    assert "val 1 фраз / 2 клипов" in output
    assert "к конвертации: 4" in output
    assert "metadata_train.csv" in output
    assert "ничего не записано" in output


def test_build_reuses_valid_wavs_reconverts_invalid_and_force(tmp_path: Path, tiny_mp3: Path) -> None:
    manifest, eval_path = _write_fixture(tmp_path, tiny_mp3, {"p001": "Один", "p002": "Два"}, takes=1)
    out_dir = tmp_path / "out"
    args = _build_args(manifest, eval_path, out_dir, "--val-fraction", "0.5")

    assert bd.main(args) == 0
    wavs = sorted((out_dir / "wavs").glob("*.wav"))
    assert len(wavs) == 2
    mtimes = {path: path.stat().st_mtime_ns for path in wavs}
    report = json.loads((out_dir / "dataset_report.json").read_text(encoding="utf-8"))
    assert report["run"] == {"converted": 2, "reused": 0, "total": 2}

    assert bd.main([*args, "--resume"]) == 0
    report = json.loads((out_dir / "dataset_report.json").read_text(encoding="utf-8"))
    assert report["run"] == {"converted": 0, "reused": 2, "total": 2}
    assert {path: path.stat().st_mtime_ns for path in wavs} == mtimes

    bad_wav = wavs[0]
    with wave.open(str(bad_wav), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(44100)
        wav.writeframes(b"\x00\x00" * 100)
    assert bd.probe_wav(bad_wav, 22050)[0] is False

    assert bd.main(args) == 0
    report = json.loads((out_dir / "dataset_report.json").read_text(encoding="utf-8"))
    assert report["run"] == {"converted": 1, "reused": 1, "total": 2}
    assert bd.probe_wav(bad_wav, 22050)[0] is True

    assert bd.main([*args, "--force"]) == 0
    report = json.loads((out_dir / "dataset_report.json").read_text(encoding="utf-8"))
    assert report["run"] == {"converted": 2, "reused": 0, "total": 2}


def test_build_rejects_eval_overlap(tmp_path: Path, capsys: Any) -> None:
    fake_audio = tmp_path / "fake.mp3"
    fake_audio.write_bytes(b"ID3fake-audio-bytes")
    manifest = tmp_path / "manifest.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "clip_id": "p001_01",
                "phrase_id": "p001",
                "take": 1,
                "text": " Привет   МИР ",
                "audio_path": fake_audio.as_posix(),
                "sha256": _sha256(fake_audio),
            },
            {
                "clip_id": "p002_01",
                "phrase_id": "p002",
                "take": 1,
                "text": "Другой текст",
                "audio_path": fake_audio.as_posix(),
                "sha256": _sha256(fake_audio),
            },
        ],
    )
    _write_jsonl(eval_path, [{"id": "e1", "text": "привет мир"}])
    out_dir = tmp_path / "out"
    rc = bd.main(_build_args(manifest, eval_path, out_dir))
    assert rc == 1
    captured = capsys.readouterr()
    assert "Утечка eval" in captured.err
    assert not out_dir.exists()


@pytest.mark.parametrize(
    "case",
    [
        "duplicate_clip_id",
        "missing_audio",
        "sha_mismatch",
        "empty_text",
        "bad_clip_id",
        "tag_without_clean",
    ],
)
def test_build_manifest_validation_errors(tmp_path: Path, capsys: Any, case: str) -> None:
    fake_audio = tmp_path / "fake.mp3"
    fake_audio.write_bytes(b"ID3fake-audio-bytes")
    manifest, eval_path = _write_fixture(tmp_path, fake_audio, {"p001": "Один", "p002": "Два"}, takes=1)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if case == "duplicate_clip_id":
        rows[1]["clip_id"] = rows[0]["clip_id"]
    elif case == "missing_audio":
        rows[0]["audio_path"] = (tmp_path / "missing.mp3").as_posix()
    elif case == "sha_mismatch":
        rows[0]["sha256"] = "0" * 64
    elif case == "empty_text":
        rows[0]["text"] = "   "
    elif case == "bad_clip_id":
        rows[0]["clip_id"] = "../evil"
    elif case == "tag_without_clean":
        rows[0]["text"] = "<soft>Привет</soft>"
    _write_jsonl(manifest, rows)

    out_dir = tmp_path / "out"
    rc = bd.main(_build_args(manifest, eval_path, out_dir))
    assert rc == 1
    captured = capsys.readouterr()
    assert "ОШИБКА" in captured.err
    assert not out_dir.exists()


def test_build_corrupt_audio_leaves_no_partial_files(tmp_path: Path, tiny_mp3: Path, capsys: Any) -> None:
    assert tiny_mp3.is_file()  # ensures ffmpeg is available and not skipped
    corrupt = tmp_path / "corrupt.mp3"
    corrupt.write_bytes(b"this is not an mp3 file " * 20)
    manifest, eval_path = _write_fixture(tmp_path, corrupt, {"p001": "Один", "p002": "Два"}, takes=1)
    out_dir = tmp_path / "out"
    rc = bd.main(_build_args(manifest, eval_path, out_dir, "--val-fraction", "0.5"))
    assert rc == 1
    captured = capsys.readouterr()
    assert "ffmpeg" in captured.err.lower()
    wavs_dir = out_dir / "wavs"
    if wavs_dir.exists():
        assert list(wavs_dir.glob("*.wav")) == []
        assert list(wavs_dir.glob(".*tmp*")) == []
    assert not (out_dir / "metadata_train.csv").exists()
    assert not (out_dir / "metadata_val.csv").exists()
    assert not (out_dir / "split.json").exists()
    assert not (out_dir / "dataset_report.json").exists()


def test_build_missing_ffmpeg_error_before_conversion(tmp_path: Path, tiny_mp3: Path, capsys: Any) -> None:
    manifest, eval_path = _write_fixture(tmp_path, tiny_mp3, {"p001": "Один", "p002": "Два"}, takes=1)
    out_dir = tmp_path / "out"
    rc = bd.main(
        _build_args(
            manifest,
            eval_path,
            out_dir,
            "--val-fraction",
            "0.5",
            "--ffmpeg",
            str(tmp_path / "no-such-ffmpeg"),
        )
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert "ffmpeg не найден" in captured.err
    assert not out_dir.exists()


def test_build_force_and_resume_are_mutually_exclusive() -> None:
    with pytest.raises(SystemExit) as exc_info:
        bd.main(["--force", "--resume"])
    assert exc_info.value.code == 2


# --------------------------------------------------------------------------- #
#  train_piper: helpers / validation
# --------------------------------------------------------------------------- #


def _make_train_dataset(
    root: Path,
    *,
    train_rows: list[tuple[str, str]] | None = None,
    val_rows: list[tuple[str, str]] | None = None,
) -> tuple[Path, Path]:
    dataset = root / "piper_dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    audio_dir = root / "dataset" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    train_rows = train_rows or [("a1.wav", "Привет один"), ("a2.wav", "Привет два")]
    val_rows = val_rows or [("v1.wav", "Валид фраза")]
    for filename, _ in [*train_rows, *val_rows]:
        (audio_dir / filename).write_bytes(b"RIFFfake-wave")
    (dataset / "metadata_train.csv").write_text(
        "".join(f"{name}|{text}\n" for name, text in train_rows), encoding="utf-8"
    )
    (dataset / "metadata_val.csv").write_text("".join(f"{name}|{text}\n" for name, text in val_rows), encoding="utf-8")
    return dataset, audio_dir


def _train_args(dataset: Path, audio_dir: Path, run_dir: Path, *extra: str) -> list[str]:
    return [
        "--dataset-dir",
        str(dataset),
        "--audio-dir",
        str(audio_dir),
        "--run-dir",
        str(run_dir),
        *extra,
    ]


def test_default_piper_python_paths() -> None:
    assert tp.default_piper_python(Path("repo"), "nt") == Path("repo/vendor/piper/.venv/Scripts/python.exe")
    assert tp.default_piper_python(Path("repo"), "posix") == Path("repo/vendor/piper/.venv/bin/python")


def test_parser_defaults_point_to_canonical_views() -> None:
    args = tp.build_parser().parse_args([])
    assert args.dataset_dir == str(paths.derived_root() / "piper")
    assert args.audio_dir == str(paths.inputs_root() / "dataset" / "audio")
    assert args.run_dir == str(paths.runs_root() / "distil_piper")
    assert args.dry_run is False


def test_build_piper_dataset_parser_defaults() -> None:
    args = bd.build_parser().parse_args([])
    assert args.manifest == str(paths.inputs_root() / "distil" / "manifests" / "teacher_audio.jsonl")
    assert args.out_dir == str(paths.derived_root() / "piper")
    assert args.eval == str(paths.eval_root() / "phrases.jsonl")


def test_build_train_command_flags_and_warmstart_resume_exclusion(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    audio_dir = tmp_path / "canonical_audio"
    run_dir = tmp_path / "run"
    cache_dir = run_dir / "cache"
    config_path = run_dir / "config.json"
    python = tmp_path / "python.exe"
    warmstart = tmp_path / "medium.ckpt"
    resume_ckpt = run_dir / "last.ckpt"

    cmd = tp.build_train_command(
        piper_python=python,
        dataset_dir=dataset,
        audio_dir=audio_dir,
        run_dir=run_dir,
        voice_name="mita-distil",
        espeak_voice="ru",
        sample_rate=22050,
        batch_size=16,
        max_epochs=2000,
        cache_dir=cache_dir,
        config_path=config_path,
        warmstart_ckpt=warmstart,
    )
    assert cmd[:4] == [str(python), "-m", "piper_tts.train", "fit"]
    assert cmd[cmd.index("--data.voice_name") + 1] == "mita-distil"
    assert cmd[cmd.index("--data.csv_path") + 1] == str(dataset / "metadata_train.csv")
    assert cmd[cmd.index("--data.audio_dir") + 1] == str(audio_dir)
    assert cmd[cmd.index("--model.sample_rate") + 1] == "22050"
    assert cmd[cmd.index("--data.espeak_voice") + 1] == "ru"
    assert cmd[cmd.index("--data.cache_dir") + 1] == str(cache_dir)
    assert cmd[cmd.index("--data.config_path") + 1] == str(config_path)
    assert cmd[cmd.index("--data.batch_size") + 1] == "16"
    assert cmd[cmd.index("--trainer.max_epochs") + 1] == "2000"
    assert cmd[cmd.index("--trainer.default_root_dir") + 1] == str(run_dir)
    assert cmd[cmd.index("--model.warmstart_ckpt") + 1] == str(warmstart)
    assert "--ckpt_path" not in cmd
    assert str(dataset / "metadata_val.csv") not in cmd

    resume_cmd = tp.build_train_command(
        piper_python=python,
        dataset_dir=dataset,
        audio_dir=audio_dir,
        run_dir=run_dir,
        voice_name="mita-distil",
        espeak_voice="ru",
        sample_rate=22050,
        batch_size=8,
        max_epochs=2,
        cache_dir=cache_dir,
        config_path=config_path,
        resume_ckpt=resume_ckpt,
    )
    assert resume_cmd[resume_cmd.index("--ckpt_path") + 1] == str(resume_ckpt)
    assert "--model.warmstart_ckpt" not in resume_cmd

    with pytest.raises(tp.TrainError):
        tp.build_train_command(
            piper_python=python,
            dataset_dir=dataset,
            audio_dir=audio_dir,
            run_dir=run_dir,
            voice_name="mita-distil",
            espeak_voice="ru",
            sample_rate=22050,
            batch_size=16,
            max_epochs=2,
            cache_dir=cache_dir,
            config_path=config_path,
            warmstart_ckpt=warmstart,
            resume_ckpt=resume_ckpt,
        )


def test_check_trainer_python_missing_success_and_import_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing_python"
    with pytest.raises(tp.TrainError) as exc_info:
        tp.check_trainer_python(missing)
    message = str(exc_info.value)
    assert "Не найден Python тренера" in message
    assert "vendor/piper" in message

    fake_python = tmp_path / "fake_python"
    fake_python.write_text("", encoding="utf-8")
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(tp.subprocess, "run", fake_run)
    tp.check_trainer_python(fake_python)
    assert calls == [[str(fake_python), "-c", "import piper_tts.train"]]

    def failing_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ModuleNotFoundError: No module named piper_tts")

    monkeypatch.setattr(tp.subprocess, "run", failing_run)
    with pytest.raises(tp.TrainError) as exc_info:
        tp.check_trainer_python(fake_python)
    message = str(exc_info.value)
    assert "piper_tts.train" in message
    assert "vendor/piper" in message


def test_validate_dataset_rejects_overlap_and_missing_files(tmp_path: Path) -> None:
    dataset, audio_dir = _make_train_dataset(tmp_path)
    info = tp.validate_dataset(dataset, audio_dir)
    assert info["train_clips"] == 2
    assert info["val_clips"] == 1
    assert info["audio_dir"] == audio_dir

    (dataset / "metadata_val.csv").write_text("v1.wav|Привет один\n", encoding="utf-8")
    with pytest.raises(tp.TrainError) as exc_info:
        tp.validate_dataset(dataset, audio_dir)
    assert "текстам" in str(exc_info.value)

    (dataset / "metadata_val.csv").write_text("a1.wav|Совсем другой валид\n", encoding="utf-8")
    with pytest.raises(tp.TrainError) as exc_info:
        tp.validate_dataset(dataset, audio_dir)
    assert "файлам" in str(exc_info.value)

    (audio_dir / "a1.wav").unlink()
    with pytest.raises(tp.TrainError) as exc_info:
        tp.validate_dataset(dataset, audio_dir)
    assert "аудиофайл не найден" in str(exc_info.value)

    with pytest.raises(tp.TrainError) as exc_info:
        tp.validate_dataset(dataset, tmp_path / "missing_audio_dir")
    assert "Каталог аудио не найден" in str(exc_info.value)


# --------------------------------------------------------------------------- #
#  train_piper: dry-run / real-mode with mocked execution
# --------------------------------------------------------------------------- #


def test_train_dry_run_no_writes_no_trainer_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    dataset, audio_dir = _make_train_dataset(tmp_path)
    runs_base = tmp_path / "runs"
    fake_python = tmp_path / "missing_python"
    warmstart = tmp_path / "medium.ckpt"
    warmstart.write_bytes(b"fake-ckpt")

    def forbid_check(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("dry-run must not check trainer python/import")

    monkeypatch.setattr(tp, "check_trainer_python", forbid_check)

    rc = tp.main(
        _train_args(
            dataset,
            audio_dir,
            runs_base,
            "--run-id",
            "smoke",
            "--piper-python",
            str(fake_python),
            "--warmstart-ckpt",
            str(warmstart),
            "--max-epochs",
            "2",
            "--batch-size",
            "8",
            "--export-onnx",
            "--dry-run",
        )
    )
    assert rc == 0
    run_dir = runs_base / "smoke"
    assert not run_dir.exists()
    output = capsys.readouterr().out
    assert "DRY RUN" in output
    assert "piper_tts.train" in output
    assert "fit" in output
    assert str(dataset / "metadata_train.csv") in output
    assert "--model.warmstart_ckpt" in output
    assert str(warmstart) in output
    assert "--trainer.max_epochs 2" in output
    assert "--data.batch_size 8" in output
    assert "piper_tts.train.export_onnx" in output
    assert str(run_dir / "mita-distil.onnx") in output
    assert "не найден" in output
    assert "ничего не записано" in output

    rc = tp.main(
        _train_args(
            dataset,
            audio_dir,
            runs_base,
            "--run-id",
            "scratch-plan",
            "--piper-python",
            str(fake_python),
            "--dry-run",
        )
    )
    assert rc == 0
    assert not (runs_base / "scratch-plan").exists()
    output = capsys.readouterr().out
    assert "ВНИМАНИЕ" in output
    command_section = output.split("Команда:", 1)[1]
    assert "--model.warmstart_ckpt" not in command_section
    assert "--ckpt_path" not in command_section


def test_train_dry_run_allows_existing_non_empty_run_dir(tmp_path: Path, capsys: Any) -> None:
    dataset, audio_dir = _make_train_dataset(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run_config.json").write_text("{}", encoding="utf-8")

    rc = tp.main(
        _train_args(
            dataset,
            audio_dir,
            run_dir,
            "--piper-python",
            str(tmp_path / "missing_python"),
            "--dry-run",
        )
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "ничего не записано" in out
    assert (run_dir / "run_config.json").read_text(encoding="utf-8") == "{}"
    assert not (run_dir / "run.log").exists()


def test_train_real_mode_missing_piper_python_error_no_run_dir(tmp_path: Path, capsys: Any) -> None:
    dataset, audio_dir = _make_train_dataset(tmp_path)
    runs_base = tmp_path / "runs"
    warmstart = tmp_path / "medium.ckpt"
    warmstart.write_bytes(b"fake-ckpt")
    rc = tp.main(
        _train_args(
            dataset,
            audio_dir,
            runs_base,
            "--run-id",
            "smoke",
            "--piper-python",
            str(tmp_path / "missing_python"),
            "--warmstart-ckpt",
            str(warmstart),
        )
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert "Не найден Python тренера" in captured.err
    assert "vendor/piper" in captured.err
    assert not (runs_base / "smoke").exists()


def test_train_requires_dataset_even_in_dry_run(tmp_path: Path, capsys: Any) -> None:
    dataset, audio_dir = _make_train_dataset(tmp_path)
    (dataset / "metadata_val.csv").unlink()
    runs_base = tmp_path / "runs"
    rc = tp.main(
        _train_args(
            dataset,
            audio_dir,
            runs_base,
            "--piper-python",
            str(tmp_path / "missing_python"),
            "--dry-run",
        )
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert "metadata_val.csv" in captured.err
    assert not runs_base.exists()

    rc = tp.main(
        [
            "--dataset-dir",
            str(tmp_path / "missing_dataset"),
            "--run-dir",
            str(runs_base),
            "--dry-run",
        ]
    )
    assert rc == 1
    assert "Каталог датасета не найден" in capsys.readouterr().err


def test_train_real_mode_writes_run_config_and_completes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset, audio_dir = _make_train_dataset(tmp_path)
    runs_base = tmp_path / "runs"
    fake_python = tmp_path / "fake_python"
    warmstart = tmp_path / "medium.ckpt"
    warmstart.write_bytes(b"fake-ckpt")
    checked: list[Path] = []
    run_calls: list[dict[str, Any]] = []

    def fake_check(path: Path, timeout: float = tp.IMPORT_CHECK_TIMEOUT_S) -> None:
        checked.append(path)

    def fake_run_logged(cmd: Any, log_path: Path, *, append: bool, cwd: Path = tp.ROOT) -> int:
        run_calls.append({"cmd": list(cmd), "log_path": log_path, "append": append})
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("fake training line\n", encoding="utf-8")
        return 0

    monkeypatch.setattr(tp, "check_trainer_python", fake_check)
    monkeypatch.setattr(tp, "run_logged", fake_run_logged)

    rc = tp.main(
        _train_args(
            dataset,
            audio_dir,
            runs_base,
            "--run-id",
            "smoke",
            "--piper-python",
            str(fake_python),
            "--warmstart-ckpt",
            str(warmstart),
            "--max-epochs",
            "2",
            "--batch-size",
            "8",
        )
    )
    assert rc == 0
    run_dir = runs_base / "smoke"
    assert run_dir.is_dir()
    assert checked == [fake_python.resolve()]
    assert len(run_calls) == 1
    call = run_calls[0]
    assert call["append"] is False
    assert call["log_path"] == run_dir / "run.log"
    assert call["log_path"].read_text(encoding="utf-8") == "fake training line\n"

    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    assert config["status"] == "completed"
    assert config["mode"] == "fresh"
    assert config["train_exit_code"] == 0
    assert config["export_onnx"] is False
    assert config["argv"] == call["cmd"]
    assert config["command"]
    assert config["warmstart_ckpt"] == tp.display_path(warmstart.resolve())
    assert config["resume_ckpt"] is None
    assert config["dataset_counts"] == {"train_clips": 2, "val_clips": 1}
    cmd = call["cmd"]
    assert cmd[:4] == [str(fake_python.resolve()), "-m", "piper_tts.train", "fit"]
    assert cmd[cmd.index("--data.csv_path") + 1] == str(dataset / "metadata_train.csv")
    assert cmd[cmd.index("--data.audio_dir") + 1] == str(audio_dir)
    assert cmd[cmd.index("--model.warmstart_ckpt") + 1] == str(warmstart.resolve())
    assert cmd[cmd.index("--trainer.max_epochs") + 1] == "2"
    assert cmd[cmd.index("--data.batch_size") + 1] == "8"
    assert cmd[cmd.index("--trainer.default_root_dir") + 1] == str(run_dir)
    assert "--ckpt_path" not in cmd


def test_train_failure_exit_code_propagates_and_records_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset, audio_dir = _make_train_dataset(tmp_path)
    runs_base = tmp_path / "runs"
    monkeypatch.setattr(tp, "check_trainer_python", lambda *a, **k: None)
    monkeypatch.setattr(tp, "run_logged", lambda *a, **k: 7)
    rc = tp.main(
        _train_args(
            dataset,
            audio_dir,
            runs_base,
            "--run-id",
            "fail",
            "--piper-python",
            str(tmp_path / "fake_python"),
        )
    )
    assert rc == 7
    config = json.loads((runs_base / "fail" / "run_config.json").read_text(encoding="utf-8"))
    assert config["status"] == "train_failed"
    assert config["train_exit_code"] == 7
    assert "7" in config["error"]
    assert config["finished_at"] is not None


def test_find_latest_checkpoint_prefers_newest_and_last_on_tie(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    assert tp.find_latest_checkpoint(run_dir) is None

    old = run_dir / "lightning_logs" / "version_0" / "checkpoints" / "epoch=1-val_mel=2.0.ckpt"
    newest = run_dir / "lightning_logs" / "version_1" / "checkpoints" / "last.ckpt"
    other = run_dir / "lightning_logs" / "version_0" / "checkpoints" / "epoch=2-val_mel=1.0.ckpt"
    for path in (old, newest, other):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"ckpt")
    os.utime(old, ns=(1_000_000_000, 1_000_000_000))
    os.utime(other, ns=(2_000_000_000, 2_000_000_000))
    os.utime(newest, ns=(3_000_000_000, 3_000_000_000))
    assert tp.find_latest_checkpoint(run_dir) == newest

    # With equal mtime, last.ckpt wins.
    os.utime(newest, ns=(2_000_000_000, 2_000_000_000))
    assert tp.find_latest_checkpoint(run_dir) == newest

    # Without last.ckpt, newest epoch checkpoint wins.
    newest.unlink()
    assert tp.find_latest_checkpoint(run_dir) == other


def test_train_resume_uses_latest_checkpoint_without_warmstart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    dataset, audio_dir = _make_train_dataset(tmp_path)
    runs_base = tmp_path / "runs"
    run_dir = runs_base
    old_ckpt = run_dir / "lightning_logs" / "version_0" / "checkpoints" / "epoch=1-val_mel=2.0.ckpt"
    last_ckpt = run_dir / "lightning_logs" / "version_1" / "checkpoints" / "last.ckpt"
    for path in (old_ckpt, last_ckpt):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"ckpt")
    os.utime(old_ckpt, ns=(1_000_000_000, 1_000_000_000))
    os.utime(last_ckpt, ns=(2_000_000_000, 2_000_000_000))

    run_calls: list[dict[str, Any]] = []

    def fake_run_logged(cmd: Any, log_path: Path, *, append: bool, cwd: Path = tp.ROOT) -> int:
        run_calls.append({"cmd": list(cmd), "append": append})
        return 0

    monkeypatch.setattr(tp, "check_trainer_python", lambda *a, **k: None)
    monkeypatch.setattr(tp, "run_logged", fake_run_logged)

    rc = tp.main(
        _train_args(
            dataset,
            audio_dir,
            runs_base,
            "--piper-python",
            str(tmp_path / "fake_python"),
            "--resume",
            "--max-epochs",
            "3",
        )
    )
    assert rc == 0
    assert len(run_calls) == 1
    assert run_calls[0]["append"] is True
    cmd = run_calls[0]["cmd"]
    assert cmd[cmd.index("--ckpt_path") + 1] == str(last_ckpt.resolve())
    assert "--model.warmstart_ckpt" not in cmd
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    assert config["mode"] == "resume"
    assert config["resume_ckpt"] == tp.display_path(last_ckpt.resolve())
    assert config["warmstart_ckpt"] is None
    assert config["status"] == "completed"

    warmstart = tmp_path / "medium.ckpt"
    warmstart.write_bytes(b"fake-ckpt")
    rc = tp.main(
        _train_args(
            dataset,
            audio_dir,
            runs_base,
            "--piper-python",
            str(tmp_path / "fake_python"),
            "--resume",
            "--warmstart-ckpt",
            str(warmstart),
        )
    )
    assert rc == 1
    assert "смешивать" in capsys.readouterr().err

    empty_run = tmp_path / "empty_run"
    rc = tp.main(
        _train_args(
            dataset,
            audio_dir,
            empty_run,
            "--piper-python",
            str(tmp_path / "fake_python"),
            "--resume",
        )
    )
    assert rc == 1
    assert "--resume" in capsys.readouterr().err
    assert not empty_run.exists()


def test_train_refuses_existing_run_unless_force(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    dataset, audio_dir = _make_train_dataset(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run_config.json").write_text("{}", encoding="utf-8")

    rc = tp.main(
        _train_args(
            dataset,
            audio_dir,
            run_dir,
            "--piper-python",
            str(tmp_path / "missing_python"),
        )
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert "уже существует" in captured.err
    assert "--resume" in captured.err and "--force" in captured.err
    assert (run_dir / "run_config.json").read_text(encoding="utf-8") == "{}"

    calls: list[bool] = []

    def fake_run_logged(cmd: Any, log_path: Path, *, append: bool, cwd: Path = tp.ROOT) -> int:
        calls.append(append)
        return 0

    monkeypatch.setattr(tp, "check_trainer_python", lambda *a, **k: None)
    monkeypatch.setattr(tp, "run_logged", fake_run_logged)
    rc = tp.main(
        _train_args(
            dataset,
            audio_dir,
            run_dir,
            "--piper-python",
            str(tmp_path / "fake_python"),
            "--force",
        )
    )
    assert rc == 0
    assert calls == [False]
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    assert config["mode"] == "force"
    assert config["status"] == "completed"


def test_train_export_onnx_runs_export_and_copies_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset, audio_dir = _make_train_dataset(tmp_path)
    runs_base = tmp_path / "runs"
    run_dir = runs_base / "smoke"
    fake_python = tmp_path / "fake_python"
    warmstart = tmp_path / "medium.ckpt"
    warmstart.write_bytes(b"fake-ckpt")
    onnx_output = tmp_path / "exported" / "mita-distil.onnx"
    calls: list[list[str]] = []

    def fake_run_logged(cmd: Any, log_path: Path, *, append: bool, cwd: Path = tp.ROOT) -> int:
        cmd_list = [str(part) for part in cmd]
        calls.append(cmd_list)
        if len(cmd_list) > 2 and cmd_list[2] == "piper_tts.train":
            ckpt = run_dir / "lightning_logs" / "version_0" / "checkpoints" / "last.ckpt"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_bytes(b"ckpt")
            cfg_path = Path(cmd_list[cmd_list.index("--data.config_path") + 1])
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text('{"voice": "test"}', encoding="utf-8")
        elif len(cmd_list) > 2 and cmd_list[2] == "piper_tts.train.export_onnx":
            out_path = Path(cmd_list[cmd_list.index("--output-file") + 1])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"fake-onnx")
        return 0

    monkeypatch.setattr(tp, "check_trainer_python", lambda *a, **k: None)
    monkeypatch.setattr(tp, "run_logged", fake_run_logged)

    rc = tp.main(
        _train_args(
            dataset,
            audio_dir,
            runs_base,
            "--run-id",
            "smoke",
            "--piper-python",
            str(fake_python),
            "--warmstart-ckpt",
            str(warmstart),
            "--export-onnx",
            "--onnx-output",
            str(onnx_output),
        )
    )
    assert rc == 0
    assert len(calls) == 2
    export_cmd = calls[1]
    expected_ckpt = (run_dir / "lightning_logs" / "version_0" / "checkpoints" / "last.ckpt").resolve()
    assert export_cmd[:4] == [str(fake_python.resolve()), "-m", "piper_tts.train.export_onnx", "--checkpoint"]
    assert export_cmd[export_cmd.index("--checkpoint") + 1] == str(expected_ckpt)
    assert export_cmd[export_cmd.index("--output-file") + 1] == str(onnx_output.resolve())
    assert onnx_output.is_file()

    config_copy = onnx_output.with_name(onnx_output.name + ".json")
    assert config_copy.read_text(encoding="utf-8") == '{"voice": "test"}'
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    assert config["status"] == "completed"
    assert config["export_onnx"] is True
    assert config["export_exit_code"] == 0
    assert config["export_argv"] == export_cmd
    assert config["exported_onnx"] == tp.display_path(onnx_output.resolve())
    assert config["exported_config"] == tp.display_path(config_copy.resolve())
    assert config["train_exit_code"] == 0


def test_run_logged_streams_to_console_and_file(tmp_path: Path, capsys: Any) -> None:
    log_path = tmp_path / "logs" / "run.log"
    cmd = [sys.executable, "-c", "print('hello from subprocess')"]
    rc = tp.run_logged(cmd, log_path, append=False)
    assert rc == 0
    log_text = log_path.read_text(encoding="utf-8")
    assert "$ " in log_text
    assert "hello from subprocess" in log_text
    assert "=== EXIT 0 ===" in log_text
    assert "hello from subprocess" in capsys.readouterr().out

    rc = tp.run_logged([sys.executable, "-c", "import sys; sys.exit(3)"], log_path, append=True)
    assert rc == 3
    log_text = log_path.read_text(encoding="utf-8")
    assert log_text.count("hello from subprocess") == 2  # command header + one output line, not duplicated
    assert "=== EXIT 0 ===" in log_text
    assert "=== EXIT 3 ===" in log_text
