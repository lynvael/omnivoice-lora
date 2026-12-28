"""Offline tests for building per-model views from the canonical dataset."""

from __future__ import annotations

import hashlib
import json
import os
import wave
from pathlib import Path
from typing import Any

import pytest

from mita import paths
from mita.data import build_views as bv


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _write_wav(
    path: Path,
    *,
    channels: int = 1,
    sampwidth: int = 2,
    frame_rate: int = 22050,
    duration_s: float = 1.25,
) -> None:
    frames = round(duration_s * frame_rate)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(sampwidth)
        wav.setframerate(frame_rate)
        wav.writeframes(b"\x00" * frames * channels * sampwidth)


def _make_dataset(
    tmp_path: Path,
    *,
    texts: dict[str, str] | None = None,
    pools: dict[str, str] | None = None,
    splits: dict[str, str] | None = None,
) -> tuple[Path, Path, list[dict[str, Any]]]:
    dataset = tmp_path / "dataset"
    audio_dir = dataset / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    texts = texts or {
        "p001_01": "Первая фраза",
        "p002_01": "Вторая фраза",
        "p003_01": "Третья фраза",
        "r001_01": "Реальная фраза",
    }
    pools = pools or {"p001_01": "short", "p002_01": "long2", "p003_01": "long", "r001_01": "real"}
    splits = splits or {"p001_01": "train", "p002_01": "train", "p003_01": "dev", "r001_01": "dev"}
    rows: list[dict[str, Any]] = []
    for clip_id, text in texts.items():
        audio_path = audio_dir / f"{clip_id}.wav"
        _write_wav(audio_path)
        payload = audio_path.read_bytes()
        pool = pools[clip_id]
        rows.append(
            {
                "clip_id": clip_id,
                "phrase_id": clip_id.rsplit("_", 1)[0],
                "take": 1,
                "split": splits[clip_id],
                "pool": pool,
                "source": "game" if pool == "real" else "teacher",
                "text": text,
                "audio": f"audio/{clip_id}.wav",
                "duration_s": 1.25,
                "sample_rate": 22050,
                "wav_sha256": _sha(payload),
            }
        )
    _write_jsonl(dataset / "manifest.jsonl", rows)
    eval_path = tmp_path / "eval.jsonl"
    _write_jsonl(eval_path, [{"id": "e1", "text": "Совершенно другой текст", "text_ref": "Совершенно другой текст"}])
    return dataset, eval_path, rows


def _args(dataset: Path, eval_path: Path, omni: Path, piper: Path, *extra: str) -> list[str]:
    return [
        "--dataset-dir",
        str(dataset),
        "--eval",
        str(eval_path),
        "--omni-dir",
        str(omni),
        "--piper-dir",
        str(piper),
        *extra,
    ]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_cli_defaults_point_to_artifacts_layout() -> None:
    args = bv.build_parser().parse_args([])
    assert Path(args.dataset_dir) == paths.inputs_root() / "dataset"
    assert Path(args.omni_dir) == paths.derived_root() / "omni"
    assert Path(args.piper_dir) == paths.derived_root() / "piper"
    assert Path(args.eval) == paths.eval_root() / "phrases.jsonl"


def test_build_views_happy_path_outputs_and_fields(tmp_path: Path) -> None:
    dataset, eval_path, rows = _make_dataset(tmp_path)
    omni = tmp_path / "omni"
    piper = tmp_path / "piper"

    rc = bv.main(_args(dataset, eval_path, omni, piper, "--yes"))
    assert rc == 0

    omni_train = _read_jsonl(omni / "manifest_train.jsonl")
    omni_dev = _read_jsonl(omni / "manifest_dev.jsonl")
    assert [row["id"] for row in omni_train] == ["p001_01", "p002_01"]
    assert [row["id"] for row in omni_dev] == ["p003_01", "r001_01"]
    for row, source in zip([*omni_train, *omni_dev], [*rows[:2], *rows[2:]], strict=True):
        assert list(row.keys()) == ["id", "audio_path", "text", "language_id", "instruct"]
        assert row["audio_path"] == (dataset / "audio" / f"{row['id']}.wav").resolve().as_posix()
        assert Path(row["audio_path"]).is_absolute()
        assert row["text"] == source["text"]
        assert row["language_id"] == "ru"
        assert row["instruct"] == "mita"

    assert (piper / "metadata_train.csv").read_text(encoding="utf-8") == (
        "p001_01.wav|Первая фраза\np002_01.wav|Вторая фраза\n"
    )
    assert (piper / "metadata_val.csv").read_text(encoding="utf-8") == (
        "p003_01.wav|Третья фраза\nr001_01.wav|Реальная фраза\n"
    )
    for name in ("metadata_train.csv", "metadata_val.csv"):
        raw = (piper / name).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf")
        assert b"\r" not in raw

    report = json.loads((piper / "report.json").read_text(encoding="utf-8"))
    assert report["source"]["dataset_dir"] == bv.display_path(dataset)
    assert report["source"]["audio_dir"] == bv.display_path(dataset / "audio")
    assert report["counts"]["clips"] == {"train": 2, "dev": 2, "total": 4}
    assert report["counts"]["phrases"] == {"train": 2, "dev": 2, "total": 4}
    assert report["durations_s"] == {"train": 2.5, "dev": 2.5, "total": 5.0}
    assert report["pools"] == {"long": 1, "long2": 1, "real": 1, "short": 1}
    assert report["checks"]["audio_verified_clips"] == 4
    assert report["checks"]["eval_texts_checked"] == 1
    assert report["checks"]["eval_overlap"] == 0
    assert report["outputs"]["piper"]["metadata_train"]["sha256"] == _sha(
        (piper / "metadata_train.csv").read_bytes()
    )
    assert report["outputs"]["omni"]["manifest_train"]["rows"] == 2


def test_build_views_dry_run_writes_nothing(tmp_path: Path, capsys: Any) -> None:
    dataset, eval_path, _ = _make_dataset(tmp_path)
    omni = tmp_path / "omni"
    piper = tmp_path / "piper"
    rc = bv.main(_args(dataset, eval_path, omni, piper))
    assert rc == 0
    assert not omni.exists()
    assert not piper.exists()
    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "nothing written" in out


def test_build_views_deterministic_and_leaves_unrelated_files(tmp_path: Path) -> None:
    dataset, eval_path, _ = _make_dataset(tmp_path)
    omni = tmp_path / "omni"
    piper = tmp_path / "piper"
    omni.mkdir()
    (omni / "unrelated.txt").write_text("keep me", encoding="utf-8")

    assert bv.main(_args(dataset, eval_path, omni, piper, "--yes")) == 0
    names = (
        omni / "manifest_train.jsonl",
        omni / "manifest_dev.jsonl",
        piper / "metadata_train.csv",
        piper / "metadata_val.csv",
        piper / "report.json",
    )
    first = {path: path.read_bytes() for path in names}
    assert bv.main(_args(dataset, eval_path, omni, piper, "--yes")) == 0
    assert {path: path.read_bytes() for path in names} == first
    assert (omni / "unrelated.txt").read_text(encoding="utf-8") == "keep me"


def _replace_wav(dataset: Path, row: dict[str, Any], **wav_kwargs: Any) -> None:
    audio_path = dataset / row["audio"]
    _write_wav(audio_path, **wav_kwargs)
    row["wav_sha256"] = _sha(audio_path.read_bytes())


def _mutated_case(tmp_path: Path, case: str) -> tuple[Path, Path, str]:
    dataset, eval_path, rows = _make_dataset(tmp_path)
    fragment: str
    if case == "duplicate_clip_id":
        rows[1]["clip_id"] = rows[0]["clip_id"]
        rows[1]["audio"] = f"audio/{rows[0]['clip_id']}.wav"
        fragment = "duplicate clip_id"
    elif case == "missing_audio":
        (dataset / "audio" / f"{rows[0]['clip_id']}.wav").unlink()
        fragment = "audio file missing"
    elif case == "sha_mismatch":
        rows[0]["wav_sha256"] = "0" * 64
        fragment = "wav_sha256 mismatch"
    elif case == "empty_text":
        rows[0]["text"] = "   "
        fragment = "empty text"
    elif case == "pipe_in_text":
        rows[0]["text"] = "a|b"
        fragment = "text contains unsupported"
    elif case == "newline_in_text":
        rows[0]["text"] = "a\nb"
        fragment = "text contains unsupported"
    elif case == "bad_clip_id":
        rows[0]["clip_id"] = "../evil"
        fragment = "invalid clip_id"
    elif case == "bad_phrase_id":
        rows[0]["phrase_id"] = "bad phrase"
        fragment = "invalid phrase_id"
    elif case == "pool_source_mismatch":
        rows[0]["source"] = "game"
        fragment = "pool/source mismatch"
    elif case == "bad_source":
        rows[0]["source"] = "other"
        fragment = "source must be one of"
    elif case == "missing_field":
        del rows[0]["pool"]
        fragment = "missing field(s): pool"
    elif case == "extra_field":
        rows[0]["source_sha256"] = "a" * 64
        fragment = "unexpected field(s): source_sha256"
    elif case == "bad_audio_path":
        rows[0]["audio"] = f"wavs/{rows[0]['clip_id']}.wav"
        fragment = "audio must be"
    elif case == "bad_split":
        rows[0]["split"] = "val"
        fragment = "split must be one of"
    elif case == "bad_sample_rate":
        rows[0]["sample_rate"] = 16000
        fragment = "sample_rate must be 22050"
    elif case == "bad_take_bool":
        rows[0]["take"] = True
        fragment = "take must be an integer >= 1"
    elif case == "bad_take_zero":
        rows[0]["take"] = 0
        fragment = "take must be an integer >= 1"
    elif case == "zero_duration":
        rows[0]["duration_s"] = 0
        fragment = "duration_s must be a finite number > 0"
    elif case == "negative_duration":
        rows[0]["duration_s"] = -0.5
        fragment = "duration_s must be a finite number > 0"
    elif case == "nan_duration":
        rows[0]["duration_s"] = float("nan")
        fragment = "duration_s must be a finite number > 0"
    elif case == "bool_duration":
        rows[0]["duration_s"] = True
        fragment = "duration_s must be a finite number > 0"
    elif case == "wav_wrong_rate":
        _replace_wav(dataset, rows[0], frame_rate=44100)
        fragment = "WAV sample rate must be 22050"
    elif case == "wav_wrong_channels":
        _replace_wav(dataset, rows[0], channels=2)
        fragment = "WAV must be mono"
    elif case == "wav_wrong_width":
        _replace_wav(dataset, rows[0], sampwidth=1)
        fragment = "sample width must be 2 bytes"
    elif case == "wav_duration_mismatch":
        _replace_wav(dataset, rows[0], duration_s=0.25)
        fragment = "WAV duration"
    elif case == "corrupt_wav":
        audio_path = dataset / rows[0]["audio"]
        audio_path.write_bytes(b"not a wav file")
        rows[0]["wav_sha256"] = _sha(audio_path.read_bytes())
        fragment = "invalid WAV"
    elif case == "empty_manifest":
        _write_jsonl(dataset / "manifest.jsonl", [])
        return dataset, eval_path, "canonical manifest is empty"
    elif case == "split_text_leakage":
        rows[0]["text"] = " Привет   МИР "
        rows[2]["text"] = "привет мир"
        fragment = "split leakage: normalized text"
    elif case == "split_phrase_leakage":
        rows[2]["phrase_id"] = rows[0]["phrase_id"]
        fragment = "split leakage: phrase_id"
    elif case == "eval_leakage":
        _write_jsonl(eval_path, [{"id": "e1", "text": "  первая   ФРАЗА "}])
        fragment = "eval leakage"
    elif case == "invalid_json":
        (dataset / "manifest.jsonl").write_text("{not json}\n", encoding="utf-8")
        return dataset, eval_path, "invalid JSON"
    else:  # pragma: no cover
        raise AssertionError(case)
    _write_jsonl(dataset / "manifest.jsonl", rows)
    return dataset, eval_path, fragment


@pytest.mark.parametrize(
    ("case", "fragment"),
    [
        ("duplicate_clip_id", "duplicate clip_id"),
        ("missing_audio", "audio file missing"),
        ("sha_mismatch", "wav_sha256 mismatch"),
        ("empty_text", "empty text"),
        ("pipe_in_text", "text contains unsupported"),
        ("newline_in_text", "text contains unsupported"),
        ("bad_clip_id", "invalid clip_id"),
        ("bad_phrase_id", "invalid phrase_id"),
        ("pool_source_mismatch", "pool/source mismatch"),
        ("bad_source", "source must be one of"),
        ("missing_field", "missing field(s): pool"),
        ("extra_field", "unexpected field(s): source_sha256"),
        ("bad_audio_path", "audio must be"),
        ("bad_split", "split must be one of"),
        ("bad_sample_rate", "sample_rate must be 22050"),
        ("bad_take_bool", "take must be an integer >= 1"),
        ("bad_take_zero", "take must be an integer >= 1"),
        ("zero_duration", "duration_s must be a finite number > 0"),
        ("negative_duration", "duration_s must be a finite number > 0"),
        ("nan_duration", "duration_s must be a finite number > 0"),
        ("bool_duration", "duration_s must be a finite number > 0"),
        ("wav_wrong_rate", "WAV sample rate must be 22050"),
        ("wav_wrong_channels", "WAV must be mono"),
        ("wav_wrong_width", "sample width must be 2 bytes"),
        ("wav_duration_mismatch", "WAV duration"),
        ("corrupt_wav", "invalid WAV"),
        ("empty_manifest", "canonical manifest is empty"),
        ("split_text_leakage", "split leakage: normalized text"),
        ("split_phrase_leakage", "split leakage: phrase_id"),
        ("eval_leakage", "eval leakage"),
        ("invalid_json", "invalid JSON"),
    ],
)
def test_build_views_validation_errors(tmp_path: Path, capsys: Any, case: str, fragment: str) -> None:
    dataset, eval_path, expected_fragment = _mutated_case(tmp_path, case)
    assert expected_fragment == fragment
    omni = tmp_path / "omni"
    piper = tmp_path / "piper"
    rc = bv.main(_args(dataset, eval_path, omni, piper, "--yes"))
    assert rc == 1
    err = capsys.readouterr().err
    assert "ERROR" in err
    assert fragment in err
    assert not omni.exists()
    assert not piper.exists()


def test_build_views_output_target_is_directory_fails_without_writing(tmp_path: Path, capsys: Any) -> None:
    dataset, eval_path, _ = _make_dataset(tmp_path)
    omni = tmp_path / "omni"
    piper = tmp_path / "piper"
    piper.mkdir()
    (piper / "metadata_train.csv").mkdir()
    (piper / "metadata_val.csv").write_text("existing\n", encoding="utf-8")

    rc = bv.main(_args(dataset, eval_path, omni, piper, "--yes"))
    assert rc == 1
    err = capsys.readouterr().err
    assert "output path is a directory" in err
    assert "metadata_train.csv" in err
    assert not omni.exists()
    assert not (piper / "report.json").exists()
    assert (piper / "metadata_val.csv").read_text(encoding="utf-8") == "existing\n"


def test_write_views_staging_failure_leaves_targets_untouched(tmp_path: Path, capsys: Any) -> None:
    dataset, eval_path, _ = _make_dataset(tmp_path)
    omni = tmp_path / "omni"
    piper = tmp_path / "piper"
    assert bv.main(_args(dataset, eval_path, omni, piper, "--yes")) == 0
    targets = [
        omni / "manifest_train.jsonl",
        omni / "manifest_dev.jsonl",
        piper / "metadata_train.csv",
        piper / "metadata_val.csv",
        piper / "report.json",
    ]
    before = {path: path.read_bytes() for path in targets}
    capsys.readouterr()

    blocker = piper / f".metadata_val.csv.tmp-{os.getpid()}"
    blocker.mkdir()
    rc = bv.main(_args(dataset, eval_path, omni, piper, "--yes"))
    assert rc == 1
    assert capsys.readouterr().err
    assert {path: path.read_bytes() for path in targets} == before
    leftovers = [
        path
        for directory in (omni, piper)
        for path in directory.iterdir()
        if ".tmp-" in path.name and path != blocker
    ]
    assert leftovers == []
    blocker.rmdir()


def test_build_views_yes_and_dry_run_mutually_exclusive(tmp_path: Path, capsys: Any) -> None:
    dataset, eval_path, _ = _make_dataset(tmp_path)
    rc = bv.main(_args(dataset, eval_path, tmp_path / "o", tmp_path / "p", "--yes", "--dry-run"))
    assert rc == 1
    assert "mutually exclusive" in capsys.readouterr().err
