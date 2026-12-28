"""Offline tests for tokenize_shards CLI layout resolution (no torch/upstream tokenizer)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from mita import paths
from mita.data import tokenize_shards as ts


def _parse(*argv: str):
    return ts.build_parser().parse_args(list(argv))


def test_default_layout_matches_canonical_omni_view() -> None:
    manifests, shards_root = ts.resolve_layout(_parse("--split", "train"))
    base = (paths.derived_root() / "omni").resolve()
    assert ts.DEFAULT_DATASET_DIR == paths.derived_root() / "omni"
    assert ts.CALIB_DIR == paths.scratch_root() / "shards_calib"
    assert ts.LOG_DIR == paths.logs_root()
    assert manifests == {
        "train": base / "manifest_train.jsonl",
        "dev": base / "manifest_dev.jsonl",
    }
    assert shards_root == base / "shards"
    assert shards_root / "dev" == base / "shards" / "dev"
    assert Path(_parse("--split", "train").dataset_dir) == ts.DEFAULT_DATASET_DIR


def test_dataset_dir_moves_manifests_and_shards(tmp_path: Path) -> None:
    dataset = tmp_path / "omni_v3"
    manifests, shards_root = ts.resolve_layout(_parse("--split", "all", "--dataset-dir", str(dataset)))
    assert manifests["train"] == dataset / "manifest_train.jsonl"
    assert manifests["dev"] == dataset / "manifest_dev.jsonl"
    assert shards_root == dataset / "shards"


def test_manifest_dir_and_shards_dir_override(tmp_path: Path) -> None:
    manifest_dir = tmp_path / "manifests"
    shards_dir = tmp_path / "out_shards"
    args = _parse(
        "--split",
        "train",
        "--dataset-dir",
        str(tmp_path / "ignored"),
        "--manifest-dir",
        str(manifest_dir),
        "--shards-dir",
        str(shards_dir),
    )
    manifests, shards_root = ts.resolve_layout(args)
    assert manifests["train"] == manifest_dir / "manifest_train.jsonl"
    assert manifests["dev"] == manifest_dir / "manifest_dev.jsonl"
    assert shards_root == shards_dir


def test_calib_and_log_dir_defaults_and_overrides(tmp_path: Path) -> None:
    default = _parse("--calibrate")
    assert Path(default.calib_dir) == ts.CALIB_DIR
    assert Path(default.log_dir) == ts.LOG_DIR
    assert default.tokenizer_path is None

    custom = _parse(
        "--calibrate",
        "--calib-dir",
        str(tmp_path / "calib"),
        "--log-dir",
        str(tmp_path / "logs"),
        "--tokenizer-path",
        str(tmp_path / "tok"),
    )
    assert Path(custom.calib_dir) == tmp_path / "calib"
    assert Path(custom.log_dir) == tmp_path / "logs"
    assert custom.tokenizer_path == str(tmp_path / "tok")


def test_mode_is_required_and_mutually_exclusive() -> None:
    with pytest.raises(SystemExit):
        _parse()
    with pytest.raises(SystemExit):
        _parse("--calibrate", "--split", "train")


def test_check_errors_jsonl_pass_fail_missing(tmp_path: Path) -> None:
    ok, detail = ts.check_errors_jsonl(tmp_path)
    assert not ok and "MISSING" in detail

    errors = tmp_path / "errors.jsonl"
    errors.write_bytes(b"")
    assert ts.check_errors_jsonl(tmp_path) == (True, f"{errors} (0 bytes)")

    errors.write_text('{"id": "x", "reason": "boom"}\n', encoding="utf-8")
    ok, detail = ts.check_errors_jsonl(tmp_path)
    assert not ok and "expected empty" in detail


def test_nearest_existing_uses_existing_ancestor(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b" / "shards"
    assert ts.nearest_existing(nested) == tmp_path
    nested.mkdir(parents=True)
    assert ts.nearest_existing(nested) == nested


def _make_stale_fixture(tmp_path: Path) -> tuple[Path, Path]:
    dataset = tmp_path / "omni"
    dataset.mkdir(exist_ok=True)
    canonical = tmp_path / "canonical_manifest.jsonl"
    canonical.write_text('{"clip_id": "a"}\n', encoding="utf-8")
    report = {
        "source": {
            "canonical_manifest": str(canonical),
            "canonical_manifest_sha256": hashlib.sha256(canonical.read_bytes()).hexdigest(),
        }
    }
    (dataset / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return dataset, canonical


def test_stale_shards_warning_missing_report_match_and_mismatch(tmp_path: Path) -> None:
    dataset = tmp_path / "omni"
    dataset.mkdir()
    assert ts.stale_shards_warning(dataset) is None  # no report.json -> no guard

    dataset, canonical = _make_stale_fixture(tmp_path)
    assert ts.stale_shards_warning(dataset) is None  # sha matches

    canonical.write_text('{"clip_id": "b"}\n', encoding="utf-8")
    warning = ts.stale_shards_warning(dataset)
    assert warning is not None
    assert "STALE SHARDS" in warning
    assert "tokenize_shards --split all --force" in warning
    assert "vendor/OmniVoice/.venv/Scripts/python.exe" in warning


def test_main_prints_stale_shards_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset, canonical = _make_stale_fixture(tmp_path)
    canonical.write_text('{"clip_id": "changed"}\n', encoding="utf-8")
    calls: list[str] = []
    monkeypatch.setattr(ts, "discover_tokenizer", lambda override: tmp_path)
    monkeypatch.setattr(ts, "tokenize_split", lambda split, *a, **k: calls.append(split))
    monkeypatch.setattr(
        sys,
        "argv",
        ["tokenize_shards.py", "--split", "train", "--dataset-dir", str(dataset), "--tokenizer-path", str(tmp_path)],
    )
    ts.main()
    err = capsys.readouterr().err
    assert "WARNING" in err
    assert "STALE SHARDS" in err
    assert "tokenize_shards --split all --force" in err
    assert calls == ["train"]


def test_calibration_manifest_inside_created_calib_dir(tmp_path: Path) -> None:
    calib_dir = tmp_path / "nested" / "calib"
    rows = [{"id": "p001_01", "audio_path": "x.wav", "text": "text", "language_id": "ru", "instruct": "mita"}]
    manifest = ts.write_calib_manifest(calib_dir, rows)
    assert manifest == calib_dir / "manifest_calib.jsonl"
    assert manifest.is_file()
    assert [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()] == rows
    # stale_guard must not treat the calibration manifest (inside calib_dir) as stale shard output
    ts.stale_guard(calib_dir, force=False)
    (calib_dir / "data.lst").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit):
        ts.stale_guard(calib_dir, force=False)
