"""Offline tests for launch_train mode/data-config wiring (no GPU/omnivoice import required)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mita import paths
from mita.train import launch_train as lt


def _parse(*argv: str):
    return lt.build_parser().parse_args(list(argv))


def test_v3_mode_wiring_and_mode_configs_data_exist() -> None:
    assert set(lt.MODES) == {"smoke", "full", "v3", "clean", "clean-r32"}
    assert lt.LOGS == paths.logs_root()
    assert lt.TMP == paths.scratch_root()
    assert lt.MODES["smoke"]["out"] == paths.runs_root() / "train" / "mita_smoke"
    assert lt.MODES["full"]["out"] == paths.runs_root() / "train" / "mita_v1"
    v3 = lt.MODES["v3"]
    assert v3["config"] == lt.ROOT / "configs" / "train_config_mita_v3.json"
    assert v3["data_config"] == lt.ROOT / "configs" / "data_config_v3.json"
    assert v3["out"] == paths.runs_root() / "train" / "mita_v3"
    assert lt.EXPECTED["v3"]["steps"] == 1200
    assert lt.EXPECTED["v3"]["eval_steps"] == 100
    assert lt.EXPECTED["v3"]["save_steps"] == 100
    assert lt.EXPECTED["v3"]["init_from_checkpoint"] == "C:/develop/omnivoice-lora/models_warmstart"

    clean = lt.MODES["clean"]
    assert clean["config"] == lt.ROOT / "configs" / "train_config_mita_clean.json"
    assert clean["data_config"] == lt.ROOT / "configs" / "data_config_v3.json"
    assert clean["out"] == paths.runs_root() / "train" / "mita_clean"
    assert lt.EXPECTED["clean"] == {
        "steps": 4800,
        "eval_steps": 100,
        "save_steps": 400,
        "init_from_checkpoint": "k2-fsa/OmniVoice",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_modules_to_save": ["audio_embeddings", "audio_heads"],
    }

    clean_r32 = lt.MODES["clean-r32"]
    assert clean_r32["config"] == lt.ROOT / "configs" / "train_config_mita_clean_r32.json"
    assert clean_r32["data_config"] == lt.ROOT / "configs" / "data_config_v3.json"
    assert clean_r32["out"] == paths.runs_root() / "train" / "mita_clean_r32"
    assert lt.EXPECTED["clean-r32"] == {
        "steps": 2400,
        "eval_steps": 100,
        "save_steps": 400,
        "init_from_checkpoint": "k2-fsa/OmniVoice",
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_modules_to_save": ["audio_embeddings", "audio_heads"],
    }

    for mode, spec in lt.MODES.items():
        assert spec["config"].is_file(), mode
        assert spec["data_config"].is_file(), mode
        rows = lt.check_data(spec["data_config"])
        assert rows and all(ok for _, ok, _ in rows), (mode, rows)


def test_cli_modes_and_overrides() -> None:
    assert lt.selected_mode(_parse("--smoke")) == "smoke"
    assert lt.selected_mode(_parse("--full")) == "full"
    assert lt.selected_mode(_parse("--v3")) == "v3"
    assert lt.selected_mode(_parse("--clean")) == "clean"
    assert lt.selected_mode(_parse("--clean-r32")) == "clean-r32"
    v3_args = _parse("--v3", "--data-config", "custom_data.json", "--config", "custom_train.json")
    assert lt.selected_mode(v3_args) == "v3"
    assert Path(v3_args.data_config) == Path("custom_data.json")
    assert Path(v3_args.config) == Path("custom_train.json")
    clean_args = _parse("--clean", "--data-config", "custom_data.json", "--config", "custom_train.json")
    assert lt.selected_mode(clean_args) == "clean"
    assert Path(clean_args.data_config) == Path("custom_data.json")
    assert Path(clean_args.config) == Path("custom_train.json")
    clean_r32_args = _parse("--clean-r32", "--data-config", "custom_data.json", "--config", "custom_train.json")
    assert lt.selected_mode(clean_r32_args) == "clean-r32"
    assert Path(clean_r32_args.data_config) == Path("custom_data.json")
    assert Path(clean_r32_args.config) == Path("custom_train.json")
    with pytest.raises(SystemExit):
        _parse()
    with pytest.raises(SystemExit):
        _parse("--v3", "--smoke")
    with pytest.raises(SystemExit):
        _parse("--clean", "--v3")
    with pytest.raises(SystemExit):
        _parse("--clean-r32", "--clean")


def test_check_data_reports_missing_and_bad_config(tmp_path: Path) -> None:
    missing_cfg = tmp_path / "missing.json"
    rows = lt.check_data(missing_cfg)
    assert len(rows) == 1 and rows[0][1] is False

    cfg = tmp_path / "data_config.json"
    cfg.write_text(
        json.dumps({"train": [{"manifest_path": [str(tmp_path / "nope.lst")]}], "dev": []}),
        encoding="utf-8",
    )
    rows = lt.check_data(cfg)
    assert any(not ok for _, ok, _ in rows)
