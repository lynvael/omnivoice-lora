"""Offline tests for launch_train smoke mode/data-config wiring (no GPU/omnivoice import required)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mita import paths
from mita.train import launch_train as lt


def _parse(*argv: str):
    return lt.build_parser().parse_args(list(argv))


def test_smoke_mode_wiring_and_configs_exist() -> None:
    assert set(lt.MODES) == {"smoke"}
    assert set(lt.EXPECTED) == {"smoke"}
    assert lt.LOGS == paths.logs_root()
    assert lt.TMP == paths.scratch_root()
    smoke = lt.MODES["smoke"]
    assert smoke["config"] == lt.ROOT / "configs" / "train_config_smoke.json"
    assert smoke["data_config"] == lt.ROOT / "configs" / "data_config.json"
    assert smoke["out"] == paths.runs_root() / "train" / "mita_smoke"
    assert lt.EXPECTED["smoke"] == {"steps": 60, "eval_steps": 30, "save_steps": 30}
    for mode, spec in lt.MODES.items():
        assert spec["config"].is_file(), mode
        assert spec["data_config"].is_file(), mode
        rows = lt.check_data(spec["data_config"])
        assert rows and all(ok for _, ok, _ in rows), (mode, rows)


def test_cli_modes_and_overrides() -> None:
    args = _parse("--smoke")
    assert lt.selected_mode(args) == "smoke"
    custom = _parse("--smoke", "--data-config", "custom_data.json", "--config", "custom_train.json")
    assert lt.selected_mode(custom) == "smoke"
    assert Path(custom.data_config) == Path("custom_data.json")
    assert Path(custom.config) == Path("custom_train.json")
    with pytest.raises(SystemExit):
        _parse()
    for removed in ("--full", "--v3", "--clean", "--clean-r32"):
        with pytest.raises(SystemExit):
            _parse(removed)
        with pytest.raises(SystemExit):
            _parse("--smoke", removed)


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
