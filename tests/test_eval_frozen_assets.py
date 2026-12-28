"""Frozen tracked eval/ assets stay read-only during routine evaluation derivations."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from mita import paths
from mita.eval import make_baseline, run_eval


def _snapshot(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _baseline_result(name: str, created: str = "2026-12-27T00:00:00+00:00") -> dict[str, Any]:
    return {
        "variant": name,
        "created": created,
        "instruct": "mita" if name == "base_mita_tag" else "female, young adult",
        "lora_adapter": None,
        "model": "k2-fsa/OmniVoice",
        "seed": 1234,
        "limit": None,
        "n_phrases": 20,
        "flags": [],
        "wer": {"wer_pct": 0.0, "S": 0, "D": 0, "I": 0, "ref_words": 40},
        "wer_verdict": "pass",
        "sim": {
            "sim_best_mean": 0.6,
            "sim_best_std": 0.02,
            "sim_best_ceiling": {"mean": 0.7},
            "sim_centroid_mean": 0.5,
            "sim_centroid_std": 0.02,
            "sim_centroid_ceiling": {"mean": 0.7},
        },
        "generation": {
            "per_phrase": [{"id": f"p{i:02d}", "seconds_audio": 1.0} for i in range(1, 21)]
        },
    }


def _write_baseline_results(results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    for name in make_baseline.VARIANTS:
        (results_dir / f"{name}.json").write_text(
            json.dumps(_baseline_result(name)), encoding="utf-8", newline="\n"
        )


def test_maybe_rebuild_baseline_writes_under_results_dir_and_keeps_eval_identical(
    tmp_path: Path,
) -> None:
    eval_root = paths.eval_root()
    before = _snapshot(eval_root)
    results_dir = tmp_path / "results"

    run_eval.maybe_rebuild_baseline(results_dir)
    assert not (results_dir / "baseline.json").exists()

    _write_baseline_results(results_dir)
    run_eval.maybe_rebuild_baseline(results_dir)

    assert _snapshot(eval_root) == before
    baseline = results_dir / "baseline.json"
    assert baseline.is_file()
    doc = json.loads(baseline.read_text(encoding="utf-8"))
    assert set(doc["variants"]) == set(make_baseline.VARIANTS)
    assert doc["created"] == "2026-12-27T00:00:00+00:00"


def test_make_baseline_refuses_frozen_eval_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    eval_dir = repo / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "frozen.json").write_text(
        json.dumps({"phrases_sha256": "a" * 64}), encoding="utf-8"
    )
    _write_baseline_results(eval_dir)
    before = _snapshot(eval_dir)

    with pytest.raises(make_baseline.BaselineError, match="frozen tracked eval/"):
        make_baseline.build(eval_dir)
    with pytest.raises(make_baseline.BaselineError, match="frozen tracked eval/"):
        make_baseline.build(tmp_path / "results", eval_dir / "baseline.json")

    assert _snapshot(eval_dir) == before


@pytest.mark.parametrize("flag", ["--results-dir", "--audio-root"])
def test_run_eval_main_rejects_paths_inside_frozen_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    eval_dir = repo / "eval"
    eval_dir.mkdir(parents=True)
    refused = eval_dir / flag.lstrip("-")
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_eval.py", "--variant", "v", "--instruct", "mita", flag, str(refused)],
    )
    with pytest.raises(SystemExit) as exc:
        run_eval.main()
    assert "frozen tracked eval/" in str(exc.value)
    assert not refused.exists()
