"""Write-path guard tests: eval writers never touch protected trees or unsafe variants."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from mita import paths
from mita.eval import eval_guard, make_baseline, run_eval, speaker_sim, wer

PROMOTED_BUILD_ID = "20261226T000208Z-r16-s2400"
BAD_VARIANTS = [
    "",
    ".",
    "..",
    "../victim",
    "..\\victim",
    "../../victim",
    "a/b",
    "a\\b",
    "C:/victim",
    "C:\\victim",
    "/tmp/victim",
    "trailing.",
    "bad name",
    "CON",
    "con.txt",
]


def _snapshot(root: Path) -> dict[str, tuple[str, str | None]]:
    return {
        p.relative_to(root).as_posix(): (
            ("dir", None)
            if p.is_dir()
            else ("file", hashlib.sha256(p.read_bytes()).hexdigest())
        )
        for p in sorted(root.rglob("*"))
    }


def _setup_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "REPO_ROOT", repo)

    eval_dir = repo / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "report.md").write_text("frozen-report", encoding="utf-8")
    (eval_dir / "frozen.json").write_text(
        json.dumps({"phrases_sha256": "a" * 64}), encoding="utf-8"
    )
    (eval_dir / "sim_refs.json").write_text("frozen-refs", encoding="utf-8")

    inputs_dir = repo / "artifacts" / "inputs" / "eval"
    inputs_dir.mkdir(parents=True)
    (inputs_dir / "sentinel.txt").write_text("input-data", encoding="utf-8")

    build_dir = repo / "artifacts" / "models" / PROMOTED_BUILD_ID
    build_dir.mkdir(parents=True)
    (build_dir / "sentinel.txt").write_text("promoted-build", encoding="utf-8")
    releases_dir = repo / "artifacts" / "releases"
    releases_dir.mkdir(parents=True)
    (releases_dir / "r1.json").write_text(
        json.dumps({"schema_version": 1, "release_id": "r1", "build_id": PROMOTED_BUILD_ID}),
        encoding="utf-8",
    )
    return {
        "repo": repo,
        "eval": eval_dir,
        "inputs": inputs_dir,
        "build": build_dir,
    }


def _protected_roots(tmp_path: Path) -> dict[str, Path]:
    repo = tmp_path / "repo"
    return {
        "repo root": repo,
        "artifacts": repo / "artifacts",
        "builds root": repo / "artifacts" / "models",
        "releases": repo / "artifacts" / "releases",
        "release pointer": repo / "artifacts" / "releases" / "current.json",
        "eval": repo / "eval" / "x.json",
        "inputs": repo / "artifacts" / "inputs" / "eval" / "x.json",
        "derived": repo / "artifacts" / "derived" / "omni_v2" / "x",
        "promoted build": repo / "artifacts" / "models" / PROMOTED_BUILD_ID / "x.json",
        "mita": repo / "mita" / "eval" / "x.py",
        "docs": repo / "docs" / "x.md",
        "scripts": repo / "scripts" / "x.sh",
        "requirements": repo / "requirements" / "x.txt",
        "tests": repo / "tests" / "x.py",
        "configs": repo / "configs" / "x.toml",
        "vendor": repo / "vendor" / "x",
        ".git": repo / ".git" / "x",
        ".venv": repo / ".venv" / "x",
    }


def test_eval_guard_rejects_all_protected_trees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_repo(tmp_path, monkeypatch)
    for name, target in _protected_roots(tmp_path).items():
        with pytest.raises(eval_guard.EvalPathError):
            eval_guard.ensure_writable(target, label=name)
        if name == "eval":
            with pytest.raises(eval_guard.EvalPathError, match="frozen tracked eval/"):
                eval_guard.ensure_writable(target, label=name)


def test_eval_guard_allows_runs_scratch_and_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _setup_repo(tmp_path, monkeypatch)["repo"]
    allowed = [
        repo / "artifacts" / "runs" / "eval" / "audio" / "v",
        repo / "artifacts" / "runs" / "eval" / "results" / "v.json",
        repo / "artifacts" / "scratch" / "probe.json",
        repo / "artifacts" / "logs" / "probe.log",
        repo / "artifacts" / "models" / "unpromoted-build" / "x.json",
        tmp_path / "outside" / "result.json",
    ]
    for target in allowed:
        assert eval_guard.ensure_writable(target) == target.resolve()


def test_eval_guard_resolves_relative_and_mixed_separator_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _setup_repo(tmp_path, monkeypatch)["repo"]
    monkeypatch.chdir(repo)
    for raw in (
        "eval/x.json",
        "artifacts/inputs/eval/x.json",
        "artifacts\\inputs\\eval\\x.json",
        "artifacts/runs/../inputs/eval/x.json",
        f"artifacts/models/{PROMOTED_BUILD_ID}/x.json",
        "artifacts/models",
        "artifacts",
        "artifacts/releases",
        "artifacts/releases/current.json",
        "artifacts/models/..",
    ):
        with pytest.raises(eval_guard.EvalPathError):
            eval_guard.ensure_writable(raw)

    root = repo / "artifacts" / "runs" / "eval"
    with pytest.raises(eval_guard.EvalPathError):
        eval_guard.ensure_within(root, root / ".." / ".." / "inputs" / "x.json")


def test_eval_guard_rejects_bad_variant_names() -> None:
    for variant in BAD_VARIANTS:
        with pytest.raises(ValueError):
            eval_guard.validate_variant(variant)
    for variant in ("gguf_q8_0", "lora-600", "base_native", "v1.2", "build-x", "V"):
        assert eval_guard.validate_variant(variant) == variant


def _prep_victim_and_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _setup_repo(tmp_path, monkeypatch)
    victim = tmp_path / "victim"
    victim.mkdir()
    keep = victim / "keep.txt"
    keep.write_text("untouched", encoding="utf-8")
    out_root = tmp_path / "out"
    results_dir = tmp_path / "results"
    return victim, keep, out_root, results_dir


@pytest.mark.parametrize("variant", BAD_VARIANTS)
def test_run_eval_rejects_unsafe_variant_before_any_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
) -> None:
    victim, keep, out_root, results_dir = _prep_victim_and_roots(tmp_path, monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_eval.py",
            "--variant",
            variant,
            "--instruct",
            "mita",
            "--audio-root",
            str(out_root),
            "--results-dir",
            str(results_dir),
            "--force",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        run_eval.main()
    assert exc.value.code != 0
    assert keep.read_text(encoding="utf-8") == "untouched"
    assert not out_root.exists()
    assert not results_dir.exists()


@pytest.mark.parametrize("flag", ["--audio-root", "--results-dir"])
@pytest.mark.parametrize("target_kind", ["eval", "inputs", "build"])
def test_run_eval_roots_refuse_protected_destinations_before_mkdir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flag: str,
    target_kind: str,
) -> None:
    repo_paths = _setup_repo(tmp_path, monkeypatch)
    repo = repo_paths["repo"]
    before = _snapshot(repo)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_eval.py",
            "--variant",
            "v",
            "--instruct",
            "mita",
            flag,
            str(repo_paths[target_kind]),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        run_eval.main()
    assert exc.value.code != 0
    assert "refusing to write" in str(exc.value)
    assert _snapshot(repo) == before


@pytest.mark.parametrize("target_kind", ["eval", "inputs", "build"])
def test_wer_out_refuses_protected_destinations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_kind: str,
) -> None:
    repo_paths = _setup_repo(tmp_path, monkeypatch)
    repo = repo_paths["repo"]
    target = repo_paths[target_kind] / "wer.json"
    before = _snapshot(repo)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wer.py",
            "--phrases",
            str(tmp_path / "phrases.jsonl"),
            "--audio-dir",
            str(tmp_path / "audio"),
            "--out",
            str(target),
            "--variant",
            "v",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        wer.main()
    assert exc.value.code != 0
    assert "refusing to write --out" in str(exc.value)
    assert not target.exists()
    assert _snapshot(repo) == before


@pytest.mark.parametrize("target_kind", ["eval", "inputs", "build"])
def test_speaker_sim_out_refuses_protected_destinations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_kind: str,
) -> None:
    repo_paths = _setup_repo(tmp_path, monkeypatch)
    repo = repo_paths["repo"]
    target = repo_paths[target_kind] / "sim.json"
    before = _snapshot(repo)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "speaker_sim.py",
            "--audio-dir",
            str(tmp_path / "audio"),
            "--out",
            str(target),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        speaker_sim.main()
    assert exc.value.code != 0
    assert "refusing to write --out" in str(exc.value)
    assert not target.exists()
    assert _snapshot(repo) == before


@pytest.mark.parametrize("target_kind", ["eval", "inputs", "build"])
def test_speaker_sim_make_refs_out_refuses_protected_destinations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_kind: str,
) -> None:
    repo_paths = _setup_repo(tmp_path, monkeypatch)
    repo = repo_paths["repo"]
    target = repo_paths[target_kind] / "sim_refs_preview.json"
    before = _snapshot(repo)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "speaker_sim.py",
            "--make-refs",
            "--make-refs-out",
            str(target),
            "--force",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        speaker_sim.main()
    assert exc.value.code != 0
    assert "refusing to write reference set" in str(exc.value)
    assert not target.exists()
    assert _snapshot(repo) == before


@pytest.mark.parametrize("target_kind", ["eval", "inputs", "build"])
def test_make_baseline_refuses_protected_results_and_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_kind: str,
) -> None:
    repo_paths = _setup_repo(tmp_path, monkeypatch)
    repo = repo_paths["repo"]
    protected_dir = repo_paths[target_kind]
    before = _snapshot(repo)

    with pytest.raises(make_baseline.BaselineError):
        make_baseline.build(protected_dir)
    with pytest.raises(make_baseline.BaselineError):
        make_baseline.build(tmp_path / "results", protected_dir / "baseline.json")

    assert _snapshot(repo) == before


def _baseline_result(name: str) -> dict[str, Any]:
    return {
        "variant": name,
        "created": "2026-12-27T00:00:00+00:00",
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


def test_make_baseline_writes_under_default_eval_outputs_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _setup_repo(tmp_path, monkeypatch)["repo"]
    results_dir = repo / "artifacts" / "runs" / "eval" / "results"
    results_dir.mkdir(parents=True)
    for name in make_baseline.VARIANTS:
        (results_dir / f"{name}.json").write_text(
            json.dumps(_baseline_result(name)), encoding="utf-8", newline="\n"
        )
    before_eval = _snapshot(repo / "eval")

    doc = make_baseline.build(results_dir)
    assert (results_dir / "baseline.json").is_file()
    assert set(doc["variants"]) == set(make_baseline.VARIANTS)
    assert _snapshot(repo / "eval") == before_eval
