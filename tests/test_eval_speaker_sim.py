"""Offline tests for mita.eval.speaker_sim reference resolution."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from mita import paths
from mita.eval import speaker_sim


def _expected_refs_sha(audio_path: str, audio_bytes: bytes) -> str:
    return hashlib.sha256(
        f"{audio_path}\n{hashlib.sha256(audio_bytes).hexdigest()}\n".encode()
    ).hexdigest()


def test_sim_algorithm_metadata_is_explicit() -> None:
    assert speaker_sim.SIM_ALGO_VERSION
    assert "ECAPA_TDNN_WAVLM" in speaker_sim.SIM_MODEL_ID
    assert "wavlm_large_finetune" in speaker_sim.SIM_MODEL_ID
    assert speaker_sim.sim_metadata() == {
        "sim_model_id": speaker_sim.SIM_MODEL_ID,
        "sim_algo_version": speaker_sim.SIM_ALGO_VERSION,
    }


def test_refs_sha256_resolves_legacy_absolute_paths_without_changing_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    audio_bytes = b"legacy-ref-audio"
    mapped = repo / "artifacts" / "inputs" / "raw" / "finetune" / "audio" / "ref1.ogg"
    mapped.parent.mkdir(parents=True)
    mapped.write_bytes(audio_bytes)
    legacy_path = (repo / "data" / "raw" / "finetune" / "audio" / "ref1.ogg").as_posix()
    refs = [{"id": "ref1", "audio_path": legacy_path}]
    assert speaker_sim.refs_sha256(refs) == _expected_refs_sha(legacy_path, audio_bytes)


def test_refs_sha256_resolves_relative_legacy_paths_from_other_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    monkeypatch.chdir(elsewhere)
    audio_bytes = b"relative-ref-audio"
    mapped = repo / "artifacts" / "inputs" / "raw" / "ref2.ogg"
    mapped.parent.mkdir(parents=True)
    mapped.write_bytes(audio_bytes)
    legacy_path = "data/raw/ref2.ogg"
    refs = [{"id": "ref2", "audio_path": legacy_path}]
    assert speaker_sim.refs_sha256(refs) == _expected_refs_sha(legacy_path, audio_bytes)


def test_refs_sha256_reports_missing_reference_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    missing = repo / "data" / "raw" / "missing.ogg"
    with pytest.raises(SystemExit, match="reference audio missing"):
        speaker_sim.refs_sha256([{"id": "missing", "audio_path": str(missing)}])


def _write_manifest(repo: Path, audio_dir: Path) -> Path:
    rows = []
    for i in range(speaker_sim.N_REFS):
        p = audio_dir / f"r{i:02d}.ogg"
        p.write_bytes(b"ref-audio")
        rows.append({"id": f"r{i:02d}", "audio_path": str(p)})
    manifest = repo / "artifacts" / "inputs" / "raw" / "finetune" / "manifest_train.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    return manifest


def test_build_refs_refuses_frozen_eval_paths_even_with_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    eval_dir = repo / "eval"
    eval_dir.mkdir(parents=True)
    frozen = eval_dir / "sim_refs.json"
    frozen.write_text("frozen-original", encoding="utf-8")

    with pytest.raises(SystemExit, match="frozen tracked eval/"):
        speaker_sim.build_refs(frozen, force=True)
    assert frozen.read_text(encoding="utf-8") == "frozen-original"

    new_path = eval_dir / "preview_refs.json"
    with pytest.raises(SystemExit, match="frozen tracked eval/"):
        speaker_sim.build_refs(new_path, force=True)
    assert not new_path.exists()


def test_cli_make_refs_requires_non_frozen_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    monkeypatch.setattr(sys, "argv", ["speaker_sim.py", "--make-refs", "--force"])
    with pytest.raises(SystemExit) as exc:
        speaker_sim.main()
    assert "--make-refs-out" in str(exc.value)

    frozen_out = repo / "eval" / "sim_refs.json"
    frozen_out.parent.mkdir(parents=True)
    frozen_out.write_text("frozen-original", encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["speaker_sim.py", "--make-refs", "--make-refs-out", str(frozen_out), "--force"]
    )
    with pytest.raises(SystemExit) as exc:
        speaker_sim.main()
    assert "frozen tracked eval/" in str(exc.value)
    assert frozen_out.read_text(encoding="utf-8") == "frozen-original"


def test_build_refs_writes_preview_outside_frozen_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    monkeypatch.setattr(speaker_sim, "ROOT", repo)
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    manifest = _write_manifest(repo, audio_dir)
    monkeypatch.setattr(speaker_sim, "FINETUNE_MANIFEST", manifest)
    monkeypatch.setattr(speaker_sim, "ffprobe_duration", lambda path: 1.25)

    out = tmp_path / "preview" / "sim_refs.json"
    doc = speaker_sim.build_refs(out, force=False)
    assert out.is_file()
    assert len(doc["refs"]) == speaker_sim.N_REFS
    assert doc["source"] == str(manifest.relative_to(repo))
    on_disk = json.loads(out.read_text(encoding="utf-8"))
    assert on_disk == doc


def test_resolve_ref_audio_path_maps_windows_absolute_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    audio_bytes = b"windows-ref-audio"
    mapped = repo / "artifacts" / "inputs" / "raw" / "finetune" / "audio" / "win_ref.ogg"
    mapped.parent.mkdir(parents=True)
    mapped.write_bytes(audio_bytes)
    win_slash = "C:/develop/omnivoice-lora/data/raw/finetune/audio/win_ref.ogg"
    win_backslash = chr(92).join(["C:", "develop", "omnivoice-lora", "data", "raw", "finetune", "audio", "win_ref.ogg"])
    for raw in (win_slash, win_backslash):
        resolved = speaker_sim.resolve_ref_audio_path(raw)
        assert resolved == mapped.resolve()
        refs = [{"id": "win_ref", "audio_path": raw}]
        assert speaker_sim.refs_sha256(refs) == _expected_refs_sha(raw, audio_bytes)
