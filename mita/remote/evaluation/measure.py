"""Eval-v2 extended ``measure`` command builder (frozen dev-profile inputs)."""

from __future__ import annotations

from pathlib import Path

from mita.remote.evaluation import protocol


def build_measure_command(
    repo_root: Path,
    audio_dir: Path,
    result_path: Path,
    measure_dir: Path,
) -> list[str]:
    return [
        str(protocol.eval_v2_python(repo_root)),
        "-m",
        "mita.eval.extended",
        "measure",
        "--audio-dir",
        str(audio_dir),
        "--result",
        str(result_path),
        "--phrases",
        str(repo_root / "eval" / "phrases.jsonl"),
        "--refs",
        str(repo_root / "eval" / "sim_refs.json"),
        "--manifest",
        str(repo_root.joinpath(*protocol.MANIFEST_REL)),
        "--audio-root",
        str(repo_root.joinpath(*protocol.DATA_AUDIO_REL)),
        "--f0",
        "--speaker-dir",
        str(repo_root.joinpath(*protocol.SPEAKER_DIR_REL)),
        "--nisqa-dir",
        str(repo_root.joinpath(*protocol.NISQA_DIR_REL)),
        "--out",
        str(measure_dir),
        "--write",
    ]
