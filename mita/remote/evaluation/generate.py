"""Vendor ``mita.eval.run_eval`` command builder (frozen generation protocol)."""

from __future__ import annotations

from pathlib import Path

from mita.remote.evaluation import protocol


def build_run_eval_command(
    repo_root: Path,
    variant: str,
    checkpoint: Path,
    audio_root: Path,
    results_dir: Path,
    base_model: str,
    *,
    reuse_audio: bool = False,
) -> list[str]:
    cmd = [
        str(protocol.vendor_python(repo_root)),
        "-m",
        "mita.eval.run_eval",
        "--variant",
        variant,
        "--instruct",
        protocol.PROTOCOL["instruct"],
        "--phrases",
        str(repo_root / "eval" / "phrases.jsonl"),
        "--audio-root",
        str(audio_root),
        "--results-dir",
        str(results_dir),
        "--seed",
        str(protocol.PROTOCOL["seed"]),
        "--lora-adapter",
        str(checkpoint),
        "--base-model",
        str(base_model),
        "--num-step",
        str(protocol.PROTOCOL["num_step"]),
        "--guidance-scale",
        str(protocol.PROTOCOL["guidance_scale"]),
        "--t-shift",
        str(protocol.PROTOCOL["t_shift"]),
        "--device",
        str(protocol.PROTOCOL["device"]),
    ]
    if reuse_audio:
        cmd.append("--reuse-audio")
    return cmd
