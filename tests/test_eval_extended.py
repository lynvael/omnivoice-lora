"""Synthetic CPU tests for mita.eval.extended (no models, no torch, no data)."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import subprocess
import sys
import types
import wave
from pathlib import Path
from typing import Any

import pytest

from mita import paths
from mita.eval import extended
from mita.eval import identity as eid


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_extended_frozen_roots_cover_tracked_eval_and_inputs() -> None:
    from mita import paths

    assert extended.FROZEN_ROOTS == (paths.eval_root(), paths.inputs_root())


def install_fake_audio(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        "responses": {},
        "default": ({"duration_s": 1.0}, [], [], None),
        "instances": [],
        "calls": [],
    }

    class FakeAudioMetrics:
        def __init__(self, *, f0: bool, speaker_dir: Path | None, nisqa_dir: Path | None):
            self.cfg = {
                "f0": bool(f0),
                "speaker_dir": str(speaker_dir) if speaker_dir is not None else None,
                "nisqa_dir": str(nisqa_dir) if nisqa_dir is not None else None,
            }
            state["instances"].append(self)

        def metadata(self) -> dict[str, Any]:
            return {"impl": "fake", "config": self.cfg}

        def measure(self, path: Path):
            state["calls"].append(str(path))
            response = state["responses"].get(Path(path).name, state["default"])
            if callable(response):
                response = response(Path(path))
            if isinstance(response, BaseException):
                raise response
            return response

    module = types.ModuleType("mita.eval.extended_audio")
    module.AudioMetrics = FakeAudioMetrics  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mita.eval.extended_audio", module)
    return state


def make_run_inputs(
    tmp_path: Path,
    variant: str,
    *,
    seed: int = 1234,
    ids: tuple[str, ...] = ("p01", "p02"),
    wer_rows: list[dict[str, Any]] | None = None,
    sim_rows: list[dict[str, Any]] | None = None,
    phrase_rows: list[dict[str, Any]] | None = None,
    gen_flags: dict[str, list[str]] | None = None,
    sim_extra: dict[str, Any] | None = None,
    instruct: str = "mita",
    model: str = "k2-fsa/OmniVoice",
    params_override: dict[str, Any] | None = None,
    lora_adapter: str | None = None,
    base_model: str | None = None,
    sampling_rate: int | None = 24000,
    meta_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = tmp_path / "inputs" / f"{variant}_{seed}"
    audio_dir = root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    phrases_path = root / "phrases.jsonl"
    if phrase_rows is None:
        phrase_rows = [{"id": pid, "text": f"текст {pid}", "text_ref": f"текст {pid}"} for pid in ids]
    _write_jsonl(phrases_path, phrase_rows)
    phrases_sha = _sha(phrases_path.read_bytes())
    if wer_rows is None:
        wer_rows = [
            {
                "id": pid,
                "ref": "привет мир",
                "hyp": "привет мир",
                "S": 0,
                "D": 0,
                "I": 0,
                "ref_words": 2,
                "wer_pct": 0.0,
            }
            for pid in ids
        ]
    if sim_rows is None:
        sim_rows = [{"id": pid, "sim_best": 0.5, "sim_centroid": 0.4} for pid in ids]
    gen_flags = gen_flags or {}
    meta_per = []
    for idx, pid in enumerate(ids):
        data = f"wav-{variant}-{seed}-{pid}".encode()
        wav = audio_dir / f"{pid}.wav"
        wav.write_bytes(data)
        meta_per.append(
            {
                "id": pid,
                "seed": seed * 1000 + idx,
                "seconds_audio": 1.0,
                "wav_sha256": _sha(data),
                "wav_bytes": len(data),
                "flags": list(gen_flags.get(pid, [])),
            }
        )
    meta_params = {
        "num_step": 64,
        "guidance_scale": 2.0,
        "t_shift": 0.1,
        "postprocess_output": True,
        "language": "ru",
        "batch": 1,
        "dtype": "float16",
    }
    if params_override:
        meta_params.update(params_override)
    meta = {
        "phrases": str(phrases_path),
        "phrases_sha256": phrases_sha,
        "instruct": instruct,
        "lora_adapter": lora_adapter,
        "seed": seed,
        "params": meta_params,
        "model": model,
        "n_phrases": len(ids),
        "per_phrase": meta_per,
    }
    if sampling_rate is not None:
        meta["sampling_rate"] = sampling_rate
    if base_model is not None:
        meta["base_model"] = base_model
    if meta_extra:
        meta.update(meta_extra)
    _write_json(audio_dir / "generation_meta.json", meta)
    sim_block: dict[str, Any] = {
        "variant": variant,
        "n": len(ids),
        "sim_best_mean": 0.5,
        "refs": {"n": 60, "refs_sha256": "c" * 64, "sim_refs_sha256": "d" * 64},
        "per_phrase": sim_rows,
    }
    if sim_extra:
        sim_block.update(sim_extra)
    result = {
        "variant": variant,
        "created": "2026-12-27T00:00:00+00:00",
        "instruct": instruct,
        "lora_adapter": lora_adapter,
        "model": model,
        "base_model": base_model,
        "seed": seed,
        "limit": None,
        "n_phrases": len(ids),
        "phrases_sha256": phrases_sha,
        "generation": meta,
        "wer": {
            "variant": variant,
            "phrases_sha256": phrases_sha,
            "per_phrase": wer_rows,
        },
        "sim": sim_block,
    }
    result_path = root / "result.json"
    _write_json(result_path, result)
    return {
        "root": root,
        "audio_dir": audio_dir,
        "result_path": result_path,
        "phrases_path": phrases_path,
        "phrases_sha": phrases_sha,
        "ids": list(ids),
        "meta": meta,
        "result": result,
    }


def measure_argv(
    inputs: dict[str, Any],
    out: Path,
    *extra: str,
    write: bool = False,
    manifest_paths: list[Path] | None = None,
    audio_root: Path | None = None,
) -> list[str]:
    argv = [
        "measure",
        "--audio-dir",
        str(inputs["audio_dir"]),
        "--result",
        str(inputs["result_path"]),
        "--phrases",
        str(inputs["phrases_path"]),
        "--out",
        str(out),
    ]
    for manifest in manifest_paths or []:
        argv += ["--manifest", str(manifest)]
    if audio_root is not None:
        argv += ["--audio-root", str(audio_root)]
    argv += list(extra)
    if write:
        argv.append("--write")
    return argv


def make_profiles(
    tmp_path: Path,
    *,
    game: list[tuple[str, bytes]],
    teacher: list[tuple[str, bytes]],
    separate_manifests: bool = True,
) -> dict[str, Any]:
    root = tmp_path / "profiles"
    audio_dir = root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifests: list[Path] = []
    entries: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    for source, clips in (("game", game), ("teacher", teacher)):
        rows = []
        for clip_id, data in clips:
            name = f"{source}_{clip_id}.wav"
            path = audio_dir / name
            path.write_bytes(data)
            row = {
                "clip_id": clip_id,
                "source": source,
                "split": "dev",
                "audio": f"audio/{name}",
                "wav_sha256": _sha(data),
                "text": f"текст {clip_id} слово",
            }
            rows.append(row)
            all_rows.append(row)
            entries[name] = {"clip_id": clip_id, "source": source, "sha256": _sha(data)}
        if separate_manifests:
            manifest = root / f"{source}_dev.jsonl"
            _write_jsonl(manifest, rows)
            manifests.append(manifest)
    if not separate_manifests:
        combined = root / "profiles_dev.jsonl"
        _write_jsonl(combined, all_rows)
        manifests = [combined]
    return {"root": root, "audio_root": root, "manifests": manifests, "entries": entries}


def _measure_write(
    tmp_path: Path,
    state: dict[str, Any],
    name: str,
    *,
    variant: str,
    seed: int = 1234,
    responses: dict[str, Any] | None = None,
    extra: tuple[str, ...] = (),
    manifest_paths: list[Path] | None = None,
    audio_root: Path | None = None,
    **kwargs: Any,
) -> tuple[dict[str, Any], Path]:
    inputs = make_run_inputs(tmp_path, variant, seed=seed, **kwargs)
    if responses is not None:
        state["responses"] = responses
    out = tmp_path / "measured" / name
    rc = extended.main(
        measure_argv(inputs, out, *extra, write=True, manifest_paths=manifest_paths, audio_root=audio_root)
    )
    assert rc == 0
    return inputs, out


# ---------------------------------------------------------------------------
# measure: dry-run, validation, outputs


def test_measure_dry_run_does_not_write_or_load_audio_metrics(tmp_path: Path, monkeypatch, capsys) -> None:
    inputs = make_run_inputs(tmp_path, "v1")

    def _boom():
        raise AssertionError("dry-run must not load AudioMetrics")

    monkeypatch.setattr(extended, "_load_audio_metrics_class", _boom)
    out = tmp_path / "out"
    rc = extended.main(measure_argv(inputs, out))
    assert rc == 0
    assert not out.exists()
    stdout = capsys.readouterr().out
    assert "[dry-run]" in stdout
    assert "no files written" in stdout


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        ("extra_wav", "wav set mismatch"),
        ("wav_sha", "wav sha mismatch"),
        ("seed", "seed mismatch"),
        ("phrases_sha", "phrases sha mismatch"),
        ("wer_id", "wer.per_phrase id set mismatch"),
        ("sim_id", "sim.per_phrase id set mismatch"),
        ("instruct", "instruct mismatch"),
        ("params", "result.generation.params mismatch"),
    ],
)
def test_measure_validation_failures(tmp_path: Path, capsys, mutate: str, needle: str) -> None:
    inputs = make_run_inputs(tmp_path, "v1")
    audio_dir: Path = inputs["audio_dir"]
    if mutate == "extra_wav":
        (audio_dir / "extra.wav").write_bytes(b"extra")
    elif mutate == "wav_sha":
        (audio_dir / "p01.wav").write_bytes(b"tampered")
    elif mutate == "seed":
        meta = json.loads((audio_dir / "generation_meta.json").read_text(encoding="utf-8"))
        meta["per_phrase"][0]["seed"] += 1
        _write_json(audio_dir / "generation_meta.json", meta)
    elif mutate == "phrases_sha":
        meta = json.loads((audio_dir / "generation_meta.json").read_text(encoding="utf-8"))
        meta["phrases_sha256"] = "0" * 64
        _write_json(audio_dir / "generation_meta.json", meta)
    elif mutate == "wer_id":
        result = inputs["result"]
        result["wer"]["per_phrase"] = result["wer"]["per_phrase"][:-1]
        _write_json(inputs["result_path"], result)
    elif mutate == "sim_id":
        result = inputs["result"]
        result["sim"]["per_phrase"] = result["sim"]["per_phrase"] + [
            {"id": "zzz", "sim_best": 0.1, "sim_centroid": 0.1}
        ]
        _write_json(inputs["result_path"], result)
    elif mutate == "instruct":
        result = inputs["result"]
        result["instruct"] = "other"
        _write_json(inputs["result_path"], result)
    elif mutate == "params":
        result = inputs["result"]
        result["generation"]["params"]["num_step"] = 32
        _write_json(inputs["result_path"], result)
    out = tmp_path / "out"
    rc = extended.main(measure_argv(inputs, out, write=True))
    assert rc == 2
    assert not out.exists()
    assert needle in capsys.readouterr().err


def test_measure_rejects_duplicate_phrase_ids(tmp_path: Path, capsys) -> None:
    rows = [{"id": "p01", "text": "a"}, {"id": "p01", "text": "b"}]
    inputs = make_run_inputs(tmp_path, "v1", phrase_rows=rows, ids=("p01",))
    out = tmp_path / "out"
    rc = extended.main(measure_argv(inputs, out))
    assert rc == 2
    assert "duplicate id" in capsys.readouterr().err
    assert not out.exists()


def test_measure_rejects_existing_out_and_frozen_out(tmp_path: Path, monkeypatch, capsys) -> None:
    inputs = make_run_inputs(tmp_path, "v1")
    out = tmp_path / "out"
    out.mkdir()
    rc = extended.main(measure_argv(inputs, out))
    assert rc == 2
    assert "must be new" in capsys.readouterr().err

    frozen = tmp_path / "frozen"
    monkeypatch.setattr(extended, "FROZEN_ROOTS", (frozen,))
    out2 = frozen / "eval" / "new_out"
    rc = extended.main(measure_argv(inputs, out2))
    assert rc == 2
    assert "frozen/data" in capsys.readouterr().err
    assert not out2.exists()


def test_measure_write_outputs_metrics_flags_embeddings_and_profiles(tmp_path: Path, monkeypatch, capsys) -> None:
    np = pytest.importorskip("numpy")
    state = install_fake_audio(monkeypatch)
    wer_rows = [
        {
            "id": "p01",
            "ref": "привет мир",
            "hyp": "привет мир мир",
            "S": 0,
            "D": 0,
            "I": 1,
            "ref_words": 2,
            "wer_pct": 50.0,
        },
        {
            "id": "p02",
            "ref": "один два три",
            "hyp": "один два",
            "S": 0,
            "D": 1,
            "I": 0,
            "ref_words": 3,
            "wer_pct": 33.33,
        },
    ]
    sim_rows = [
        {"id": "p01", "sim_best": 0.2, "sim_centroid": 0.1},
        {"id": "p02", "sim_best": 0.4, "sim_centroid": 0.3},
    ]
    profiles = make_profiles(
        tmp_path,
        game=[("g1", b"game-audio-1")],
        teacher=[("t1", b"teacher-audio-1")],
    )
    responses = {
        "p01.wav": (
            {"duration_s": 1.0, "f0_median_hz": 210.0, "nisqa_mos": None, "weird": float("nan")},
            [{"code": "click", "start_s": 0.2, "end_s": 0.1}],
            [],
            [2.0, 0.0],
        ),
        "p02.wav": (
            {"duration_s": 2.0, "f0_median_hz": None, "nisqa_mos": None},
            [{"code": "clip", "start_s": 0.5, "end_s": 3.0}],
            ["soft_error"],
            [0.0, 3.0],
        ),
        "game_g1.wav": (
            {"duration_s": 1.0, "f0_median_hz": 210.0, "pause_ratio": 0.15, "rms_dbfs": -24.0},
            [],
            [],
            [2.0, 0.0],
        ),
        "teacher_t1.wav": (
            {"duration_s": 2.0, "f0_median_hz": 230.0, "pause_ratio": 0.25, "rms_dbfs": -20.0},
            [],
            [],
            [0.0, 4.0],
        ),
    }
    inputs = make_run_inputs(tmp_path, "v1", wer_rows=wer_rows, sim_rows=sim_rows)
    state["responses"] = responses
    out = tmp_path / "out"
    argv = measure_argv(
        inputs,
        out,
        "--f0",
        "--speaker-dir",
        str(tmp_path / "spk"),
        "--nisqa-dir",
        str(tmp_path / "nisqa"),
        write=True,
        manifest_paths=profiles["manifests"],
        audio_root=profiles["audio_root"],
    )
    rc = extended.main(argv)
    assert rc == 0, capsys.readouterr().err
    for name in ("run.json", "measurements.jsonl", "profiles.json", "embeddings.npy"):
        assert (out / name).is_file()

    run_doc = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run_doc["kind"] == extended.MEASURE_KIND
    assert run_doc["variant"] == "v1"
    assert run_doc["seed"] == 1234
    assert run_doc["phrases"] == ["p01", "p02"]
    assert run_doc["generation"]["per_phrase_seeds"] == {"p01": 1234000, "p02": 1234001}
    assert run_doc["summary"]["cer"]["edits"] == 6
    assert run_doc["summary"]["cer"]["ref_chars"] == 19
    assert run_doc["summary"]["cer"]["micro_pct"] == pytest.approx(100.0 * 6 / 19, abs=1e-5)
    assert run_doc["summary"]["wer"]["S"] == 0
    assert run_doc["summary"]["wer"]["D"] == 1
    assert run_doc["summary"]["wer"]["I"] == 1
    assert run_doc["summary"]["wer"]["micro_pct"] == pytest.approx(40.0)
    assert run_doc["summary"]["sim"]["best_mean"] == pytest.approx(0.3)
    assert run_doc["summary"]["sim"]["best_p05"] == pytest.approx(0.21)
    assert run_doc["summary"]["sim"]["centroid_p05"] == pytest.approx(0.11)
    assert run_doc["summary"]["text_flags"]["counts"]["extra_repetition"] == 1
    assert run_doc["summary"]["text_flags"]["counts"]["truncation"] == 1
    assert run_doc["summary"]["timestamp_issues"]["count"] >= 2
    assert run_doc["summary"]["audio"]["flags_count"] == 2
    assert run_doc["summary"]["audio"]["errors_count"] == 2
    audio_stats = run_doc["summary"]["audio"]["metrics"]
    assert audio_stats["f0_median_hz"]["n"] == 1
    assert audio_stats["f0_median_hz"]["missing"] == 1
    assert audio_stats["nisqa_mos"]["n"] == 0
    assert audio_stats["nisqa_mos"]["mean"] is None
    assert audio_stats["weird"]["n"] == 0
    assert run_doc["embeddings"]["present"] is True
    assert run_doc["embeddings"]["ids"] == ["p01", "p02"]
    assert run_doc["embeddings"]["dim"] == 2
    assert run_doc["embeddings"]["normalized"] is True
    assert run_doc["audio_metrics"]["impl"] == "fake"
    assert run_doc["audio_metrics"]["config"]["f0"] is True
    assert run_doc["profiles"]["included"] is True
    assert isinstance(run_doc["profiles"]["signature"], str)
    assert "embeddings.npy" in run_doc["outputs"]

    main_cfg = state["instances"][0].cfg
    profile_cfg = state["instances"][1].cfg
    assert main_cfg["f0"] is True
    assert main_cfg["speaker_dir"] == str(tmp_path / "spk")
    assert main_cfg["nisqa_dir"] == str(tmp_path / "nisqa")
    assert profile_cfg["f0"] is True
    assert profile_cfg["speaker_dir"] == str(tmp_path / "spk")
    assert profile_cfg["nisqa_dir"] is None

    rows = _read_jsonl(out / "measurements.jsonl")
    assert [row["id"] for row in rows] == ["p01", "p02"]
    assert rows[0]["seed"] == 1234000 and rows[1]["seed"] == 1234001
    assert rows[0]["cer"]["edits"] == 3
    assert rows[0]["cer"]["ref_chars"] == 9
    assert rows[0]["cer"]["hyp_chars"] == 12
    assert rows[0]["cer"]["cer_pct"] == pytest.approx(100.0 * 3 / 9, abs=1e-6)
    assert rows[1]["cer"]["edits"] == 3
    assert rows[1]["cer"]["cer_pct"] == pytest.approx(30.0)
    assert rows[0]["wer"]["S"] == 0 and rows[0]["wer"]["I"] == 1
    assert rows[0]["sim"]["sim_best"] == pytest.approx(0.2)
    assert rows[0]["speech_rate_wps"] == pytest.approx(2.0, abs=1e-6)
    assert rows[0]["speech_rate_hyp_wps"] == pytest.approx(3.0, abs=1e-6)
    assert rows[0]["speech_rate_cps"] == pytest.approx(9.0, abs=1e-6)
    assert rows[1]["speech_rate_wps"] == pytest.approx(1.5, abs=1e-6)
    assert rows[1]["speech_rate_hyp_wps"] == pytest.approx(1.0, abs=1e-6)
    assert rows[1]["speech_rate_cps"] == pytest.approx(5.0, abs=1e-6)
    assert sum(rows[0]["error_kinds"].values()) == len(rows[0]["errors"])
    assert sum(rows[1]["error_kinds"].values()) == len(rows[1]["errors"])
    assert run_doc["summary"]["speech_rate"]["wps"]["mean"] == pytest.approx(1.75, abs=1e-6)
    assert run_doc["summary"]["speech_rate"]["cps"]["mean"] == pytest.approx(7.0, abs=1e-6)
    assert run_doc["summary"]["audio"]["errors_by_kind"]["other"] == 2
    assert rows[0]["metrics"]["weird"] is None
    assert rows[0]["metrics"]["f0_median_hz"] == pytest.approx(210.0)
    assert rows[1]["metrics"]["f0_median_hz"] is None
    assert any("non_finite_metric: weird" in err for err in rows[0]["errors"])
    assert any("end_before_start" == issue["reason"] for issue in rows[0]["timestamp_issues"])
    assert any("beyond_duration" == issue["reason"] for issue in rows[1]["timestamp_issues"])
    assert any(flag["code"] == "extra_repetition" for flag in rows[0]["text_flags"])
    assert any(flag["code"] == "truncation" for flag in rows[1]["text_flags"])
    assert rows[0]["embedding_present"] is True
    assert rows[1]["errors"] == ["soft_error"]

    emb = np.load(out / "embeddings.npy", allow_pickle=False)
    assert emb.shape == (2, 2)
    assert emb.dtype == np.float32
    assert np.allclose(emb, np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))

    profiles_doc = json.loads((out / "profiles.json").read_text(encoding="utf-8"))
    assert profiles_doc["kind"] == extended.PROFILES_KIND
    assert profiles_doc["status"] == "ok"
    assert profiles_doc["embedding_status"] == "ok"
    game_group = profiles_doc["groups"]["game"]
    teacher_group = profiles_doc["groups"]["teacher"]
    assert game_group["status"] == "ok" and game_group["embedding_status"] == "ok"
    assert teacher_group["status"] == "ok" and teacher_group["embedding_status"] == "ok"
    assert game_group["count"] == 1 and teacher_group["count"] == 1
    assert game_group["centroid"] == pytest.approx([1.0, 0.0], abs=1e-6)
    assert teacher_group["centroid"] == pytest.approx([0.0, 1.0], abs=1e-6)
    assert game_group["metrics"]["f0_median_hz"]["mean"] == pytest.approx(210.0)
    assert game_group["metrics"]["f0_median_hz"]["n"] == 1
    assert game_group["metrics"]["pause_ratio"]["mean"] == pytest.approx(0.15)
    assert game_group["metrics"]["rms_dbfs"]["mean"] == pytest.approx(-24.0)
    assert teacher_group["metrics"]["f0_median_hz"]["mean"] == pytest.approx(230.0)
    assert teacher_group["metrics"]["pause_ratio"]["mean"] == pytest.approx(0.25)
    assert game_group["derived_metrics"]["speech_rate_wps"]["mean"] == pytest.approx(3.0)
    assert game_group["derived_metrics"]["speech_rate_cps"]["mean"] == pytest.approx(12.0)
    assert teacher_group["derived_metrics"]["speech_rate_wps"]["mean"] == pytest.approx(1.5)
    assert teacher_group["derived_metrics"]["speech_rate_cps"]["mean"] == pytest.approx(6.0)
    assert profiles_doc["signature"] == run_doc["profiles"]["signature"]
    assert isinstance(profiles_doc["signature"], str) and len(profiles_doc["signature"]) == 64
    assert profiles_doc["content_signature"] == run_doc["profiles"]["content_signature"]
    assert isinstance(profiles_doc["content_signature"], str) and len(profiles_doc["content_signature"]) == 64


def test_measure_missing_values_are_na_not_zero_and_no_embeddings(tmp_path: Path, monkeypatch) -> None:
    state = install_fake_audio(monkeypatch)
    wer_rows = [{"id": "p01", "ref": "", "hyp": "привет", "S": 0, "D": 0, "I": 0, "ref_words": 0, "wer_pct": None}]
    sim_rows = [{"id": "p01", "sim_best": None, "sim_centroid": None}]
    inputs = make_run_inputs(tmp_path, "v1", ids=("p01",), wer_rows=wer_rows, sim_rows=sim_rows)
    state["default"] = ({"duration_s": None, "nisqa_mos": None}, [], [], None)
    out = tmp_path / "out"
    rc = extended.main(measure_argv(inputs, out, write=True))
    assert rc == 0
    assert not (out / "embeddings.npy").exists()
    run_doc = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run_doc["summary"]["wer"]["micro_pct"] is None
    assert run_doc["summary"]["cer"]["micro_pct"] is None
    assert run_doc["summary"]["cer"]["edits"] == 6
    assert run_doc["summary"]["cer"]["ref_chars"] == 0
    assert run_doc["summary"]["sim"]["best_mean"] is None
    assert run_doc["summary"]["sim"]["best_p05"] is None
    assert run_doc["summary"]["speech_rate"]["wps"]["mean"] is None
    assert run_doc["summary"]["speech_rate"]["hyp_wps"]["mean"] is None
    assert run_doc["summary"]["speech_rate"]["cps"]["mean"] is None
    assert run_doc["summary"]["audio"]["metrics"]["nisqa_mos"]["mean"] is None
    assert run_doc["summary"]["audio"]["metrics"]["nisqa_mos"]["p05"] is None
    assert run_doc["embeddings"]["present"] is False
    row = _read_jsonl(out / "measurements.jsonl")[0]
    assert row["cer"]["cer_pct"] is None
    assert row["sim"]["sim_best"] is None
    assert row["speech_rate_wps"] is None
    assert row["speech_rate_cps"] is None
    assert row["embedding_present"] is False
    profiles_doc = json.loads((out / "profiles.json").read_text(encoding="utf-8"))
    assert profiles_doc["status"] == "not_provided"
    assert profiles_doc["signature"] is None
    assert run_doc["profiles"]["signature"] is None


def test_measure_handles_measure_exception_as_error_not_crash(tmp_path: Path, monkeypatch, capsys) -> None:
    state = install_fake_audio(monkeypatch)
    inputs = make_run_inputs(tmp_path, "v1", ids=("p01",))
    state["responses"] = {"p01.wav": RuntimeError("boom")}
    out = tmp_path / "out"
    rc = extended.main(measure_argv(inputs, out, write=True))
    assert rc == 0, capsys.readouterr().err
    row = _read_jsonl(out / "measurements.jsonl")[0]
    assert row["metrics"] == {}
    assert row["embedding_present"] is False
    assert any("measure_exception: RuntimeError: boom" in err for err in row["errors"])


# ---------------------------------------------------------------------------
# text helpers


def test_profile_text_rates_use_wer_normalization() -> None:
    from mita.eval import wer

    text = "Привет, мир! Ёж 2"
    normalized = wer.normalize(text)
    rates = extended._profile_text_rates(text, 2.0)
    chars = "".join(normalized.split())
    assert len(normalized.split()) == 4
    assert rates["text_word_count"] == 4.0
    assert rates["text_nonspace_chars"] == float(len(chars))
    assert rates["speech_rate_wps"] == pytest.approx(2.0)
    assert rates["speech_rate_cps"] == pytest.approx(len(chars) / 2.0)
    empty = extended._profile_text_rates(None, 2.0)
    assert all(value is None for value in empty.values())
    assert extended._profile_text_rates(text, None)["speech_rate_wps"] is None


def test_cer_and_text_flags_helpers() -> None:
    counts = extended._cer_counts("Привет мир", "Привет мир мир")
    assert counts == {"edits": 3, "ref_chars": 9, "hyp_chars": 12}
    empty = extended._cer_counts("", "аб")
    assert empty == {"edits": 2, "ref_chars": 0, "hyp_chars": 2}
    assert extended._pct_or_none(0, 0) is None
    assert extended._pct_or_none(0, 5) == 0.0

    flags = extended._text_flags("да да", "да да", [])
    assert flags == []
    flags = extended._text_flags("да да", "да да да", [])
    assert [f["code"] for f in flags] == ["extra_repetition"]
    flags = extended._text_flags("один два три", "один два", [])
    assert [f["code"] for f in flags] == ["truncation"]
    assert flags[0]["reason"] == "trailing_reference_words_missing"
    flags = extended._text_flags("один два", "один два", ["too_fast"])
    assert [f["code"] for f in flags] == ["truncation"]
    assert flags[0]["reason"] == "generation_flag:too_fast"


# ---------------------------------------------------------------------------
# refs and profiles validation


def test_refs_hash_verification(tmp_path: Path, monkeypatch, capsys) -> None:
    install_fake_audio(monkeypatch)
    ref_audio = tmp_path / "ref1.wav"
    ref_audio.write_bytes(b"ref-audio")
    content_hash = hashlib.sha256(f"{ref_audio}\n{_sha(b'ref-audio')}\n".encode()).hexdigest()
    refs_doc = {"refs": [{"id": "r1", "audio_path": str(ref_audio)}]}
    refs_path = tmp_path / "sim_refs.json"
    _write_json(refs_path, refs_doc)
    refs_file_sha = _sha(refs_path.read_bytes())
    inputs = make_run_inputs(
        tmp_path,
        "v1",
        sim_extra={
            "refs": {
                "n": 1,
                "sim_refs_sha256": refs_file_sha,
                "refs_sha256": content_hash,
            }
        },
    )
    out = tmp_path / "out"
    rc = extended.main(measure_argv(inputs, out, "--refs", str(refs_path), write=True))
    assert rc == 0, capsys.readouterr().err
    run_doc = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run_doc["inputs"]["refs"]["file_verified"] is True
    assert run_doc["inputs"]["refs"]["content_verified"] is True

    # file hash mismatch
    bad = make_run_inputs(
        tmp_path,
        "v2",
        sim_extra={"refs": {"n": 1, "sim_refs_sha256": "0" * 64}},
    )
    out2 = tmp_path / "out2"
    rc = extended.main(measure_argv(bad, out2, "--refs", str(refs_path)))
    assert rc == 2
    assert "refs file sha256 mismatch" in capsys.readouterr().err
    assert not out2.exists()

    # content hash mismatch
    bad2 = make_run_inputs(
        tmp_path,
        "v3",
        sim_extra={
            "refs": {
                "n": 1,
                "sim_refs_sha256": refs_file_sha,
                "refs_sha256": "f" * 64,
            }
        },
    )
    out3 = tmp_path / "out3"
    rc = extended.main(measure_argv(bad2, out3, "--refs", str(refs_path)))
    assert rc == 2
    assert "refs content sha256 mismatch" in capsys.readouterr().err


def test_refs_validation_maps_windows_absolute_paths(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    audio_bytes = b"legacy-ref-audio"
    mapped = repo / "artifacts" / "inputs" / "raw" / "finetune" / "audio" / "win_ref.ogg"
    mapped.parent.mkdir(parents=True)
    mapped.write_bytes(audio_bytes)
    win_slash = "C:/develop/omnivoice-lora/data/raw/finetune/audio/win_ref.ogg"
    win_backslash = chr(92).join(["C:", "develop", "omnivoice-lora", "data", "raw", "finetune", "audio", "win_ref.ogg"])
    for raw in (win_slash, win_backslash):
        refs_doc = {"refs": [{"id": "r1", "audio_path": raw}]}
        refs_path = tmp_path / f"sim_refs_{len(raw)}.json"
        _write_json(refs_path, refs_doc)
        file_sha = _sha(refs_path.read_bytes())
        content_sha = hashlib.sha256((raw + "\n" + _sha(audio_bytes) + "\n").encode()).hexdigest()
        result = {
            "sim": {
                "refs": {
                    "n": 1,
                    "sim_refs_sha256": file_sha,
                    "refs_sha256": content_sha,
                }
            }
        }
        info = extended._validate_refs(refs_path, result)
        assert info["file_verified"] is True
        assert info["content_verified"] is True
        assert info["warnings"] == []

        bad = {
            "sim": {
                "refs": {
                    "n": 1,
                    "sim_refs_sha256": file_sha,
                    "refs_sha256": "f" * 64,
                }
            }
        }
        with pytest.raises(extended.ExtendedError, match="refs content sha256 mismatch"):
            extended._validate_refs(refs_path, bad)

        bad_file = {
            "sim": {
                "refs": {
                    "n": 1,
                    "sim_refs_sha256": "0" * 64,
                    "refs_sha256": content_sha,
                }
            }
        }
        with pytest.raises(extended.ExtendedError, match="refs file sha256 mismatch"):
            extended._validate_refs(refs_path, bad_file)


def test_profile_manifest_validation_failures(tmp_path: Path, capsys) -> None:
    profiles = make_profiles(tmp_path, game=[("g1", b"game-1")], teacher=[("t1", b"teacher-1")])
    audio_file = profiles["audio_root"] / "audio" / "game_g1.wav"
    inputs = make_run_inputs(tmp_path, "v1")

    def _run(manifest_rows: list[dict], *, audio_root: Path | None = None) -> int:
        manifest = tmp_path / "bad_manifest.jsonl"
        _write_jsonl(manifest, manifest_rows)
        out = tmp_path / f"out_{len(list(tmp_path.glob('out_*')))}"
        return extended.main(
            measure_argv(inputs, out, manifest_paths=[manifest], audio_root=audio_root or profiles["audio_root"])
        )

    base_row = {
        "clip_id": "g1",
        "source": "game",
        "split": "dev",
        "audio": "audio/game_g1.wav",
        "wav_sha256": _sha(audio_file.read_bytes()),
    }
    assert _run([{**base_row, "split": "validation"}]) == 2
    assert "unknown split" in capsys.readouterr().err
    assert _run([{**base_row, "source": "other"}]) == 2
    assert "source must be" in capsys.readouterr().err
    assert _run([{**base_row, "audio": "../escape.wav"}]) == 2
    assert "escapes audio-root" in capsys.readouterr().err
    assert _run([{**base_row, "wav_sha256": "0" * 64}]) == 2
    assert "sha256 mismatch" in capsys.readouterr().err
    assert _run([base_row, base_row]) == 2
    assert "duplicate clip_id" in capsys.readouterr().err

    # manifest/audio-root must be paired
    out = tmp_path / "out_pair"
    rc = extended.main(measure_argv(inputs, out, manifest_paths=[profiles["manifests"][0]], audio_root=None))
    assert rc == 2
    assert "provided together" in capsys.readouterr().err
    rc = extended.main(measure_argv(inputs, out, manifest_paths=None, audio_root=profiles["audio_root"]))
    assert rc == 2
    assert "provided together" in capsys.readouterr().err


def test_profile_derived_manifest_selects_dev_and_never_measures_train(tmp_path: Path, monkeypatch) -> None:
    state = install_fake_audio(monkeypatch)
    profiles = make_profiles(tmp_path, game=[("g1", b"game-1")], teacher=[("t1", b"teacher-1")])
    dev_rows = []
    for manifest in profiles["manifests"]:
        dev_rows.extend(_read_jsonl(manifest))
    train_rows = [
        {
            "clip_id": "train_missing_audio",
            "source": "game",
            "split": "train",
            "audio": "../does_not_exist_train.wav",
            "wav_sha256": "0" * 64,
            "text": "train row must be skipped before access",
        },
        {
            "clip_id": "train_missing_audio_2",
            "source": "teacher",
            "split": "train",
            "audio": "audio/never_opened.wav",
            "wav_sha256": "1" * 64,
        },
    ]
    derived = tmp_path / "derived_profile_manifest.jsonl"
    _write_jsonl(derived, train_rows + dev_rows)
    state["responses"] = {
        "game_g1.wav": ({"duration_s": 1.0, "f0_median_hz": 210.0}, [], [], [1.0, 0.0]),
        "teacher_t1.wav": ({"duration_s": 1.0, "f0_median_hz": 230.0}, [], [], [0.0, 1.0]),
    }
    inputs = make_run_inputs(tmp_path, "derived_v", ids=("p01",))
    out = tmp_path / "out_derived"
    rc = extended.main(
        measure_argv(inputs, out, write=True, manifest_paths=[derived], audio_root=profiles["audio_root"])
    )
    assert rc == 0
    profiles_doc = json.loads((out / "profiles.json").read_text(encoding="utf-8"))
    assert profiles_doc["inputs"][0]["rows"] == 4
    assert profiles_doc["inputs"][0]["dev_rows"] == 2
    assert profiles_doc["inputs"][0]["train_skipped"] == 2
    assert profiles_doc["groups"]["game"]["count"] == 1
    assert profiles_doc["groups"]["teacher"]["count"] == 1
    assert profiles_doc["groups"]["game"]["clip_ids"] == ["g1"]
    assert profiles_doc["groups"]["teacher"]["clip_ids"] == ["t1"]
    assert profiles_doc["groups"]["game"]["status"] == "ok"
    assert profiles_doc["groups"]["game"]["embedding_status"] == "ok"
    called_basenames = {Path(call).name for call in state["calls"]}
    assert called_basenames == {"p01.wav", "game_g1.wav", "teacher_t1.wav"}
    assert not any("does_not_exist" in call or "never_opened" in call for call in state["calls"])


# ---------------------------------------------------------------------------
# compare


def _install_profile_responses(state: dict[str, Any]) -> None:
    state["responses"] = {
        "game_g1.wav": (
            {"duration_s": 1.0, "f0_hz": 200.0, "pause_ratio": 0.1, "rms_dbfs": -24.0},
            [],
            [],
            [1.0, 0.0],
        ),
        "teacher_t1.wav": (
            {"duration_s": 1.0, "f0_hz": 220.0, "pause_ratio": 0.2, "rms_dbfs": -20.0},
            [],
            [],
            [0.0, 1.0],
        ),
    }


def _build_two_variant_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state = install_fake_audio(monkeypatch)
    profiles = make_profiles(tmp_path, game=[("g1", b"game-1")], teacher=[("t1", b"teacher-1")])
    outputs: dict[str, Any] = {}

    def _run_measure_state(seed: int, variant: str, responses: dict[str, Any]) -> Path:
        _install_profile_responses(state)
        state["responses"].update(responses)
        sim_rows = [
            {"id": "p01", "sim_best": 0.5 if seed == 1234 else 0.52, "sim_centroid": 0.4}
            if variant == "base"
            else {
                "id": "p01",
                "sim_best": 0.7 if seed == 1234 else 0.72,
                "sim_centroid": 0.45,
            },
            {"id": "p02", "sim_best": 0.6 if seed == 1234 else 0.62, "sim_centroid": 0.5}
            if variant == "base"
            else {
                "id": "p02",
                "sim_best": 0.74 if seed == 1234 else 0.76,
                "sim_centroid": 0.5,
            },
        ]
        inputs = make_run_inputs(tmp_path, variant, seed=seed, sim_rows=sim_rows)
        out = tmp_path / "measured" / f"{variant}_{seed}"
        argv = measure_argv(
            inputs,
            out,
            write=True,
            manifest_paths=profiles["manifests"],
            audio_root=profiles["audio_root"],
        )
        rc = extended.main(argv)
        assert rc == 0
        return out

    for seed in (1234, 2345):
        outputs.setdefault("base", {})[seed] = _run_measure_state(
            seed,
            "base",
            {
                "p01.wav": (
                    {"duration_s": 1.0, "f0_hz": 200.0 if seed == 1234 else 202.0, "nisqa_mos": None},
                    [{"code": "click", "start_s": 0.1, "end_s": 0.2}],
                    [],
                    [1.0, 0.0],
                ),
                "p02.wav": (
                    {"duration_s": 1.0, "f0_hz": 200.0 if seed == 1234 else 202.0, "nisqa_mos": None},
                    [],
                    [],
                    [0.0, 1.0],
                ),
            },
        )
    candidate_embedding_p01 = {1234: [1.0, 0.0], 2345: [0.0, 1.0]}
    for seed in (1234, 2345):
        emb_p01 = candidate_embedding_p01[seed]
        outputs.setdefault("cand", {})[seed] = _run_measure_state(
            seed,
            "cand",
            {
                "p01.wav": (
                    {"duration_s": 1.0, "f0_hz": 230.0 if seed == 1234 else 232.0, "nisqa_mos": 3.0},
                    [
                        {"code": "click", "start_s": 0.1, "end_s": 0.2},
                        {"code": "echo", "start_s": 0.4, "end_s": 0.6},
                    ],
                    [],
                    emb_p01,
                ),
                "p02.wav": (
                    {"duration_s": 1.0, "f0_hz": 230.0 if seed == 1234 else 232.0, "nisqa_mos": 3.0},
                    [],
                    [],
                    [1.0, 0.0],
                ),
            },
        )
    return {"outputs": outputs, "profiles": profiles}


def _compare_argv(run_dirs: list[Path], out: Path, baseline: str = "base", write: bool = False) -> list[str]:
    argv = ["compare", "--runs"]
    argv += [str(path) for path in run_dirs]
    argv += ["--baseline", baseline, "--out", str(out)]
    if write:
        argv.append("--write")
    return argv


def test_compare_dry_run_write_paired_seed_variability_and_consistency(tmp_path: Path, monkeypatch, capsys) -> None:
    np = pytest.importorskip("numpy")
    built = _build_two_variant_runs(tmp_path, monkeypatch)
    run_dirs = [built["outputs"][variant][seed] for variant in ("base", "cand") for seed in (1234, 2345)]
    out = tmp_path / "comparison"
    rc = extended.main(_compare_argv(run_dirs, out))
    assert rc == 0
    assert not out.exists()
    assert "[dry-run]" in capsys.readouterr().out

    rc = extended.main(_compare_argv(run_dirs, out, write=True))
    assert rc == 0, capsys.readouterr().err
    assert (out / "comparison.json").is_file()
    assert (out / "report.md").is_file()
    raw = (out / "comparison.json").read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    doc = json.loads(raw)
    assert doc["kind"] == extended.COMPARE_KIND
    assert doc["baseline"] == "base"
    assert doc["no_single_rating"] is True
    assert doc["comparability"]["status"] == "ok"
    assert doc["comparability"]["seeds"] == [1234, 2345]
    assert doc["comparability"]["n_phrases"] == 2

    base_info = doc["variants"]["base"]
    cand_info = doc["variants"]["cand"]
    assert base_info["is_baseline"] is True
    assert cand_info["is_baseline"] is False

    comp = doc["comparisons"]["cand"]["paired"]
    assert comp["n_pairs"] == 4
    sim_metric = comp["metrics"]["sim_best"]
    assert sim_metric["n"] == 4
    assert sim_metric["missing"] == 0
    assert sim_metric["delta_mean"] == pytest.approx(0.17, abs=1e-6)
    assert sim_metric["delta_min"] == pytest.approx(0.14, abs=1e-6)
    assert sim_metric["delta_max"] == pytest.approx(0.2, abs=1e-6)
    cer_metric = comp["metrics"]["cer_pct"]
    assert cer_metric["n"] == 4
    assert cer_metric["delta_mean"] == pytest.approx(0.0, abs=1e-6)
    f0_metric = comp["metrics"]["audio.f0_hz"]
    assert f0_metric["n"] == 4
    assert f0_metric["delta_mean"] == pytest.approx(30.0, abs=1e-6)
    missing_metric = comp["metrics"]["audio.nisqa_mos"]
    assert missing_metric["n"] == 0
    assert missing_metric["missing"] == 4
    assert missing_metric["delta_mean"] is None
    game_dist = comp["metrics"]["profile_distance.game"]
    assert game_dist["n"] == 4
    assert game_dist["delta_mean"] == pytest.approx(-0.25, abs=1e-6)
    teacher_dist = comp["metrics"]["profile_distance.teacher"]
    assert teacher_dist["delta_mean"] == pytest.approx(0.25, abs=1e-6)

    p01_pair = next(p for p in comp["per_phrase"] if p["id"] == "p01" and p["seed_base"] == 1234)
    assert p01_pair["seed"] == 1234000
    assert p01_pair["metrics"]["sim_best"] == {"baseline": 0.5, "variant": 0.7, "delta": 0.2}
    assert p01_pair["metrics"]["audio.nisqa_mos"] == {"baseline": None, "variant": 3.0, "delta": None}
    assert any(
        item["id"] == "p01" and item["seed_base"] == 1234 and item["flag"]["code"] == "echo"
        for item in comp["new_flags"]
    )
    assert all(item["flag"]["code"] != "click" or item["id"] != "p01" for item in comp["new_flags"])
    echo_item = next(item for item in comp["new_flags"] if item["flag"]["code"] == "echo")
    assert echo_item["timestamps"] == {"start_s": 0.4, "end_s": 0.6}

    summary_delta = doc["comparisons"]["cand"]["paired"]["summary_deltas"]["1234"]
    assert summary_delta["sim_best_mean"]["delta"] == pytest.approx(0.17, abs=1e-6)
    assert summary_delta["audio.nisqa_mos.mean"]["delta"] is None

    variability = base_info["seed_variability"]
    assert variability["status"] == "ok"
    sim_mean_var = variability["metrics"]["sim_best_mean"]
    assert sim_mean_var["n_seeds"] == 2
    assert sim_mean_var["mean"] == pytest.approx(0.56, abs=1e-6)
    assert sim_mean_var["std"] == pytest.approx(0.014142, abs=1e-5)
    assert sim_mean_var["range"] == pytest.approx(0.02, abs=1e-6)
    assert variability["per_phrase"]["sim_best"]["p01"]["std"] == pytest.approx(0.014142, abs=1e-5)

    base_between = base_info["embedding_consistency"]["between_phrases"]
    assert base_between["per_seed"]["1234"]["n_pairs"] == 1
    assert base_between["per_seed"]["1234"]["mean"] == pytest.approx(0.0, abs=1e-6)
    assert base_between["overall"]["mean"] == pytest.approx(0.0, abs=1e-6)
    cand_between = cand_info["embedding_consistency"]["between_phrases"]
    assert cand_between["per_seed"]["1234"]["mean"] == pytest.approx(1.0, abs=1e-6)
    base_seeds = base_info["embedding_consistency"]["between_seeds"]
    assert base_seeds["status"] == "ok"
    assert base_seeds["n_pairs"] == 2
    assert base_seeds["n_phrases_multi"] == 2
    assert base_seeds["mean"] == pytest.approx(1.0, abs=1e-6)
    cand_seeds = cand_info["embedding_consistency"]["between_seeds"]
    assert cand_seeds["mean"] == pytest.approx(0.5, abs=1e-6)
    assert cand_seeds["per_phrase"]["p01"]["mean"] == pytest.approx(0.0, abs=1e-6)
    assert cand_seeds["per_phrase"]["p02"]["mean"] == pytest.approx(1.0, abs=1e-6)

    base_profile = base_info["summary_by_seed"]["1234"]["profile_distances"]
    assert base_profile["game"]["status"] == "ok"
    assert base_profile["game"]["mean_distance"] == pytest.approx(0.5, abs=1e-6)
    assert base_profile["teacher"]["mean_cosine"] == pytest.approx(0.5, abs=1e-6)
    cand_profile = cand_info["summary_by_seed"]["1234"]["profile_distances"]
    assert cand_profile["game"]["mean_distance"] == pytest.approx(0.0, abs=1e-6)
    assert cand_profile["teacher"]["mean_distance"] == pytest.approx(1.0, abs=1e-6)
    base_acoustic = base_info["summary_by_seed"]["1234"]["profile_acoustic"]
    assert base_acoustic["game"]["status"] == "ok"
    base_f0 = base_acoustic["game"]["metrics"]["f0_hz"]
    assert base_f0["profile_mean"] == pytest.approx(200.0)
    assert base_f0["variant_mean"] == pytest.approx(200.0)
    assert base_f0["difference"] == pytest.approx(0.0)
    assert base_f0["mean_abs_phrase_difference"] == pytest.approx(0.0)
    base_pause = base_acoustic["game"]["metrics"]["pause_ratio"]
    assert base_pause["profile_mean"] == pytest.approx(0.1)
    assert base_pause["variant_n"] == 0
    assert base_pause["difference"] is None
    base_rate = base_acoustic["game"]["derived_metrics"]["speech_rate_wps"]
    assert base_rate["profile_mean"] == pytest.approx(3.0)
    assert base_rate["variant_mean"] == pytest.approx(2.0)
    assert base_rate["difference"] == pytest.approx(-1.0)
    cand_acoustic = cand_info["summary_by_seed"]["1234"]["profile_acoustic"]
    cand_f0 = cand_acoustic["game"]["metrics"]["f0_hz"]
    assert cand_f0["variant_mean"] == pytest.approx(230.0)
    assert cand_f0["difference"] == pytest.approx(30.0)
    assert doc["profile_distributions"]["game"]["metrics"]["f0_hz"]["mean"] == pytest.approx(200.0)
    assert doc["profile_distributions"]["teacher"]["metrics"]["pause_ratio"]["mean"] == pytest.approx(0.2)
    assert base_info["timestamp_problems"]["count"] == 0
    assert len(base_info["timestamp_problems"]["invalid_flag_timestamps"]) == 0

    report = (out / "report.md").read_text(encoding="utf-8")
    assert "No single score or ranking is computed" in report
    assert "N/A" in report
    assert "cand" in report and "base" in report
    assert "echo" in report
    assert "0.4" in report
    assert "Profile distributions" in report
    assert "Acoustic differences to profiles" in report
    assert "pause_ratio" in report
    assert "winner" not in report.lower()
    assert "ranked" not in report.lower()

    emb = np.load(built["outputs"]["cand"][1234] / "embeddings.npy", allow_pickle=False)
    assert emb.shape == (2, 2)
    assert np.allclose(emb, np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32))


def test_compare_single_seed_na_variability_and_no_profiles(tmp_path: Path, monkeypatch) -> None:
    state = install_fake_audio(monkeypatch)
    run_dirs: list[Path] = []
    for variant in ("base", "cand"):
        inputs = make_run_inputs(tmp_path, variant, seed=1234)
        state["responses"] = {
            "p01.wav": ({"duration_s": 1.0, "nisqa_mos": None}, [], [], None),
            "p02.wav": ({"duration_s": 1.0, "nisqa_mos": None}, [], [], None),
        }
        out = tmp_path / "measured" / variant
        rc = extended.main(measure_argv(inputs, out, write=True))
        assert rc == 0
        run_dirs.append(out)
    out = tmp_path / "cmp"
    rc = extended.main(_compare_argv(run_dirs, out, write=True))
    assert rc == 0
    doc = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    base_info = doc["variants"]["base"]
    assert base_info["seed_variability"]["status"] == "insufficient"
    sim_var = base_info["seed_variability"]["metrics"]["sim_best_mean"]
    assert sim_var["std"] is None
    assert sim_var["range"] is None
    assert sim_var["mean"] == pytest.approx(0.5)
    assert base_info["embedding_consistency"]["between_seeds"]["status"] == "not_available"
    assert base_info["embedding_consistency"]["between_seeds"]["mean"] is None
    assert base_info["summary_by_seed"]["1234"]["profile_distances"] == {}
    assert base_info["embedding_consistency"]["between_phrases"]["overall"]["status"] == "not_available"
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "N/A" in report


@pytest.mark.parametrize(
    ("case", "needle"),
    [
        ("bad_baseline", "baseline variant"),
        ("seed_sets", "seed sets differ"),
        ("dup_seed", "duplicate run"),
        ("metadata", "audio_metrics metadata differs"),
        ("profiles", "actual profile content differs"),
        ("phrases", "phrases_sha256 differs"),
        ("instruct", "instruct differs"),
        ("params", "synthesis params differ"),
        ("sampling_rate", "sampling_rate differs"),
        ("sim_refs", "recorded SIM refs hashes differ"),
    ],
)
def test_compare_strict_comparability_failures(tmp_path: Path, monkeypatch, capsys, case: str, needle: str) -> None:
    state = install_fake_audio(monkeypatch)
    profiles = make_profiles(tmp_path, game=[("g1", b"game-1")], teacher=[("t1", b"teacher-1")])
    _install_profile_responses(state)

    def _measure(
        variant: str,
        seed: int,
        *,
        with_profiles: bool = True,
        f0: bool = False,
        ids: tuple[str, ...] = ("p01", "p02"),
        tag: str = "",
        **kwargs: Any,
    ) -> Path:
        inputs = make_run_inputs(tmp_path, f"{variant}{tag}", seed=seed, ids=ids, **kwargs)
        state["responses"] = {}
        _install_profile_responses(state)
        out = tmp_path / "measured" / f"{variant}{tag}_{seed}"
        extra: tuple[str, ...] = ("--f0",) if f0 else ()
        rc = extended.main(
            measure_argv(
                inputs,
                out,
                *extra,
                write=True,
                manifest_paths=profiles["manifests"] if with_profiles else None,
                audio_root=profiles["audio_root"] if with_profiles else None,
            )
        )
        assert rc == 0
        return out

    if case == "bad_baseline":
        base_run = _measure("base", 1234)
        cand_run = _measure("cand", 1234)
        out = tmp_path / "cmp"
        rc = extended.main(_compare_argv([base_run, cand_run], out, baseline="missing"))
        assert rc == 2 and needle in capsys.readouterr().err and not out.exists()
        return
    if case == "seed_sets":
        runs = [_measure("base", 1234), _measure("cand", 1234), _measure("cand", 2345)]
    elif case == "dup_seed":
        run = _measure("base", 1234)
        runs = [run, run, _measure("cand", 1234)]
    elif case == "metadata":
        runs = [_measure("base", 1234, f0=False), _measure("cand", 1234, f0=True)]
    elif case == "profiles":
        runs = [_measure("base", 1234, with_profiles=True), _measure("cand", 1234, with_profiles=False)]
    elif case == "instruct":
        runs = [_measure("base", 1234), _measure("cand", 1234, instruct="other")]
    elif case == "params":
        runs = [_measure("base", 1234), _measure("cand", 1234, params_override={"num_step": 32})]
    elif case == "sampling_rate":
        runs = [_measure("base", 1234), _measure("cand", 1234, sampling_rate=16000)]
    elif case == "sim_refs":
        runs = [
            _measure(
                "base",
                1234,
                sim_extra={"refs": {"n": 60, "refs_sha256": "a" * 64, "sim_refs_sha256": "b" * 64}},
            ),
            _measure(
                "cand",
                1234,
                sim_extra={"refs": {"n": 60, "refs_sha256": "c" * 64, "sim_refs_sha256": "b" * 64}},
            ),
        ]
    else:  # phrases
        runs = [_measure("base", 1234, ids=("p01", "p02")), _measure("cand", 1234, ids=("p01", "p03"), tag="b")]
    out = tmp_path / "cmp"
    rc = extended.main(_compare_argv(runs, out))
    assert rc == 2
    assert needle in capsys.readouterr().err
    assert not out.exists()


def test_compare_allows_different_model_and_adapter_between_variants(tmp_path: Path, monkeypatch, capsys) -> None:
    install_fake_audio(monkeypatch)
    specs: dict[str, dict[str, Any]] = {
        "v1_merged": {
            "model": "/models/v1_merged",
            "meta_extra": {"model_sha256": "1" * 64, "model_bytes": 1000},
        },
        "v2_adapter_a": {
            "model": "/models/clean_base",
            "lora_adapter": "/adapters/a",
            "base_model": "/models/clean_base",
            "meta_extra": {
                "adapter_sha256": "a" * 64,
                "adapter_path_resolved": "/adapters/a",
                "adapter_bytes": 111,
                "base_model_sha256": "f" * 64,
                "base_model_bytes": 222,
            },
        },
        "v2_adapter_b": {
            "model": "/models/clean_base",
            "lora_adapter": "/adapters/b",
            "base_model": "/models/clean_base",
            "meta_extra": {
                "adapter_sha256": "b" * 64,
                "adapter_path_resolved": "/adapters/b",
                "adapter_bytes": 333,
                "base_model_sha256": "f" * 64,
                "base_model_bytes": 222,
            },
        },
    }
    run_dirs: dict[str, Path] = {}
    for variant, kwargs in specs.items():
        inputs = make_run_inputs(tmp_path, variant, seed=1234, **kwargs)
        out = tmp_path / "measured" / variant
        rc = extended.main(measure_argv(inputs, out, write=True))
        assert rc == 0, capsys.readouterr().err
        run_dirs[variant] = out
        run_doc = json.loads((out / "run.json").read_text(encoding="utf-8"))
        assert run_doc["generation"]["model"] == kwargs["model"]
    adapter_run = json.loads((run_dirs["v2_adapter_a"] / "run.json").read_text(encoding="utf-8"))
    assert adapter_run["generation"]["adapter_sha256"] == "a" * 64
    assert adapter_run["generation"]["adapter_path_resolved"] == "/adapters/a"

    cmp_out = tmp_path / "cmp_models"
    rc = extended.main(
        _compare_argv(
            [run_dirs["v1_merged"], run_dirs["v2_adapter_a"], run_dirs["v2_adapter_b"]],
            cmp_out,
            baseline="v1_merged",
            write=True,
        )
    )
    assert rc == 0, capsys.readouterr().err
    doc = json.loads((cmp_out / "comparison.json").read_text(encoding="utf-8"))
    assert doc["comparability"]["status"] == "ok"
    assert doc["comparability"]["strict"] is True
    assert doc["comparability"]["not_strict_reasons"] == []
    checks = {item["name"]: item["status"] for item in doc["comparability"]["checks"]}
    assert checks["sim_refs_content_hashes"] == "verified"
    assert checks["model_adapter_identity_within_variant"] == "verified"
    assert checks["profiles_actual_content"] == "not_provided"
    assert sorted(doc["comparisons"]) == ["v2_adapter_a", "v2_adapter_b"]
    provenance = doc["provenance"]["variants"]
    assert provenance["v1_merged"]["model_identity"]["model"] == "/models/v1_merged"
    assert provenance["v1_merged"]["model_identity"]["lora_adapter"] is None
    assert provenance["v1_merged"]["model_identity"]["model_sha256"] == "1" * 64
    identity_a = provenance["v2_adapter_a"]["model_identity"]
    assert identity_a["lora_adapter"] == "/adapters/a"
    assert identity_a["adapter_sha256"] == "a" * 64
    assert identity_a["base_model"] == "/models/clean_base"
    assert identity_a["base_model_sha256"] == "f" * 64
    identity_b = provenance["v2_adapter_b"]["model_identity"]
    assert identity_b["lora_adapter"] == "/adapters/b"
    assert identity_b["adapter_sha256"] == "b" * 64
    assert len(
        {provenance[name]["model_identity_sha256"] for name in ("v1_merged", "v2_adapter_a", "v2_adapter_b")}
    ) == 3
    comparability = doc["comparability"]
    assert comparability["global_synthesis_config"]["instruct"] == "mita"
    assert comparability["variant_model_identities"]["v2_adapter_a"]["model_identity"]["adapter_sha256"] == "a" * 64
    assert doc["variants"]["v2_adapter_a"]["provenance"]["model_identity"]["adapter_sha256"] == "a" * 64
    report = (cmp_out / "report.md").read_text(encoding="utf-8")
    assert "## Provenance" in report
    assert "/adapters/a" in report and "/adapters/b" in report
    assert "a" * 64 in report


def test_compare_rejects_different_model_identity_within_variant(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    install_fake_audio(monkeypatch)

    def _run(variant: str, seed: int, **kwargs: Any) -> Path:
        inputs = make_run_inputs(tmp_path, variant, seed=seed, **kwargs)
        out = tmp_path / "measured" / f"{variant}_{seed}"
        rc = extended.main(measure_argv(inputs, out, write=True))
        assert rc == 0, capsys.readouterr().err
        return out

    merged = {"model": "/models/v1_merged", "meta_extra": {"model_sha256": "1" * 64, "model_bytes": 1000}}
    adapter_a = {
        "model": "/models/clean_base",
        "lora_adapter": "/adapters/a",
        "meta_extra": {"adapter_sha256": "a" * 64, "adapter_path_resolved": "/adapters/a"},
    }
    adapter_b = {
        "model": "/models/clean_base",
        "lora_adapter": "/adapters/b",
        "meta_extra": {"adapter_sha256": "b" * 64, "adapter_path_resolved": "/adapters/b"},
    }
    runs = [
        _run("base", 1234, **merged),
        _run("base", 2345, **merged),
        _run("v2", 1234, **adapter_a),
        _run("v2", 2345, **adapter_b),
    ]
    out = tmp_path / "cmp_bad_variant"
    rc = extended.main(_compare_argv(runs, out, baseline="base"))
    assert rc == 2
    assert "model/adapter identity differs within variant" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    ("sim_extra", "expected_codes"),
    [
        ({"refs": None}, {"missing_sim_refs_recorded"}),
        ({"refs": {"n": 60}}, {"missing_refs_sha256", "missing_sim_refs_sha256"}),
        ({"refs": {"n": 60, "sim_refs_sha256": "d" * 64}}, {"missing_refs_sha256"}),
    ],
)
def test_compare_not_strict_on_missing_refs_hashes(
    tmp_path: Path, monkeypatch, sim_extra: dict[str, Any], expected_codes: set[str]
) -> None:
    state = install_fake_audio(monkeypatch)
    runs = [
        _measure_write(tmp_path, state, f"refs_{variant}", variant=variant, sim_extra=sim_extra)[1]
        for variant in ("base", "cand")
    ]
    out = tmp_path / "cmp_refs"
    rc = extended.main(_compare_argv(runs, out, baseline="base", write=True))
    assert rc == 0
    doc = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    comp = doc["comparability"]
    assert comp["status"] == "not_strict"
    assert comp["strict"] is False
    codes = {item["code"] for item in comp["not_strict_reasons"]}
    assert codes == expected_codes
    checks = {item["name"]: item["status"] for item in comp["checks"]}
    assert checks["sim_refs_content_hashes"] == "not_strict"
    assert checks["phrases_and_ids"] == "verified"
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "NOT STRICT" in report
    assert "Comparability: strict" not in report
    for code in expected_codes:
        assert code in report
    assert "Verified conditions:" in report


def test_compare_not_strict_on_missing_refs_allows_one_known_side(tmp_path: Path, monkeypatch) -> None:
    state = install_fake_audio(monkeypatch)
    base = _measure_write(tmp_path, state, "refs_base", variant="base")[1]
    cand = _measure_write(
        tmp_path, state, "refs_cand", variant="cand", sim_extra={"refs": {"n": 60, "sim_refs_sha256": "d" * 64}}
    )[1]
    out = tmp_path / "cmp_refs_mixed"
    rc = extended.main(_compare_argv([base, cand], out, baseline="base", write=True))
    assert rc == 0
    comp = json.loads((out / "comparison.json").read_text(encoding="utf-8"))["comparability"]
    assert comp["status"] == "not_strict"
    assert {item["code"] for item in comp["not_strict_reasons"]} == {"missing_refs_sha256"}


def test_compare_not_strict_for_path_only_model_identity(tmp_path: Path, monkeypatch) -> None:
    state = install_fake_audio(monkeypatch)
    runs = [
        _measure_write(tmp_path, state, "base_default", variant="base")[1],
        _measure_write(
            tmp_path,
            state,
            "merged_path_only",
            variant="merged_path_only",
            model="/models/v1_merged",
            meta_extra={"model_bytes": 1000},
        )[1],
        _measure_write(
            tmp_path,
            state,
            "adapter_path_only",
            variant="adapter_path_only",
            model="/models/clean_base",
            lora_adapter="/adapters/a",
            base_model="/models/clean_base",
            meta_extra={"adapter_path_resolved": "/adapters/a", "adapter_bytes": 111},
        )[1],
    ]
    out = tmp_path / "cmp_path_only"
    rc = extended.main(_compare_argv(runs, out, baseline="base", write=True))
    assert rc == 0
    doc = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    comp = doc["comparability"]
    assert comp["status"] == "not_strict"
    assert comp["strict"] is False
    codes = {item["code"] for item in comp["not_strict_reasons"]}
    assert codes == {"missing_model_sha256", "missing_adapter_sha256", "missing_base_model_sha256"}
    checks = {item["name"]: item["status"] for item in comp["checks"]}
    assert checks["model_adapter_identity_within_variant"] == "not_strict"
    assert checks["sim_refs_content_hashes"] == "verified"
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "NOT STRICT" in report
    assert "missing_model_sha256" in report
    assert "path-only" in report


def test_compare_rejects_different_model_hashes_for_same_path_within_variant(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    state = install_fake_audio(monkeypatch)
    base_runs = [
        _measure_write(tmp_path, state, f"base_{seed}", variant="base", seed=seed)[1] for seed in (1234, 2345)
    ]
    variant_runs = [
        _measure_write(
            tmp_path,
            state,
            f"merged_{seed}",
            variant="merged",
            seed=seed,
            model="/models/v1_merged",
            meta_extra={"model_sha256": ("1" if seed == 1234 else "2") * 64},
        )[1]
        for seed in (1234, 2345)
    ]
    out = tmp_path / "cmp_same_path_model"
    rc = extended.main(_compare_argv(base_runs + variant_runs, out, baseline="base"))
    assert rc == 2
    err = capsys.readouterr().err
    assert "model/adapter identity differs within variant" in err
    assert "model_sha256 differs" in err
    assert not out.exists()


def test_compare_rejects_different_adapter_hashes_for_same_path_within_variant(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    state = install_fake_audio(monkeypatch)
    base_runs = [
        _measure_write(tmp_path, state, f"base_{seed}", variant="base", seed=seed)[1] for seed in (1234, 2345)
    ]
    variant_runs = [
        _measure_write(
            tmp_path,
            state,
            f"adapted_{seed}",
            variant="adapted",
            seed=seed,
            model="/models/clean_base",
            lora_adapter="/adapters/same",
            base_model="/models/clean_base",
            meta_extra={
                "adapter_sha256": ("a" if seed == 1234 else "b") * 64,
                "base_model_sha256": "f" * 64,
            },
        )[1]
        for seed in (1234, 2345)
    ]
    out = tmp_path / "cmp_same_path_adapter"
    rc = extended.main(_compare_argv(base_runs + variant_runs, out, baseline="base"))
    assert rc == 2
    err = capsys.readouterr().err
    assert "model/adapter identity differs within variant" in err
    assert "adapter_sha256 differs" in err
    assert not out.exists()


def test_compare_profiles_content_ignores_paths(tmp_path: Path, monkeypatch) -> None:
    state = install_fake_audio(monkeypatch)
    profiles_a = make_profiles(tmp_path / "loc_a", game=[("g1", b"same-game")], teacher=[("t1", b"same-teacher")])
    profiles_b = make_profiles(tmp_path / "loc_b", game=[("g1", b"same-game")], teacher=[("t1", b"same-teacher")])
    state["responses"] = {
        "game_g1.wav": ({"duration_s": 1.0, "f0_hz": 200.0}, [], [], [1.0, 0.0]),
        "teacher_t1.wav": ({"duration_s": 1.0, "f0_hz": 220.0}, [], [], [0.0, 1.0]),
        "p01.wav": ({"duration_s": 1.0, "f0_hz": 205.0}, [], [], None),
        "p02.wav": ({"duration_s": 1.0, "f0_hz": 205.0}, [], [], None),
    }
    runs = []
    for variant, profiles in (("base", profiles_a), ("cand", profiles_b)):
        inputs = make_run_inputs(tmp_path, variant, seed=1234)
        out = tmp_path / "measured" / f"profiles_paths_{variant}"
        rc = extended.main(
            measure_argv(
                inputs,
                out,
                write=True,
                manifest_paths=profiles["manifests"],
                audio_root=profiles["audio_root"],
            )
        )
        assert rc == 0
        runs.append(out)
    out = tmp_path / "cmp_profiles_paths"
    rc = extended.main(_compare_argv(runs, out, baseline="base", write=True))
    assert rc == 0
    doc = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert doc["comparability"]["status"] == "ok"
    assert doc["comparability"]["profiles_content_signature"] is not None
    run_sigs = [
        json.loads((path / "run.json").read_text(encoding="utf-8"))["profiles"]["content_signature"]
        for path in runs
    ]
    assert run_sigs[0] == run_sigs[1] == doc["comparability"]["profiles_content_signature"]
    checks = {item["name"]: item["status"] for item in doc["comparability"]["checks"]}
    assert checks["profiles_actual_content"] == "verified"


def test_compare_rejects_different_actual_profile_content_same_inputs(tmp_path: Path, monkeypatch, capsys) -> None:
    state = install_fake_audio(monkeypatch)
    profiles = make_profiles(tmp_path, game=[("g1", b"game-1")], teacher=[("t1", b"teacher-1")])
    base_inputs = make_run_inputs(tmp_path, "base", seed=1234)
    state["responses"] = {
        "game_g1.wav": ({"duration_s": 1.0, "f0_hz": 200.0}, [], [], [1.0, 0.0]),
        "teacher_t1.wav": ({"duration_s": 1.0, "f0_hz": 220.0}, [], [], [0.0, 1.0]),
    }
    base_out = tmp_path / "measured" / "actual_base"
    rc = extended.main(
        measure_argv(
            base_inputs,
            base_out,
            write=True,
            manifest_paths=profiles["manifests"],
            audio_root=profiles["audio_root"],
        )
    )
    assert rc == 0
    cand_inputs = make_run_inputs(tmp_path, "cand", seed=1234)
    state["responses"] = {
        "game_g1.wav": ({"duration_s": 1.0, "f0_hz": 999.0}, [], [], [1.0, 0.0]),
        "teacher_t1.wav": ({"duration_s": 1.0, "f0_hz": 220.0}, [], [], [0.0, 1.0]),
    }
    cand_out = tmp_path / "measured" / "actual_cand"
    rc = extended.main(
        measure_argv(
            cand_inputs,
            cand_out,
            write=True,
            manifest_paths=profiles["manifests"],
            audio_root=profiles["audio_root"],
        )
    )
    assert rc == 0
    base_doc = json.loads((base_out / "run.json").read_text(encoding="utf-8"))
    cand_doc = json.loads((cand_out / "run.json").read_text(encoding="utf-8"))
    assert base_doc["profiles"]["signature"] == cand_doc["profiles"]["signature"]
    assert base_doc["profiles"]["content_signature"] != cand_doc["profiles"]["content_signature"]
    out = tmp_path / "cmp_profile_content"
    rc = extended.main(_compare_argv([base_out, cand_out], out, baseline="base"))
    assert rc == 2
    assert "actual profile content differs" in capsys.readouterr().err
    assert not out.exists()


def test_profile_status_error_and_partial_use_raw_error_prefix(tmp_path: Path, monkeypatch) -> None:
    state = install_fake_audio(monkeypatch)
    profiles = make_profiles(
        tmp_path,
        game=[("g1", b"game-1"), ("g2", b"game-2")],
        teacher=[("t1", b"teacher-1")],
    )
    state["responses"] = {
        "game_g1.wav": ({"duration_s": 1.0}, [], [], None),
        "game_g2.wav": ({}, [], ["error:technical:measure_failed"], None),
        "teacher_t1.wav": ({}, [], ["error:technical:measure_failed"], None),
    }
    inputs = make_run_inputs(tmp_path, "profiles_status", ids=("p01",))
    out = tmp_path / "out_profiles_status"
    rc = extended.main(
        measure_argv(
            inputs,
            out,
            write=True,
            manifest_paths=profiles["manifests"],
            audio_root=profiles["audio_root"],
        )
    )
    assert rc == 0
    doc = json.loads((out / "profiles.json").read_text(encoding="utf-8"))
    assert doc["groups"]["game"]["status"] == "partial"
    assert doc["groups"]["teacher"]["status"] == "error"
    assert any("error:technical:measure_failed" in err for err in doc["groups"]["game"]["errors"])
    assert doc["groups"]["teacher"]["errors"] == ["t1: error:technical:measure_failed"]


def test_legacy_sampling_rate_policy_consistent(tmp_path: Path, monkeypatch, capsys) -> None:
    state = install_fake_audio(monkeypatch)
    _, base_out = _measure_write(tmp_path, state, "legacy_base", variant="base", sampling_rate=None)
    _, cand_out = _measure_write(tmp_path, state, "legacy_cand", variant="cand", sampling_rate=None)
    run_doc = json.loads((base_out / "run.json").read_text(encoding="utf-8"))
    assert run_doc["generation"]["sampling_rate"] is None
    assert any("sampling_rate" in warning for warning in run_doc["warnings"])
    out = tmp_path / "cmp_legacy"
    rc = extended.main(_compare_argv([base_out, cand_out], out, baseline="base", write=True))
    assert rc == 0
    doc = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert doc["comparability"]["status"] == "ok"
    assert doc["comparability"]["global_synthesis_config"]["sampling_rate"] is None
    _, present_out = _measure_write(tmp_path, state, "present_cand", variant="present", sampling_rate=24000)
    out2 = tmp_path / "cmp_legacy_mixed"
    rc = extended.main(_compare_argv([base_out, present_out], out2, baseline="base"))
    assert rc == 2
    assert "sampling_rate differs" in capsys.readouterr().err
    assert not out2.exists()


def test_compare_timestamp_issues_and_compare_frozen_out(tmp_path: Path, monkeypatch, capsys) -> None:
    state = install_fake_audio(monkeypatch)
    run_dirs: list[Path] = []
    for variant in ("base", "cand"):
        inputs = make_run_inputs(tmp_path, variant, seed=1234)
        state["responses"] = {
            "p01.wav": (
                {"duration_s": 1.0},
                [{"code": "click", "start_s": 0.9, "end_s": 2.0}],
                [],
                None,
            ),
            "p02.wav": ({"duration_s": 1.0}, [], [], None),
        }
        out = tmp_path / "measured" / variant
        rc = extended.main(measure_argv(inputs, out, write=True))
        assert rc == 0
        run_dirs.append(out)
    out = tmp_path / "cmp"
    rc = extended.main(_compare_argv(run_dirs, out, write=True))
    assert rc == 0
    doc = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    problems = doc["variants"]["base"]["timestamp_problems"]
    assert problems["count"] == 1
    assert problems["timed_flags_count"] == 1
    assert problems["invalid_flag_timestamps"][0]["id"] == "p01"
    assert problems["invalid_flag_timestamps"][0]["issues"][0]["reason"] == "beyond_duration"
    assert doc["variants"]["base"]["summary_by_seed"]["1234"]["timestamp_issues"]
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "Timestamp problems" in report
    assert "beyond_duration" in report

    frozen = tmp_path / "frozen"
    monkeypatch.setattr(extended, "FROZEN_ROOTS", (frozen,))
    out2 = frozen / "eval" / "cmp2"
    rc = extended.main(_compare_argv(run_dirs, out2))
    assert rc == 2
    assert "frozen/data" in capsys.readouterr().err
    assert not out2.exists()


# ---------------------------------------------------------------------------
# real extended_audio integration (CPU, synthetic WAVs; skipped without NISQA dir)


def _write_tone_wav(path: Path, *, freq: float = 220.0, duration_s: float = 1.0, sr: int = 22050) -> None:
    np = pytest.importorskip("numpy")
    count = int(round(duration_s * sr))
    t = np.arange(count, dtype=np.float64) / sr
    signal = 0.2 * np.sin(2.0 * math.pi * freq * t)
    fade = int(round(0.05 * sr))
    if fade > 1 and count > 2 * fade:
        signal[:fade] *= np.linspace(0.0, 1.0, fade)
        signal[-fade:] *= np.linspace(1.0, 0.0, fade)
    ints = np.clip(np.rint(signal * 32767.0), -32768, 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(ints.tobytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.getvalue())


def _make_real_inputs(tmp_path: Path, variant: str, seed: int, freq: float) -> dict[str, Any]:
    inputs = make_run_inputs(tmp_path, variant, seed=seed, ids=("p01",))
    audio_dir: Path = inputs["audio_dir"]
    meta = json.loads((audio_dir / "generation_meta.json").read_text(encoding="utf-8"))
    wav_path = audio_dir / "p01.wav"
    _write_tone_wav(wav_path, freq=freq, duration_s=1.0)
    data = wav_path.read_bytes()
    meta["per_phrase"][0]["wav_sha256"] = _sha(data)
    meta["per_phrase"][0]["wav_bytes"] = len(data)
    _write_json(audio_dir / "generation_meta.json", meta)
    result = inputs["result"]
    result["generation"] = meta
    _write_json(inputs["result_path"], result)
    return inputs


def _make_real_profiles(tmp_path: Path) -> dict[str, Any]:
    root = tmp_path / "real_profiles"
    audio_dir = root / "audio"
    rows = []
    for source, clip_id, freq in (("game", "g1", 210.0), ("teacher", "t1", 230.0)):
        wav = audio_dir / f"{source}_{clip_id}.wav"
        _write_tone_wav(wav, freq=freq, duration_s=0.8)
        rows.append(
            {
                "clip_id": clip_id,
                "source": source,
                "split": "dev",
                "audio": f"audio/{wav.name}",
                "wav_sha256": _sha(wav.read_bytes()),
                "text": "один два три",
            }
        )
    manifest = root / "profiles_dev.jsonl"
    _write_jsonl(manifest, rows)
    return {"root": root, "manifest": manifest}


@pytest.mark.skipif(
    not os.environ.get("EXTENDED_AUDIO_NISQA_DIR"),
    reason="EXTENDED_AUDIO_NISQA_DIR is not set",
)
def test_real_cli_measure_f0_nisqa_and_compare(tmp_path: Path) -> None:
    nisqa_dir = Path(os.environ["EXTENDED_AUDIO_NISQA_DIR"])
    profiles = _make_real_profiles(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("OMP_NUM_THREADS", "4")
    current_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + current_path if current_path else "")

    def _run_cli(argv: list[str]) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "mita.eval.extended", *argv],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.returncode == 0, proc.stderr

    run_dirs: list[Path] = []
    for variant, freq in (("base", 220.0), ("cand", 230.0)):
        inputs = _make_real_inputs(tmp_path, variant, 1234, freq)
        out = tmp_path / "measured" / variant
        argv = measure_argv(
            inputs,
            out,
            "--f0",
            "--nisqa-dir",
            str(nisqa_dir),
            write=True,
            manifest_paths=[profiles["manifest"]],
            audio_root=profiles["root"],
        )
        _run_cli(argv)
        run_doc = json.loads((out / "run.json").read_text(encoding="utf-8"))
        rows = _read_jsonl(out / "measurements.jsonl")
        assert len(rows) == 1
        row = rows[0]
        metric_keys = run_doc["audio_metrics"]["metric_keys"]
        assert set(row["metrics"]) == set(metric_keys)
        assert row["metrics"]["duration_s"] == pytest.approx(1.0, abs=0.05)
        assert row["metrics"]["f0_median_hz"] is not None
        assert 185.0 <= row["metrics"]["f0_median_hz"] <= 275.0
        assert row["metrics"]["nisqa_mos"] is not None
        assert not any(item.startswith(("error:nisqa:", "unavailable:nisqa:")) for item in row["errors"])
        assert any(item.startswith("unavailable:speaker:") for item in row["errors"])
        assert row["error_kinds"]["error"] == 0
        assert row["error_kinds"]["unavailable"] >= 1
        assert sum(row["error_kinds"].values()) == len(row["errors"])
        assert row["speech_rate_wps"] == pytest.approx(2.0, abs=0.1)
        assert row["speech_rate_hyp_wps"] == pytest.approx(2.0, abs=0.1)
        assert run_doc["summary"]["speech_rate"]["wps"]["mean"] is not None
        assert run_doc["summary"]["audio"]["metrics"]["nisqa_mos"]["n"] == 1
        assert run_doc["summary"]["audio"]["metrics"]["speaker_drift_window_count"]["mean"] is None
        profiles_doc = json.loads((out / "profiles.json").read_text(encoding="utf-8"))
        assert profiles_doc["groups"]["game"]["status"] == "ok"
        assert profiles_doc["groups"]["teacher"]["status"] == "ok"
        assert profiles_doc["groups"]["game"]["embedding_status"] == "unavailable"
        assert profiles_doc["groups"]["teacher"]["embedding_status"] == "unavailable"
        assert profiles_doc["groups"]["game"]["metrics"]["f0_median_hz"]["n"] == 1
        assert profiles_doc["groups"]["game"]["metrics"]["f0_median_hz"]["mean"] is not None
        assert "pause_ratio" in profiles_doc["groups"]["game"]["metrics"]
        assert "rms_dbfs" in profiles_doc["groups"]["game"]["metrics"]
        assert profiles_doc["groups"]["game"]["derived_metrics"]["speech_rate_wps"]["n"] == 1
        assert profiles_doc["groups"]["game"]["derived_metrics"]["speech_rate_cps"]["n"] == 1
        assert profiles_doc["signature"] == run_doc["profiles"]["signature"]
        run_dirs.append(out)

    cmp_out = tmp_path / "comparison"
    _run_cli(_compare_argv(run_dirs, cmp_out, write=True))
    doc = json.loads((cmp_out / "comparison.json").read_text(encoding="utf-8"))
    assert doc["comparability"]["status"] == "ok"
    paired = doc["comparisons"]["cand"]["paired"]["metrics"]
    assert paired["audio.f0_median_hz"]["n"] == 1
    assert paired["audio.f0_median_hz"]["delta_mean"] is not None
    assert paired["audio.nisqa_mos"]["n"] == 1
    assert paired["audio.nisqa_mos"]["delta_mean"] is not None
    assert paired["speech_rate_wps"]["n"] == 1
    assert paired["audio.duration_s"]["n"] == 1
    assert paired["profile_distance.game"]["n"] == 0
    assert paired["profile_distance.game"]["missing"] == 1
    assert paired["profile_distance.game"]["delta_mean"] is None
    assert doc["variants"]["base"]["embedding_consistency"]["between_phrases"]["overall"]["status"] == "not_available"
    base_acoustic = doc["variants"]["base"]["summary_by_seed"]["1234"]["profile_acoustic"]
    assert base_acoustic["game"]["status"] == "ok"
    assert base_acoustic["game"]["metrics"]["f0_median_hz"]["profile_mean"] is not None
    assert base_acoustic["game"]["metrics"]["f0_median_hz"]["variant_mean"] is not None
    assert base_acoustic["game"]["metrics"]["f0_median_hz"]["difference"] is not None
    assert base_acoustic["game"]["metrics"]["pause_ratio"]["profile_mean"] is not None
    assert base_acoustic["game"]["derived_metrics"]["speech_rate_wps"]["profile_mean"] is not None
    assert base_acoustic["game"]["derived_metrics"]["speech_rate_wps"]["difference"] is not None
    assert doc["profile_distributions"]["game"]["metrics"]["f0_median_hz"]["n"] == 1
    report = (cmp_out / "report.md").read_text(encoding="utf-8")
    assert "No single score or ranking is computed" in report
    assert "Profile distributions" in report
    assert "Acoustic differences to profiles" in report
    assert "N/A" in report


@pytest.mark.skipif(
    not os.environ.get("EXTENDED_AUDIO_SPEAKER_DIR"),
    reason="EXTENDED_AUDIO_SPEAKER_DIR is not set",
)
def test_real_cli_speaker_embeddings_drift_profile_distance(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    speaker_dir = Path(os.environ["EXTENDED_AUDIO_SPEAKER_DIR"])
    base_root = Path(os.environ.get("EXTENDED_AUDIO_EVAL_V2_BASE", str(speaker_dir.parent.parent)))
    source_wav = Path(
        os.environ.get("EXTENDED_AUDIO_SPEAKER_WAV", str(base_root / "speaker_cpu_check" / "synth_speaker_6s.wav"))
    )
    if not source_wav.is_file():
        pytest.skip(f"synthetic speaker WAV not found: {source_wav}")
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("OMP_NUM_THREADS", "4")
    current_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + current_path if current_path else "")

    def _run_cli(argv: list[str]) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "mita.eval.extended", *argv],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.returncode == 0, proc.stderr

    profile_root = tmp_path / "speaker_profiles"
    profile_audio = profile_root / "audio"
    profile_audio.mkdir(parents=True, exist_ok=True)
    profile_rows = []
    wav_bytes = source_wav.read_bytes()
    for source, clip_id in (("game", "g1"), ("teacher", "t1")):
        wav = profile_audio / f"{source}_{clip_id}.wav"
        wav.write_bytes(wav_bytes)
        profile_rows.append(
            {
                "clip_id": clip_id,
                "source": source,
                "split": "dev",
                "audio": f"audio/{wav.name}",
                "wav_sha256": _sha(wav_bytes),
                "text": "один два три",
            }
        )
    profile_manifest = profile_root / "profiles_dev.jsonl"
    _write_jsonl(profile_manifest, profile_rows)

    run_dirs: list[Path] = []
    for variant in ("base", "cand"):
        inputs = make_run_inputs(tmp_path, variant, seed=1234, ids=("p01", "p02"))
        audio_dir: Path = inputs["audio_dir"]
        meta = json.loads((audio_dir / "generation_meta.json").read_text(encoding="utf-8"))
        for entry in meta["per_phrase"]:
            wav_path = audio_dir / f"{entry['id']}.wav"
            wav_path.write_bytes(wav_bytes)
            entry["wav_sha256"] = _sha(wav_bytes)
            entry["wav_bytes"] = len(wav_bytes)
        _write_json(audio_dir / "generation_meta.json", meta)
        result = inputs["result"]
        result["generation"] = meta
        _write_json(inputs["result_path"], result)
        out = tmp_path / "measured" / variant
        argv = measure_argv(
            inputs,
            out,
            "--speaker-dir",
            str(speaker_dir),
            write=True,
            manifest_paths=[profile_manifest],
            audio_root=profile_root,
        )
        _run_cli(argv)
        run_doc = json.loads((out / "run.json").read_text(encoding="utf-8"))
        assert run_doc["embeddings"]["present"] is True
        assert run_doc["embeddings"]["ids"] == ["p01", "p02"]
        assert run_doc["embeddings"]["dim"] and run_doc["embeddings"]["dim"] > 0
        assert run_doc["embeddings"]["normalized"] is True
        assert (out / "embeddings.npy").is_file()
        rows = _read_jsonl(out / "measurements.jsonl")
        assert len(rows) == 2
        for row in rows:
            assert row["embedding_present"] is True
            assert row["metrics"]["speaker_drift_window_count"] is not None
            assert row["metrics"]["speaker_drift_window_count"] > 0
            assert row["metrics"]["speaker_drift_mean_adjacent_cos"] is not None
            assert row["metrics"]["speaker_drift_min_to_full_cos"] is not None
            assert not any(
                item.startswith(("error:speaker:", "unavailable:speaker:")) for item in row["errors"]
            )
        profiles_doc = json.loads((out / "profiles.json").read_text(encoding="utf-8"))
        for source in ("game", "teacher"):
            group = profiles_doc["groups"][source]
            assert group["status"] == "ok"
            assert group["embedding_status"] == "ok"
            assert group["centroid"] is not None
            assert len(group["centroid"]) == run_doc["embeddings"]["dim"]
        run_dirs.append(out)

    cmp_out = tmp_path / "comparison"
    _run_cli(_compare_argv(run_dirs, cmp_out, write=True))
    doc = json.loads((cmp_out / "comparison.json").read_text(encoding="utf-8"))
    base_info = doc["variants"]["base"]
    assert base_info["embedding_consistency"]["between_phrases"]["per_seed"]["1234"]["status"] == "ok"
    assert base_info["embedding_consistency"]["between_phrases"]["per_seed"]["1234"]["n_pairs"] == 1
    assert base_info["embedding_consistency"]["between_phrases"]["per_seed"]["1234"]["mean"] == pytest.approx(
        1.0, abs=1e-3
    )
    assert base_info["embedding_consistency"]["between_seeds"]["status"] == "insufficient"
    base_profile = base_info["summary_by_seed"]["1234"]["profile_distances"]
    assert base_profile["game"]["status"] == "ok"
    assert base_profile["game"]["n"] == 2
    assert base_profile["game"]["mean_distance"] is not None
    assert base_profile["teacher"]["n"] == 2
    paired = doc["comparisons"]["cand"]["paired"]["metrics"]
    assert paired["profile_distance.game"]["n"] == 2
    assert paired["profile_distance.game"]["delta_mean"] is not None
    assert paired["profile_cosine.game"]["n"] == 2
    assert doc["comparability"]["status"] == "ok"


# ---------------------------------------------------------------------------
# evaluation identity linkage in measure/compare


def _attach_result_identity(inputs: dict[str, Any], identity: Any) -> None:
    result = json.loads(inputs["result_path"].read_text(encoding="utf-8"))
    result["evaluation_identity"] = identity
    _write_json(inputs["result_path"], result)
    inputs["result"] = result


def _make_identity_inputs(
    tmp_path: Path,
    variant: str,
    *,
    seed: int = 1234,
    model: str = "k2-fsa/OmniVoice",
    lora_adapter: str | None = None,
    meta_extra: dict[str, Any] | None = None,
    with_identity: bool = True,
    identity_override: Any = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if lora_adapter is not None:
        extra = {
            "adapter_sha256": (meta_extra or {}).get("adapter_sha256", "a" * 64),
            "adapter_path_resolved": str(Path(lora_adapter).resolve()),
            "adapter_bytes": 123,
        }
        if meta_extra:
            extra.update(meta_extra)
    else:
        extra = dict(meta_extra or {})
    inputs = make_run_inputs(
        tmp_path,
        variant,
        seed=seed,
        model=model,
        lora_adapter=lora_adapter,
        meta_extra=extra or None,
    )
    identity = None
    if with_identity:
        identity = identity_override
        if identity is None:
            identity = eid.resolve_evaluation_identity(inputs["meta"])
        _attach_result_identity(inputs, identity)
    return inputs, identity


def test_measure_validates_and_copies_evaluation_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_audio(monkeypatch)
    inputs, identity = _make_identity_inputs(
        tmp_path, "v1", lora_adapter="/adapters/v1"
    )
    assert identity is not None
    assert identity["kind"] == eid.KIND_CHECKPOINT
    # dry-run validates too and writes nothing
    dry = tmp_path / "measured" / "dry"
    rc = extended.main(measure_argv(inputs, dry))
    assert rc == 0
    assert not dry.exists()
    out = tmp_path / "measured" / "v1"
    rc = extended.main(measure_argv(inputs, out, write=True))
    assert rc == 0
    run_doc = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run_doc["evaluation_identity"] == identity
    assert run_doc["inputs"]["result"]["path"] == str(inputs["result_path"])
    assert run_doc["outputs"] == ["run.json", "measurements.jsonl", "profiles.json"]


def test_measure_omits_evaluation_identity_for_legacy_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_audio(monkeypatch)
    inputs, identity = _make_identity_inputs(tmp_path, "legacy", with_identity=False)
    assert identity is None
    out = tmp_path / "measured" / "legacy"
    rc = extended.main(measure_argv(inputs, out, write=True))
    assert rc == 0
    run_doc = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert "evaluation_identity" not in run_doc


@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        ("malformed", "evaluation_identity is invalid"),
        ("bad_schema", "evaluation_identity is invalid"),
        ("contradictory", "contradicts result.generation"),
        ("no_generation", "cannot be verified"),
    ],
)
def test_measure_rejects_invalid_identity_before_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    write: bool,
    mutate: str,
    needle: str,
) -> None:
    inputs, identity = _make_identity_inputs(tmp_path, "v1", lora_adapter="/adapters/v1")
    result = json.loads(inputs["result_path"].read_text(encoding="utf-8"))
    if mutate == "malformed":
        result["evaluation_identity"] = ["not", "an", "object"]
    elif mutate == "bad_schema":
        broken = json.loads(json.dumps(identity))
        broken["adapter"]["sha256"] = "short"
        result["evaluation_identity"] = broken
    elif mutate == "contradictory":
        broken = json.loads(json.dumps(identity))
        broken["adapter"]["sha256"] = "b" * 64
        result["evaluation_identity"] = broken
    else:
        result.pop("generation")
    _write_json(inputs["result_path"], result)
    out = tmp_path / "measured" / "bad"
    rc = extended.main(measure_argv(inputs, out, write=write))
    assert rc == 2
    assert needle in capsys.readouterr().err
    assert not out.exists()


def test_compare_identity_linkage_ok_same_identity_across_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    install_fake_audio(monkeypatch)
    run_dirs: list[Path] = []
    for variant in ("base", "cand"):
        for seed in (1234, 2345):
            inputs, identity = _make_identity_inputs(
                tmp_path, variant, seed=seed, lora_adapter=f"/adapters/{variant}"
            )
            out = tmp_path / "measured" / f"{variant}_{seed}"
            rc = extended.main(measure_argv(inputs, out, write=True))
            assert rc == 0, capsys.readouterr().err
            run_dirs.append(out)
    out = tmp_path / "cmp_identity_ok"
    rc = extended.main(_compare_argv(run_dirs, out, baseline="base", write=True))
    assert rc == 0, capsys.readouterr().err
    doc = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert doc["identity_linkage"]["status"] == "ok"
    assert doc["identity_linkage"]["available"] is True
    assert doc["identity_linkage"]["complete"] is True
    assert doc["identity_linkage"]["consistent"] is True
    assert doc["identity_linkage"]["weights_consistent"] is True
    for variant in ("base", "cand"):
        info = doc["identity_linkage"]["variants"][variant]
        assert info["status"] == "ok"
        assert info["n_runs"] == 2
        assert info["missing"] == []
        assert info["linkage_drift"] == []
        assert doc["variants"][variant]["identity_linkage"] == info
        assert all(run["evaluation_identity"]["kind"] == "checkpoint" for run in info["runs"])
    # identity presence/absence never changes strict comparability semantics
    assert doc["comparability"]["status"] == "ok"
    assert doc["comparability"]["strict"] is True
    assert doc["comparability"]["not_strict_reasons"] == []
    checks = {item["name"]: item["status"] for item in doc["comparability"]["checks"]}
    assert checks["model_adapter_identity_within_variant"] == "verified"
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "## Evaluation identity linkage" in report
    assert "Overall linkage status: `ok`" in report
    assert "checkpoint" in report


def test_compare_identity_linkage_missing_is_unavailable_and_strict_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    install_fake_audio(monkeypatch)
    run_dirs: list[Path] = []
    for seed in (1234, 2345):
        inputs, _ = _make_identity_inputs(tmp_path, "base", seed=seed, with_identity=False)
        out = tmp_path / "measured" / f"base_{seed}"
        rc = extended.main(measure_argv(inputs, out, write=True))
        assert rc == 0, capsys.readouterr().err
        run_dirs.append(out)
    out = tmp_path / "cmp_identity_missing"
    rc = extended.main(_compare_argv(run_dirs, out, baseline="base", write=True))
    assert rc == 0, capsys.readouterr().err
    doc = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    linkage = doc["identity_linkage"]
    assert linkage["status"] == "unavailable"
    assert linkage["available"] is False
    assert linkage["complete"] is False
    assert linkage["consistent"] is True
    assert linkage["weights_consistent"] is True
    info = linkage["variants"]["base"]
    assert info["status"] == "unavailable"
    assert len(info["missing"]) == 2
    assert info["conflicts"] == []
    assert info["linkage_drift"] == []
    comp = doc["comparability"]
    assert comp["status"] == "ok"
    assert comp["strict"] is True
    assert comp["not_strict_reasons"] == []
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "## Evaluation identity linkage" in report
    assert "evaluation identity unavailable" in report
    assert "NOT STRICT" not in report


def test_compare_identity_linkage_partial_is_reported_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    install_fake_audio(monkeypatch)
    model_dir = tmp_path / "external_model"
    model_dir.mkdir()
    model_path = str(model_dir.resolve())
    run_dirs: list[Path] = []
    for seed in (1234, 2345):
        inputs, identity = _make_identity_inputs(
            tmp_path,
            "base",
            seed=seed,
            model=model_path,
            meta_extra={"model_sha256": "1" * 64, "model_bytes": 1000},
            with_identity=(seed == 1234),
        )
        if seed == 1234:
            assert identity is not None and identity["kind"] == eid.KIND_STANDALONE
        out = tmp_path / "measured" / f"base_{seed}"
        rc = extended.main(measure_argv(inputs, out, write=True))
        assert rc == 0, capsys.readouterr().err
        run_dirs.append(out)
    out = tmp_path / "cmp_identity_partial"
    rc = extended.main(_compare_argv(run_dirs, out, baseline="base", write=True))
    assert rc == 0, capsys.readouterr().err
    doc = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    linkage = doc["identity_linkage"]
    assert linkage["status"] == "partial"
    assert linkage["available"] is True
    assert linkage["complete"] is False
    info = linkage["variants"]["base"]
    assert info["status"] == "partial"
    assert len(info["missing"]) == 1
    assert info["missing"][0]["seed"] == 2345
    assert doc["comparability"]["status"] == "ok"
    assert doc["comparability"]["strict"] is True
    assert doc["comparability"]["not_strict_reasons"] == []
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "Overall linkage status: `partial`" in report


def test_compare_identity_linkage_manifest_drift_is_reported_not_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    install_fake_audio(monkeypatch)
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    build_id = "20261226T000208Z-drift"
    model_path = str(paths.builds_root() / build_id / "models")
    base_identity = {
        "schema_version": eid.SCHEMA_VERSION,
        "kind": eid.KIND_BUILD,
        "build_id": build_id,
        "build_manifest_sha256": "a" * 64,
        "build_status": "complete",
        "payload": {"model": "models/model.safetensors"},
    }
    run_dirs: list[Path] = []
    for seed, manifest_sha in ((1234, "a" * 64), (2345, "b" * 64)):
        identity = {**base_identity, "build_manifest_sha256": manifest_sha}
        inputs, _ = _make_identity_inputs(
            tmp_path,
            "base",
            seed=seed,
            model=model_path,
            meta_extra={"model_sha256": "1" * 64, "model_bytes": 1000},
            identity_override=identity,
        )
        out = tmp_path / "measured" / f"base_{seed}"
        rc = extended.main(measure_argv(inputs, out, write=True))
        assert rc == 0, capsys.readouterr().err
        run_dirs.append(out)
    out = tmp_path / "cmp_identity_drift"
    rc = extended.main(_compare_argv(run_dirs, out, baseline="base", write=True))
    assert rc == 0, capsys.readouterr().err
    doc = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    linkage = doc["identity_linkage"]
    assert linkage["status"] == "drift"
    assert linkage["weights_consistent"] is True
    assert linkage["consistent"] is False
    info = linkage["variants"]["base"]
    assert info["status"] == "drift"
    assert info["weights_consistent"] is True
    assert len(info["linkage_drift"]) == 1
    assert info["linkage_drift"][0]["code"] == "build_manifest_changed"
    assert info["conflicts"] == []
    assert info["missing"] == []
    assert doc["comparability"]["status"] == "ok"
    assert doc["comparability"]["strict"] is True
    assert doc["comparability"]["not_strict_reasons"] == []
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "LINKAGE DRIFT" in report
    assert "build_manifest_changed" in report
    assert "Overall linkage status: `drift`" in report


def test_compare_identity_linkage_conflict_fails_before_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    install_fake_audio(monkeypatch)
    run_dirs: list[Path] = []
    for seed in (1234, 2345):
        inputs, _ = _make_identity_inputs(
            tmp_path, "base", seed=seed, lora_adapter="/adapters/base"
        )
        out = tmp_path / "measured" / f"base_{seed}"
        rc = extended.main(measure_argv(inputs, out, write=True))
        assert rc == 0, capsys.readouterr().err
        run_dirs.append(out)
    run_doc_path = run_dirs[1] / "run.json"
    run_doc = json.loads(run_doc_path.read_text(encoding="utf-8"))
    assert run_doc["evaluation_identity"]["adapter"]["sha256"] == "a" * 64
    run_doc["evaluation_identity"]["adapter"]["sha256"] = "b" * 64
    _write_json(run_doc_path, run_doc)
    out = tmp_path / "cmp_identity_conflict"
    rc = extended.main(_compare_argv(run_dirs, out, baseline="base", write=True))
    assert rc == 2
    err = capsys.readouterr().err
    assert "evaluation identity conflict" in err
    assert "identity_generation_contradiction" in err
    assert not out.exists()
