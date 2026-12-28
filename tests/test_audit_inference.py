"""Offline tests for the audit inference suite and factor plan (no GPU)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mita import paths
from mita.audit import __main__ as audit_main
from mita.audit.cases import inference_v1
from mita.audit.schema import DEFECT_CODES, VERDICTS, json_dumps_pretty
from mita.audit.suites import common as suite_common
from mita.audit.suites import inference as inference_suite
from mita.audit.workers import omnivoice_tts

REPO_ROOT = Path(__file__).resolve().parents[1]
VENDOR_PYTHON = REPO_ROOT / "vendor" / "OmniVoice" / ".venv" / "Scripts" / "python.exe"
OFFLINE_ENV_VARS = (
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_HUB_DISABLE_TELEMETRY",
    "PYTHONDONTWRITEBYTECODE",
)
NETBLOCK_SITECUSTOMIZE = '''\
import builtins
import json
import os
import pathlib
import socket

_net_marker = os.environ.get("NETBLOCK_MARKER")
_env_marker = os.environ.get("ENV_IMPORT_MARKER")


def _blocked(*args, **kwargs):
    if _net_marker:
        pathlib.Path(_net_marker).write_text("network-attempted", encoding="utf-8")
    raise OSError("network access blocked by test")


socket.socket.connect = _blocked
socket.socket.connect_ex = _blocked
socket.create_connection = _blocked
socket.getaddrinfo = _blocked

if _env_marker:
    _orig_import = builtins.__import__
    _written = set()

    def _watching_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".", 1)[0]
        if root in {"torch", "transformers", "omnivoice"} and not _written:
            _written.add(root)
            values = {
                key: os.environ.get(key)
                for key in (
                    "HF_HUB_OFFLINE",
                    "TRANSFORMERS_OFFLINE",
                    "HF_HUB_DISABLE_TELEMETRY",
                    "PYTHONDONTWRITEBYTECODE",
                )
            }
            pathlib.Path(_env_marker).write_text(json.dumps(values), encoding="utf-8")
        return _orig_import(name, globals, locals, fromlist, level)

    builtins.__import__ = _watching_import
'''


def _strict_json_loads(line: str) -> Any:
    def reject(constant: str) -> Any:
        raise ValueError(f"non-finite JSON constant: {constant}")

    return json.loads(line, parse_constant=reject)


def _run_offline_worker(argv: list[str], stdin: bytes, tmp_path: Path) -> subprocess.CompletedProcess[bytes]:
    site_dir = tmp_path / "netblock_site"
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "sitecustomize.py").write_text(NETBLOCK_SITECUSTOMIZE, encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([str(site_dir), str(REPO_ROOT)])
    env["NETBLOCK_MARKER"] = str(tmp_path / "network_attempted.marker")
    env["ENV_IMPORT_MARKER"] = str(tmp_path / "env_import.json")
    for name in OFFLINE_ENV_VARS:
        env.pop(name, None)
    return subprocess.run(
        argv,
        input=stdin,
        capture_output=True,
        cwd=str(REPO_ROOT),
        env=env,
        timeout=240,
        check=False,
    )


def _fake_tts(requests: list[dict[str, Any]], audio_dir: Path, params: dict[str, Any]) -> dict[str, Any]:
    responses: dict[str, dict[str, Any]] = {}
    for request in requests:
        filename = f"{request['id']}.wav"
        data = b"RIFF" + request["text"].encode("utf-8")
        (audio_dir / filename).write_bytes(data)
        responses[request["id"]] = {
            "id": request["id"],
            "status": "ok",
            "wav": filename,
            "wav_sha256": hashlib.sha256(data).hexdigest(),
            "wav_bytes": len(data),
            "wav_subtype": "FLOAT",
            "sample_rate": 24000,
            "samples": 240,
            "duration_s": 0.01,
            "rms": 0.1,
            "peak": 0.2,
            "wall_s": 0.02,
            "parameters": {"input": request["text"], "seed": params["seed"]},
            "runtime": {"torch": "stub", "cuda_device": "stub-gpu"},
            "cuda_peak_allocated_mb": 123.4,
            "cuda_peak_reserved_mb": 200.0,
        }
    return {"responses": responses, "error": None, "returncode": 0, "stderr_tail": "", "parse_errors": []}


@pytest.fixture
def fake_model_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "fake_models"
    (root / "audio_tokenizer").mkdir(parents=True)
    (root / "model.safetensors").write_bytes(b"fake-model")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "audio_tokenizer" / "model.safetensors").write_bytes(b"fake-tokenizer")

    def fake_resolve(value: Any, root_dir: Any = None) -> Path:
        if str(value) == "models":
            return root
        return Path(value)

    monkeypatch.setattr(inference_suite, "resolve_repo_path", fake_resolve)
    monkeypatch.setattr(inference_suite.paths, "current_full_model_dir", lambda: root)
    return root


def test_resolve_model_path_maps_models_token_to_current_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = tmp_path / "artifacts" / "models" / "build-x" / "models"
    monkeypatch.setattr(paths, "current_full_model_dir", lambda: current)
    assert suite_common.resolve_model_path("models") == current
    custom = tmp_path / "custom_model"
    assert suite_common.resolve_model_path(str(custom)) == custom.resolve()


def _two_phrase_file(tmp_path: Path) -> Path:
    path = tmp_path / "phrases.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"case_id": "t1", "text": "Ага, понятно.", "category": "short"}, ensure_ascii=False),
                json.dumps({"case_id": "t2", "text": "Ой! Да ладно?", "category": "interjection"}, ensure_ascii=False),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_inference_plan_uses_current_full_model_dir(
    tmp_path: Path, fake_model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = inference_suite.build_inference_plan(runs_dir_override=tmp_path / "runs")
    assert plan["baseline"]["model_path"] == "models"
    assert plan["model_dir_exists"] is True
    assert plan["model_dir"].endswith("fake_models")


def test_inference_phrases_valid_and_cover_categories() -> None:
    phrases = inference_v1.builtin_phrases()
    inference_v1.validate_phrases(phrases)
    assert 8 <= len(phrases) <= 12
    assert len({row["case_id"] for row in phrases}) == len(phrases)
    categories = {row["category"] for row in phrases}
    assert {
        "short",
        "interjection",
        "question",
        "consonant_clusters",
        "emotional",
        "numbers_names",
        "numbers",
        "long",
        "neutral",
    } <= categories
    assert len(inference_v1.LONG_PHRASE_TEXT) > 600

    with pytest.raises(ValueError):
        inference_v1.validate_phrases([{"case_id": "a", "text": "x", "category": "short"},
                                       {"case_id": "a", "text": "y", "category": "short"}])
    with pytest.raises(ValueError):
        inference_v1.validate_phrases([{"case_id": "a", "text": "  ", "category": "short"}])
    with pytest.raises(ValueError):
        inference_v1.validate_phrases([{"case_id": "a", "text": "x", "category": "unknown"}])
    with pytest.raises(ValueError):
        inference_v1.validate_phrases([{"case_id": "../a", "text": "x", "category": "short"}])


def test_load_phrases_file_accepts_id_alias(tmp_path: Path) -> None:
    path = _two_phrase_file(tmp_path)
    raw = path.read_text(encoding="utf-8").replace('"case_id": "t1"', '"id": "t1"')
    path.write_text(raw, encoding="utf-8")
    rows = inference_v1.load_phrases_file(path)
    assert [row["case_id"] for row in rows] == ["t1", "t2"]


def test_plan_schema_factors_and_pending_decisions() -> None:
    plan = inference_v1.build_plan()
    inference_v1.validate_plan(plan)
    assert plan["plan_id"] == "inference-plan-v1"
    assert plan["dataset_id"] == "inference-v1"
    baseline = plan["baseline"]
    assert baseline["model_label"] == "r16-2400"
    assert baseline["dtype"] == "bfloat16"
    assert baseline["mode"] == "instruct"
    assert baseline["instruct"] == "mita"
    assert baseline["language"] == "ru"
    assert baseline["num_step"] == 64
    assert baseline["guidance_scale"] == 2.0
    assert baseline["t_shift"] == 0.1
    assert baseline["seed"] == 1234
    assert [factor["factor"] for factor in plan["factors"]] == [
        "model",
        "num_step",
        "guidance_scale",
        "seed",
        "dtype",
        "mode",
        "runtime",
    ]
    factor_map = {factor["factor"]: factor for factor in plan["factors"]}
    assert [v["value"] for v in factor_map["num_step"]["variants"]] == [16, 32, 48, 64]
    assert [v["value"] for v in factor_map["guidance_scale"]["variants"]] == [1.5, 2.0, 2.5]
    assert len(factor_map["seed"]["variants"]) >= 2
    clone_variant = next(v for v in factor_map["mode"]["variants"] if v["value"] == "clone")
    assert clone_variant["v1_0_status"] == "pending_decision"
    pending_ids = {item["id"] for item in plan["pending_decisions"]}
    assert "clone_reference" in pending_ids
    assert "manual_listening" in pending_ids
    assert all(item["status"] == "pending" for item in plan["pending_decisions"])
    factor_names = {"model", "num_step", "guidance_scale", "seed", "dtype", "mode", "runtime"}
    for comparison in plan["comparisons"]:
        assert comparison["factor"] not in comparison["hold_constant"]
        assert set(comparison["hold_constant"]) == factor_names - {comparison["factor"]}
    serialized = json_dumps_pretty(plan)
    assert json.loads(serialized)["plan_id"] == "inference-plan-v1"


def test_listening_template_row_uses_audit_vocabulary() -> None:
    row = inference_v1.listening_template_row("inf-01", "audio/inf-01.wav")
    assert row["case_id"] == "inf-01"
    assert row["wav"] == "audio/inf-01.wav"
    assert row["verdict"] is None
    assert row["defects"] == []
    assert set(row["verdict_options"]) == set(VERDICTS)
    assert set(row["defect_codes"]) == set(DEFECT_CODES)


def test_inference_cli_dry_run_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fake_model_dir: Path
) -> None:
    runs_dir = tmp_path / "runs"
    code = audit_main.main(["inference", "--runs-dir", str(runs_dir)])
    out = capsys.readouterr().out
    assert code == 0
    assert "Inference suite" in out
    assert "DRY RUN: nothing written" in out
    assert "num_step: 16[planned]" in out
    assert not runs_dir.exists()
    assert audit_main.main(["inference", "--runs-dir", str(runs_dir), "--yes", "--dry-run"]) == 1
    assert not runs_dir.exists()


def test_inference_run_yes_writes_baseline_artifacts(tmp_path: Path, fake_model_dir: Path) -> None:
    runs_dir = tmp_path / "runs"
    calls: list[dict[str, Any]] = []

    def fake_tts(requests: list[dict[str, Any]], audio_dir: Path, params: dict[str, Any]) -> dict[str, Any]:
        calls.append({"requests": requests, "audio_dir": audio_dir, "params": params})
        return _fake_tts(requests, audio_dir, params)

    result = inference_suite.run_inference(
        runs_dir_override=runs_dir,
        tts_runner=fake_tts,
    )
    assert result["status"] == "complete"
    assert result["run_id"].endswith("-inference")
    assert result["phrases_count"] == 12
    assert result["generations_ok"] == 12
    assert len(calls) == 1
    assert calls[0]["params"]["seed"] == 1234
    assert calls[0]["params"]["model_path"] == "models"
    assert [r["id"] for r in calls[0]["requests"]] == [p["case_id"] for p in inference_v1.builtin_phrases()]

    run_dir = result["run_dir"]
    suite_dir = result["suite_dir"]
    assert suite_dir == run_dir / "inference"
    for relative in (
        "run.json",
        "inference/phrases.jsonl",
        "inference/plan.json",
        "inference/generations.jsonl",
        "inference/listening.jsonl",
        "inference/settings.json",
    ):
        assert (run_dir / relative).is_file(), relative
    assert len(list((suite_dir / "audio").glob("*.wav"))) == 12
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["suite"] == "inference" and meta["status"] == "complete"
    plan = json.loads((suite_dir / "plan.json").read_text(encoding="utf-8"))
    inference_v1.validate_plan(plan)
    settings = json.loads((suite_dir / "settings.json").read_text(encoding="utf-8"))
    assert settings["baseline"]["seed"] == 1234
    assert settings["baseline"]["dtype"] == "bfloat16"
    assert settings["baseline"]["mode"] == "instruct"
    assert settings["model"]["label"] == "r16-2400"
    assert "model.safetensors" in settings["model"]["files"]
    assert settings["model"]["files"]["model.safetensors"]["exists"] is True
    assert len(settings["model"]["files"]["model.safetensors"]["sha256"]) == 64
    assert settings["worker"]["runtime"]["torch"] == "stub"
    assert settings["summary"]["ok"] == 12
    assert settings["summary"]["max_cuda_peak_allocated_mb"] == 123.4
    assert any("listening.jsonl" in step for step in settings["manual_steps"])

    generations = [
        json.loads(line) for line in (suite_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(generations) == 12
    first = generations[0]
    assert first["status"] == "ok"
    assert first["seed"] == 1234
    assert first["wav"].startswith("audio/") and first["wav_sha256"]
    assert first["parameters"]["num_step"] == 64
    assert first["parameters"]["guidance_scale"] == 2.0
    assert first["parameters"]["t_shift"] == 0.1
    assert first["parameters"]["instruct"] == "mita"
    assert first["parameters"]["language"] == "ru"
    assert isinstance(first["parameters"]["model_path"], str) and first["parameters"]["model_path"]
    listening = [
        json.loads(line) for line in (suite_dir / "listening.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(listening) == 12
    assert all(row["verdict"] is None and row["defects"] == [] for row in listening)

    with pytest.raises(inference_suite.InferenceError, match="refusing to overwrite"):
        inference_suite.run_inference(out_dir=run_dir, tts_runner=fake_tts)


def test_inference_attach_and_no_overwrite(tmp_path: Path, fake_model_dir: Path) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "core_run"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text('{"run_id": "core_run"}\n', encoding="utf-8")
    before = (run_dir / "run.json").read_bytes()
    result = inference_suite.run_inference(
        phrases_path=_two_phrase_file(tmp_path),
        runs_dir_override=runs_dir,
        run_id="core_run",
        tts_runner=_fake_tts,
    )
    assert result["suite_dir"] == run_dir / "inference"
    assert result["standalone"] is False
    assert (run_dir / "inference" / "generations.jsonl").is_file()
    assert (run_dir / "run.json").read_bytes() == before
    with pytest.raises(inference_suite.InferenceError, match="refusing to overwrite"):
        inference_suite.run_inference(
            phrases_path=_two_phrase_file(tmp_path),
            runs_dir_override=runs_dir,
            run_id="core_run",
            tts_runner=_fake_tts,
        )
    with pytest.raises(inference_suite.InferenceError):
        inference_suite.run_inference(
            runs_dir_override=runs_dir,
            run_id="does_not_exist",
            tts_runner=_fake_tts,
        )


def test_inference_worker_errors_produce_partial_status(tmp_path: Path, fake_model_dir: Path) -> None:
    def failing_tts(requests: list[dict[str, Any]], audio_dir: Path, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "responses": {},
            "error": "worker exited with code 1",
            "returncode": 1,
            "stderr_tail": "load_failed",
            "parse_errors": [],
        }

    result = inference_suite.run_inference(
        phrases_path=_two_phrase_file(tmp_path),
        runs_dir_override=tmp_path / "runs",
        tts_runner=failing_tts,
    )
    assert result["status"] == "partial"
    assert result["generations_ok"] == 0
    rows = [
        json.loads(line)
        for line in (result["suite_dir"] / "generations.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(row["status"] == "error" and row["code"] == "missing_response" for row in rows)
    listing = (result["suite_dir"] / "listening.jsonl").read_text(encoding="utf-8")
    assert listing == ""
    assert result["issues"]


def test_inference_wav_verification(tmp_path: Path, fake_model_dir: Path) -> None:
    def fake_bad(
        requests: list[dict[str, Any]],
        audio_dir: Path,
        params: dict[str, Any],
        mode: str,
    ) -> dict[str, Any]:
        responses: dict[str, dict[str, Any]] = {}
        for request in requests:
            filename = f"{request['id']}.wav"
            if mode == "hash":
                (audio_dir / filename).write_bytes(b"wrong bytes")
            responses[request["id"]] = {
                "id": request["id"],
                "status": "ok",
                "wav": filename,
                "wav_sha256": "b" * 64,
                "wav_bytes": 4,
                "sample_rate": 24000,
                "duration_s": 0.01,
                "wall_s": 0.01,
            }
        return {"responses": responses, "error": None, "returncode": 0, "stderr_tail": "", "parse_errors": []}

    result_missing = inference_suite.run_inference(
        phrases_path=_two_phrase_file(tmp_path),
        runs_dir_override=tmp_path / "runs1",
        tts_runner=lambda reqs, audio_dir, params: fake_bad(reqs, audio_dir, params, "missing"),
    )
    assert result_missing["status"] == "partial"
    rows = [
        json.loads(line)
        for line in (result_missing["suite_dir"] / "generations.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(row["status"] == "error" and row["code"] == "wav_missing" for row in rows)

    result_hash = inference_suite.run_inference(
        phrases_path=_two_phrase_file(tmp_path),
        runs_dir_override=tmp_path / "runs2",
        tts_runner=lambda reqs, audio_dir, params: fake_bad(reqs, audio_dir, params, "hash"),
    )
    assert result_hash["status"] == "partial"
    rows = [
        json.loads(line)
        for line in (result_hash["suite_dir"] / "generations.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(row["status"] == "error" and row["code"] == "wav_hash_mismatch" for row in rows)


# --------------------------------------------------------------------------- #
#  TTS worker strict JSON, non-finite audio and offline guarantees (no GPU)
# --------------------------------------------------------------------------- #

def test_tts_worker_write_json_is_strict_and_sanitizes_nonfinite() -> None:
    buffer = io.BytesIO()
    omnivoice_tts._write_json(
        buffer,
        {
            "id": "x",
            "status": "ok",
            "rms": float("nan"),
            "peak": float("inf"),
            "nested": {"value": -float("inf"), "list": [1.5, float("nan")]},
        },
    )
    parsed = _strict_json_loads(buffer.getvalue().decode("utf-8"))
    assert parsed["rms"] is None
    assert parsed["peak"] is None
    assert parsed["nested"]["value"] is None
    assert parsed["nested"]["list"] == [1.5, None]


def test_tts_worker_nonfinite_audio_is_not_written(tmp_path: Path) -> None:
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    written: list[Path] = []

    def wav_writer(path: Path, array: Any, sample_rate: int) -> None:
        written.append(path)
        path.write_bytes(b"RIFFfake")

    with pytest.raises(omnivoice_tts.NonFiniteAudioError) as excinfo:
        omnivoice_tts.build_audio_response(
            request_id="bad",
            audio=np.array([0.1, np.nan, np.inf, -0.2], dtype=np.float32),
            audio_dir=audio_dir,
            sampling_rate=24000,
            parameters={"input": "x", "seed": 1234},
            runtime_info={"torch": "stub"},
            wall_s=0.1,
            wav_writer=wav_writer,
        )
    assert excinfo.value.samples == 4
    assert excinfo.value.non_finite_samples == 2
    assert written == []
    assert not (audio_dir / "bad.wav").exists()
    assert list(audio_dir.iterdir()) == []
    serialized = {
        "id": "bad",
        "status": "error",
        "code": "non_finite_audio",
        "message": str(excinfo.value),
    }
    buffer = io.BytesIO()
    omnivoice_tts._write_json(buffer, serialized)
    parsed = _strict_json_loads(buffer.getvalue().decode("utf-8"))
    assert parsed["status"] == "error"
    assert parsed["code"] == "non_finite_audio"

    response = omnivoice_tts.build_audio_response(
        request_id="good",
        audio=np.array([0.0, 0.5, -0.25], dtype=np.float32),
        audio_dir=audio_dir,
        sampling_rate=24000,
        parameters={"input": "x", "seed": 1234},
        runtime_info={"torch": "stub"},
        wall_s=0.1,
        wav_writer=wav_writer,
    )
    assert response["status"] == "ok"
    assert response["samples"] == 3
    assert response["rms"] > 0 and response["peak"] == 0.5
    assert written == [audio_dir / "good.wav"]
    assert (audio_dir / "good.wav").is_file()
    buffer = io.BytesIO()
    omnivoice_tts._write_json(buffer, response)
    parsed = _strict_json_loads(buffer.getvalue().decode("utf-8"))
    assert parsed["wav"] == "good.wav"
    assert parsed["wav_sha256"] == hashlib.sha256(b"RIFFfake").hexdigest()


def test_tts_worker_enforces_offline_env_before_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in OFFLINE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    omnivoice_tts._enforce_offline_env()
    for name in OFFLINE_ENV_VARS:
        assert os.environ[name] == "1"
    assert sys.dont_write_bytecode is True


@pytest.mark.skipif(not VENDOR_PYTHON.is_file(), reason="vendor OmniVoice venv is not available")
def test_tts_worker_offline_netblock_and_env_at_import(tmp_path: Path) -> None:
    missing_model = tmp_path / "missing_model"
    result = _run_offline_worker(
        [
            str(VENDOR_PYTHON),
            "-B",
            "-m",
            "mita.audit.workers.omnivoice_tts",
            "--model",
            str(missing_model),
            "--audio-dir",
            str(tmp_path / "audio"),
            "--device",
            "cpu",
            "--dtype",
            "bfloat16",
        ],
        b'{"id":"t1","text":"privet"}\n',
        tmp_path,
    )
    stderr = result.stderr.decode("utf-8", errors="replace")
    assert result.returncode == 0, stderr[-2000:]
    assert not (tmp_path / "network_attempted.marker").exists(), "TTS worker attempted network access"
    env_marker = tmp_path / "env_import.json"
    assert env_marker.is_file(), f"third-party import hook did not fire: {stderr[-1000:]}"
    assert json.loads(env_marker.read_text(encoding="utf-8")) == {name: "1" for name in OFFLINE_ENV_VARS}
    lines = [line for line in result.stdout.decode("utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    payload = _strict_json_loads(lines[0])
    assert payload["id"] == "t1"
    assert payload["status"] == "not_run"
    assert payload["code"] == "model_missing"
    assert not (tmp_path / "audio").exists()
