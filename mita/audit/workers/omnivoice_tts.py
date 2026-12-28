"""Offline OmniVoice TTS worker for the inference baseline (runs in vendor OmniVoice venv).

The worker loads one model, then answers JSONL requests on stdin/stdout. Each valid
request runs the production HTTP server generation path:

    payload built from CLI flags + request text
    -> mita.runtime.openai_protocol.parse_speech_request
    -> mita.runtime.openai_server.SpeechService._validate_instructions / _generate
    -> float32 waveform saved as uncompressed IEEE-float WAV (lossless vs model output)

Request line (stdin):
    {"id": "inf-01", "text": "..."}

Response line (stdout):
    {"id": "...", "status": "ok", "wav": "inf-01.wav", ...}
    {"id": "...", "status": "error", "code": "...", "message": "..."}

Diagnostics go to stderr only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections.abc import Callable
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mita import paths  # noqa: E402

ROOT = paths.repo_root()
SUPPORTED_DTYPES = {"bfloat16": "bfloat16", "float16": "float16", "float32": "float32"}
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class WorkerError(Exception):
    """Structured worker-level failure."""


class NonFiniteAudioError(ValueError):
    """Generated audio contains NaN/Inf; no WAV is written for it."""

    def __init__(self, samples: int, non_finite_samples: int) -> None:
        super().__init__(
            f"generated audio contains {non_finite_samples} non-finite samples out of {samples}; "
            "wav was not written"
        )
        self.samples = samples
        self.non_finite_samples = non_finite_samples


def _enforce_offline_env() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True


def _json_safe(value: Any) -> Any:
    """Recursively convert to strict JSON types; non-finite floats become null."""
    if value is None or isinstance(value, bool) or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


def _write_json(stream: Any, payload: dict[str, Any]) -> None:
    line = json.dumps(_json_safe(payload), ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    stream.write(line.encode("utf-8"))
    stream.flush()


def parse_request_line(raw_line: bytes) -> dict[str, Any]:
    """Parse one stdin line into a request or an error payload."""
    try:
        text = raw_line.decode("utf-8")
    except UnicodeDecodeError as exc:
        return {"error": {"id": None, "status": "error", "code": "invalid_utf8", "message": str(exc)}}
    stripped = text.strip()
    if not stripped:
        return {}
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return {"error": {"id": None, "status": "error", "code": "invalid_json", "message": str(exc)}}
    if not isinstance(obj, dict):
        return {
            "error": {
                "id": None,
                "status": "error",
                "code": "invalid_request",
                "message": "request must be an object",
            }
        }
    request_id = obj.get("id")
    if not isinstance(request_id, str) or not request_id or not _SAFE_ID_RE.fullmatch(request_id):
        return {
            "error": {
                "id": request_id if isinstance(request_id, str) else None,
                "status": "error",
                "code": "invalid_id",
                "message": "request 'id' must be a safe non-empty identifier",
            }
        }
    text_value = obj.get("text")
    if not isinstance(text_value, str) or not text_value.strip():
        return {
            "error": {
                "id": request_id,
                "status": "error",
                "code": "invalid_text",
                "message": "request 'text' must be a non-empty string",
            }
        }
    return {"id": request_id, "text": text_value}


def build_payload(args: argparse.Namespace, text: str) -> dict[str, Any]:
    """Build the /v1/audio/speech JSON payload from CLI baseline parameters."""
    payload: dict[str, Any] = {
        "input": text,
        "language": args.language,
        "instructions": args.instruct,
        "seed": args.seed,
        "num_step": args.num_step,
        "guidance_scale": args.guidance_scale,
        "t_shift": args.t_shift,
        "speed": args.speed,
        "layer_penalty_factor": args.layer_penalty_factor,
        "position_temperature": args.position_temperature,
        "class_temperature": args.class_temperature,
        "denoise": args.denoise,
        "preprocess_prompt": args.preprocess_prompt,
        "response_format": "wav",
        "chunk_duration": args.chunk_duration,
        "chunk_threshold": args.chunk_threshold,
    }
    # The /v1/audio/speech protocol accepts 'duration' only as a number; omit it when unset.
    if args.duration is not None:
        payload["duration"] = args.duration
    return payload


def prepare_audio(audio: Any) -> tuple[Any, dict[str, Any]]:
    """Validate audio finiteness before any WAV is written and compute safe metrics."""
    import numpy as np

    audio_array = np.asarray(audio, dtype=np.float32).reshape(-1)
    samples = int(audio_array.size)
    non_finite = int(np.count_nonzero(~np.isfinite(audio_array))) if samples else 0
    if non_finite:
        raise NonFiniteAudioError(samples, non_finite)
    if samples:
        rms = float(np.sqrt(np.mean(np.square(audio_array, dtype=np.float64))))
        peak = float(np.max(np.abs(audio_array)))
    else:
        rms = 0.0
        peak = 0.0
    if not (math.isfinite(rms) and math.isfinite(peak)):
        raise NonFiniteAudioError(samples, samples)
    return audio_array, {"samples": samples, "rms": rms, "peak": peak}


def build_audio_response(
    *,
    request_id: str,
    audio: Any,
    audio_dir: Path,
    sampling_rate: int,
    parameters: dict[str, Any],
    runtime_info: dict[str, Any],
    wall_s: float,
    wav_writer: Callable[[Path, Any, int], None],
    cuda_peak_allocated_mb: float | None = None,
    cuda_peak_reserved_mb: float | None = None,
) -> dict[str, Any]:
    """Validate audio, write the WAV through ``wav_writer`` and build the JSON-safe response."""
    audio_array, metrics = prepare_audio(audio)
    wav_path = Path(audio_dir) / f"{request_id}.wav"
    if wav_path.exists():
        raise FileExistsError(f"refusing to overwrite existing wav: {wav_path}")
    wav_writer(wav_path, audio_array, sampling_rate)
    data = wav_path.read_bytes()
    return {
        "id": request_id,
        "status": "ok",
        "wav": wav_path.name,
        "wav_sha256": hashlib.sha256(data).hexdigest(),
        "wav_bytes": len(data),
        "wav_subtype": "FLOAT",
        "sample_rate": int(sampling_rate),
        "samples": metrics["samples"],
        "duration_s": round(metrics["samples"] / sampling_rate, 4) if sampling_rate else None,
        "rms": round(metrics["rms"], 6),
        "peak": round(metrics["peak"], 6),
        "wall_s": wall_s,
        "parameters": parameters,
        "runtime": runtime_info,
        "cuda_peak_allocated_mb": cuda_peak_allocated_mb,
        "cuda_peak_reserved_mb": cuda_peak_reserved_mb,
    }


def _resolve_model_dir(value: str) -> Path:
    if value == "models":
        return paths.current_full_model_dir()
    return Path(value).expanduser().resolve()


def _llm_dtype_summary(model: Any) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for param in model.llm.parameters():
        if param.is_floating_point():
            key = str(param.dtype)
            counts[key] = counts.get(key, 0) + param.numel()
    return {"dtype_counts": counts, "total_floating_params": sum(counts.values())}


def _load_model(args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    import torch

    from mita.runtime.run_mita_bf16 import verify_llm_bf16
    from mita.runtime.runtime import load_model, patch_instruct

    patch_instruct(args.instruct)
    dtype = getattr(torch, SUPPORTED_DTYPES[args.dtype])
    model_dir = _resolve_model_dir(args.model)
    if not model_dir.is_dir():
        raise WorkerError(f"model dir not found: {model_dir}")
    t0 = time.time()
    model = load_model(device=args.device, dtype=dtype, model=str(model_dir))
    load_s = round(time.time() - t0, 2)
    detail = None
    if args.dtype == "bfloat16":
        _llm_dtype, detail = verify_llm_bf16(model)
    info: dict[str, Any] = {
        "model_dir": str(model_dir),
        "dtype": args.dtype,
        "device": args.device,
        "load_s": load_s,
        "llm_dtype_summary": _llm_dtype_summary(model),
        "llm_dtype_detail": detail,
    }
    if torch.cuda.is_available() and str(args.device).startswith("cuda"):
        info["cuda_device"] = torch.cuda.get_device_name(0)
        info["cuda_allocated_after_load_mb"] = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    return model, info


def _run(
    args: argparse.Namespace,
    requests: list[dict[str, Any] | None],
    responses: dict[int, dict[str, Any]],
) -> None:
    import soundfile as sf
    import torch
    import transformers

    from mita.runtime.openai_protocol import parse_speech_request
    from mita.runtime.openai_server import SpeechService

    try:
        model, model_info = _load_model(args)
    except Exception as exc:
        status = "not_run" if isinstance(exc, WorkerError) else "error"
        code = "model_missing" if isinstance(exc, WorkerError) else "load_failed"
        message = str(exc) if isinstance(exc, WorkerError) else f"{type(exc).__name__}: {exc}"
        print(f"omnivoice_tts: model unavailable ({code}): {message}", file=sys.stderr)
        for index, request in enumerate(requests):
            if request is None:
                continue
            responses[index] = {
                "id": request["id"],
                "status": status,
                "code": code,
                "message": message,
            }
        return

    audio_dir = Path(args.audio_dir).expanduser().resolve()
    audio_dir.mkdir(parents=True, exist_ok=True)
    sampling_rate = int(model.sampling_rate)
    service = SpeechService(model, sampling_rate)
    del model
    runtime_info = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": sys.version.split()[0],
        **model_info,
    }
    try:
        for index, request in enumerate(requests):
            if request is None:
                continue
            request_id = request["id"]
            try:
                payload = build_payload(args, request["text"])
                params = parse_speech_request(payload)
                service._validate_instructions(params)
                t0 = time.time()
                audio = service._generate(params)
                wall_s = round(time.time() - t0, 2)
                cuda_peak_mb = None
                cuda_reserved_mb = None
                if torch.cuda.is_available() and str(args.device).startswith("cuda"):
                    torch.cuda.synchronize()
                    cuda_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                    cuda_reserved_mb = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
                responses[index] = build_audio_response(
                    request_id=request_id,
                    audio=audio,
                    audio_dir=audio_dir,
                    sampling_rate=sampling_rate,
                    parameters=asdict(params),
                    runtime_info=runtime_info,
                    wall_s=wall_s,
                    wav_writer=lambda path, array, sr: sf.write(
                        str(path), array, sr, format="WAV", subtype="FLOAT"
                    ),
                    cuda_peak_allocated_mb=cuda_peak_mb,
                    cuda_peak_reserved_mb=cuda_reserved_mb,
                )
            except NonFiniteAudioError as exc:
                message = str(exc)
                print(f"omnivoice_tts: request {request_id!r} produced non-finite audio: {message}", file=sys.stderr)
                responses[index] = {
                    "id": request_id,
                    "status": "error",
                    "code": "non_finite_audio",
                    "message": message,
                    "samples": exc.samples,
                    "non_finite_samples": exc.non_finite_samples,
                }
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                print(f"omnivoice_tts: request {request_id!r} failed: {message}", file=sys.stderr)
                responses[index] = {
                    "id": request_id,
                    "status": "error",
                    "code": "generate_failed",
                    "message": message,
                }
    finally:
        service.close()


def run_worker(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline OmniVoice TTS worker (JSONL stdin/stdout).")
    parser.add_argument(
        "--model", required=True, help="local model dir ('models' resolves to the current build full model dir)"
    )
    parser.add_argument("--audio-dir", required=True, help="directory for generated WAV files")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16", choices=sorted(SUPPORTED_DTYPES))
    parser.add_argument("--instruct", default="mita")
    parser.add_argument("--language", default="ru")
    parser.add_argument("--num-step", type=int, default=64)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--t-shift", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--layer-penalty-factor", type=float, default=5.0)
    parser.add_argument("--position-temperature", type=float, default=5.0)
    parser.add_argument("--class-temperature", type=float, default=0.0)
    parser.add_argument("--chunk-duration", type=float, default=15.0)
    parser.add_argument("--chunk-threshold", type=float, default=30.0)
    parser.add_argument("--denoise", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--preprocess-prompt", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    _enforce_offline_env()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    # item list preserves stdin order; None marks malformed/empty lines
    items: list[dict[str, Any] | None] = []
    responses: dict[int, dict[str, Any]] = {}
    requests: list[dict[str, Any] | None] = []
    for raw_line in sys.stdin.buffer:
        parsed = parse_request_line(raw_line)
        if not parsed:
            continue
        index = len(items)
        if "error" in parsed:
            items.append(None)
            requests.append(None)
            responses[index] = parsed["error"]
            continue
        request = {"id": parsed["id"], "text": parsed["text"]}
        items.append(request)
        requests.append(request)

    with redirect_stdout(sys.stderr):
        _run(args, requests, responses)

    out = sys.stdout.buffer
    for index in range(len(items)):
        _write_json(out, responses.get(index, {"status": "error", "code": "missing_response", "id": None}))
    return 0


def main(argv: list[str] | None = None) -> int:
    return run_worker(argv)


if __name__ == "__main__":
    raise SystemExit(main())
