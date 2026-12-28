r"""OpenAI-compatible HTTP TTS server for the current Mita full model (bfloat16, CUDA).

``--model`` defaults to the current build full model dir from
``artifacts/releases/current.json`` (``artifacts/models/<build-id>/models``).

Run from the repo root with the vendored OmniVoice environment::

    vendor/OmniVoice/.venv/Scripts/python.exe -m mita.runtime.openai_server \
        --model artifacts/models/<build-id>/models --host 127.0.0.1 --port 8080 --device cuda:0

Endpoints:
    - ``GET /health`` -> ``{"status": "ok"}``
    - ``GET /v1/models`` -> one model, id ``mita``
    - ``POST /v1/audio/speech`` -> OpenAI speech JSON in, audio bytes out

Example::

    curl -X POST http://127.0.0.1:8080/v1/audio/speech \
        -H "Content-Type: application/json" \
        -d '{"input":"Привет. Я Мита.","language":"ru","instructions":"mita","seed":1234,"response_format":"wav"}' \
        -o out.wav

Notes:
    - Single-voice model: ``voice`` is accepted and ignored; ``instructions`` defaults to ``mita``.
    - ``response_format``: mp3 (default), wav, flac, opus, pcm (raw s16le 24 kHz mono); aac is rejected.
    - ``duration`` requests one exact-length single-pass generation (chunking disabled, speed ignored),
      but vendor post-processing adds ``pad_duration=0.1`` s per side, so the returned audio is
      roughly ``duration + 0.2`` s (e.g. ``duration=1.0`` yields ~1.2 s).
    - This is a local server without authentication; any ``Authorization`` header is accepted and ignored.
    - One model instance is loaded and freed on shutdown; generation is serialized with a lock.
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi import FastAPI, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mita import paths  # noqa: E402

ROOT = paths.repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omnivoice.models import omnivoice as om  # noqa: E402
from omnivoice.utils.common import fix_random_seed  # noqa: E402

from mita.runtime.openai_protocol import (  # noqa: E402
    AUDIO_CONTENT_TYPES,
    CHUNKING_DISABLED_THRESHOLD,
    DEFAULT_CHUNK_DURATION,
    INSTRUCT_DEFAULT,
    MODEL_ID,
    ApiError,
    SpeechParams,
    error_response_body,
    parse_request_body,
    parse_speech_request,
)
from mita.runtime.run_mita_bf16 import verify_llm_bf16  # noqa: E402
from mita.runtime.runtime import free_model, load_model, patch_instruct  # noqa: E402

logger = logging.getLogger(__name__)
_STARTED_AT = int(time.time())


def encode_audio(audio: np.ndarray, sampling_rate: int, response_format: str) -> tuple[bytes, str]:
    """Encode mono float32 audio as the requested format; returns (body, media_type)."""
    if response_format == "pcm":
        clipped = np.clip(audio, -1.0, 1.0)
        samples = np.rint(clipped * 32767.0).astype("<i2")
        return samples.tobytes(), AUDIO_CONTENT_TYPES["pcm"]

    buffer = io.BytesIO()
    if response_format == "wav":
        sf.write(buffer, audio, sampling_rate, format="WAV", subtype="PCM_16")
    elif response_format == "mp3":
        sf.write(buffer, audio, sampling_rate, format="MP3", subtype="MPEG_LAYER_III")
    elif response_format == "flac":
        sf.write(buffer, audio, sampling_rate, format="FLAC", subtype="PCM_16")
    elif response_format == "opus":
        sf.write(buffer, audio, sampling_rate, format="OGG", subtype="OPUS")
    else:
        raise ValueError(f"unsupported response_format: {response_format!r}")
    return buffer.getvalue(), AUDIO_CONTENT_TYPES[response_format]


class SpeechService:
    """Owns the single loaded model and serializes generation with a lock."""

    def __init__(self, model: Any, sampling_rate: int) -> None:
        self._model = model
        self.sampling_rate = sampling_rate
        self._lock = threading.Lock()

    def close(self) -> None:
        """Drop the model reference and release CUDA memory (idempotent)."""
        if self._model is None:
            return
        self._model = None
        # The model is unreachable now; free_model(None) only runs gc + cuda.empty_cache.
        free_model(None)

    def _validate_instructions(self, params: SpeechParams) -> None:
        """Validate ``instructions`` against the vendor whitelist before generation.

        Mirrors vendor ``_preprocess_all`` (``use_zh`` comes from the target text). The shared
        whitelist keeps its startup semantics: only ``mita`` was patched in once.
        """
        use_zh = bool(params.input and om._ZH_RE.search(params.input))
        try:
            om._resolve_instruct(params.instructions, use_zh=use_zh)
        except ValueError as exc:
            raise ApiError(400, str(exc), "invalid_request_error", "instructions") from exc

    def synthesize(self, params: SpeechParams) -> tuple[bytes, str]:
        """Generate speech and encode it; raises ApiError with the OpenAI error mapping."""
        self._validate_instructions(params)
        try:
            audio = self._generate(params)
        except ApiError:
            raise
        except Exception as exc:
            # Any ValueError escaping model.generate() is a runtime failure, not a bad request.
            raise ApiError(502, f"speech synthesis failed: {exc}", "server_error") from exc
        try:
            return encode_audio(audio, self.sampling_rate, params.response_format)
        except Exception as exc:
            raise ApiError(502, f"audio encoding failed: {exc}", "server_error") from exc

    def _generate(self, params: SpeechParams) -> np.ndarray:
        chunk_duration = params.chunk_duration if params.chunk_duration > 0 else DEFAULT_CHUNK_DURATION
        chunk_threshold = params.chunk_threshold
        if params.duration is not None or params.chunk_duration <= 0:
            # duration: single-pass synthesis (overrides speed and chunking); chunk_duration <= 0
            # disables chunking too. Keep chunk_duration > 0 because _generate_chunked divides by
            # it if the threshold were ever crossed. Vendor post-processing still adds
            # pad_duration=0.1 s per side (fade_and_pad_audio), so duration=1.0 returns ~1.2 s.
            chunk_threshold = CHUNKING_DISABLED_THRESHOLD
        speed = None if params.duration is not None else params.speed

        with self._lock:
            model = self._model
            if model is None:
                raise ApiError(502, "model is not loaded", "server_error")
            if params.seed is not None:
                fix_random_seed(params.seed)
            audios = model.generate(
                text=[params.input],
                language=params.language,
                instruct=params.instructions,
                duration=params.duration,
                speed=speed,
                num_step=params.num_step,
                guidance_scale=params.guidance_scale,
                t_shift=params.t_shift,
                layer_penalty_factor=params.layer_penalty_factor,
                position_temperature=params.position_temperature,
                class_temperature=params.class_temperature,
                denoise=params.denoise,
                preprocess_prompt=params.preprocess_prompt,
                postprocess_output=True,
                audio_chunk_duration=chunk_duration,
                audio_chunk_threshold=chunk_threshold,
            )

        # Generated audio is 1-D (T,), mono.
        return np.asarray(audios[0], dtype=np.float32).reshape(-1)


def _error_response(error: ApiError) -> Response:
    """Render an ApiError as the OpenAI error envelope, safe for any message string."""
    return Response(
        content=error_response_body(error),
        status_code=error.status_code,
        media_type="application/json",
    )


def create_app(service: SpeechService) -> FastAPI:
    """Build the FastAPI app bound to ``service``."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        service.close()

    app = FastAPI(title="Mita OpenAI-compatible TTS", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": MODEL_ID,
                    "object": "model",
                    "created": _STARTED_AT,
                    "owned_by": "local",
                }
            ],
        }

    @app.post("/v1/audio/speech")
    async def create_speech(request: Request) -> Response:
        try:
            params = parse_speech_request(parse_request_body(await request.body()))
            data, media_type = await run_in_threadpool(service.synthesize, params)
        except ApiError as exc:
            return _error_response(exc)
        except Exception as exc:
            logger.exception("unhandled error in /v1/audio/speech")
            return _error_response(ApiError(502, f"speech synthesis failed: {exc}", "server_error"))
        return Response(content=data, media_type=media_type)

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OpenAI-compatible HTTP TTS server for Mita in bfloat16.")
    parser.add_argument(
        "--model",
        default=None,
        help="Model directory; relative paths resolve against the repo root "
        "(default: current build full model dir from artifacts/releases/current.json).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import torch
    import uvicorn

    args = parse_args(argv)
    if args.model is None:
        model_dir = paths.current_full_model_dir().resolve()
    else:
        model_dir = Path(args.model)
        if not model_dir.is_absolute():
            model_dir = (ROOT / model_dir).resolve()
    if not model_dir.is_dir():
        sys.exit(f"model dir not found: {model_dir}")

    patch_instruct(INSTRUCT_DEFAULT)
    model = load_model(model=str(model_dir), device=args.device, dtype=torch.bfloat16)
    try:
        llm_dtype, dtype_detail = verify_llm_bf16(model)
    except Exception:
        free_model(model)
        raise

    sampling_rate = int(model.sampling_rate)
    print(dtype_detail, flush=True)
    print(f"model dir: {model_dir}", flush=True)
    print(f"dtype: {llm_dtype} | sampling rate: {sampling_rate} | device: {args.device}", flush=True)

    service = SpeechService(model, sampling_rate)
    del model  # the service is now the sole owner; close() frees it
    app = create_app(service)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        service.close()


if __name__ == "__main__":
    main()
