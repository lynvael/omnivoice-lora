"""Stdlib-only OpenAI-compatible speech protocol for the Mita HTTP server.

Holds the pure request validation, error-envelope rendering and JSON body parsing so
the rules are testable in the lite project venv (see ``tests/test_openai_server.py``).
FastAPI, numpy, soundfile and torch stay in ``mita.runtime.openai_server``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

MODEL_ID = "mita"
INSTRUCT_DEFAULT = "mita"
DEFAULT_LANGUAGE = "ru"
DEFAULT_RESPONSE_FORMAT = "mp3"
DEFAULT_NUM_STEP = 64
MIN_NUM_STEP = 1
MAX_NUM_STEP = 256
DEFAULT_SPEED = 1.0
MIN_SPEED = 0.25
MAX_SPEED = 4.0
DEFAULT_GUIDANCE_SCALE = 2.0
DEFAULT_T_SHIFT = 0.1
DEFAULT_LAYER_PENALTY_FACTOR = 5.0
DEFAULT_POSITION_TEMPERATURE = 5.0
DEFAULT_CLASS_TEMPERATURE = 0.0
DEFAULT_DENOISE = True
DEFAULT_PREPROCESS_PROMPT = True
DEFAULT_POSTPROC = True
MAX_DURATION_SECONDS = 300.0
DEFAULT_CHUNK_DURATION = 15.0
DEFAULT_CHUNK_THRESHOLD = 30.0
MAX_CHUNK_SECONDS = 3600.0
# A threshold far above any reachable target length keeps get_indices() on the single-pass path.
CHUNKING_DISABLED_THRESHOLD = 1e9
# fix_random_seed() feeds numpy.random.seed(), which requires 0 <= seed < 2**32.
MAX_SEED = 2**32 - 1

# response_format -> HTTP Content-Type (mp3 is the OpenAI API default; wav etc. are extras)
AUDIO_CONTENT_TYPES: dict[str, str] = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "flac": "audio/flac",
    "opus": "audio/ogg",
    "pcm": "audio/pcm",
}
SUPPORTED_FORMATS = ", ".join(AUDIO_CONTENT_TYPES)
_MISSING = object()


class ApiError(Exception):
    """An error that maps onto the OpenAI error JSON envelope."""

    def __init__(
        self,
        status_code: int,
        message: str,
        error_type: str = "invalid_request_error",
        param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.param = param

    def payload(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": self.param,
                "code": None,
            }
        }


def error_response_body(error: ApiError) -> bytes:
    """Serialize an error envelope as UTF-8 JSON that is safe for any message string.

    ``ensure_ascii=True`` escapes lone surrogates (e.g. from a JSON ``\\ud800`` escape)
    instead of letting Starlette's UTF-8 encoding of the response raise.
    """
    return json.dumps(error.payload(), ensure_ascii=True, allow_nan=False).encode("utf-8")


def _invalid(param: str | None, message: str) -> ApiError:
    return ApiError(400, message, "invalid_request_error", param)


def _reject_surrogates(value: str, name: str) -> str:
    """Reject lone UTF-16 surrogates, which cannot be encoded as UTF-8."""
    if any("\ud800" <= ch <= "\udfff" for ch in value):
        raise _invalid(name, f"'{name}' must not contain lone surrogates")
    return value


@dataclass(frozen=True)
class SpeechParams:
    """Validated fields of one ``/v1/audio/speech`` request."""

    input: str
    language: str
    instructions: str
    seed: int | None
    response_format: str
    speed: float
    duration: float | None
    num_step: int
    guidance_scale: float
    t_shift: float
    layer_penalty_factor: float
    position_temperature: float
    class_temperature: float
    denoise: bool
    preprocess_prompt: bool
    chunk_duration: float
    chunk_threshold: float


def _string_field(payload: dict[str, Any], name: str, default: str | None) -> str | None:
    value = payload.get(name, _MISSING)
    if value is _MISSING or value is None:
        return default
    if not isinstance(value, str):
        raise _invalid(name, f"'{name}' must be a string")
    return _reject_surrogates(value, name)


def _bool_field(payload: dict[str, Any], name: str, default: bool) -> bool:
    value = payload.get(name, _MISSING)
    if value is _MISSING:
        return default
    if not isinstance(value, bool):
        raise _invalid(name, f"'{name}' must be a boolean")
    return value


def _number_field(
    payload: dict[str, Any],
    name: str,
    default: float | None,
    *,
    minimum: float | None = None,
    exclusive_minimum: bool = False,
    maximum: float | None = None,
) -> float | None:
    value = payload.get(name, _MISSING)
    if value is _MISSING:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _invalid(name, f"'{name}' must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise _invalid(name, f"'{name}' must be a finite number") from None
    if not math.isfinite(number):
        raise _invalid(name, f"'{name}' must be a finite number")
    if minimum is not None:
        if exclusive_minimum and number <= minimum:
            raise _invalid(name, f"'{name}' must be > {minimum:g}")
        if not exclusive_minimum and number < minimum:
            raise _invalid(name, f"'{name}' must be >= {minimum:g}")
    if maximum is not None and number > maximum:
        raise _invalid(name, f"'{name}' must be <= {maximum:g}")
    return number


def _step_count(payload: dict[str, Any]) -> int:
    raw_num_step = payload.get("num_step", _MISSING)
    raw_steps = payload.get("steps", _MISSING)

    def parse(name: str, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise _invalid(name, f"'{name}' must be an integer")
        if not MIN_NUM_STEP <= value <= MAX_NUM_STEP:
            raise _invalid(name, f"'{name}' must be between {MIN_NUM_STEP} and {MAX_NUM_STEP}")
        return value

    if raw_num_step is not _MISSING and raw_steps is not _MISSING:
        num_step = parse("num_step", raw_num_step)
        steps = parse("steps", raw_steps)
        if num_step != steps:
            raise _invalid("steps", f"'num_step' ({num_step}) and 'steps' ({steps}) conflict; pass one value")
        return num_step
    if raw_num_step is not _MISSING:
        return parse("num_step", raw_num_step)
    if raw_steps is not _MISSING:
        return parse("steps", raw_steps)
    return DEFAULT_NUM_STEP


def _seed_field(payload: dict[str, Any]) -> int | None:
    value = payload.get("seed", _MISSING)
    if value is _MISSING:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise _invalid("seed", "'seed' must be an integer")
    if not 0 <= value <= MAX_SEED:
        raise _invalid("seed", f"'seed' must be between 0 and {MAX_SEED}")
    return value


def parse_speech_request(payload: dict[str, Any]) -> SpeechParams:
    """Validate an OpenAI-style speech JSON payload; unknown fields are ignored."""
    input_value = payload.get("input")
    if not isinstance(input_value, str) or not input_value.strip():
        raise _invalid("input", "'input' must be a non-empty string")
    _reject_surrogates(input_value, "input")

    language_raw = _string_field(payload, "language", DEFAULT_LANGUAGE)
    assert language_raw is not None
    language = language_raw.strip()
    if not language:
        raise _invalid("language", "'language' must be a non-empty string")

    voice = payload.get("voice", _MISSING)
    if voice is not _MISSING and voice is not None:
        if not isinstance(voice, str):
            raise _invalid("voice", "'voice' must be a string")
        _reject_surrogates(voice, "voice")

    instructions_raw = _string_field(payload, "instructions", INSTRUCT_DEFAULT)
    assert instructions_raw is not None
    instructions = instructions_raw.strip() or INSTRUCT_DEFAULT

    seed = _seed_field(payload)

    response_format_raw = _string_field(payload, "response_format", DEFAULT_RESPONSE_FORMAT)
    assert response_format_raw is not None
    response_format = response_format_raw.strip().lower()
    if response_format == "aac":
        raise _invalid("response_format", f"'aac' is not supported; supported formats: {SUPPORTED_FORMATS}")
    if response_format not in AUDIO_CONTENT_TYPES:
        raise _invalid(
            "response_format",
            f"unsupported response_format {response_format_raw!r}; supported formats: {SUPPORTED_FORMATS}",
        )

    speed = _number_field(payload, "speed", DEFAULT_SPEED, minimum=MIN_SPEED, maximum=MAX_SPEED)
    assert speed is not None
    duration = _number_field(
        payload,
        "duration",
        None,
        minimum=0.0,
        exclusive_minimum=True,
        maximum=MAX_DURATION_SECONDS,
    )
    num_step = _step_count(payload)
    guidance_scale = _number_field(payload, "guidance_scale", DEFAULT_GUIDANCE_SCALE, minimum=0.0)
    assert guidance_scale is not None
    t_shift = _number_field(payload, "t_shift", DEFAULT_T_SHIFT, minimum=0.0, exclusive_minimum=True)
    assert t_shift is not None
    layer_penalty_factor = _number_field(payload, "layer_penalty_factor", DEFAULT_LAYER_PENALTY_FACTOR, minimum=0.0)
    assert layer_penalty_factor is not None
    position_temperature = _number_field(payload, "position_temperature", DEFAULT_POSITION_TEMPERATURE, minimum=0.0)
    assert position_temperature is not None
    class_temperature = _number_field(payload, "class_temperature", DEFAULT_CLASS_TEMPERATURE, minimum=0.0)
    assert class_temperature is not None
    denoise = _bool_field(payload, "denoise", DEFAULT_DENOISE)
    preprocess_prompt = _bool_field(payload, "preprocess_prompt", DEFAULT_PREPROCESS_PROMPT)
    postproc = _bool_field(payload, "postproc", DEFAULT_POSTPROC)
    if not postproc:
        raise _invalid("postproc", "'postproc': false is not supported; the server always post-processes output")
    chunk_duration = _number_field(payload, "chunk_duration", DEFAULT_CHUNK_DURATION, maximum=MAX_CHUNK_SECONDS)
    assert chunk_duration is not None
    chunk_threshold = _number_field(
        payload,
        "chunk_threshold",
        DEFAULT_CHUNK_THRESHOLD,
        minimum=0.0,
        exclusive_minimum=True,
        maximum=MAX_CHUNK_SECONDS,
    )
    assert chunk_threshold is not None

    return SpeechParams(
        input=input_value,
        language=language,
        instructions=instructions,
        seed=seed,
        response_format=response_format,
        speed=speed,
        duration=duration,
        num_step=num_step,
        guidance_scale=guidance_scale,
        t_shift=t_shift,
        layer_penalty_factor=layer_penalty_factor,
        position_temperature=position_temperature,
        class_temperature=class_temperature,
        denoise=denoise,
        preprocess_prompt=preprocess_prompt,
        chunk_duration=chunk_duration,
        chunk_threshold=chunk_threshold,
    )


def parse_request_body(raw: bytes | str) -> dict[str, Any]:
    """Parse a JSON request body into an object; invalid/deeply nested input -> 400 ApiError."""
    try:
        payload = json.loads(raw)
    except RecursionError as exc:
        raise _invalid(None, "request body must be valid JSON: nesting is too deep") from exc
    except ValueError as exc:  # JSONDecodeError, UnicodeDecodeError
        raise _invalid(None, f"request body must be valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise _invalid(None, "request body must be a JSON object")
    return payload
