"""Offline protocol tests for the OpenAI-compatible Mita TTS server.

Runs in the lite project venv: only stdlib + pytest (no FastAPI/numpy/torch).
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from mita.runtime import openai_protocol as proto


def _invalid(payload: dict[str, Any]) -> proto.ApiError:
    with pytest.raises(proto.ApiError) as info:
        proto.parse_speech_request(payload)
    err = info.value
    assert err.status_code == 400
    assert err.error_type == "invalid_request_error"
    return err


def test_defaults_and_format_constants() -> None:
    params = proto.parse_speech_request({"input": "Привет."})
    assert params == proto.SpeechParams(
        input="Привет.",
        language="ru",
        instructions="mita",
        seed=None,
        response_format="mp3",
        speed=1.0,
        duration=None,
        num_step=64,
        guidance_scale=2.0,
        t_shift=0.1,
        layer_penalty_factor=5.0,
        position_temperature=5.0,
        class_temperature=0.0,
        denoise=True,
        preprocess_prompt=True,
        chunk_duration=15.0,
        chunk_threshold=30.0,
    )
    assert proto.AUDIO_CONTENT_TYPES == {
        "mp3": "audio/mpeg",
        "wav": "audio/wav",
        "flac": "audio/flac",
        "opus": "audio/ogg",
        "pcm": "audio/pcm",
    }
    assert proto.SUPPORTED_FORMATS == "mp3, wav, flac, opus, pcm"


def test_valid_overrides() -> None:
    params = proto.parse_speech_request(
        {
            "input": " Hello ",
            "language": " en ",
            "voice": "alloy",
            "instructions": " female, young adult ",
            "seed": 1234,
            "response_format": " WAV ",
            "speed": 0.25,
            "duration": 300,
            "num_step": 256,
            "guidance_scale": 0,
            "t_shift": 0.5,
            "layer_penalty_factor": 0.0,
            "position_temperature": 0.0,
            "class_temperature": 1.5,
            "denoise": False,
            "preprocess_prompt": False,
            "postproc": True,
            "chunk_duration": 0,
            "chunk_threshold": 3600,
        }
    )
    assert params.input == " Hello "
    assert params.language == "en"
    assert params.instructions == "female, young adult"
    assert params.seed == 1234
    assert params.response_format == "wav"
    assert params.speed == 0.25
    assert params.duration == 300.0
    assert params.num_step == 256
    assert params.guidance_scale == 0.0
    assert params.t_shift == 0.5
    assert params.layer_penalty_factor == 0.0
    assert params.position_temperature == 0.0
    assert params.class_temperature == 1.5
    assert params.denoise is False
    assert params.preprocess_prompt is False
    assert params.chunk_duration == 0.0
    assert params.chunk_threshold == 3600.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("speed", 0.25),
        ("speed", 4.0),
        ("duration", 0.001),
        ("duration", 300.0),
        ("num_step", 1),
        ("num_step", 256),
        ("guidance_scale", 0.0),
        ("t_shift", 0.001),
        ("layer_penalty_factor", 0.0),
        ("position_temperature", 0.0),
        ("class_temperature", 0.0),
        ("chunk_duration", -5.0),
        ("chunk_duration", 0.0),
        ("chunk_duration", 3600.0),
        ("chunk_threshold", 0.001),
        ("chunk_threshold", 3600.0),
    ],
)
def test_inclusive_bounds_accepted(field: str, value: float) -> None:
    params = proto.parse_speech_request({"input": "x", field: value})
    got = getattr(params, field)
    if field == "num_step":
        assert got == value
    else:
        assert got == float(value)


def test_steps_alias_and_equal_pair() -> None:
    assert proto.parse_speech_request({"input": "x", "steps": 32}).num_step == 32
    assert proto.parse_speech_request({"input": "x", "num_step": 16, "steps": 16}).num_step == 16


def test_steps_conflict_and_null() -> None:
    err = _invalid({"input": "x", "num_step": 32, "steps": 64})
    assert err.param == "steps"
    assert "conflict" in err.message
    err = _invalid({"input": "x", "num_step": 32, "steps": None})
    assert err.param == "steps"


def test_unknown_fields_ignored_including_model() -> None:
    params = proto.parse_speech_request(
        {
            "input": "hi",
            "model": "tts-1",
            "voice": "alloy",
            "extra": {"nested": [1, 2, 3], "flag": False},
            "tempo": 999,
        }
    )
    assert params.input == "hi"
    assert params.instructions == "mita"
    assert params.response_format == "mp3"


def test_null_handling() -> None:
    params = proto.parse_speech_request(
        {
            "input": "hi",
            "language": None,
            "voice": None,
            "instructions": None,
            "response_format": None,
        }
    )
    assert params.language == "ru"
    assert params.instructions == "mita"
    assert params.response_format == "mp3"
    for field in [
        "speed",
        "duration",
        "seed",
        "num_step",
        "denoise",
        "preprocess_prompt",
        "postproc",
        "chunk_duration",
        "chunk_threshold",
    ]:
        err = _invalid({"input": "hi", field: None})
        assert err.param == field


@pytest.mark.parametrize(
    ("payload", "param"),
    [
        ({"input": "x", "speed": 0.24}, "speed"),
        ({"input": "x", "speed": 4.0001}, "speed"),
        ({"input": "x", "duration": 0}, "duration"),
        ({"input": "x", "duration": -1}, "duration"),
        ({"input": "x", "duration": 300.1}, "duration"),
        ({"input": "x", "num_step": 0}, "num_step"),
        ({"input": "x", "num_step": 257}, "num_step"),
        ({"input": "x", "steps": 0}, "steps"),
        ({"input": "x", "steps": 257}, "steps"),
        ({"input": "x", "guidance_scale": -0.01}, "guidance_scale"),
        ({"input": "x", "t_shift": 0}, "t_shift"),
        ({"input": "x", "t_shift": -0.1}, "t_shift"),
        ({"input": "x", "layer_penalty_factor": -0.1}, "layer_penalty_factor"),
        ({"input": "x", "position_temperature": -0.1}, "position_temperature"),
        ({"input": "x", "class_temperature": -0.1}, "class_temperature"),
        ({"input": "x", "chunk_duration": 3600.1}, "chunk_duration"),
        ({"input": "x", "chunk_threshold": 0}, "chunk_threshold"),
        ({"input": "x", "chunk_threshold": -1}, "chunk_threshold"),
        ({"input": "x", "chunk_threshold": 3600.1}, "chunk_threshold"),
        ({"input": "x", "seed": -1}, "seed"),
        ({"input": "x", "seed": 2**32}, "seed"),
    ],
)
def test_out_of_range_values(payload: dict[str, Any], param: str) -> None:
    err = _invalid(payload)
    assert err.param == param


@pytest.mark.parametrize(
    "field",
    [
        "speed",
        "duration",
        "guidance_scale",
        "t_shift",
        "layer_penalty_factor",
        "position_temperature",
        "class_temperature",
        "chunk_duration",
        "chunk_threshold",
    ],
)
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_numbers_rejected(field: str, value: float) -> None:
    err = _invalid({"input": "x", field: value})
    assert err.param == field
    assert "finite" in err.message


WRONG_TYPE_CASES: list[tuple[dict[str, Any], str]] = [
    ({"input": None}, "input"),
    ({"input": 5}, "input"),
    ({"input": ["hi"]}, "input"),
    ({"input": ""}, "input"),
    ({"input": "   "}, "input"),
    ({"input": "x", "language": 5}, "language"),
    ({"input": "x", "language": ""}, "language"),
    ({"input": "x", "language": "   "}, "language"),
    ({"input": "x", "language": []}, "language"),
    ({"input": "x", "voice": 5}, "voice"),
    ({"input": "x", "voice": ["alloy"]}, "voice"),
    ({"input": "x", "instructions": 5}, "instructions"),
    ({"input": "x", "instructions": []}, "instructions"),
    ({"input": "x", "response_format": 5}, "response_format"),
    ({"input": "x", "seed": "1234"}, "seed"),
    ({"input": "x", "seed": 12.5}, "seed"),
    ({"input": "x", "seed": True}, "seed"),
    ({"input": "x", "seed": None}, "seed"),
    ({"input": "x", "num_step": True}, "num_step"),
    ({"input": "x", "num_step": 64.0}, "num_step"),
    ({"input": "x", "num_step": "64"}, "num_step"),
    ({"input": "x", "num_step": None}, "num_step"),
    ({"input": "x", "steps": 32.0}, "steps"),
    ({"input": "x", "speed": True}, "speed"),
    ({"input": "x", "speed": "1"}, "speed"),
    ({"input": "x", "speed": None}, "speed"),
    ({"input": "x", "duration": True}, "duration"),
    ({"input": "x", "duration": "1"}, "duration"),
    ({"input": "x", "duration": None}, "duration"),
    ({"input": "x", "guidance_scale": False}, "guidance_scale"),
    ({"input": "x", "t_shift": None}, "t_shift"),
    ({"input": "x", "layer_penalty_factor": True}, "layer_penalty_factor"),
    ({"input": "x", "position_temperature": "5"}, "position_temperature"),
    ({"input": "x", "class_temperature": None}, "class_temperature"),
    ({"input": "x", "chunk_duration": True}, "chunk_duration"),
    ({"input": "x", "chunk_duration": None}, "chunk_duration"),
    ({"input": "x", "chunk_threshold": True}, "chunk_threshold"),
    ({"input": "x", "chunk_threshold": None}, "chunk_threshold"),
    ({"input": "x", "denoise": 1}, "denoise"),
    ({"input": "x", "denoise": "true"}, "denoise"),
    ({"input": "x", "denoise": None}, "denoise"),
    ({"input": "x", "preprocess_prompt": 0}, "preprocess_prompt"),
    ({"input": "x", "preprocess_prompt": None}, "preprocess_prompt"),
    ({"input": "x", "postproc": 1}, "postproc"),
    ({"input": "x", "postproc": None}, "postproc"),
]


@pytest.mark.parametrize(("payload", "param"), WRONG_TYPE_CASES)
def test_wrong_types(payload: dict[str, Any], param: str) -> None:
    err = _invalid(payload)
    assert err.param == param


@pytest.mark.parametrize("fmt", ["aac", "AAC", "aac "])
def test_aac_rejected(fmt: str) -> None:
    err = _invalid({"input": "hi", "response_format": fmt})
    assert err.param == "response_format"
    assert "aac" in err.message.lower()
    assert "mp3" in err.message


@pytest.mark.parametrize("fmt", ["json", "ogg", "wma", ""])
def test_unknown_format_rejected(fmt: str) -> None:
    err = _invalid({"input": "hi", "response_format": fmt})
    assert err.param == "response_format"


def test_postproc_false_rejected() -> None:
    err = _invalid({"input": "hi", "postproc": False})
    assert err.param == "postproc"
    assert "false" in err.message


@pytest.mark.parametrize("field", ["input", "language", "voice", "instructions", "response_format"])
@pytest.mark.parametrize("surrogate", ["\ud800", "\udfff", "bad\udc00text"])
def test_lone_surrogates_rejected(field: str, surrogate: str) -> None:
    payload: dict[str, Any] = {"input": "hi"}
    payload[field] = surrogate
    err = _invalid(payload)
    assert err.param == field
    assert "surrogate" in err.message
    body = proto.error_response_body(err)
    parsed = json.loads(body.decode("utf-8"))
    assert parsed["error"]["type"] == "invalid_request_error"
    assert parsed["error"]["param"] == field


def test_astral_text_and_valid_surrogate_pair_accepted() -> None:
    assert proto.parse_speech_request({"input": "hi 😀"}).input == "hi 😀"
    payload = proto.parse_request_body(b'{"input":"hi \\ud83d\\ude00"}')
    assert proto.parse_speech_request(payload).input == "hi 😀"


def test_lone_surrogate_instructions_json_error_is_valid_utf8_json() -> None:
    payload = proto.parse_request_body(b'{"input":"hi","instructions":"\\ud800"}')
    with pytest.raises(proto.ApiError) as info:
        proto.parse_speech_request(payload)
    err = info.value
    assert err.status_code == 400
    assert err.error_type == "invalid_request_error"
    assert err.param == "instructions"
    body = proto.error_response_body(err)
    parsed = json.loads(body.decode("utf-8"))
    assert parsed["error"]["type"] == "invalid_request_error"
    assert parsed["error"]["param"] == "instructions"
    assert parsed["error"]["code"] is None


def test_error_serialization_survives_lone_surrogate_message() -> None:
    err = proto.ApiError(400, "vendor said: bad \ud800 value", "invalid_request_error", "instructions")
    body = proto.error_response_body(err)
    assert b"\\ud800" in body
    parsed = json.loads(body.decode("utf-8"))
    assert parsed["error"]["type"] == "invalid_request_error"
    assert parsed["error"]["param"] == "instructions"
    assert parsed["error"]["code"] is None
    assert "\ud800" in parsed["error"]["message"]


@pytest.mark.parametrize("depth", [5000, 10000])
def test_deeply_nested_json_body_is_400_invalid_request(depth: int) -> None:
    raw = b'{"input":"hi","ignored":' + b"[" * depth + b"0" + b"]" * depth + b"}"
    with pytest.raises(proto.ApiError) as info:
        proto.parse_request_body(raw)
    err = info.value
    assert err.status_code == 400
    assert err.error_type == "invalid_request_error"
    assert err.param is None
    assert "JSON" in err.message
    parsed = json.loads(proto.error_response_body(err).decode("utf-8"))
    assert parsed["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize(
    "raw",
    [
        b'{"input": "x"',
        b"",
        b"not json",
        b'{"input": }',
        b"\xff\xfe",
    ],
)
def test_invalid_json_body(raw: bytes) -> None:
    with pytest.raises(proto.ApiError) as info:
        proto.parse_request_body(raw)
    err = info.value
    assert err.status_code == 400
    assert err.error_type == "invalid_request_error"
    assert err.param is None
    parsed = json.loads(proto.error_response_body(err).decode("utf-8"))
    assert parsed["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize("raw", [b"[]", b'["input"]', b'"input"', b"123", b"true", b"null"])
def test_non_object_json_body(raw: bytes) -> None:
    with pytest.raises(proto.ApiError) as info:
        proto.parse_request_body(raw)
    err = info.value
    assert err.status_code == 400
    assert err.error_type == "invalid_request_error"
    assert err.param is None
    assert "JSON object" in err.message


def test_parse_request_body_accepts_object_bytes_and_str() -> None:
    assert proto.parse_request_body(b'{"input":"hi","unknown":[1,2]}') == {"input": "hi", "unknown": [1, 2]}
    assert proto.parse_request_body('{"input":"hi"}') == {"input": "hi"}


def test_error_envelope_shape_and_rendering() -> None:
    err = proto.ApiError(400, "bad field", "invalid_request_error", "input")
    assert err.payload() == {
        "error": {
            "message": "bad field",
            "type": "invalid_request_error",
            "param": "input",
            "code": None,
        }
    }
    assert json.loads(proto.error_response_body(err).decode("utf-8")) == err.payload()
    err502 = proto.ApiError(502, "boom", "server_error")
    assert err502.payload() == {
        "error": {
            "message": "boom",
            "type": "server_error",
            "param": None,
            "code": None,
        }
    }
