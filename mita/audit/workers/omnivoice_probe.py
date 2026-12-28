"""Offline OmniVoice text-path probe worker (runs in ``vendor/OmniVoice/.venv``).

The worker answers JSONL requests on stdin/stdout and follows the exact production text
path used by ``mita.runtime.openai_server`` without mutating vendor or runtime code:

    API payload -> mita.runtime.openai_protocol.parse_speech_request
    -> OmniVoice._preprocess_all(normalize_text=False)
    -> OmniVoice._prepare_inference_inputs / _tokenize_with_nonverbal_tags

Model weights are loaded sequentially on CPU (bfloat16) so no GPU is required. All
vendor calls are real model code; only the model layout is captured (effective text,
text token ids, decoded text and a hash of the conditioning input).

Request line (stdin):
    {"id": "case::format", "payload": {...}}  (payload = /v1/audio/speech JSON fields)

Response line (stdout):
    {"id": "...", "status": "ok", "models": {"<label>": {...}, ...}}
    {"id": "...", "status": "error", "code": "...", "message": "..."}  # malformed request

Diagnostics go to stderr only.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mita import paths  # noqa: E402

ROOT = paths.repo_root()
DEFAULT_DTYPE = "bfloat16"
DEFAULT_DEVICE = "cpu"
SUPPORTED_DTYPES = ("bfloat16", "float16", "float32")


class WorkerError(Exception):
    """Structured worker-level failure."""


def _enforce_offline_env() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True


def parse_model_specs(
    model_args: list[str] | None,
    adapter_args: list[str] | None,
) -> list[dict[str, Any]]:
    """Parse repeatable ``--model label=path`` / ``--lora-adapter label=path`` options."""
    if not model_args:
        raise WorkerError("at least one --model LABEL=PATH is required")
    adapters: dict[str, str] = {}
    for raw in adapter_args or []:
        if "=" not in raw:
            raise WorkerError(f"--lora-adapter must be LABEL=PATH, got {raw!r}")
        label, path = raw.split("=", 1)
        if not label or not path:
            raise WorkerError(f"--lora-adapter must be LABEL=PATH, got {raw!r}")
        if label in adapters:
            raise WorkerError(f"duplicate --lora-adapter label {label!r}")
        adapters[label] = path
    specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in model_args:
        if "=" not in raw:
            raise WorkerError(f"--model must be LABEL=PATH, got {raw!r}")
        label, path = raw.split("=", 1)
        if not label or not path:
            raise WorkerError(f"--model must be LABEL=PATH, got {raw!r}")
        if label in seen:
            raise WorkerError(f"duplicate --model label {label!r}")
        seen.add(label)
        specs.append(
            {
                "label": label,
                "path": str(Path(path).expanduser().resolve()),
                "adapter": adapters.pop(label, None),
            }
        )
    if adapters:
        raise WorkerError(f"adapter labels without --model: {sorted(adapters)}")
    return specs


def parse_request_line(raw_line: bytes) -> dict[str, Any]:
    """Parse and validate one stdin line into a request or an error payload."""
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
    if not isinstance(request_id, str) or not request_id:
        return {
            "error": {
                "id": None,
                "status": "error",
                "code": "invalid_request",
                "message": "request 'id' must be a non-empty string",
            }
        }
    payload = obj.get("payload")
    if not isinstance(payload, dict):
        return {
            "error": {
                "id": request_id,
                "status": "error",
                "code": "invalid_payload",
                "message": "request 'payload' must be an object",
            }
        }
    return {"id": request_id, "payload": payload}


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


def _probe_one(model: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Run the production text path for one payload against one loaded model."""
    import omnivoice.models.omnivoice as om
    from omnivoice.models.omnivoice import _combine_text, _tokenize_with_nonverbal_tags

    from mita.runtime.openai_protocol import (
        CHUNKING_DISABLED_THRESHOLD,
        DEFAULT_CHUNK_DURATION,
        parse_speech_request,
    )

    try:
        params = parse_speech_request(payload)
    except Exception as exc:  # ApiError or unexpected validation error
        return {"status": "error", "code": "invalid_api_payload", "error": f"{type(exc).__name__}: {exc}"}

    try:
        use_zh = bool(params.input and om._ZH_RE.search(params.input))
        om._resolve_instruct(params.instructions, use_zh=use_zh)
        speed_effective = None if params.duration is not None else params.speed
        chunk_duration_effective = params.chunk_duration if params.chunk_duration > 0 else DEFAULT_CHUNK_DURATION
        if params.duration is not None or params.chunk_duration <= 0:
            chunk_threshold_effective = CHUNKING_DISABLED_THRESHOLD
        else:
            chunk_threshold_effective = params.chunk_threshold

        # Mirrors openai_server.SpeechService._generate: server does not pass normalize_text,
        # so model.generate() uses its default normalize_text=False.
        task = model._preprocess_all(
            text=[params.input],
            language=params.language,
            instruct=params.instructions,
            preprocess_prompt=params.preprocess_prompt,
            speed=speed_effective,
            duration=params.duration,
            normalize_text=False,
        )
        inp = model._prepare_inference_inputs(
            task.texts[0],
            task.target_lens[0],
            task.ref_texts[0],
            task.ref_audio_tokens[0],
            task.langs[0],
            task.instructs[0],
            params.denoise,
        )
        cond = inp["input_ids"].detach().cpu().contiguous()
        wrapped = f"<|text_start|>{_combine_text(task.texts[0])}<|text_end|>"
        text_ids_tensor = _tokenize_with_nonverbal_tags(wrapped, model.text_tokenizer)
        text_ids = [int(token) for token in text_ids_tensor[0].tolist()]
        decoded_text = model.text_tokenizer.decode(text_ids, skip_special_tokens=False)
        cond_bytes = cond.numpy().tobytes()
        cond_shape = [int(dim) for dim in cond.shape]
        target_len = int(task.target_lens[0])
    except Exception as exc:  # keep the batch alive and report the failing case
        return {"status": "error", "code": "effective_path_error", "error": f"{type(exc).__name__}: {exc}"}

    effective_params = asdict(params)
    effective_params.update(
        {
            "normalize_text": False,
            "normalize_text_note": "OmniVoice.generate default; openai_server does not pass normalize_text",
            "speed_effective": speed_effective,
            "chunk_duration_effective": chunk_duration_effective,
            "chunk_threshold_effective": chunk_threshold_effective,
            "postprocess_output": True,
            "instruct_resolved": task.instructs[0],
            "language_resolved": task.langs[0],
        }
    )
    return {
        "status": "ok",
        "effective_params": effective_params,
        "effective_text": task.texts[0],
        "effective_text_unchanged": task.texts[0] == params.input,
        "target_len": target_len,
        "text_token_ids": text_ids,
        "text_token_count": len(text_ids),
        "text_token_sha256": hashlib.sha256(json.dumps(text_ids).encode("utf-8")).hexdigest(),
        "decoded_text": decoded_text,
        "conditioning_input_shape": cond_shape,
        "conditioning_input_sha256": hashlib.sha256(cond_bytes).hexdigest(),
        "style_token_count": cond_shape[2] - len(text_ids) - target_len,
        "audio_mask_true_count": int(inp["audio_mask"].sum().item()),
    }


def _load_model(spec: dict[str, Any], device: str, dtype_name: str) -> tuple[Any | None, dict[str, Any] | None]:
    import torch
    from omnivoice.models.omnivoice import OmniVoice

    path = Path(spec["path"])
    if not path.is_dir():
        return None, {"status": "not_run", "code": "model_missing", "error": f"model dir not found: {path}"}
    if spec.get("adapter") is not None and not Path(spec["adapter"]).is_dir():
        return None, {
            "status": "not_run",
            "code": "adapter_missing",
            "error": f"lora adapter dir not found: {spec['adapter']}",
        }
    t0 = time.time()
    with redirect_stdout(sys.stderr):
        model = OmniVoice.from_pretrained(path, device_map=device, dtype=getattr(torch, dtype_name))
        if spec.get("adapter"):
            from omnivoice.utils.lora import load_lora_adapter

            model = load_lora_adapter(model, spec["adapter"])
        model.eval()
    load_s = round(time.time() - t0, 2)
    return model, {"load_s": load_s, "path": str(path), "adapter": spec.get("adapter")}


def _free_model(model: Any) -> None:
    try:
        del model
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_worker(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline OmniVoice text-path probe worker (JSONL stdin/stdout).")
    parser.add_argument("--model", action="append", metavar="LABEL=PATH", help="model dir to probe (repeatable)")
    parser.add_argument("--lora-adapter", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--dtype", default=DEFAULT_DTYPE, choices=SUPPORTED_DTYPES)
    args = parser.parse_args(argv)

    _enforce_offline_env()
    try:
        specs = parse_model_specs(args.model, args.lora_adapter)
    except WorkerError as exc:
        print(f"omnivoice_probe: {exc}", file=sys.stderr)
        return 2
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    items: list[dict[str, Any]] = []
    for raw_line in sys.stdin.buffer:
        parsed = parse_request_line(raw_line)
        if not parsed:
            continue
        items.append(parsed)

    valid_indices = [index for index, item in enumerate(items) if "error" not in item]
    responses: dict[int, dict[str, Any]] = {}
    for index, item in enumerate(items):
        if "error" in item:
            responses[index] = item["error"]

    with redirect_stdout(sys.stderr):
        from mita.runtime.runtime import patch_instruct

        patch_instruct("mita")

    for spec in specs:
        label = spec["label"]
        try:
            with redirect_stdout(sys.stderr):
                model, info = _load_model(spec, args.device, args.dtype)
        except Exception as exc:  # load failure must not kill other models
            model, info = None, {"status": "error", "code": "load_failed", "error": f"{type(exc).__name__}: {exc}"}
        if model is None:
            failure = info or {"status": "error", "code": "load_failed", "error": "unknown load failure"}
            for index in valid_indices:
                request = items[index]
                models = responses.setdefault(index, {"id": request["id"], "status": "ok", "models": {}})["models"]
                models[label] = dict(failure)
            continue
        for index in valid_indices:
            request = items[index]
            result: dict[str, Any]
            try:
                with redirect_stdout(sys.stderr):
                    result = _probe_one(model, request["payload"])
            except Exception as exc:  # defensive: keep batch running
                result = {"status": "error", "code": "probe_failed", "error": f"{type(exc).__name__}: {exc}"}
            if result.get("status") == "ok":
                result["load_s"] = info.get("load_s") if info else None
                result["model_path"] = info.get("path") if info else None
                result["adapter_path"] = info.get("adapter") if info else None
            models = responses.setdefault(index, {"id": request["id"], "status": "ok", "models": {}})["models"]
            models[label] = result
        _free_model(model)

    out = sys.stdout.buffer
    for index, item in enumerate(items):
        response = responses[index]
        if "error" not in item and "models" not in response:
            response["models"] = {}
        _write_json(out, response)
    return 0


def main(argv: list[str] | None = None) -> int:
    return run_worker(argv)


if __name__ == "__main__":
    raise SystemExit(main())
