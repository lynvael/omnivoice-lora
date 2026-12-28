"""Shared helpers for the optional extended audio metrics (eval v2)."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import re
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np

from mita.audit.schema import finite_float, rounded, to_jsonable

UNAVAILABLE = "unavailable"
FAILED = "error"
NOT_APPLICABLE = "not_applicable"

_WHITESPACE_RE = re.compile(r"\s+")


def clean_reason(value: Any, limit: int = 180) -> str:
    """Single-line, bounded reason text safe to embed into an error string."""
    text = _WHITESPACE_RE.sub(" ", str(value)).strip()
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def exception_reason(exc: BaseException) -> str:
    return clean_reason(f"{type(exc).__name__}: {exc}")


def unavailable(component: str, reason: str) -> str:
    return f"{UNAVAILABLE}:{component}:{clean_reason(reason)}"


def failed(component: str, reason: str) -> str:
    return f"{FAILED}:{component}:{clean_reason(reason)}"


def not_applicable(component: str, reason: str) -> str:
    return f"{NOT_APPLICABLE}:{component}:{clean_reason(reason)}"


def num(value: Any, digits: int = 6) -> float | None:
    """Finite float (never bool) rounded for flat metrics."""
    if isinstance(value, bool):
        return None
    number = finite_float(value)
    if number is None:
        return None
    return rounded(number, digits)


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, AttributeError, ValueError):
        return False


def missing_modules(names: tuple[str, ...]) -> list[str]:
    return [name for name in names if not module_available(name)]


def package_version(names: tuple[str, ...]) -> str | None:
    for name in names:
        try:
            return importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    return None


def clamp_interval(start: float, end: float, duration: float | None) -> tuple[float, float]:
    lo = max(0.0, float(start))
    hi = max(lo, float(end))
    if duration is not None and math.isfinite(duration) and duration > 0:
        hi = min(hi, float(duration))
        lo = min(lo, hi)
    return round(lo, 6), round(hi, 6)


def file_fingerprint(path: Path) -> dict[str, Any] | None:
    """Size and SHA-256 for a fixed local weight file (reproducible metadata)."""
    try:
        if not path.is_file():
            return None
        digest = hashlib.sha256()
        size = 0
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
                size += len(chunk)
    except OSError:
        return None
    return {"file": path.name, "size_bytes": size, "sha256": digest.hexdigest()}


TORCH_DEVICE = "cuda"


def cuda_unavailable_reason(torch_module: Any) -> str | None:
    """Return None when CUDA is usable; otherwise a short error reason (no CPU fallback)."""
    try:
        available = bool(torch_module.cuda.is_available())
    except Exception as exc:
        return f"cuda_check_failed:{exception_reason(exc)}"
    if not available:
        return "cuda_unavailable"
    return None


def torch_cuda_status() -> tuple[str, str | None]:
    """Return (status, reason) for the required CUDA torch device."""
    try:
        torch = importlib.import_module("torch")
    except Exception as exc:
        return "package_missing", f"package_missing:{exception_reason(exc)}"
    reason = cuda_unavailable_reason(torch)
    if reason is not None:
        return "cuda_unavailable", reason
    return "ready", None


RESAMPLER_NAME = "torchaudio.functional.resample"
RESAMPLER_PACKAGE = "torchaudio"
RESAMPLER_MECHANISM = "sinc_interp_hann (lowpass_filter_width=6, rolloff=0.99), CPU float32"
RESAMPLER_PARAMS: dict[str, Any] = {
    "lowpass_filter_width": 6,
    "rolloff": 0.99,
    "resampling_method": "sinc_interp_hann",
    "dtype": "float32",
    "device": "cpu",
}
RESAMPLER_TARGETS_HZ: dict[str, int] = {"speaker": 16000, "nisqa": 48000}


class ResamplerUnavailableError(RuntimeError):
    """The fixed torchaudio resampler cannot be imported (no fallback allowed)."""


def resampler_metadata() -> dict[str, Any]:
    """Deterministic resampler identity for metadata before any measurement."""
    return {
        "name": RESAMPLER_NAME,
        "package": RESAMPLER_PACKAGE,
        "version": package_version(("torchaudio",)),
        "mechanism": RESAMPLER_MECHANISM,
        "params": dict(RESAMPLER_PARAMS),
        "identity_same_rate": "float32 cast without resampling",
        "fallback": None,
        "available": module_available("torch") and module_available("torchaudio"),
        "targets_hz": dict(RESAMPLER_TARGETS_HZ),
    }


def resample_mono(x: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """Resample a mono float waveform to ``target_sr`` (float32) via torchaudio.

    There is a single deterministic backend (torchaudio sinc resampling) with
    no linear-interpolation fallback. Missing/broken torchaudio raises
    ``ResamplerUnavailableError``; runtime resampling errors propagate.
    """
    data = np.asarray(x, dtype=np.float64).reshape(-1)
    if sr <= 0 or target_sr <= 0:
        raise ValueError("invalid_sample_rate")
    if sr == target_sr:
        return data.astype(np.float32, copy=False)
    try:
        import torch
        import torchaudio
    except Exception as exc:
        raise ResamplerUnavailableError(f"torchaudio_unavailable:{exception_reason(exc)}") from exc
    try:
        tensor = torch.from_numpy(np.ascontiguousarray(data.astype(np.float32)))
        out = torchaudio.functional.resample(
            tensor,
            orig_freq=int(sr),
            new_freq=int(target_sr),
            lowpass_filter_width=6,
            rolloff=0.99,
            resampling_method="sinc_interp_hann",
        )
        result = out.detach().cpu().numpy().astype(np.float32, copy=False)
    except Exception as exc:
        raise RuntimeError(f"resample_failed:{exception_reason(exc)}") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError("non_finite_resampled_audio")
    return result


def make_extended_flag(
    *,
    component: str,
    code: str,
    severity: str,
    start_s: float,
    end_s: float,
    metric: str,
    value: float | None,
    unit: str | None,
    threshold_id: str,
    threshold_value: float,
    reason: str,
    candidate_defect: str | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Flag dictionary with timecodes, matching the audit make_flag key layout."""
    start, end = clamp_interval(start_s, end_s, None)
    if end < start:
        end = start
    return {
        "flag_id": None,
        "clip_id": None,
        "check": "extended",
        "component": component,
        "code": code,
        "severity": severity,
        "start_s": round(float(start), 6),
        "end_s": round(float(end), 6),
        "metric": metric,
        "value": num(value),
        "unit": unit,
        "threshold_id": threshold_id,
        "threshold_value": rounded(float(threshold_value)),
        "reason": clean_reason(reason, 400),
        "candidate_defect": candidate_defect,
        "details": to_jsonable(details or {}),
    }
