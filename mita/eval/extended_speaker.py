"""Optional ECAPA-TDNN/WavLM speaker embeddings and window drift (eval v2).

Uses the project's fixed local ECAPA/WavLM weights and trusted installed Python
packages (torch, torchaudio, s3prl, omnivoice). Never downloads models, never
runs remote torch.hub code, never executes code from configured input
directories, and loads checkpoints with ``torch.load(..., weights_only=True)``
only after pinning both official weight files by SHA-256.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from mita.eval import extended_common as common

SPEAKER_ALGO_VERSION = "speaker-ecapa-wavlm-v1-pinned"
SPEAKER_SAMPLE_RATE = 16000
SPEAKER_EMBEDDING_DIM = 256
SPEAKER_WINDOW_S = 4.0
SPEAKER_HOP_S = 2.0
SPEAKER_DRIFT_MIN_DURATION_S = 6.0
SPEAKER_DRIFT_ADJACENT_COS_THRESHOLD = 0.70
SPEAKER_MIN_DURATION_S = 0.1
SPEAKER_MAX_FLAGS = 10
SPEAKER_REQUIRED_PACKAGES = ("torch", "torchaudio", "s3prl", "omnivoice")
SPEAKER_SV_WEIGHT_SHA256 = "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b"
SPEAKER_SSL_WEIGHT_SHA256 = "6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f"
# The official ECAPA fine-tune checkpoint carries the training loss head, which
# is intentionally not part of the inference model.
SPEAKER_ALLOWED_EXTRA_STATE_KEYS = frozenset({"loss_calculator.projection.weight"})

# Fixed layouts relative to speaker_dir, checked in this order.
SPEAKER_LAYOUTS: tuple[tuple[str, str, str], ...] = (
    (
        "speaker_similarity",
        "speaker_similarity/wavlm_large_finetune.pth",
        "speaker_similarity/wavlm_large/wavlm_large.pt",
    ),
    (
        "flat",
        "wavlm_large_finetune.pth",
        "wavlm_large/wavlm_large.pt",
    ),
)
SPEAKER_DEFAULT_SV_REL = SPEAKER_LAYOUTS[0][1]
SPEAKER_DEFAULT_SSL_REL = SPEAKER_LAYOUTS[0][2]

SPEAKER_METRIC_KEYS = (
    "speaker_drift_window_count",
    "speaker_drift_min_adjacent_cos",
    "speaker_drift_mean_adjacent_cos",
    "speaker_drift_min_to_full_cos",
)

SPEAKER_FLAG_CODES = ("speaker_drift",)

SPEAKER_PARAMS: dict[str, Any] = {
    "sample_rate": SPEAKER_SAMPLE_RATE,
    "embedding_dim": SPEAKER_EMBEDDING_DIM,
    "normalize_embedding": "l2",
    "window_s": SPEAKER_WINDOW_S,
    "hop_s": SPEAKER_HOP_S,
    "drift_min_duration_s": SPEAKER_DRIFT_MIN_DURATION_S,
    "drift_adjacent_cos_threshold": SPEAKER_DRIFT_ADJACENT_COS_THRESHOLD,
    "min_duration_s": SPEAKER_MIN_DURATION_S,
    "drift_definition": "adjacent overlapping-window cosine similarity",
}


def resolve_speaker_weights(
    speaker_dir: Path,
) -> tuple[str, Path, Path] | None:
    """Resolve fixed relative weight files under ``speaker_dir`` (first complete layout)."""
    if not speaker_dir.is_dir():
        return None
    for layout, sv_rel, ssl_rel in SPEAKER_LAYOUTS:
        sv_path = speaker_dir / sv_rel
        ssl_path = speaker_dir / ssl_rel
        if sv_path.is_file() and ssl_path.is_file():
            return layout, sv_path, ssl_path
    return None


def verify_pinned_speaker_weights(
    sv_path: Path,
    ssl_path: Path,
    *,
    fingerprint: Callable[[Path], dict[str, Any] | None] = common.file_fingerprint,
) -> str | None:
    """Verify both official weight files before any checkpoint loading.

    Returns a ready-to-use error string or ``None`` when both hashes match.
    """
    checks = (
        ("speaker_similarity", sv_path, SPEAKER_SV_WEIGHT_SHA256),
        ("wavlm_large", ssl_path, SPEAKER_SSL_WEIGHT_SHA256),
    )
    for role, path, expected in checks:
        info = fingerprint(path)
        actual = info.get("sha256") if isinstance(info, dict) else None
        if not isinstance(actual, str):
            return common.failed("speaker", f"weights_read_failed:{role}")
        if actual != expected:
            return common.failed(
                "speaker",
                f"weights_hash_mismatch:{role}:expected={expected},actual={actual}",
            )
    return None


def validate_ecapa_state_dict_keys(model_keys: set[str], state_keys: set[str]) -> None:
    """Require all model keys and allow no foreign keys beyond the known loss head."""
    missing = sorted(model_keys - state_keys)
    unexpected = sorted(state_keys - model_keys - SPEAKER_ALLOWED_EXTRA_STATE_KEYS)
    if missing:
        raise ValueError(f"speaker_checkpoint_missing_keys:{len(missing)}:{','.join(missing[:5])}")
    if unexpected:
        raise ValueError(f"speaker_checkpoint_unexpected_keys:{len(unexpected)}:{','.join(unexpected[:5])}")


def validate_wavlm_state_dict_keys(model_keys: set[str], state_keys: set[str]) -> None:
    """Require an exact WavLM checkpoint/model state-dict key match."""
    missing = sorted(model_keys - state_keys)
    unexpected = sorted(state_keys - model_keys)
    if missing or unexpected:
        raise ValueError(
            "wavlm_checkpoint_key_mismatch:"
            f"missing={len(missing)}:{','.join(missing[:5])},"
            f"unexpected={len(unexpected)}:{','.join(unexpected[:5])}"
        )


def window_plan(
    duration_s: float,
    *,
    window_s: float = SPEAKER_WINDOW_S,
    hop_s: float = SPEAKER_HOP_S,
    min_duration_s: float = SPEAKER_DRIFT_MIN_DURATION_S,
) -> list[tuple[float, float]]:
    """Overlapping windows covering the clip; empty if too short for drift."""
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        return []
    if duration_s + 1e-9 < min_duration_s:
        return []
    if window_s <= 0.0 or hop_s <= 0.0:
        return []
    windows: list[tuple[float, float]] = []
    start = 0.0
    while start + window_s <= duration_s + 1e-9:
        windows.append((round(start, 6), round(min(duration_s, start + window_s), 6)))
        start += hop_s
    return windows


def _unit(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValueError("non_finite_embedding")
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("zero_embedding")
    return arr / norm


def drift_summary(
    embeddings: list[np.ndarray],
    windows: list[tuple[float, float]],
    full_embedding: np.ndarray | None,
    *,
    threshold: float = SPEAKER_DRIFT_ADJACENT_COS_THRESHOLD,
    duration_s: float | None = None,
) -> tuple[dict[str, float | None], list[dict[str, Any]]]:
    """Window-embedding drift metrics and candidate flags from normalized vectors."""
    metrics: dict[str, float | None] = {key: None for key in SPEAKER_METRIC_KEYS}
    if len(embeddings) < 2 or len(embeddings) != len(windows):
        return metrics, []
    vectors = [_unit(vector) for vector in embeddings]
    adjacent = [float(np.dot(vectors[index], vectors[index + 1])) for index in range(len(vectors) - 1)]
    to_full: list[float] = []
    if full_embedding is not None:
        full = _unit(full_embedding)
        to_full = [float(np.dot(vector, full)) for vector in vectors]
    metrics["speaker_drift_window_count"] = float(len(vectors))
    metrics["speaker_drift_min_adjacent_cos"] = common.num(min(adjacent))
    metrics["speaker_drift_mean_adjacent_cos"] = common.num(float(np.mean(adjacent)))
    metrics["speaker_drift_min_to_full_cos"] = common.num(min(to_full)) if to_full else None

    events: list[dict[str, Any]] = []
    for index, similarity in enumerate(adjacent):
        if similarity >= threshold:
            continue
        start = float(windows[index][0])
        end = float(windows[index + 1][1])
        if duration_s is not None:
            start, end = common.clamp_interval(start, end, duration_s)
        events.append(common.make_extended_flag(
            component="speaker",
            code="speaker_drift",
            severity="medium",
            start_s=start,
            end_s=end,
            metric="speaker_drift_adjacent_cos",
            value=similarity,
            unit="cosine",
            threshold_id="speaker_drift_adjacent_cos_threshold",
            threshold_value=threshold,
            reason=(
                f"adjacent {SPEAKER_WINDOW_S:g} s window embeddings similarity {similarity:.3f} "
                f"below {threshold:.2f} across {windows[index][0]:.2f}-{windows[index + 1][1]:.2f} s; "
                "timbre-change candidate only, confirm by listening"
            ),
            candidate_defect="F",
            details={
                "window_index": index,
                "window_start_s": round(float(windows[index][0]), 4),
                "window_end_s": round(float(windows[index][1]), 4),
                "next_window_start_s": round(float(windows[index + 1][0]), 4),
                "next_window_end_s": round(float(windows[index + 1][1]), 4),
                "adjacent_cos": round(similarity, 6),
                "threshold": threshold,
            },
        ))
    if len(events) > SPEAKER_MAX_FLAGS:
        events.sort(key=lambda item: float(item["value"]) if item["value"] is not None else 1.0)
        events = events[:SPEAKER_MAX_FLAGS]
        events.sort(key=lambda item: float(item["start_s"]))
    return metrics, events


def _make_wavlm_expert(torch: Any, interfaces: Any, wavlm_module: Any, ckpt_path: Path) -> Any:
    """Build a WavLM feature extractor from the trusted s3prl package and a local checkpoint."""
    F = torch.nn.functional
    pad_sequence = torch.nn.utils.rnn.pad_sequence
    WavLM = wavlm_module.WavLM
    WavLMConfig = wavlm_module.WavLMConfig

    class SafeWavLMExpert(interfaces.UpstreamBase):
        def __init__(self) -> None:
            super().__init__()
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if not isinstance(checkpoint, dict) or "cfg" not in checkpoint or "model" not in checkpoint:
                raise ValueError("unexpected_wavlm_checkpoint")
            self.cfg = WavLMConfig(checkpoint["cfg"])
            self.model = WavLM(self.cfg)
            state_dict = checkpoint["model"]
            if not isinstance(state_dict, dict):
                raise ValueError("unexpected_wavlm_state_dict")
            validate_wavlm_state_dict_keys(set(self.model.state_dict().keys()), set(state_dict.keys()))
            self.model.load_state_dict(state_dict, strict=True)
            self.model.feature_grad_mult = 0.0
            self.model.encoder.layerdrop = 0.0
            module_name = "self.model.encoder.layers"
            for module_id in range(len(self.model.encoder.layers)):
                self.add_hook(
                    f"{module_name}[{module_id}]",
                    lambda input, output: input[0].transpose(0, 1),
                )
            self.add_hook("self.model.encoder", lambda input, output: output[0])
            self._init_layerdrop = self.model.encoder.layerdrop

        @property
        def layer_drop(self) -> float:
            return float(self.model.encoder.layerdrop)

        def forward(self, wavs: list[Any]) -> dict[str, Any]:
            if self.cfg.normalize:
                wavs = [F.layer_norm(wav, wav.shape) for wav in wavs]
            device = wavs[0].device
            wav_lengths = torch.tensor([len(wav) for wav in wavs], dtype=torch.long, device=device)
            wav_padding_mask = ~torch.lt(
                torch.arange(int(wav_lengths.max().item()), device=device).unsqueeze(0),
                wav_lengths.unsqueeze(1),
            )
            padded_wav = pad_sequence(wavs, batch_first=True)
            self.model.extract_features(
                padded_wav,
                padding_mask=wav_padding_mask,
                mask=False,
            )
            return {}

    return SafeWavLMExpert()


def _build_ecapa_model(
    torch: Any,
    ecapa_module: Any,
    feature_extract: Any,
    sv_path: Path,
) -> Any:
    """Construct ECAPA_TDNN_WAVLM without torch.hub/local hubconf imports."""
    cls = ecapa_module.ECAPA_TDNN_WAVLM
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.sr = SPEAKER_SAMPLE_RATE
    model.feature_extract = feature_extract

    layers = model.feature_extract.model.encoder.layers
    if len(layers) == 24:
        for layer_index in (23, 11):
            layer = layers[layer_index]
            if hasattr(layer.self_attn, "fp32_attention"):
                layer.self_attn.fp32_attention = False

    model.feat_num = model.get_feat_num()
    model.feature_weight = torch.nn.Parameter(torch.zeros(model.feat_num))
    model.instance_norm = torch.nn.InstanceNorm1d(1024)
    model.channels = [512, 512, 512, 512, 1536]
    model.layer1 = ecapa_module.Conv1dReluBn(1024, 512, kernel_size=5, padding=2)
    model.layer2 = ecapa_module.SE_Res2Block(
        512, 512, kernel_size=3, stride=1, padding=2, dilation=2, scale=8, se_bottleneck_dim=128
    )
    model.layer3 = ecapa_module.SE_Res2Block(
        512, 512, kernel_size=3, stride=1, padding=3, dilation=3, scale=8, se_bottleneck_dim=128
    )
    model.layer4 = ecapa_module.SE_Res2Block(
        512, 512, kernel_size=3, stride=1, padding=4, dilation=4, scale=8, se_bottleneck_dim=128
    )
    model.conv = torch.nn.Conv1d(1536, 1536, kernel_size=1)
    model.pooling = ecapa_module.AttentiveStatsPool(1536, attention_channels=128, global_context_att=False)
    model.bn = torch.nn.BatchNorm1d(3072)
    model.linear = torch.nn.Linear(3072, SPEAKER_EMBEDDING_DIM)

    state = torch.load(sv_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and isinstance(state.get("model"), dict):
        state_dict = state["model"]
    elif isinstance(state, dict):
        state_dict = state
    else:
        raise ValueError("unexpected_speaker_checkpoint")
    if not state_dict or not all(isinstance(key, str) for key in state_dict):
        raise ValueError("unexpected_speaker_state_dict")
    expected_keys = set(model.state_dict().keys())
    validate_ecapa_state_dict_keys(expected_keys, set(state_dict.keys()))
    filtered_state = {key: state_dict[key] for key in expected_keys}
    model.load_state_dict(filtered_state, strict=True)
    model.eval()
    return model


class SpeakerBackend:
    """Lazy local ECAPA/WavLM embedding backend with fixed weights."""

    def __init__(
        self,
        speaker_dir: Path | None,
        *,
        fingerprint: Callable[[Path], dict[str, Any] | None] = common.file_fingerprint,
    ) -> None:
        self.speaker_dir = speaker_dir
        self._fingerprint = fingerprint
        self._model: Any = None
        self._torch: Any = None
        self._device = common.TORCH_DEVICE
        self._loaded = False
        self._load_error: str | None = None
        self._pinned_cache: tuple[tuple[str, str], str | None] | None = None

    def _resolved(self) -> tuple[str, Path, Path] | None:
        if self.speaker_dir is None:
            return None
        return resolve_speaker_weights(self.speaker_dir)

    def _verify_pinned(self, sv_path: Path, ssl_path: Path) -> str | None:
        cache_key = (str(sv_path), str(ssl_path))
        if self._pinned_cache is not None and self._pinned_cache[0] == cache_key:
            return self._pinned_cache[1]
        error = verify_pinned_speaker_weights(sv_path, ssl_path, fingerprint=self._fingerprint)
        self._pinned_cache = (cache_key, error)
        return error

    def preflight_error(self) -> str | None:
        """Static unavailability error (without loading checkpoints)."""
        if self.speaker_dir is None:
            return common.unavailable("speaker", "disabled")
        resolved = self._resolved()
        if resolved is None:
            return common.unavailable(
                "speaker",
                f"weights_missing:{SPEAKER_DEFAULT_SV_REL}|{SPEAKER_DEFAULT_SSL_REL}",
            )
        _layout, sv_path, ssl_path = resolved
        hash_error = self._verify_pinned(sv_path, ssl_path)
        if hash_error is not None:
            return hash_error
        missing = common.missing_modules(SPEAKER_REQUIRED_PACKAGES)
        if missing:
            return common.unavailable("speaker", f"package_missing:{','.join(missing)}")
        cuda_status, cuda_reason = common.torch_cuda_status()
        if cuda_status != "ready":
            return common.unavailable("speaker", cuda_reason or cuda_status)
        return None

    def _load(self) -> bool:
        if self._loaded:
            return self._model is not None
        self._loaded = True
        preflight = self.preflight_error()
        if preflight is not None:
            self._load_error = preflight
            return False
        resolved = self._resolved()
        if resolved is None:  # pragma: no cover - guarded by preflight
            self._load_error = common.unavailable(
                "speaker",
                f"weights_missing:{SPEAKER_DEFAULT_SV_REL}|{SPEAKER_DEFAULT_SSL_REL}",
            )
            return False
        _layout, sv_path, ssl_path = resolved
        try:
            torch = importlib.import_module("torch")
            interfaces = importlib.import_module("s3prl.upstream.interfaces")
            wavlm_module = importlib.import_module("s3prl.upstream.wavlm.WavLM")
            ecapa_module = importlib.import_module("omnivoice.eval.models.ecapa_tdnn_wavlm")
        except ImportError as exc:
            self._load_error = common.unavailable("speaker", f"package_missing:{common.exception_reason(exc)}")
            return False
        cuda_status, cuda_reason = common.torch_cuda_status()
        if cuda_status != "ready":
            self._load_error = common.unavailable("speaker", cuda_reason or cuda_status)
            return False
        try:
            expert = _make_wavlm_expert(torch, interfaces, wavlm_module, ssl_path)
            model = _build_ecapa_model(torch, ecapa_module, expert, sv_path)
            model = model.to(self._device)
        except Exception as exc:
            self._load_error = common.failed("speaker", f"load_failed:{common.exception_reason(exc)}")
            return False
        self._torch = torch
        self._model = model
        self._load_error = None
        return True

    def _embed(self, wave16: np.ndarray) -> np.ndarray:
        torch = self._torch
        model = self._model
        tensor = torch.from_numpy(np.ascontiguousarray(wave16, dtype=np.float32)).to(self._device)
        with torch.no_grad():
            output = model([tensor])[0]
        vector = output.detach().cpu().numpy().astype(np.float64).reshape(-1)
        return _unit(vector)

    def measure(
        self,
        x: np.ndarray,
        sr: int,
        duration_s: float,
    ) -> tuple[dict[str, float | None], list[dict[str, Any]], list[str], list[float] | None]:
        metrics: dict[str, float | None] = {key: None for key in SPEAKER_METRIC_KEYS}
        flags: list[dict[str, Any]] = []
        errors: list[str] = []
        embedding: list[float] | None = None

        preflight = self.preflight_error()
        if preflight is not None:
            errors.append(preflight)
            return metrics, flags, errors, embedding
        if duration_s <= 0.0 or len(x) == 0:
            errors.append(common.not_applicable("speaker", "empty_audio"))
            return metrics, flags, errors, embedding
        if duration_s < SPEAKER_MIN_DURATION_S:
            errors.append(common.not_applicable("speaker", "too_short"))
            return metrics, flags, errors, embedding
        if not self._load():
            errors.append(self._load_error or common.failed("speaker", "load_failed"))
            return metrics, flags, errors, embedding

        try:
            wave16 = common.resample_mono(x, sr, SPEAKER_SAMPLE_RATE)
        except common.ResamplerUnavailableError as exc:
            errors.append(common.unavailable("speaker", f"resampler_unavailable:{exc}"))
            return metrics, flags, errors, embedding
        except Exception as exc:
            errors.append(common.failed("speaker", f"resample_failed:{common.exception_reason(exc)}"))
            return metrics, flags, errors, embedding
        if wave16.size == 0:
            errors.append(common.not_applicable("speaker", "empty_audio"))
            return metrics, flags, errors, embedding

        try:
            full = self._embed(wave16)
        except Exception as exc:
            errors.append(common.failed("speaker", f"inference_failed:{common.exception_reason(exc)}"))
            return metrics, flags, errors, embedding
        embedding = [round(float(value), 6) for value in full]

        windows = window_plan(duration_s)
        if len(windows) < 2:
            errors.append(common.not_applicable("speaker", "drift_short_duration"))
            return metrics, flags, errors, embedding

        window_embeddings: list[np.ndarray] = []
        win_samples = int(round(SPEAKER_WINDOW_S * SPEAKER_SAMPLE_RATE))
        for start_s, end_s in windows:
            start = max(0, int(round(start_s * SPEAKER_SAMPLE_RATE)))
            end = min(int(wave16.size), int(round(end_s * SPEAKER_SAMPLE_RATE)))
            segment = wave16[start : max(start, end)]
            if segment.size < win_samples:
                pad = np.zeros(win_samples - segment.size, dtype=np.float32)
                segment = np.concatenate([segment, pad])
            try:
                window_embeddings.append(self._embed(segment))
            except Exception as exc:
                errors.append(
                    common.failed("speaker", f"window_inference_failed:{common.exception_reason(exc)}")
                )
                return metrics, flags, errors, embedding

        try:
            drift_metrics, drift_flags = drift_summary(
                window_embeddings,
                windows,
                full,
                threshold=SPEAKER_DRIFT_ADJACENT_COS_THRESHOLD,
                duration_s=duration_s,
            )
        except Exception as exc:
            errors.append(common.failed("speaker", f"drift_failed:{common.exception_reason(exc)}"))
            return metrics, flags, errors, embedding
        metrics.update(drift_metrics)
        flags.extend(drift_flags)
        return metrics, flags, errors, embedding

    def _weights_metadata(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        if self.speaker_dir is None:
            return entries
        resolved = self._resolved()
        if resolved is None:
            for role, rel, expected in (
                ("speaker_similarity", SPEAKER_DEFAULT_SV_REL, SPEAKER_SV_WEIGHT_SHA256),
                ("wavlm_large", SPEAKER_DEFAULT_SSL_REL, SPEAKER_SSL_WEIGHT_SHA256),
            ):
                entries.append({
                    "role": role,
                    "relative_path": rel,
                    "expected_sha256": expected,
                    "present": False,
                })
            return entries
        layout, sv_path, ssl_path = resolved
        base = self.speaker_dir
        entries.extend([
            {
                "role": "speaker_similarity",
                "layout": layout,
                "relative_path": sv_path.relative_to(base).as_posix(),
                "expected_sha256": SPEAKER_SV_WEIGHT_SHA256,
                "present": True,
            },
            {
                "role": "wavlm_large",
                "layout": layout,
                "relative_path": ssl_path.relative_to(base).as_posix(),
                "expected_sha256": SPEAKER_SSL_WEIGHT_SHA256,
                "present": True,
            },
        ])
        for entry, path in zip(entries, (sv_path, ssl_path), strict=True):
            fingerprint = self._fingerprint(path)
            if fingerprint:
                entry["size_bytes"] = fingerprint.get("size_bytes")
                entry["sha256"] = fingerprint.get("sha256")
        return entries

    def metadata(self) -> dict[str, Any]:
        missing = common.missing_modules(SPEAKER_REQUIRED_PACKAGES)
        resolved = self._resolved()
        weight_files = self._weights_metadata()
        has_hash_mismatch = any(
            entry.get("present")
            and (
                not isinstance(entry.get("sha256"), str)
                or entry.get("sha256") != entry.get("expected_sha256")
            )
            for entry in weight_files
        )
        if self.speaker_dir is None:
            status = "disabled"
        elif resolved is None:
            status = "weights_missing"
        elif has_hash_mismatch:
            status = "weights_hash_mismatch"
        elif missing:
            status = "package_missing"
        else:
            cuda_status, _cuda_reason = common.torch_cuda_status()
            status = "ready" if cuda_status == "ready" else cuda_status
        return {
            "enabled": self.speaker_dir is not None,
            "status": status,
            "dir": self.speaker_dir.as_posix() if self.speaker_dir is not None else None,
            "device": self._device,
            "layouts": [list(layout) for layout in SPEAKER_LAYOUTS],
            "resolved_layout": resolved[0] if resolved is not None else None,
            "expected_weights_sha256": {
                "speaker_similarity": SPEAKER_SV_WEIGHT_SHA256,
                "wavlm_large": SPEAKER_SSL_WEIGHT_SHA256,
            },
            "weight_files": weight_files,
            "required_packages": list(SPEAKER_REQUIRED_PACKAGES),
            "missing_packages": missing,
            "versions": {
                "torch": common.package_version(("torch",)),
                "torchaudio": common.package_version(("torchaudio",)),
                "s3prl": common.package_version(("s3prl",)),
                "omnivoice": common.package_version(("omnivoice",)),
            },
            "params": SPEAKER_PARAMS,
            "resampler": common.resampler_metadata(),
            "metric_keys": list(SPEAKER_METRIC_KEYS),
            "flag_codes": list(SPEAKER_FLAG_CODES),
        }
