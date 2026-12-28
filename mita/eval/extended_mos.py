"""Optional MOS adapter: NISQA v2.0 DIM (official source).

NISQA uses the pinned official source at commit ``fe84f0...`` from a fixed
local directory. The imported module bytes (``NISQA_lib.py``) and the local
checkpoint are SHA-256 checked against pinned values before execution/load;
the checkpoint is loaded with ``torch.load(..., weights_only=True)`` only.

No automatic downloads and no remote torch.hub calls are performed.
"""

from __future__ import annotations

import hashlib
import importlib
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from mita.eval import extended_common as common

NISQA_ALGO_VERSION = "nisqa-v2.0-official-src"
NISQA_COMMIT = "fe84f0f252abec382b24367d5b22498a7ce34dbb"
NISQA_ARCHIVE_SHA256 = "751a57bb873660d376d436f3d06e52b70a88befefa7a0294d36389eea893daca"
NISQA_CODE_SHA256 = "f3ace1c00e21ae06e5d0fed9710f4e988c13685b2316a3b3ded46607fb25b71e"
NISQA_WEIGHTS_SHA256 = "7ec4cf937514dd3f8860b21e66fabd8ca87a168572675ef8d979c4c4ad2e805c"
NISQA_SAMPLE_RATE = 48000.0
NISQA_MODEL_TYPE = "NISQA_DIM"
NISQA_REQUIRED_PACKAGES = ("torch", "torchaudio", "librosa", "numpy", "pandas", "matplotlib", "tqdm", "scipy")
NISQA_METRIC_KEYS = (
    "nisqa_mos",
    "nisqa_noisiness",
    "nisqa_discontinuity",
    "nisqa_coloration",
    "nisqa_loudness",
)
NISQA_OUTPUT_ORDER = list(NISQA_METRIC_KEYS)

# Fixed layouts relative to nisqa_dir, checked in this order.
NISQA_LAYOUTS: tuple[tuple[str, str, str], ...] = (
    ("models_nisqa", "src/nisqa/NISQA_lib.py", "src/weights/nisqa.tar"),
    ("nisqa_src", "nisqa/NISQA_lib.py", "weights/nisqa.tar"),
)

_NISQA_MODEL_ARG_KEYS = (
    "ms_seg_length",
    "ms_n_mels",
    "cnn_model",
    "cnn_c_out_1",
    "cnn_c_out_2",
    "cnn_c_out_3",
    "cnn_kernel_size",
    "cnn_dropout",
    "cnn_pool_1",
    "cnn_pool_2",
    "cnn_pool_3",
    "cnn_fc_out_h",
    "td",
    "td_sa_d_model",
    "td_sa_nhead",
    "td_sa_pos_enc",
    "td_sa_num_layers",
    "td_sa_h",
    "td_sa_dropout",
    "td_lstm_h",
    "td_lstm_num_layers",
    "td_lstm_dropout",
    "td_lstm_bidirectional",
    "td_2",
    "td_2_sa_d_model",
    "td_2_sa_nhead",
    "td_2_sa_pos_enc",
    "td_2_sa_num_layers",
    "td_2_sa_h",
    "td_2_sa_dropout",
    "td_2_lstm_h",
    "td_2_lstm_num_layers",
    "td_2_lstm_dropout",
    "td_2_lstm_bidirectional",
    "pool",
    "pool_att_h",
    "pool_att_dropout",
)


def _safe_torch_load(torch: Any, path: Path) -> Any:
    """Explicit safe load; never falls back to unsafe pickle."""
    return torch.load(path, map_location="cpu", weights_only=True)


class NisqaBackend:
    """NISQA v2.0 DIM five-output adapter using pinned official local source."""

    def __init__(
        self,
        nisqa_dir: Path | None,
        *,
        fingerprint: Callable[[Path], dict[str, Any] | None] = common.file_fingerprint,
    ) -> None:
        self.nisqa_dir = nisqa_dir
        self._fingerprint = fingerprint
        self._model: Any = None
        self._module: Any = None
        self._torch: Any = None
        self._librosa: Any = None
        self._device = common.TORCH_DEVICE
        self._args: Any = None
        self._loaded = False
        self._load_error: str | None = None
        self._code_bytes: bytes | None = None
        self._code_verified = False
        self._code_error: str | None = None
        self._resolved_layout: tuple[str, Path, Path] | None = None
        self._layout_checked = False

    def _candidate_layouts(self) -> list[tuple[str, Path, Path]]:
        if self.nisqa_dir is None:
            return []
        return [
            (layout, self.nisqa_dir / code_rel, self.nisqa_dir / weights_rel)
            for layout, code_rel, weights_rel in NISQA_LAYOUTS
        ]

    def _select_layout(self) -> tuple[str, Path, Path] | None:
        if self._layout_checked:
            return self._resolved_layout
        self._layout_checked = True
        candidates = self._candidate_layouts()
        for layout, code_path, weights_path in candidates:
            if code_path.is_file() and weights_path.is_file():
                self._resolved_layout = (layout, code_path, weights_path)
                return self._resolved_layout
        self._resolved_layout = None
        return None

    def _missing_files_error(self) -> str:
        candidates = self._candidate_layouts()
        prefer = next(
            (
                item
                for item in candidates
                if item[1].is_file() or item[2].is_file()
            ),
            candidates[0] if candidates else None,
        )
        if prefer is None:  # pragma: no cover - guarded by caller
            return common.unavailable("nisqa", "files_missing")
        _layout, code_path, weights_path = prefer
        code_rel = code_path.relative_to(self.nisqa_dir).as_posix() if self.nisqa_dir else code_path.name
        weights_rel = weights_path.relative_to(self.nisqa_dir).as_posix() if self.nisqa_dir else weights_path.name
        code_present = code_path.is_file()
        weights_present = weights_path.is_file()
        if not code_present and not weights_present:
            return common.unavailable("nisqa", f"files_missing:{code_rel}|{weights_rel}")
        if not code_present:
            return common.unavailable("nisqa", f"code_missing:{code_rel}")
        return common.unavailable("nisqa", f"weights_missing:{weights_rel}")

    def _verify_code(self) -> tuple[bool, str | None]:
        if self._code_verified:
            return self._code_bytes is not None, self._code_error
        self._code_verified = True
        resolved = self._select_layout()
        if resolved is None:
            return False, self._missing_files_error()
        _layout, code_path, _weights_path = resolved
        try:
            data = code_path.read_bytes()
            actual = hashlib.sha256(data).hexdigest()
        except OSError as exc:
            self._code_error = common.failed("nisqa", f"code_read_failed:{common.exception_reason(exc)}")
            return False, self._code_error
        if actual != NISQA_CODE_SHA256:
            self._code_error = common.failed(
                "nisqa",
                f"code_hash_mismatch:expected={NISQA_CODE_SHA256},actual={actual}",
            )
            return False, self._code_error
        self._code_bytes = data
        self._code_error = None
        return True, None

    def preflight_error(self) -> str | None:
        if self.nisqa_dir is None:
            return common.unavailable("nisqa", "disabled")
        resolved = self._select_layout()
        if resolved is None:
            return self._missing_files_error()
        missing = common.missing_modules(NISQA_REQUIRED_PACKAGES)
        if missing:
            return common.unavailable("nisqa", f"package_missing:{','.join(missing)}")
        ok, error = self._verify_code()
        if not ok:
            return error
        cuda_status, cuda_reason = common.torch_cuda_status()
        if cuda_status != "ready":
            return common.unavailable("nisqa", cuda_reason or cuda_status)
        return None

    def _weights_hash_ok(self, weights_path: Path) -> tuple[bool, str | None]:
        info = self._fingerprint(weights_path)
        actual = info.get("sha256") if isinstance(info, dict) else None
        if not isinstance(actual, str):
            return False, common.failed("nisqa", "weights_read_failed")
        if actual != NISQA_WEIGHTS_SHA256:
            return False, common.failed(
                "nisqa",
                f"weights_hash_mismatch:expected={NISQA_WEIGHTS_SHA256},actual={actual}",
            )
        return True, None

    def _load(self) -> bool:
        if self._loaded:
            return self._model is not None
        self._loaded = True
        preflight = self.preflight_error()
        if preflight is not None:
            self._load_error = preflight
            return False
        resolved = self._select_layout()
        if resolved is None or self._code_bytes is None:  # pragma: no cover
            self._load_error = self._missing_files_error()
            return False
        _layout, code_path, weights_path = resolved
        ok, error = self._weights_hash_ok(weights_path)
        if not ok:
            self._load_error = error
            return False
        try:
            torch = importlib.import_module("torch")
            librosa = importlib.import_module("librosa")
        except ImportError as exc:
            self._load_error = common.unavailable("nisqa", f"package_missing:{common.exception_reason(exc)}")
            return False
        cuda_status, cuda_reason = common.torch_cuda_status()
        if cuda_status != "ready":
            self._load_error = common.unavailable("nisqa", cuda_reason or cuda_status)
            return False
        try:
            module_name = "_mita_verified_nisqa_lib_v1"
            module = types.ModuleType(module_name)
            module.__file__ = str(code_path)
            code = compile(self._code_bytes, str(code_path), "exec")
            exec(code, module.__dict__)  # noqa: S102 - pinned SHA-256 verified official source
            checkpoint = _safe_torch_load(torch, weights_path)
            if (
                not isinstance(checkpoint, dict)
                or "args" not in checkpoint
                or "model_state_dict" not in checkpoint
            ):
                raise ValueError("unexpected_nisqa_checkpoint")
            args = checkpoint["args"]
            if not isinstance(args, dict):
                raise ValueError("unexpected_nisqa_args")
            if args.get("model") != NISQA_MODEL_TYPE:
                raise ValueError(f"unexpected_nisqa_model:{args.get('model')}")
            model_args = {key: args[key] for key in _NISQA_MODEL_ARG_KEYS}
            model = module.NISQA_DIM(**model_args)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            model.eval()
            model = model.to(self._device)
        except Exception as exc:
            self._load_error = common.failed("nisqa", f"load_failed:{common.exception_reason(exc)}")
            return False
        self._torch = torch
        self._librosa = librosa
        self._module = module
        self._args = args
        self._model = model
        self._load_error = None
        return True

    def _melspec(self, wave48: np.ndarray) -> np.ndarray:
        librosa = self._librosa
        args = self._args
        sr = NISQA_SAMPLE_RATE
        hop_length = int(sr * args["ms_hop_length"])
        win_length = int(sr * args["ms_win_length"])
        spectrogram = librosa.feature.melspectrogram(
            y=np.asarray(wave48, dtype=np.float32),
            sr=sr,
            S=None,
            n_fft=args["ms_n_fft"],
            hop_length=hop_length,
            win_length=win_length,
            window="hann",
            center=True,
            pad_mode="reflect",
            power=1.0,
            n_mels=args["ms_n_mels"],
            fmin=0.0,
            fmax=args["ms_fmax"],
            htk=False,
            norm="slaney",
        )
        return librosa.core.amplitude_to_db(spectrogram, ref=1.0, amin=1e-4, top_db=80.0)

    def measure(
        self,
        x: np.ndarray,
        sr: int,
        duration_s: float,
    ) -> tuple[dict[str, float | None], list[dict[str, Any]], list[str]]:
        metrics: dict[str, float | None] = {key: None for key in NISQA_METRIC_KEYS}
        flags: list[dict[str, Any]] = []
        errors: list[str] = []
        preflight = self.preflight_error()
        if preflight is not None:
            errors.append(preflight)
            return metrics, flags, errors
        if duration_s <= 0.0 or len(x) == 0:
            errors.append(common.not_applicable("nisqa", "empty_audio"))
            return metrics, flags, errors
        if not self._load():
            errors.append(self._load_error or common.failed("nisqa", "load_failed"))
            return metrics, flags, errors
        try:
            wave48 = common.resample_mono(x, sr, int(NISQA_SAMPLE_RATE))
        except common.ResamplerUnavailableError as exc:
            errors.append(common.unavailable("nisqa", f"resampler_unavailable:{exc}"))
            return metrics, flags, errors
        except Exception as exc:
            errors.append(common.failed("nisqa", f"resample_failed:{common.exception_reason(exc)}"))
            return metrics, flags, errors
        torch = self._torch
        try:
            spec = self._melspec(wave48)
            segmented, n_wins = self._module.segment_specs(
                "<decoded-input>",
                spec,
                int(self._args["ms_seg_length"]),
                int(self._args["ms_seg_hop_length"]),
                int(self._args["ms_max_segments"]),
            )
            n_wins_value = int(np.asarray(n_wins).reshape(-1)[0])
            batch = torch.as_tensor(segmented, dtype=torch.float32, device=self._device).unsqueeze(0)
            n_wins_tensor = torch.tensor([n_wins_value], dtype=torch.long, device=self._device)
            with torch.no_grad():
                output = self._model(batch, n_wins_tensor)
            values = output.detach().cpu().numpy().astype(np.float64).reshape(-1)
        except Exception as exc:
            message = str(exc).lower()
            if "too short" in message or "seg_length" in message:
                errors.append(common.not_applicable("nisqa", "input_too_short"))
            elif "max_length" in message or "too long" in message:
                errors.append(common.not_applicable("nisqa", "input_too_long"))
            else:
                errors.append(common.failed("nisqa", f"inference_failed:{common.exception_reason(exc)}"))
            return metrics, flags, errors
        if values.size != len(NISQA_METRIC_KEYS) or not np.all(np.isfinite(values)):
            errors.append(common.failed("nisqa", "non_finite_or_unexpected_output"))
            return metrics, flags, errors
        for key, value in zip(NISQA_METRIC_KEYS, values, strict=True):
            metrics[key] = common.num(float(value))
        return metrics, flags, errors

    def _status(self) -> tuple[str, str | None]:
        if self.nisqa_dir is None:
            return "disabled", None
        resolved = self._select_layout()
        if resolved is None:
            return "files_missing", self._missing_files_error()
        missing = common.missing_modules(NISQA_REQUIRED_PACKAGES)
        if missing:
            return "package_missing", common.unavailable("nisqa", f"package_missing:{','.join(missing)}")
        ok, error = self._verify_code()
        if not ok:
            return "code_hash_mismatch", error
        _layout, _code_path, weights_path = resolved
        ok, error = self._weights_hash_ok(weights_path)
        if not ok:
            return "weights_hash_mismatch", error
        cuda_status, cuda_reason = common.torch_cuda_status()
        if cuda_status != "ready":
            return cuda_status, common.unavailable("nisqa", cuda_reason or cuda_status)
        return "ready", None

    def _file_entries(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        code_entries: list[dict[str, Any]] = []
        weight_entries: list[dict[str, Any]] = []
        if self.nisqa_dir is None:
            return code_entries, weight_entries
        resolved = self._select_layout()
        if resolved is not None:
            layout, code_path, weights_path = resolved
            code_rel = code_path.relative_to(self.nisqa_dir).as_posix()
            weights_rel = weights_path.relative_to(self.nisqa_dir).as_posix()
        else:
            candidates = self._candidate_layouts()
            prefer = next((item for item in candidates if item[1].is_file() or item[2].is_file()), candidates[0])
            layout, code_path, weights_path = prefer
            code_rel = code_path.relative_to(self.nisqa_dir).as_posix()
            weights_rel = weights_path.relative_to(self.nisqa_dir).as_posix()
        for role, rel, path, expected_sha, entries in (
            ("nisqa_lib", code_rel, code_path, NISQA_CODE_SHA256, code_entries),
            ("nisqa_weights", weights_rel, weights_path, NISQA_WEIGHTS_SHA256, weight_entries),
        ):
            entry: dict[str, Any] = {
                "role": role,
                "layout": layout,
                "relative_path": rel,
                "expected_sha256": expected_sha,
                "present": path.is_file(),
            }
            info = self._fingerprint(path) if path.is_file() else None
            if isinstance(info, dict):
                entry["size_bytes"] = info.get("size_bytes")
                entry["sha256"] = info.get("sha256")
            entries.append(entry)
        return code_entries, weight_entries

    def metadata(self) -> dict[str, Any]:
        status, reason = self._status()
        code_entries, weight_entries = self._file_entries()
        missing = common.missing_modules(NISQA_REQUIRED_PACKAGES)
        resolved = self._select_layout()
        return {
            "enabled": self.nisqa_dir is not None,
            "status": status,
            "reason": reason,
            "dir": self.nisqa_dir.as_posix() if self.nisqa_dir is not None else None,
            "device": self._device,
            "official_commit": NISQA_COMMIT,
            "archive_expected_sha256": NISQA_ARCHIVE_SHA256,
            "layouts": [list(layout) for layout in NISQA_LAYOUTS],
            "resolved_layout": resolved[0] if resolved is not None else None,
            "code_files": code_entries,
            "weight_files": weight_entries,
            "required_packages": list(NISQA_REQUIRED_PACKAGES),
            "missing_packages": missing,
            "versions": {
                "torch": common.package_version(("torch",)),
                "librosa": common.package_version(("librosa",)),
                "numpy": common.package_version(("numpy",)),
            },
            "sample_rate": NISQA_SAMPLE_RATE,
            "output_order": list(NISQA_OUTPUT_ORDER),
            "metric_keys": list(NISQA_METRIC_KEYS),
            "params": {
                "model": NISQA_MODEL_TYPE,
                "official_source_sha256_verified_before_exec": True,
                "weights_sha256_verified_before_load": True,
                "torch_load_weights_only": True,
                "model_arg_keys": list(_NISQA_MODEL_ARG_KEYS),
                "resampler": common.resampler_metadata(),
            },
            "license": {
                "code": "MIT",
                "weights": "CC BY-NC-SA 4.0 (attribution, non-commercial, share-alike)",
            },
        }
