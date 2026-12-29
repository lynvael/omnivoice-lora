"""Training-config contract validation against the vendor TrainingConfig annotations (stdlib only)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

from mita import paths
from mita.remote import common


class ConfigError(common.RemoteError):
    """Invalid training config JSON or contract violation."""


OPTIONAL_TRAINING_KEYS = frozenset({"data_config", "output_dir", "deepspeed_config"})
ALLOWED_MODULES_TO_SAVE = ("audio_embeddings", "audio_heads")

# Fixed model/architecture/optimizer contract (independent of the files being validated).
FIXED_VALUES: dict[str, Any] = {
    "llm_name_or_path": "Qwen/Qwen3-0.6B",
    "init_from_checkpoint": "k2-fsa/OmniVoice",
    "resume_from_checkpoint": None,
    "audio_vocab_size": 1025,
    "audio_mask_id": 1024,
    "num_audio_codebook": 8,
    "audio_codebook_weights": [8, 8, 6, 6, 4, 4, 2, 2],
    "language_ratio": 1.0,
    "instruct_ratio": 1.0,
    "only_instruct_ratio": 0.0,
    "prompt_ratio_range": [0.0, 0.0],
    "drop_cond_ratio": 0.1,
    "mask_ratio_range": [0.0, 1.0],
    "use_pinyin_ratio": 0.0,
    "use_lora": True,
    "lora_bias": "none",
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "lr_scheduler_type": "cosine",
    "warmup_type": "ratio",
    "warmup_ratio": 0.05,
    "warmup_steps": 0,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "seed": 42,
    "batch_tokens": 2048,
    "gradient_accumulation_steps": 1,
    "max_batch_size": 32,
    "max_sample_tokens": 256,
    "min_sample_tokens": 11,
    "num_workers": 2,
    "keep_last_n_checkpoints": -1,
    "mixed_precision": "bf16",
    "allow_tf32": True,
    "attn_implementation": "sdpa",
    "use_deepspeed": False,
}

# Experiment knobs allowed to differ from the base contract.
TUNABLE_KEYS = frozenset({
    "learning_rate",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "lora_modules_to_save",
    "steps",
    "logging_steps",
    "eval_steps",
    "save_steps",
})

_BOOL_FIELDS = frozenset({"use_lora", "allow_tf32", "use_deepspeed"})
_INT_FIELDS = frozenset({
    "audio_vocab_size", "audio_mask_id", "num_audio_codebook", "lora_r", "lora_alpha", "seed",
    "batch_tokens", "gradient_accumulation_steps", "max_batch_size", "max_sample_tokens",
    "min_sample_tokens", "num_workers", "steps", "logging_steps", "eval_steps", "save_steps",
    "keep_last_n_checkpoints", "warmup_steps",
})
_FLOAT_FIELDS = frozenset({
    "language_ratio", "instruct_ratio", "only_instruct_ratio", "drop_cond_ratio", "use_pinyin_ratio",
    "lora_dropout", "learning_rate", "warmup_ratio", "weight_decay", "max_grad_norm",
})
_STR_FIELDS = frozenset({
    "llm_name_or_path", "lora_bias", "lr_scheduler_type", "warmup_type", "mixed_precision",
    "attn_implementation",
})
_NULLABLE_STR_FIELDS = frozenset({"init_from_checkpoint", "resume_from_checkpoint"}) | OPTIONAL_TRAINING_KEYS
_LIST_STR_FIELDS = frozenset({"lora_target_modules", "lora_modules_to_save"})
_RANGE_FIELDS = frozenset({"prompt_ratio_range", "mask_ratio_range"})

_FIELDS_CACHE: dict[str, tuple[str, ...]] = {}
_CLASS_CACHE: dict[str, Any] = {}


def _load_vendor_config_module(config_py: Path) -> Any:
    spec = importlib.util.spec_from_file_location("_mita_remote_training_config", config_py)
    if spec is None or spec.loader is None:
        raise ConfigError(f"cannot load TrainingConfig source from {config_py}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def _vendor_config_path(repo_root: str | Path | None) -> Path:
    root = paths.repo_root() if repo_root is None else Path(repo_root)
    return (root / "vendor" / "OmniVoice" / "omnivoice" / "training" / "config.py").resolve()


def training_config_fields(repo_root: str | Path | None = None) -> tuple[str, ...]:
    """Field names of the vendor ``TrainingConfig`` dataclass, read from source (no torch)."""
    config_py = _vendor_config_path(repo_root)
    key = str(config_py)
    if key not in _FIELDS_CACHE:
        if not config_py.is_file():
            raise ConfigError(f"vendor TrainingConfig source not found: {config_py}")
        module = _load_vendor_config_module(config_py)
        annotations = getattr(getattr(module, "TrainingConfig", None), "__annotations__", None)
        if not isinstance(annotations, dict) or not annotations:
            raise ConfigError(f"TrainingConfig annotations not found in {config_py}")
        _FIELDS_CACHE[key] = tuple(annotations)
    return _FIELDS_CACHE[key]


def training_config_class(repo_root: str | Path | None = None) -> Any:
    config_py = _vendor_config_path(repo_root)
    key = str(config_py)
    if key not in _CLASS_CACHE:
        if not config_py.is_file():
            raise ConfigError(f"vendor TrainingConfig source not found: {config_py}")
        cls = getattr(_load_vendor_config_module(config_py), "TrainingConfig", None)
        if cls is None:
            raise ConfigError(f"TrainingConfig class not found in {config_py}")
        _CLASS_CACHE[key] = cls
    return _CLASS_CACHE[key]


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _type_problem(key: str, value: Any) -> str | None:
    if key in _NULLABLE_STR_FIELDS:
        if value is None or isinstance(value, str):
            return None
        return f"{key} must be a string or null, got {type(value).__name__}"
    if key in _BOOL_FIELDS:
        if isinstance(value, bool):
            return None
        return f"{key} must be a boolean, got {type(value).__name__}"
    if key in _INT_FIELDS:
        if isinstance(value, int) and not isinstance(value, bool):
            return None
        return f"{key} must be an integer, got {type(value).__name__}"
    if key in _FLOAT_FIELDS:
        if _is_number(value):
            return None
        return f"{key} must be a finite number, got {value!r}"
    if key in _STR_FIELDS:
        if isinstance(value, str):
            return None
        return f"{key} must be a string, got {type(value).__name__}"
    if key in _LIST_STR_FIELDS:
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return None
        return f"{key} must be a list of strings, got {value!r}"
    if key == "audio_codebook_weights":
        if isinstance(value, list) and value and all(_is_number(item) for item in value):
            return None
        return f"{key} must be a non-empty list of numbers, got {value!r}"
    if key in _RANGE_FIELDS:
        if isinstance(value, list) and len(value) == 2 and all(_is_number(item) for item in value):
            return None
        return f"{key} must be a two-number list, got {value!r}"
    return None


def _tunable_problems(doc: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for key in ("steps", "logging_steps", "eval_steps", "save_steps", "lora_r", "lora_alpha"):
        value = doc.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value <= 0:
            problems.append(f"{key} must be positive, got {value}")
    lr = doc.get("learning_rate")
    if _is_number(lr) and float(lr) <= 0:
        problems.append(f"learning_rate must be positive, got {lr!r}")
    dropout = doc.get("lora_dropout")
    if _is_number(dropout) and not 0.0 <= float(dropout) <= 1.0:
        problems.append(f"lora_dropout must be within [0, 1], got {dropout!r}")
    modules = doc.get("lora_modules_to_save")
    if isinstance(modules, list) and all(isinstance(item, str) for item in modules):
        unknown = [item for item in modules if item not in ALLOWED_MODULES_TO_SAVE]
        if unknown:
            problems.append(f"lora_modules_to_save has unknown modules {unknown}")
        if len(set(modules)) != len(modules):
            problems.append(f"lora_modules_to_save has duplicates: {modules}")
    return problems


def validate_config_doc(
    doc: Any,
    *,
    repo_root: str | Path | None = None,
    fields: tuple[str, ...] | list[str] | None = None,
) -> list[str]:
    """Return human-readable contract problems for a raw config JSON object."""
    if not isinstance(doc, dict):
        return [f"config must be a JSON object, got {type(doc).__name__}"]
    field_list = training_config_fields(repo_root) if fields is None else tuple(fields)
    fields_set = set(field_list)
    problems: list[str] = []
    contract_keys = fields_set - OPTIONAL_TRAINING_KEYS
    expected_keys = set(FIXED_VALUES) | set(TUNABLE_KEYS)
    if contract_keys != expected_keys:
        problems.append(
            "contract out of sync with vendor TrainingConfig: missing expected values "
            f"{sorted(contract_keys - expected_keys)}, unknown contract keys {sorted(expected_keys - contract_keys)}"
        )
    raw_keys = set(doc)
    dropped = sorted(raw_keys - fields_set)
    if dropped:
        problems.append(f"unknown keys would be dropped by TrainingConfig.from_json: {dropped}")
    missing = sorted(fields_set - raw_keys - OPTIONAL_TRAINING_KEYS)
    if missing:
        problems.append(f"keys missing from config (silent dataclass defaults): {missing}")

    type_problems = []
    for key in sorted(raw_keys & fields_set):
        problem = _type_problem(key, doc[key])
        if problem:
            type_problems.append(problem)
    if type_problems:
        problems.append("invalid value types: " + "; ".join(type_problems))

    changed: list[str] = []
    for key in sorted(set(FIXED_VALUES) & raw_keys):
        try:
            same = canonical_json(doc[key]) == canonical_json(FIXED_VALUES[key])
        except ValueError:
            same = False
        if not same:
            changed.append(f"{key}: expected {FIXED_VALUES[key]!r}, got {doc[key]!r}")
    if changed:
        problems.append("values differ from the contract: " + "; ".join(changed))
    tunable = _tunable_problems(doc)
    if tunable:
        problems.append("out-of-contract values: " + "; ".join(tunable))
    return problems


def validate_config_file(
    path: str | Path,
    *,
    repo_root: str | Path | None = None,
    fields: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"config file not found: {config_path}")
    try:
        doc = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot parse config {config_path}: {exc}") from exc
    problems = validate_config_doc(doc, repo_root=repo_root, fields=fields)
    if problems:
        raise ConfigError(f"config contract failed for {config_path}: " + "; ".join(problems))
    return doc
