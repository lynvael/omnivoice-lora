"""LoRA/model inspection checks ported from preflight (torch/vendor imports are lazy)."""

from __future__ import annotations

import gc
import math
import sys
from pathlib import Path
from typing import Any

from mita.remote.training.scheduler import (
    cfg_get,
    expected_scheduler_lr,
    observe_scheduler,
    scheduler_checkpoints,
    scheduler_plan,
)

LORA_CHECK_ID = "lora: build real model and inspect actual LoRA/optimizer/scheduler"


def normalize_peft_module_name(name: str) -> str:
    for prefix in ("base_model.model.", "model."):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def classify_trainable_param(name: str, modules_to_save: tuple[str, ...] | list[str]) -> str:
    if "lora_" in name:
        return "lora"
    normalized = normalize_peft_module_name(name)
    known = list(dict.fromkeys([*modules_to_save, "audio_embeddings", "audio_heads"]))
    marker = ".modules_to_save."
    if marker in normalized:
        module_path = normalized.split(marker, 1)[0]
        for module in known:
            if module_path == module or module_path.startswith(module + "."):
                return module
        return "other"
    for module in known:
        if normalized == module or normalized.startswith(module + "."):
            return module
    return "other"


def summarize_param_groups(
    named_params: list[tuple[str, bool, int]] | Any,
    modules_to_save: tuple[str, ...] | list[str],
) -> tuple[int, int, dict[str, int]]:
    base = sorted(dict.fromkeys([*map(str, modules_to_save), "audio_embeddings", "audio_heads"]))
    groups: dict[str, int] = {"lora": 0, **{name: 0 for name in base}, "other": 0}
    total = 0
    trainable = 0
    for name, requires_grad, numel in named_params:
        total += int(numel)
        if not requires_grad:
            continue
        trainable += int(numel)
        group = classify_trainable_param(str(name), modules_to_save)
        groups[group] = groups.get(group, 0) + int(numel)
    return total, trainable, groups


def _num_eq(a: Any, b: Any, *, tol: float = 1e-12) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=tol)
    except (TypeError, ValueError):
        return False


def check_lora_actual(actual: dict[str, Any], cfg: Any) -> list[str]:
    """Compare actual PEFT/model/optimizer state and observed scheduler LR curve against the config."""
    problems: list[str] = []
    peft = actual.get("peft") or {}
    expected_target = sorted(str(x) for x in cfg_get(cfg, "lora_target_modules"))
    expected_save = sorted(str(x) for x in cfg_get(cfg, "lora_modules_to_save"))
    actual_target = sorted(str(x) for x in (peft.get("target_modules") or []))
    actual_save = sorted(str(x) for x in (peft.get("modules_to_save") or []))

    if peft.get("r") != cfg_get(cfg, "lora_r"):
        problems.append(f"peft r {peft.get('r')!r} != config lora_r {cfg_get(cfg, 'lora_r')!r}")
    if peft.get("lora_alpha") != cfg_get(cfg, "lora_alpha"):
        problems.append(
            f"peft lora_alpha {peft.get('lora_alpha')!r} != config lora_alpha {cfg_get(cfg, 'lora_alpha')!r}"
        )
    if not _num_eq(peft.get("lora_dropout"), cfg_get(cfg, "lora_dropout")):
        problems.append(
            f"peft lora_dropout {peft.get('lora_dropout')!r} != config lora_dropout {cfg_get(cfg, 'lora_dropout')!r}"
        )
    if peft.get("lora_bias") != cfg_get(cfg, "lora_bias"):
        problems.append(f"peft bias {peft.get('lora_bias')!r} != config lora_bias {cfg_get(cfg, 'lora_bias')!r}")
    if actual_target != expected_target:
        problems.append(f"peft target_modules {actual_target} != config {expected_target}")
    if actual_save != expected_save:
        problems.append(f"peft modules_to_save {actual_save} != config {expected_save}")

    wrappers = sorted(normalize_peft_module_name(str(x)) for x in (actual.get("modules_to_save_wrappers") or []))
    if wrappers != expected_save:
        problems.append(
            f"ModulesToSaveWrapper modules {wrappers} != expected {expected_save} "
            "(an empty modules_to_save must not be replaced by a default)"
        )

    groups = actual.get("param_groups") or {}
    if int(groups.get("lora", 0)) <= 0:
        problems.append("no trainable LoRA parameters detected")
    for module in expected_save:
        if int(groups.get(module, 0)) <= 0:
            problems.append(f"modules_to_save module {module!r} has no trainable parameters")
    for module in ("audio_embeddings", "audio_heads"):
        if module not in expected_save and int(groups.get(module, 0)) != 0:
            problems.append(f"frozen module {module!r} unexpectedly has trainable parameters")
    if int(groups.get("other", 0)) != 0:
        problems.append(f"unexpected trainable parameters outside LoRA/modules_to_save: {groups.get('other')}")

    trainable = int(actual.get("trainable_params", 0))
    grouped = sum(int(v) for v in groups.values())
    if trainable != grouped:
        problems.append(f"trainable parameter count {trainable} != grouped sum {grouped}")
    optimizer_params = int(actual.get("optimizer", {}).get("params", 0))
    if optimizer_params != trainable:
        problems.append(f"optimizer parameter count {optimizer_params} != trainable parameters {trainable}")

    scheduler = actual.get("scheduler") or {}
    plan = actual.get("scheduler_plan") or {}
    base_lrs = scheduler.get("base_lrs") or []
    if len(base_lrs) != 1 or not _num_eq(base_lrs[0], cfg_get(cfg, "learning_rate")):
        problems.append(f"scheduler base_lrs {base_lrs!r} != [learning_rate {cfg_get(cfg, 'learning_rate')!r}]")
    observed = scheduler.get("observed")
    if not isinstance(observed, dict):
        problems.append("scheduler behavior was not observed")
        return problems
    base_lr = float(cfg_get(cfg, "learning_rate"))
    tol = max(1e-12, 1e-6 * abs(base_lr))
    steps_plan = {
        "warmup_steps_effective": int(plan.get("warmup_steps_effective", -1)),
        "steps": int(plan.get("steps", -1)),
        "actual_scheduler": str(plan.get("actual_scheduler", "cosine")),
    }
    if steps_plan["warmup_steps_effective"] < 0 or steps_plan["steps"] <= 0:
        problems.append(f"scheduler plan is invalid: {plan!r}")
        return problems
    expected_initial = expected_scheduler_lr(base_lr, 0, steps_plan)
    initial_lr = observed.get("initial_lr")
    if not _num_eq(initial_lr, expected_initial, tol=tol):
        problems.append(f"scheduler initial lr {initial_lr!r} != expected {expected_initial!r} (step 0)")
    points = scheduler_checkpoints(steps_plan)
    lrs = observed.get("lrs_by_step")
    if not isinstance(lrs, dict):
        problems.append("scheduler observed lrs_by_step missing")
        return problems
    for step in points:
        got = lrs.get(str(step))
        want = expected_scheduler_lr(base_lr, step, steps_plan)
        if got is None:
            problems.append(f"scheduler observation missing for step {step}")
        elif not _num_eq(got, want, tol=tol):
            problems.append(f"scheduler lr at step {step} {got!r} != expected {want!r}")
    max_step = max(points)
    if observed.get("steps_stepped") != max_step:
        problems.append(f"scheduler steps_stepped {observed.get('steps_stepped')!r} != expected {max_step}")
    if observed.get("last_epoch") != max_step:
        problems.append(f"scheduler last_epoch {observed.get('last_epoch')!r} != expected {max_step}")
    return problems


def _vendor_paths(repo_root: Path) -> None:
    vendor = Path(repo_root) / "vendor" / "OmniVoice"
    if vendor.is_dir() and str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))


def inspect_model(cfg: Any, repo_root: Path) -> tuple[dict[str, Any], list[str]]:
    """Build the real LoRA model via the vendor builder, inspect PEFT params and step the scheduler."""
    _vendor_paths(repo_root)
    import torch
    from omnivoice.training.builder import build_model_and_tokenizer
    from transformers import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

    model, _tokenizer = build_model_and_tokenizer(cfg)
    try:
        peft_configs = getattr(model, "peft_config", None)
        if not isinstance(peft_configs, dict) or "default" not in peft_configs:
            raise RuntimeError("model has no peft_config['default']; LoRA was not applied")
        peft_config = peft_configs["default"]
        target_modules = getattr(peft_config, "target_modules", None)
        if isinstance(target_modules, str):
            target_list = [target_modules]
        else:
            target_list = sorted(str(x) for x in (target_modules or []))
        save_list = sorted(str(x) for x in (getattr(peft_config, "modules_to_save", None) or []))
        wrappers = sorted(
            normalize_peft_module_name(name)
            for name, module in model.named_modules()
            if type(module).__name__ == "ModulesToSaveWrapper"
        )
        expected_save = [str(x) for x in cfg_get(cfg, "lora_modules_to_save")]
        total_params, trainable_params, groups = summarize_param_groups(
            [(name, bool(param.requires_grad), int(param.numel())) for name, param in model.named_parameters()],
            expected_save,
        )
        trainable_list = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_list,
            lr=float(cfg_get(cfg, "learning_rate")),
            weight_decay=float(cfg_get(cfg, "weight_decay")),
        )
        optimizer_params = sum(p.numel() for group in optimizer.param_groups for p in group["params"])
        plan = scheduler_plan(cfg)
        if str(cfg_get(cfg, "lr_scheduler_type")) == "constant":
            scheduler = get_constant_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=plan["warmup_steps_effective"],
            )
        else:
            scheduler = get_cosine_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=plan["warmup_steps_effective"],
                num_training_steps=int(cfg_get(cfg, "steps")),
            )
        observed_scheduler = observe_scheduler(scheduler, plan)
        actual = {
            "peft": {
                "r": getattr(peft_config, "r", None),
                "lora_alpha": getattr(peft_config, "lora_alpha", None),
                "lora_dropout": getattr(peft_config, "lora_dropout", None),
                "lora_bias": getattr(peft_config, "bias", None),
                "target_modules": target_list,
                "modules_to_save": save_list,
            },
            "modules_to_save_wrappers": wrappers,
            "param_groups": groups,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "frozen_params": total_params - trainable_params,
            "optimizer": {
                "name": "AdamW",
                "params": optimizer_params,
                "param_groups": len(optimizer.param_groups),
                "lr": float(cfg_get(cfg, "learning_rate")),
                "weight_decay": float(cfg_get(cfg, "weight_decay")),
            },
            "scheduler_plan": plan,
            "scheduler": {
                "class": type(scheduler).__name__,
                "base_lrs": [float(x) for x in scheduler.base_lrs],
                "observed": observed_scheduler,
            },
        }
        problems = check_lora_actual(actual, cfg)
        return actual, problems
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_lora_check(cfg: Any, repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        actual, problems = inspect_model(cfg, repo_root)
    except Exception as exc:
        error = f"{type(exc).__name__}: {str(exc)[:500]}"
        row = {"id": LORA_CHECK_ID, "status": "fail", "detail": error}
        return [row], {"error": error}
    peft = actual["peft"]
    plan = actual.get("scheduler_plan") or {}
    observed = (actual.get("scheduler") or {}).get("observed") or {}
    observed_lrs = observed.get("lrs_by_step") or {}
    detail = (
        f"r={peft['r']} alpha={peft['lora_alpha']} dropout={peft['lora_dropout']} bias={peft['lora_bias']} "
        f"modules_to_save={peft['modules_to_save']} wrappers={actual['modules_to_save_wrappers']} "
        f"trainable={actual['trainable_params']} groups={actual['param_groups']} "
        f"optimizer_params={actual['optimizer']['params']} "
        f"scheduler_initial_lr={observed.get('initial_lr')} "
        f"scheduler_lr_at_warmup={observed_lrs.get(str(plan.get('warmup_steps_effective')))} "
        f"scheduler_lr_at_horizon={observed_lrs.get(str(plan.get('steps')))}"
        + (f"; problems: {problems}" if problems else "")
    )
    row = {"id": LORA_CHECK_ID, "status": "pass" if not problems else "fail", "detail": detail, "data": actual}
    return [row], actual
