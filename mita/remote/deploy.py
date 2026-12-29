"""Deploy and preflight the ``work-ai`` server root (dry-run by default).

CLI:
    python -m mita.remote.deploy [TARGET] [--host HOST] [--write]

Without ``--write`` the read-only preflight checks run and the mutation plan is
printed. With ``--write`` the same preflight runs first and the idempotent deploy
steps execute over ssh/rsync, stopping at the first failure.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from mita.remote import paths, transport
from mita.remote.setup import Action, checks, environments, models, q, ssh_script_argv, sync


@dataclass(frozen=True)
class Step:
    name: str
    ok: bool | None
    detail: str = ""
    command: tuple[str, ...] | None = None


@dataclass
class Report:
    host: str
    root: str
    mode: str
    steps: list[Step] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(step.ok is not False for step in self.steps)

    @property
    def failed(self) -> list[Step]:
        return [step for step in self.steps if step.ok is False]

    def add(self, step: Step) -> Step:
        self.steps.append(step)
        return step

    def render(self) -> str:
        lines = [f"=== deploy ({self.mode}) host={self.host} root={self.root} ==="]
        for step in self.steps:
            mark = "PLAN" if step.ok is None else ("PASS" if step.ok else "FAIL")
            lines.append(f"  [{mark}] {step.name:<36} {step.detail}")
            if step.command is not None and step.ok is None and self.mode in {"plan", "dry-run"}:
                rendered = shlex.join(step.command)
                if len(rendered) > 300:
                    rendered = rendered[:297] + "..."
                lines.append(f"         $ {rendered}")
        lines.append(f"Result: {'OK' if self.ok else 'FAILED'}")
        return "\n".join(lines)


@dataclass
class Plan:
    host: str
    root: PurePosixPath
    layout: paths.ServerLayout
    local_steps: list[Step]
    preflight: list[tuple[str, tuple[str, ...]]]
    actions: list[Action]


def _local_checks(repo_root: Path) -> tuple[list[Step], dict[str, dict[str, Any]], bool]:
    steps: list[Step] = []
    ok, detail = checks.local_tools_check()
    steps.append(Step("local-tools", ok, detail))

    code_meta = sync.collect_code_metadata(repo_root)
    code_detail = (
        f"missing: {', '.join(code_meta['missing'])}"
        if code_meta["missing"]
        else f"{code_meta['files']} files, {code_meta['bytes']} bytes, tree sha256 {code_meta['sha256']}"
    )
    steps.append(Step("local-code-sources", not code_meta["missing"], code_detail))

    artifact_meta, artifact_missing, artifact_issues = sync.collect_artifact_metadata(repo_root)
    artifact_files = sum(meta["files"] for meta in artifact_meta.values())
    artifact_bytes = sum(meta["bytes"] for meta in artifact_meta.values())
    artifact_ok = not artifact_missing and not artifact_issues
    if artifact_ok:
        artifact_detail = f"{artifact_files} files, {artifact_bytes} bytes across {len(artifact_meta)} entries"
    else:
        parts = [
            text
            for text in (
                f"missing: {', '.join(artifact_missing)}" if artifact_missing else "",
                f"issues: {', '.join(artifact_issues)}" if artifact_issues else "",
            )
            if text
        ]
        artifact_detail = "; ".join(parts)
    steps.append(Step("local-artifact-sources", artifact_ok, artifact_detail))

    eval_models_meta = artifact_meta.get(sync.VENDOR_EVAL_MODELS_SOURCE, {})
    required = eval_models_meta.get("required_files", {})
    if eval_models_meta:
        steps.append(
            Step(
                "local-vendor-eval-models",
                bool(required) and len(required) == len(sync.VENDOR_EVAL_MODELS_REQUIRED),
                f"{sync.VENDOR_EVAL_MODELS_SOURCE}: {len(required)} required files with size+sha256 "
                f"(total {eval_models_meta['bytes']} bytes, {eval_models_meta['files']} files); "
                f"external_symlinks={eval_models_meta.get('external_symlinks', [])}",
            )
        )

    vendor_meta = sync.collect_vendor_metadata(repo_root)
    vendor_ok = bool(vendor_meta["git_head"]) and vendor_meta["uv_lock_sha256"] is not None
    steps.append(
        Step(
            "local-vendor-metadata",
            vendor_ok,
            f"HEAD {vendor_meta['git_head'] or 'unavailable'}; "
            f"uv.lock modified={vendor_meta['uv_lock_modified']} sha256={vendor_meta['uv_lock_sha256']}; "
            f"porcelain={vendor_meta['git_status_porcelain']}",
        )
    )

    qwen_meta = models.detect_qwen_requirement(repo_root / "configs")
    qwen_ok = len(qwen_meta["checked"]) > 0
    if not qwen_ok:
        qwen_detail = "no train_config_*.json found under configs/"
    elif qwen_meta["required"]:
        qwen_detail = (
            f"{len(qwen_meta['checked'])} train configs checked; Qwen required by {qwen_meta['requiring']} -> "
            "explicit download step added"
        )
    else:
        qwen_detail = (
            f"{len(qwen_meta['checked'])} train configs checked; all set init_from_checkpoint -> "
            "Qwen/Qwen3-0.6B not required"
        )
    steps.append(Step("local-configs-qwen", qwen_ok, qwen_detail))
    return steps, required, bool(qwen_meta["required"])


def _mkdirs_action(host: str, layout: paths.ServerLayout) -> Action:
    dirs = list(dict.fromkeys([*layout.runtime_dirs, *layout.project_dirs]))
    for directory in dirs:
        paths.posix_within(layout.root, directory, allow_equal=False)
    lines: list[str] = []
    chunk: list[str] = []
    for directory in sorted(dirs, key=lambda p: p.as_posix()):
        chunk.append(q(directory.as_posix()))
        if len(chunk) >= 6:
            lines.append("iso mkdir -p " + " ".join(chunk))
            chunk = []
    if chunk:
        lines.append("iso mkdir -p " + " ".join(chunk))
    return Action(
        name="mkdirs",
        argv=ssh_script_argv(host, layout, lines),
        detail=f"create {len(dirs)} directories under {layout.root}",
    )


def _build_actions(
    host: str,
    layout: paths.ServerLayout,
    repo_root: Path,
    *,
    eval_model_files: dict[str, dict[str, Any]],
    qwen_required: bool,
    include_eval_asr_model: bool,
) -> list[Action]:
    actions = [_mkdirs_action(host, layout)]
    actions.extend(sync.sync_actions(host, layout, repo_root))
    verify = sync.verify_eval_models_action(host, layout, eval_model_files)
    if verify is not None:
        actions.append(verify)
    actions.append(environments.external_snapshot_action(host, layout))
    actions.extend(environments.install_actions(host, layout))
    actions.extend(
        environments.hf_actions(
            host, layout, include_eval_asr_model=include_eval_asr_model, qwen_required=qwen_required
        )
    )
    actions.extend(environments.verification_actions(host, layout, include_eval_asr_model=include_eval_asr_model))
    return actions


def build_plan(
    host: str = paths.DEFAULT_HOST,
    target: str | PurePosixPath = paths.DEFAULT_ROOT,
    *,
    repo_root: Path | None = None,
    include_eval_asr_model: bool = True,
) -> Plan:
    host = paths.validate_host(host)
    root = paths.normalize_root(target)
    layout = paths.server_layout(root)
    repo = Path(repo_root) if repo_root is not None else paths.repo_root()
    local_steps, eval_model_files, qwen_required = _local_checks(repo)
    preflight = checks.preflight_specs(host, layout)
    actions = _build_actions(
        host,
        layout,
        repo,
        eval_model_files=eval_model_files,
        qwen_required=qwen_required,
        include_eval_asr_model=include_eval_asr_model,
    )
    return Plan(host, root, layout, local_steps, preflight, actions)


def _run_with_runner(runner: transport.Runner | None, argv: tuple[str, ...]) -> transport.CommandResult:
    try:
        return transport.run(argv, runner=runner)
    except Exception as exc:
        return transport.CommandResult(127, "", f"{type(exc).__name__}: {exc}", argv)


def run_deploy(
    host: str = paths.DEFAULT_HOST,
    target: str | PurePosixPath = paths.DEFAULT_ROOT,
    *,
    repo_root: Path | None = None,
    write: bool = False,
    runner: transport.Runner | None = None,
    include_eval_asr_model: bool = True,
) -> Report:
    plan = build_plan(host, target, repo_root=repo_root, include_eval_asr_model=include_eval_asr_model)
    report = Report(host=plan.host, root=plan.root.as_posix(), mode="write" if write else "dry-run")
    steps: list[Step] = list(plan.local_steps)

    local_tools_ok = next(step.ok for step in plan.local_steps if step.name == "local-tools")
    for name, argv in plan.preflight:
        if not local_tools_ok:
            steps.append(Step(name, None, "not run (local tool missing)", argv))
            continue
        result = _run_with_runner(runner, argv)
        ok, detail = checks.parse_preflight(name, result)
        steps.append(Step(name, ok, detail, argv))

    preflight_ok = all(step.ok is not False for step in steps)
    if not write:
        steps.extend(Step(action.name, None, action.detail, action.argv) for action in plan.actions)
    else:
        failed = not preflight_ok
        for action in plan.actions:
            if failed:
                reason = "preflight failed" if not preflight_ok else "earlier step failed"
                steps.append(Step(action.name, None, f"not run ({reason})", action.argv))
                continue
            result = _run_with_runner(runner, action.argv)
            detail = checks.json_detail(action.name, result) if action.json_result else checks.result_detail(result)
            steps.append(Step(action.name, result.ok, detail, action.argv))
            if not result.ok:
                failed = True
    report.steps = steps
    return report


def _download_hf_repo_cli(repo_id: str, required_files: list[str], root_arg: str) -> int:
    try:
        layout = paths.server_layout(root_arg)
        hf_home = Path(str(layout.hf_home))
        server_root = Path(str(layout.root))
        cache_root = checks.hf_cache_root_from_env()
        checks.validate_hf_download_target(cache_root, cache_root=cache_root, hf_home=hf_home, server_root=server_root)
    except (models.HfCacheError, ValueError) as exc:
        print(f"ERROR: invalid HF download target: {exc}", file=sys.stderr)
        return 1
    try:
        result = models.ensure_hf_snapshot(repo_id, tuple(required_files))
        checks.validate_hf_download_target(
            result["path"], cache_root=cache_root, hf_home=hf_home, server_root=server_root
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


def _hidden_command(argv: list[str]) -> int | None:
    if not argv or argv[0] not in {"_copy-hf-cache", "_download-hf-repo"}:
        return None
    command, rest = argv[0], argv[1:]
    if command == "_copy-hf-cache":
        parser = argparse.ArgumentParser(prog=f"python -m mita.remote.deploy {command}")
        parser.add_argument("--source", required=True)
        parser.add_argument("--dest", required=True)
        parser.add_argument("--repo-id", default=models.HF_OMNIVOICE_REPO_ID)
        parser.add_argument("--root", default=str(paths.DEFAULT_ROOT))
        args = parser.parse_args(rest)
        return checks.copy_hf_cache_cli(args.source, args.dest, args.repo_id, args.root)
    parser = argparse.ArgumentParser(prog=f"python -m mita.remote.deploy {command}")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--required-file", action="append", default=[])
    parser.add_argument("--root", default=str(paths.DEFAULT_ROOT))
    args = parser.parse_args(rest)
    return _download_hf_repo_cli(args.repo_id, args.required_file, args.root)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mita.remote.deploy",
        description="Deploy and preflight the work-ai server root (dry-run by default).",
    )
    parser.add_argument("target", nargs="?", default=str(paths.DEFAULT_ROOT), help="server root on the target host")
    parser.add_argument("--host", default=paths.DEFAULT_HOST)
    parser.add_argument("--write", action="store_true", help="execute the plan (default: read-only checks + plan)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    hidden = _hidden_command(args_list)
    if hidden is not None:
        return hidden
    args = build_parser().parse_args(args_list)
    try:
        report = run_deploy(host=args.host, target=args.target, write=bool(args.write))
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(report.render())
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
