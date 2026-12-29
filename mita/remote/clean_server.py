"""Server-side clean plan/execute CLI for ``run_clean`` (stdlib only)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from mita import paths as project_paths
from mita.remote import checkpoints, common, manifests, paths
from mita.remote.run_paths import gpu_job_active, run_job_active, run_paths

TRAIN_REL = "artifacts/runs/train"
EVAL_REL = "artifacts/runs/eval"


class CleanError(common.RemoteError):
    """Unsafe or invalid clean target."""


def safe_target(repo_root: str | Path, rel_parts: tuple[str, ...]) -> Path:
    repo = Path(repo_root).resolve()
    if not rel_parts:
        raise CleanError("empty clean target")
    current = repo
    for index, part in enumerate(rel_parts):
        if not part or part in {".", ".."} or "\\" in part or "\x00" in part:
            raise CleanError(f"unsafe clean target component: {part!r}")
        current = current / part
        if current.is_symlink():
            raise CleanError(f"refusing symlink in clean target path: {current}")
        if index < len(rel_parts) - 1 and current.exists() and not current.is_dir():
            raise CleanError(f"clean target parent is not a directory: {current}")
    resolved = current.resolve()
    if resolved == repo or not resolved.is_relative_to(repo):
        raise CleanError(f"clean target escapes project root {repo}: {resolved}")
    return resolved


def _check_tree_symlinks(target: Path, repo: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
        for name in [*dirnames, *filenames]:
            entry = Path(dirpath) / name
            if entry.is_symlink():
                resolved = entry.resolve()
                if not resolved.is_relative_to(repo):
                    raise CleanError(f"refusing symlink escaping project root in clean target: {entry}")
                raise CleanError(f"refusing symlink in clean target tree: {entry}")


def tree_usage(path: Path) -> tuple[int, int]:
    files = 0
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path, followlinks=False):
        for name in filenames:
            file_path = Path(dirpath) / name
            try:
                total += file_path.stat().st_size
            except OSError:
                continue
            files += 1
    return files, total


def _safe_dir_info(repo_root: str | Path, rel_parts: tuple[str, ...], rel: str) -> dict[str, Any]:
    repo = Path(repo_root).resolve()
    info: dict[str, Any] = {
        "rel": rel, "path": str(repo.joinpath(*rel_parts)), "exists": False, "is_dir": False,
        "files": 0, "bytes": 0, "problem": None,
    }
    try:
        target = safe_target(repo, rel_parts)
    except CleanError as exc:
        info["problem"] = str(exc)
        return info
    info["path"] = target.as_posix()
    if not target.exists():
        return info
    info["exists"] = True
    if not target.is_dir():
        info["problem"] = f"clean target is not a directory: {target}"
        return info
    try:
        _check_tree_symlinks(target, repo)
    except CleanError as exc:
        info["problem"] = str(exc)
        return info
    info["is_dir"] = True
    info["files"], info["bytes"] = tree_usage(target)
    return info


def _group_status(repo: Path, run_id: str, group: str, info: dict[str, Any]) -> dict[str, Any]:
    if info["problem"]:
        return {
            "exists": info["exists"], "files": info["files"], "bytes": info["bytes"],
            "exported": False, "matches": False, "reason": "invalid target", "already_missing": False,
            "problem": info["problem"],
        }
    status = manifests.export_status(repo, run_id, group)
    exported = bool(status.get("exported"))
    matches = bool(status.get("matches"))
    reason = status.get("reason")
    already_missing = exported and not matches and reason == "missing on server"
    return {
        "exists": info["exists"], "files": info["files"], "bytes": info["bytes"],
        "exported": exported, "matches": matches, "reason": reason,
        "already_missing": already_missing, "problem": None,
    }


def build_clean_plan(
    repo_root: str | Path,
    run_id: str,
    *,
    include_report: bool = False,
    discard_unexported: bool = False,
) -> dict[str, Any]:
    paths.validate_run_id(run_id)
    repo = Path(repo_root)
    rp = run_paths(repo, run_id)
    blocked: list[str] = []
    if run_job_active(repo, run_id):
        blocked.append(f"run {run_id} is active (train/eval job lock held); wait or stop before cleaning")
    if gpu_job_active(repo):
        blocked.append("global GPU job lock is held; wait for the running job before cleaning")

    rel_train = f"{TRAIN_REL}/{run_id}"
    rel_eval = f"{EVAL_REL}/{run_id}"
    rel_report = f"artifacts/runs/experiments/{run_id}/report"
    train_info = _safe_dir_info(repo, ("artifacts", "runs", "train", run_id), rel_train)
    eval_info = _safe_dir_info(repo, ("artifacts", "runs", "eval", run_id), rel_eval)
    report_info = _safe_dir_info(repo, ("artifacts", "runs", "experiments", run_id, "report"), rel_report)
    for info in (train_info, eval_info, report_info):
        if info["problem"]:
            blocked.append(info["problem"])

    checkpoint_rows: list[dict[str, Any]] = []
    exported_steps: list[int] = []
    discarded_steps: list[int] = []
    if train_info["is_dir"] and not train_info["problem"]:
        for item in checkpoints.discover_checkpoints(rp.train):
            step = int(item["step"])
            status = manifests.export_status(repo, run_id, manifests.group_key("train", step))
            exported = bool(status.get("exported"))
            matches = bool(status.get("matches"))
            reason = status.get("reason")
            if exported and matches:
                exported_steps.append(step)
            elif exported:
                blocked.append(
                    f"checkpoint-{step} changed on the server since export ({reason}); "
                    "re-pull the checkpoint before cleaning"
                )
            elif discard_unexported:
                discarded_steps.append(step)
            else:
                blocked.append(
                    f"checkpoint-{step} is not exported; pull it or pass --discard-unexported to delete it"
                )
            checkpoint_rows.append(
                {
                    "step": step,
                    "bytes": item["bytes"],
                    "files": item["files"],
                    "complete": item["complete"],
                    "exported": exported,
                    "matches": matches if exported else None,
                    "reason": reason,
                }
            )

    report_status = _group_status(repo, run_id, "report", report_info)
    eval_status = _group_status(repo, run_id, "eval", eval_info)
    if include_report:
        for label, info, status in (("report", report_info, report_status), ("eval", eval_info, eval_status)):
            if info["problem"] or not info["exists"] or info["files"] == 0:
                continue
            if status["already_missing"]:
                continue
            if not status["exported"]:
                blocked.append(f"{label} is not exported; run pull --report --write before cleaning")
            elif not status["matches"]:
                blocked.append(f"{label} changed on the server since export ({status['reason']}); re-pull it")

    targets: list[dict[str, Any]] = []
    delete_targets: list[dict[str, Any]] = []
    for kind, info in (("train", train_info), ("eval", eval_info), ("report", report_info)):
        selected = kind == "train" or include_report
        targets.append(
            {
                "kind": kind,
                "rel": info["rel"],
                "exists": info["exists"],
                "is_dir": info["is_dir"],
                "files": info["files"],
                "bytes": info["bytes"],
                "selected": selected,
                "problem": info["problem"],
            }
        )
        if selected and info["exists"] and not info["problem"]:
            delete_targets.append({"kind": kind, "rel": info["rel"], "bytes": info["bytes"], "files": info["files"]})
    allowed = not blocked
    action = "blocked" if not allowed else ("delete" if delete_targets else "noop")
    keep = [
        f"artifacts/logs/{run_id}",
        f"artifacts/runs/experiments/{run_id} metadata (run.json, config.json, exports.json, results)",
    ]
    return {
        "ok": True,
        "run_id": run_id,
        "allowed": allowed,
        "action": action,
        "blocked": blocked,
        "delete_paths": [item["rel"] for item in delete_targets],
        "delete_targets": delete_targets,
        "freed_bytes": sum(int(item["bytes"]) for item in delete_targets),
        "targets": targets,
        "checkpoints": checkpoint_rows,
        "exported_steps": sorted(exported_steps),
        "discarded_steps": sorted(discarded_steps),
        "report": report_status,
        "eval": eval_status,
        "keep": keep,
        "include_report": include_report,
        "discard_unexported": discard_unexported,
    }


def execute_clean(
    repo_root: str | Path,
    run_id: str,
    *,
    include_report: bool = False,
    discard_unexported: bool = False,
) -> dict[str, Any]:
    plan = build_clean_plan(repo_root, run_id, include_report=include_report, discard_unexported=discard_unexported)
    if not plan["allowed"]:
        return {
            "ok": False, "run_id": run_id, "blocked": plan["blocked"], "plan": plan,
            "removed": [], "freed_bytes": 0,
        }
    if plan["action"] == "noop":
        return {"ok": True, "run_id": run_id, "noop": True, "removed": [], "freed_bytes": 0, "plan": plan}
    repo = Path(repo_root).resolve()
    prepared: list[tuple[str, Path, int]] = []
    for item in plan["delete_targets"]:
        rel = item["rel"]
        target = safe_target(repo, tuple(rel.split("/")))
        if not target.exists():
            continue
        if target.is_symlink() or not target.is_dir():
            raise CleanError(f"refusing to remove non-directory or symlink: {target}")
        _check_tree_symlinks(target, repo)
        _files, size = tree_usage(target)
        prepared.append((rel, target, size))
    removed: list[str] = []
    freed = 0
    for rel, target, size in prepared:
        if not target.exists():
            continue
        if target.is_symlink() or not target.is_dir():
            raise CleanError(f"refusing to remove non-directory or symlink: {target}")
        shutil.rmtree(target)
        removed.append(rel)
        freed += size
    return {
        "ok": True,
        "run_id": run_id,
        "noop": not removed,
        "removed": removed,
        "freed_bytes": freed,
        "plan": plan,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--report", action="store_true", help="also delete report and eval package")
    parser.add_argument("--discard-unexported", action="store_true")
    parser.add_argument("--write", action="store_true", help="delete (default: plan only)")
    return parser


def run_cli(argv: list[str]) -> tuple[int, dict[str, Any]]:
    args = build_parser().parse_args(argv)
    repo = Path(args.repo_root) if args.repo_root else Path(project_paths.repo_root())
    try:
        if args.write:
            payload = execute_clean(
                repo,
                args.run_id,
                include_report=bool(args.report),
                discard_unexported=bool(args.discard_unexported),
            )
        else:
            payload = build_clean_plan(
                repo,
                args.run_id,
                include_report=bool(args.report),
                discard_unexported=bool(args.discard_unexported),
            )
    except Exception as exc:
        return 1, {"ok": False, "error": str(exc)}
    return 0, payload


def main(argv: list[str] | None = None) -> int:
    code, payload = run_cli(sys.argv[1:] if argv is None else argv)
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
