"""Server-side run directory layout and active-job checks (stdlib only)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mita.remote import jobs, paths


@dataclass(frozen=True)
class RunPaths:
    repo_root: Path
    run_id: str
    train: Path
    evaluation: Path
    experiment: Path
    report: Path
    logs: Path

    @property
    def run_json(self) -> Path:
        return self.experiment / paths.RUN_JSON

    @property
    def config_json(self) -> Path:
        return self.experiment / paths.CONFIG_JSON

    @property
    def data_config_json(self) -> Path:
        return self.experiment / paths.DATA_CONFIG_JSON

    @property
    def data_lst(self) -> Path:
        return self.experiment / paths.DATA_LST

    @property
    def preflight_json(self) -> Path:
        return self.experiment / "preflight.json"

    @property
    def exports_json(self) -> Path:
        return self.experiment / paths.EXPORTS_JSON

    @property
    def train_result_json(self) -> Path:
        return self.experiment / paths.TRAIN_RESULT_JSON


def run_paths(repo_root: str | Path, run_id: str) -> RunPaths:
    paths.validate_run_id(run_id)
    repo = Path(repo_root)
    runs = repo / "artifacts" / "runs"
    experiment = runs / "experiments" / run_id
    return RunPaths(
        repo_root=repo,
        run_id=run_id,
        train=runs / "train" / run_id,
        evaluation=runs / "eval" / run_id,
        experiment=experiment,
        report=experiment / "report",
        logs=repo / "artifacts" / "logs" / run_id,
    )


def run_job_active(repo_root: str | Path, run_id: str) -> bool:
    paths.validate_run_id(run_id)
    repo = Path(repo_root)
    return jobs.is_locked(jobs.job_lock_path(repo, run_id, "train")) or jobs.is_locked(
        jobs.job_lock_path(repo, run_id, "eval")
    )


def gpu_job_active(repo_root: str | Path) -> bool:
    return jobs.is_locked(jobs.gpu_lock_path(repo_root))
