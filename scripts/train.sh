#!/usr/bin/env bash
# Launch OmniVoice LoRA training detached after a config/data/GPU preflight.
#
# Usage:
#   bash scripts/train.sh --smoke|--full|--v3|--clean|--clean-r32 [--resume CKPT] [--force] [--yes]
#   bash scripts/train.sh -h
#
# Runs `python -m mita.train.launch_train` in the vendor venv from the repo
# root, so relative argument paths are repo-root-relative. Flags, validation,
# defaults, and safety live in Python; see -h for every option.
#
# Dry-run is the default (preflight + printed command; writes nothing). --yes
# launches detached training into artifacts/runs/train/<run-id>/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/_common.sh
. "$SCRIPT_DIR/_common.sh"

mita_run vendor mita.train.launch_train "$@"
