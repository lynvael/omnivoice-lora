#!/usr/bin/env bash
# Rebuild all deployable model artifacts from one LoRA checkpoint or LoRA soup.
#
# Usage:
#   bash scripts/rebuild_models.sh --checkpoint DIR [--build-id ID] [--force] [--yes]
#   bash scripts/rebuild_models.sh --soup DIR [--build-id ID] [--force] [--yes]
#   bash scripts/rebuild_models.sh -h
#
# Runs `python -m mita.model.rebuild_models` in the vendor venv from the repo
# root, so relative argument paths are repo-root-relative. Flags, validation,
# defaults, and safety live in Python; see -h for every option.
#
# Dry-run by default: prints the plan and writes nothing. --yes executes
# (models/ -> compact -> compact_pruned -> GGUF); existing outputs are replaced
# only with --force and are backed up/restored on failure. Outputs go to
# artifacts/models/<build-id>/; private logs and report go to
# artifacts/logs/model_builds/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/_common.sh
. "$SCRIPT_DIR/_common.sh"

mita_run vendor mita.model.rebuild_models "$@"
