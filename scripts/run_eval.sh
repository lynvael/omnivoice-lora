#!/usr/bin/env bash
# Render and score one evaluation variant (WER + SIM).
#
# Usage:
#   bash scripts/run_eval.sh --variant VARIANT --instruct INSTRUCT [options]
#   bash scripts/run_eval.sh -h
#
# Runs `python -m mita.eval.run_eval` in the vendor venv from the repo root,
# so relative argument paths are repo-root-relative. Flags, validation,
# defaults, and outputs live in Python; see -h for every option.
#
# Executes directly (no dry-run wrapper): the evaluation run and its output
# directory are written by Python.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/_common.sh
. "$SCRIPT_DIR/_common.sh"

mita_run vendor mita.eval.run_eval "$@"
