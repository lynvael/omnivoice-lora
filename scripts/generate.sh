#!/usr/bin/env bash
# Render frozen phrases with OmniVoice (base model or LoRA adapter).
#
# Usage:
#   bash scripts/generate.sh --phrases FILE --out-dir DIR --instruct TEXT [options]
#   bash scripts/generate.sh -h
#
# Runs `python -m mita.runtime.generate` in the vendor venv from the repo root,
# so relative argument paths are repo-root-relative. Flags, validation,
# defaults, and outputs live in Python; see -h for every option.
#
# Executes directly (no dry-run wrapper): the generated audio and metadata are
# written to --out-dir by Python.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/_common.sh
. "$SCRIPT_DIR/_common.sh"

mita_run vendor mita.runtime.generate "$@"
