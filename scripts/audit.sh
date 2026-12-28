#!/usr/bin/env bash
# Local audit tool for the OmniVoice Mita corpus.
#
# Usage:
#   bash scripts/audit.sh <doctor|scan|review|report|stress|inference|derive> [options]
#   bash scripts/audit.sh -h
#   bash scripts/audit.sh <subcommand> -h
#
# Runs `python -m mita.audit` in the project venv from the repo root, so
# relative argument paths are repo-root-relative. Subcommands, flags,
# validation, and defaults live in Python; see -h for every option.
#
# Writing subcommands are dry-run by default and write only with --yes; the
# canonical dataset and frozen eval stay read-only.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/_common.sh
. "$SCRIPT_DIR/_common.sh"

mita_run project mita.audit "$@"
