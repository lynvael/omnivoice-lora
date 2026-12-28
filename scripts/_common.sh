#!/usr/bin/env bash
# Shared launcher for the named wrapper scripts in scripts/.
# Sourced, not executed directly.
#
# Resolves the repo root, changes into it (so relative paths in arguments are
# repo-root-relative), selects the venv interpreter, and execs
# `python -m <module> "$@"` with arguments, exit codes, and signals passed
# through unchanged.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# mita_run <vendor|project> <python-module> [args...]
mita_run() {
  local env_name="$1"
  local module="$2"
  shift 2

  local py=""
  local cand=""
  local missing=""
  case "$env_name" in
    vendor)
      missing="$ROOT/vendor/OmniVoice/.venv/Scripts/python.exe"
      for cand in "$ROOT/vendor/OmniVoice/.venv/Scripts/python.exe" "$ROOT/vendor/OmniVoice/.venv/bin/python"; do
        if [ -x "$cand" ]; then
          py="$cand"
          break
        fi
      done
      if [ -z "$py" ]; then
        echo "ERROR: vendor Python interpreter not found: $missing" >&2
        echo "Hint: run 'bash scripts/setup.sh' to create or repair the vendor venv." >&2
        return 1
      fi
      ;;
    project)
      missing="$ROOT/.venv/Scripts/python.exe"
      for cand in "$ROOT/.venv/Scripts/python.exe" "$ROOT/.venv/bin/python"; do
        if [ -x "$cand" ]; then
          py="$cand"
          break
        fi
      done
      if [ -z "$py" ]; then
        echo "ERROR: project Python interpreter not found: $missing" >&2
        echo "Hint: run 'bash scripts/setup.sh' to create or repair the project venv." >&2
        return 1
      fi
      ;;
    *)
      echo "ERROR: unknown environment '$env_name' (expected 'vendor' or 'project')." >&2
      return 2
      ;;
  esac

  exec "$py" -m "$module" "$@"
}
