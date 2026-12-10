#!/usr/bin/env bash
# Shared setup for launchers; source only.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python3}"
read -r -a SEED_LIST <<< "${SEEDS:-0 1 2}"
N_ENVS="${N_ENVS:-4}"
EPISODES="${EPISODES:-20}"
DRY_RUN="${DRY_RUN:-0}"
run() {
  printf '%q ' "$PYTHON" "$@"
  printf '\n'
  if [[ "$DRY_RUN" != 1 ]]; then "$PYTHON" "$@"; fi
}
require_files() {
  local path
  for path in "$@"; do
    if [[ ! -f "$path" && "$DRY_RUN" != 1 ]]; then
      printf 'Missing prerequisite: %s\nSee docs/environment.md for setup and teammate entry points.\n' "$path" >&2
      exit 1
    fi
  done
}
