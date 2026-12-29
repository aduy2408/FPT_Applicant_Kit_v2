#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"
if [[ "${1:-}" == "api" ]]; then
  : "${CODEX_API_TOKEN:?Set CODEX_API_TOKEN before starting the Codex API}"
  exec "$PYTHON" outer_loop/codex_api.py
elif [[ "${1:-}" == "finalize" ]]; then
  shift
  exec "$PYTHON" outer_loop/finalize.py "$@"
elif [[ "${1:-}" == "proxy" ]]; then
  shift
  exec "$PYTHON" outer_loop/local_eval.py "$@"
fi
exec "$PYTHON" outer_loop/optimize.py "$@"
