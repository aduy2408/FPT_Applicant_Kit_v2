#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"
if [[ "${1:-}" == "finalize" ]]; then
  shift
  exec "$PYTHON" outer_loop/finalize.py "$@"
elif [[ "${1:-}" == "proxy" ]]; then
  shift
  exec "$PYTHON" outer_loop/local_eval.py "$@"
fi
exec "$PYTHON" outer_loop/optimize.py "$@"
