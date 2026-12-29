#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
VENV_DIR="${VENV_DIR:-${HOME:-/tmp}/.venvs/fpt-applicant-kit-v2}"
check_only=0
local_python=0

for arg in "$@"; do
  case "$arg" in
    --check-only) check_only=1 ;;
    --local-python) local_python=1 ;;
    *) echo "Usage: $0 [--check-only] [--local-python]" >&2; exit 2 ;;
  esac
done

if (( check_only )); then
  exec "$PYTHON" "$ROOT/run.py" check --entry "$ROOT"
fi

if (( ! local_python )); then
  if ! command -v docker >/dev/null || ! docker info >/dev/null 2>&1; then
    echo 'Docker CLI/daemon is required for the sandboxed runner; no dependencies were installed.' >&2
    echo 'Use a Docker-enabled runtime, or explicitly opt into unprotected Python with --local-python.' >&2
    exit 2
  fi
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  mkdir -p "$(dirname -- "$VENV_DIR")"
  "$PYTHON" -m venv "$VENV_DIR"
fi
RUN_PYTHON="$VENV_DIR/bin/python"
"$RUN_PYTHON" -m pip install -r "$ROOT/requirements.txt"
"$RUN_PYTHON" "$ROOT/run.py" check --entry "$ROOT"

if (( local_python )); then
  echo 'WARNING: Docker sandbox skipped; generated Python will run unprotected when --local-python is used.' >&2
else
  "$RUN_PYTHON" "$ROOT/sandbox.py" build
fi

cat <<EOF
Setup complete.
Start the matching model server in a separate terminal:
  "$RUN_PYTHON" "$ROOT/run.py" serve --entry "$ROOT"
After it is healthy, run the unchanged baseline against it:
  PYTHON="$RUN_PYTHON" bash "$ROOT/outer_loop/run_outer_loop.sh" --experiment "$ROOT/outer_loop/experiments/marimo-baseline" --candidates 0 --seed 243 --url "\${MODEL_URL:-http://127.0.0.1:8000}"
EOF
