#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
VENV_DIR="${VENV_DIR:-${HOME:-/tmp}/.venvs/fpt-applicant-kit-v2-training}"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  mkdir -p "$(dirname -- "$VENV_DIR")"
  "$PYTHON" -m venv "$VENV_DIR"
  "$VENV_DIR/bin/python" -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r "$ROOT/outer_loop/requirements-training.txt"
fi

"$VENV_DIR/bin/python" - <<'PY'
import importlib.metadata as metadata
import json
import torch

versions = {name: metadata.version(name) for name in ("torch", "transformers", "peft", "datasets", "huggingface-hub", "safetensors", "numpy")}
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in this Marimo runtime; refusing GPU training setup")
print(json.dumps({"versions": versions, "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "memory": torch.cuda.mem_get_info()}, indent=2))
PY

printf 'Training Python: %s\n' "$VENV_DIR/bin/python"
