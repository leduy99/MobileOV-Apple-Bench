#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  printf '%s\n' 'Use a native arm64 Terminal on the Apple Silicon Mac.' >&2
  exit 1
fi

BOOT="${PYTHON_BIN:-python3.11}"
"$BOOT" -c 'import platform, sys; assert platform.machine() == "arm64" and sys.version_info[:2] == (3, 11), "Use native arm64 Python 3.11"'
mkdir -p results
[[ -x .venv/bin/python ]] || "$BOOT" -m venv .venv
export PYTHONNOUSERSITE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 PIP_CACHE_DIR="$PWD/.venv/pip-cache"
.venv/bin/python -m pip install -r requirements.txt 2>&1 | tee "results/setup-$(date +%Y%m%d-%H%M%S).log"
.venv/bin/python -m pip check
.venv/bin/python -m pip freeze > results/environment.txt
.venv/bin/python -m apple_bench doctor | tee results/doctor.json
