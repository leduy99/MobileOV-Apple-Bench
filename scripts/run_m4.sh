#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -lt 3 || $# -gt 4 ]]; then
  printf '%s\n' 'Usage: bash scripts/run_m4.sh <longsana7|longsana20|sana-ltx|sv2> <smoke|pilot|matched> <bf16|fp16> [unique-retry-tag]' >&2
  exit 2
fi

model="$1"
stage="$2"
dtype="$3"
tag="${4:-}"
case "$model" in longsana7|longsana20|sana-ltx|sv2) ;; *) exit 2 ;; esac
case "$dtype" in bf16|fp16) ;; *) exit 2 ;; esac
case "$tag" in *[!A-Za-z0-9_-]*) printf '%s\n' 'Invalid retry tag' >&2; exit 2 ;; esac
case "$stage" in
  smoke) options=(--profile smoke --blocks --previews) ;;
  pilot) options=(--profile matched --prompts 1 --repeats 1) ;;
  matched) options=(--profile matched --prompts 3 --repeats 2 --blocks --previews) ;;
  *) exit 2 ;;
esac

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  printf '%s\n' 'Refusing to run an M4 benchmark on a non-Apple Silicon host.' >&2
  exit 1
fi
if [[ ! -x .venv/bin/python || ! -f results/doctor.json ]]; then
  printf '%s\n' 'Run scripts/setup_m4.sh first.' >&2
  exit 1
fi

tag="${tag:+-$tag}"
out="results/m4/${model}-${dtype}-${stage}${tag}"
mkdir -p results/m4
if [[ -e "$out" || -e "$out.log" ]]; then
  printf 'Run already exists at %s; use a new retry tag\n' "$out" >&2
  exit 1
fi
export PYTHONNOUSERSITE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
.venv/bin/python -u -m apple_bench run "$model" --dtype "$dtype" --out "$out" "${options[@]}" 2>&1 | tee "$out.log"
