#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
variants="${4:-all}"
if [[ $# -lt 3 || $# -gt 4 || ! "$variants" =~ ^(all|fp16_mixed)$ || ! "$1" =~ ^[a-zA-Z0-9_-]+$ || ! "$2" =~ ^(longsana8|longsana10ffn)$ || ! "$3" =~ ^(smoke|matched)$ ]]; then
  echo "Usage: bash scripts/coreml_dit_m4.sh TAG longsana8|longsana10ffn smoke|matched [all|fp16_mixed]" >&2
  exit 2
fi
py=.venv/bin/python
if [[ "$(uname -s)-$(uname -m)" != Darwin-arm64 || ! -x "$py" || ! -s results/doctor.json ]]; then
  echo "Needs the native Mac environment. See MAC_ROUND3.md." >&2
  exit 1
fi
export PYTHONNOUSERSITE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "Tracked files modified. Stop and preserve local work." >&2
  exit 1
fi
base="results/student/$1"
root="$base/coreml/$2/$3"
if [[ ! -s "$base/$2-taew2_1-pilot/summary.json" || "$(cat "$base/run.txt")" != "$(git rev-parse HEAD) ${MPS_FRACTION:-0.70}" ]]; then
  echo "First complete the MPS pilot with this tag, revision and cap." >&2
  exit 1
fi
actions=(reference export0 export1 fp16_mixed)
required=(fp16_mixed)
if [[ "$variants" == all ]]; then
  actions+=(w8-0 w8-1 w8_weights_only)
  required+=(w8_weights_only)
fi
if [[ "$3" == matched ]]; then
  for variant in "${required[@]}"; do
    if [[ ! -s "$base/coreml/$2/smoke/$variant/summary.json" ]]; then
      echo "Pass the $variant smoke first." >&2
      exit 1
    fi
  done
fi
"$py" -c 'import importlib.metadata as m; print("Core ML Tools", m.version("coremltools")); raise SystemExit(0 if m.version("coremltools") == "9.0" else 1)'
mkdir -p "$root"
for action in "${actions[@]}"; do
  if [[ -s "$root/$action/summary.json" ]]; then
    echo "Already completed: $root/$action"
    continue
  fi
  if [[ -e "$root/$action" || -e "$root/$action.log" ]]; then
    echo "Incomplete $root/$action. Preserve outputs and review the failure before retrying." >&2
    exit 1
  fi
  echo "Starting $2 $3 $action"
  "$py" -u -m apple_bench.coreml_dit "$action" "$2" "$3" --root "$root" --units cpu-gpu \
    2>&1 | tee "$root/$action.log"
  test -s "$root/$action/summary.json"
done
printf 'Verified summary: %s\n' "${required[@]/#/$root/}"
