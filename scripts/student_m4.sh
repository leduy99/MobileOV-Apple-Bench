#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 2 || ! "$1" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "Usage: bash scripts/student_m4.sh TAG smoke|pilot|teacher|students|control7|prefix|report|r3-smoke|r3-pilot|r3-matched|r3-prefix" >&2
  exit 2
fi
[[ "$(uname -s)-$(uname -m)" == Darwin-arm64 && -x .venv/bin/python && -f results/doctor.json ]] || {
  echo "Use the native Mac environment; see MAC_NEXT.md." >&2
  exit 1
}
base="results/student/$1"
py=.venv/bin/python
cap="${MPS_FRACTION:-0.70}"
export PYTHONNOUSERSITE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
mkdir -p "$base"
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "Tracked files modified. Preserve changes and review before benchmarking." >&2
  exit 1
fi
identity="$(git rev-parse HEAD) $cap"
if [[ ! -e "$base/run.txt" ]]; then printf '%s\n' "$identity" > "$base/run.txt"; fi
if [[ "$(cat "$base/run.txt")" != "$identity" ]]; then
  echo "Different revision or memory cap; use a new tag." >&2
  exit 1
fi

run() {
  local model="$1" decoder="$2" stage="$3" out="$base/$1-$2-$3"
  local opts=()
  case "$stage" in
    smoke) opts=(--profile smoke --previews) ;;
    pilot) opts=(--profile matched --previews) ;;
    matched)
      opts=(--profile matched --prompts 3 --repeats 2 --previews --save-pairs)
      if [[ "$model" == longsana8 || "$model" == longsana10ffn ]]; then opts+=(--blocks); fi
      ;;
    prefix) opts=(--profile prefix --prompts 3) ;;
    *) exit 2 ;;
  esac
  if [[ -f "$out/summary.json" ]]; then
    echo "Already completed: $out"
    return 0
  fi
  if [[ -e "$out" || -e "$out.log" ]]; then
    echo "Partial run: $out. Stop; preserve the log and use a new tag after review." >&2
    exit 1
  fi
  "$py" -u -m apple_bench run "$model" --out "$out" --dtype bf16 --decoder "$decoder" \
      --mps-fraction "$cap" "${opts[@]}" 2>&1 | tee "$out.log"
  test -s "$out/summary.json"
}

case "$2" in
  r3-smoke|r3-pilot|r3-matched|r3-prefix)
    stage="${2#r3-}"
    for model in longsana8 longsana10ffn; do
      case "$stage" in
        pilot) test -s "$base/$model-taew2_1-smoke/summary.json" ;;
        matched|prefix) test -s "$base/$model-taew2_1-pilot/summary.json" ;;
      esac
      run "$model" taew2_1 "$stage"
    done
    if [[ "$stage" == matched ]]; then
      "$py" -m apple_bench summarize "$base"/{longsana8,longsana10ffn}-taew2_1-matched/summary.json \
        | tee "$base/r3-comparison.md"
    fi
    ;;
  smoke|pilot|teacher)
    stage="$2"
    if [[ "$2" == teacher ]]; then stage=matched; fi
    run longsana20 native "$stage"
    run longsana20 taew2_1 "$stage"
    "$py" -m apple_bench.pair "$base/longsana20-native-$stage" "$base/longsana20-taew2_1-$stage" \
      | tee "$base/pair-$stage.json"
    ;;
  students|prefix)
    test -s "$base/longsana20-taew2_1-pilot/summary.json" || {
      echo "First complete the teacher pilot and review its previews." >&2
      exit 1
    }
    for model in longsana7 longsana10 longsana12; do
      run "$model" taew2_1 smoke
      if [[ "$2" == students ]]; then
        run "$model" taew2_1 pilot
        run "$model" taew2_1 matched
      else
        run "$model" taew2_1 prefix
      fi
    done
    ;;
  report)
    for model in longsana7 longsana10 longsana12; do
      test -s "$base/$model-taew2_1-matched/summary.json" || {
        echo "Missing matched run for $model" >&2
        exit 1
      }
    done
    "$py" -m apple_bench summarize "$base"/*-matched/summary.json | tee "$base/comparison.md"
    ;;
  control7)
    test -s "$base/longsana7-taew2_1-matched/summary.json"
    for stage in smoke pilot matched; do run longsana7 native "$stage"; done
    "$py" -m apple_bench.pair "$base/longsana7-native-matched" "$base/longsana7-taew2_1-matched" \
      | tee "$base/pair7-matched.json"
    ;;
  *) exit 2 ;;
esac
