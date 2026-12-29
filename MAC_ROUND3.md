# Round 3 | Mac agent handoff

Duy needs **both** tests below on the same MacBook Pro M4 Max. Run one
process at a time, in order. This supersedes earlier checklists. Do not train,
repeat VBench, change the OS, use sudo, enable MPS fallback, delete caches,
or upload anything without the owner's approval. No cloud or iPhone estimates.

| Runner | Original blocks retained | Heads | FFN | DiT parameters |
| --- | --- | ---: | ---: | ---: |
| `longsana8` | 0,3,5,8,11,14,16,19 | 20 | 6720 | 850,460,864 |
| `longsana10ffn` | 0,2,4,6,8,11,13,15,17,19 | 20 | 3712 | 848,728,384 |

These use the local pilot's depth8 and ffn10 layouts. Do **not** substitute
Round 2 `longsana10` (14 heads). Both are unrecovered slices, not trained
checkpoints. We are testing deployment cost, not visual quality.

## 0. Before running

Use the existing checkout and its Python 3.11 arm64 environment. First run
`git status -sb`. If local work would be affected, stop and preserve it.
Otherwise:

```bash
git fetch origin feature/mac-student-decoder
git switch feature/mac-student-decoder
git pull --ff-only origin feature/mac-student-decoder
git rev-parse HEAD
uname -m
sw_vers
sysctl -n hw.model hw.memsize machdep.cpu.brand_string
df -h .
pmset -g batt
pmset -g therm
system_profiler SPPowerDataType | grep -i wattage
```

Use AC power, preferably the same 94 W supply as Round 2. Note charge,
power mode, other apps and thermal warnings. Let the Mac cool before each
comparison. No external sitecustomize patches or borrowed PYTHONPATH. The
cross-attention fix is in the repo. Watch Activity Monitor. **Stop** on yellow
or red pressure, more than 512 MiB swap growth, thermal warning, OOM, bad
numerics or a failed command. Do not loosen a limit. Save partial logs.

Use at least 32 GiB RAM and start with **50 GiB free** for the complete
Core ML matrix, including temporary conversions. Keep 18 GiB free at each
stage. Fixed graphs duplicate weights on disk. If space or owner time is
limited, finish task 1 and run the 8-block Core ML smoke first. Report omissions.

Only if setting up a fresh Mac and the owner approves downloads: run
`bash scripts/setup_m4.sh`, then `.venv/bin/python -m apple_bench plan longsana8`.
After approval use `.venv/bin/python -m apple_bench fetch longsana8` and
`.venv/bin/python -m apple_bench.tiny`. Both students reuse the same assets.
If Core ML Tools is missing, ask before using
`.venv/bin/python -m pip install -r requirements-coreml.txt`. Do not reinstall
the previous Mac environment.

```bash
export PYTHONNOUSERSITE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
export TAG="r3-$(date +%Y%m%d-%H%M%S)"
export MPS_FRACTION=0.70
echo "$TAG"
mkdir -p results
.venv/bin/python -m pip check
.venv/bin/python -m apple_bench doctor | tee "results/$TAG-doctor.json"
.venv/bin/python -c 'from importlib.metadata import version; print(version("coremltools"))'
SANA_TEST_ROOT="$PWD/.sources/longsana" .venv/bin/python -m unittest discover -s tests -v
```

Require BF16 passed, Core ML Tools 9.0, macOS 15+, and no skipped upstream
or MPS tests. Keep the previous `results/doctor.json` from setup. If absent
after a successful doctor check, run `.venv/bin/python -m apple_bench doctor > results/doctor.json`.
Do not assume the previous 0.90 cap approval still applies. Keep one cap, tag
and Git commit. Reuse that tag if reopening Terminal; restore the exports.
Completed stages skip; incomplete stages must be reviewed, not overwritten.

## 1. Prompt to RGB on MPS

Run each line separately. Both students run automatically per line.

```bash
bash scripts/student_m4.sh "$TAG" r3-smoke
bash scripts/student_m4.sh "$TAG" r3-pilot
bash scripts/student_m4.sh "$TAG" r3-matched
bash scripts/student_m4.sh "$TAG" r3-prefix
cat "results/student/$TAG/r3-comparison.md"
```

- Smoke: 256x160, 41 frames. Check both summary files and playable previews.
  A noisy clip is expected. Missing frames or NaNs are not.
- Pilot: 512x288, 81 frames at 16 FPS. Check 10 forwards, two cache updates,
  correct parameter counts, and swap before the longer run.
- Matched: Gemma and DiT BF16, TAEW2.1 decoder FP32. One first clip, six warm
  clips (three prompts, two repeats), then one separate block-timing pass.
  Compare warm medians and ranges. Report slow blocks from `block_summary.json`
  separately, not as a sum or part of the timed six. Check previews for breaks
  at frames 40-42. Do not infer post-training quality.
- Prefix: 512x288, 41 frames, three warm prompts. Report first latent chunk
  and prefix RGB time separately. Neither is time to first displayed frame.

## 2. Full DiT on Core ML

Run the two smoke lines first. Inspect results after each before continuing.
Use the same tag as task 1. Reference generation runs on CPU and may be slow.
Each launcher runs reference, two graph exports, mixed FP16 measurement,
two W8 conversions, and W8 measurement in **separate** processes.

```bash
bash scripts/coreml_dit_m4.sh "$TAG" longsana8 smoke
bash scripts/coreml_dit_m4.sh "$TAG" longsana10ffn smoke
bash scripts/coreml_dit_m4.sh "$TAG" longsana8 matched
bash scripts/coreml_dit_m4.sh "$TAG" longsana10ffn matched
```

- Both profiles model **81 frames** (21 latent frames), even the 256x160
  Core ML smoke. Only 512x288 matched counts. Use CPU + GPU, not ALL, and do
  not infer which device executed which operation.
- This is not the old single-block probe. Two fixed graphs cover 11 then 10
  latent frames, including patch input, learned time/text projections, all
  blocks, output head and unpatchify. The pinned LongLive sampler does four
  denoise calls and a cache update per chunk. Each graph returns three cache
  tensors per block; only the update calls commit them. Transfers are included.
- Gemma conditioning for prompt 0 (toy car), seed 2026, the sinusoidal time
  features and RoPE tables are precomputed. The CPU scheduler uses the BF16
  times 1000/960/888/728/0. Ten reference inputs check flow and both cache
  updates against the unmodified student in FP32 using BF16-loaded weights.
  The timed runs use their **own** predictions and cache, not replayed states.
- `fp16_mixed`: FP16 for linear and convolution layers, FP32 for sensitive
  attention math, normalization and residuals. A real pruned activation
  exceeded 3 million on Linux; pure FP16 would overflow. Two projections
  scale inputs by powers of two, restoring scale before adding bias.
  `w8_weights_only`: same policy with per-channel INT8 weights for eligible
  linear/conv layers, not INT8 activations or a claim of integer execution.
- Require a passing summary per variant. Diagnostic relative RMSE limits:
  1% for the FP32 rewrite; 5% mixed FP16 and 15% W8 for same-input tests
  and final closed-loop latent. These are engineering checks, not quality
  scores. Never relax them or report a failed timing. Preserve `parity.json`,
  `failure.json`, run JSON and the last 80 log lines. If one student fails
  numerically, skip its matched run; the other may proceed if resources are safe.
- After parity, one untimed-for-ranking warmup, then three warm runs for
  matched (one for smoke). Report median `warm_sampler_seconds` (including
  host scheduling and transfers) and `warm_predict_seconds` (sum of ten
  synchronous predictions per run). **Neither includes Gemma or decoding.**
  Do not combine them with MPS video latency or claim an iPhone speedup.

## 3. Return to Duy

Use `results/student/$TAG/` and `coreml/<student>/<profile>/<stage>/`
under it. Return a short report, commit, Mac and power conditions, timing
ranges, failure details, logs and JSONs. Include these two tables:

| Student | First clip | Warm prompt to RGB | DiT | Decode | First latent | Prefix RGB | Observed driver GiB | RSS GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | | | | | | | | |
| 10 FFN | | | | | | | | |

| Student / precision | Load both graphs | Both packages MiB | Sampler | Predict | Worst flow/cache error | Worst latent error | RSS GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 / mixed FP16 | | | | | | | |
| 8 / W8 | | | | | | | |
| 10 FFN / mixed FP16 | | | | | | | |
| 10 FFN / W8 | | | | | | | |

Report seconds and relative errors. Driver allocation is sampled; RSS is a
process high-water mark. Never add the two. Compare W8 to mixed FP16 only
within the same student. Do not send packages, reference tensors, credentials,
caches or previews without approval. Do not commit raw outputs.
