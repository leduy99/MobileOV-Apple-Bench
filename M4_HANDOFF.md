# Agent Tasks: MacBook Pro M4

For the follow-up decoder and student experiments use [MAC_NEXT.md](MAC_NEXT.md)
instead of repeating this first-round workflow.

Collect real **MacBook** latency and memory measurements for Duy. This is not
VBench, training, or iPhone profiling. Do not use `sudo`, install system tools,
change OS settings, clear existing caches, or upload results without the owner.
Ask the owner before large downloads or long runs. Run one model at a time.
If blocked, return the failure log rather than switching to CPU inference,
bypassing a memory guard, or changing the model/sampler.

## 1. Identify and prepare the machine

Record the exact chip (`M4` and `M4 Pro` are not the same), unified memory,
macOS, whether on AC power, and the active power mode. Use an existing native
arm64 Python 3.11 and Git. If Python is at another path, set `PYTHON_BIN` to
that executable before setup. Ask the owner for missing system tools rather
than installing them yourself. Xcode is optional for basic timing.

```bash
uname -m
sw_vers
sysctl -n hw.model hw.memsize machdep.cpu.brand_string
df -h .
git --version
bash scripts/setup_m4.sh
```

Stop if `pip check` or setup fails. Read `results/doctor.json`. The MPS FP16/BF16
fields test matmul availability, not model correctness. Do not fetch weights for
the default BF16 run unless `mps_bf16_smoke` says `passed`. Avoid other heavy
workloads while timing; if the Mac is already hot, let it cool before measuring.

## 2. Establish the LongSANA baseline

**First checkpoint to send back:** `results/doctor.json`, the BF16 LongSANA-7
smoke log, and its `summary.json` or `failure.json`. Run commands one at a time.
Inspect download size from `plan` and get approval before `fetch`:

```bash
.venv/bin/python -m apple_bench plan longsana7
HF_HOME="$PWD/.hf-cache" HF_HUB_DISABLE_XET=1 .venv/bin/python -m apple_bench fetch longsana7
bash scripts/run_m4.sh longsana7 smoke bf16
```

Verify `results/m4/longsana7-bf16-smoke/preview.mp4` plays. Its summary must
report five DiT forwards including one cache update; all seven blocks must be
present in `block_summary.json`. Poor visuals are fine for this unrecovered
student, but non-finite output, incorrect shape, or a missing summary is a fail.
Try the same smoke in FP16 separately:

```bash
bash scripts/run_m4.sh longsana7 smoke fp16
```

If FP16 fails, preserve the log. BF16 is a labeled baseline, **not a substitute
for a successful FP16 result**. Both options keep LongSANA's VAE in FP32.
The 20-block teacher is already downloaded. Gauge runtime and memory first:

```bash
bash scripts/run_m4.sh longsana7 pilot bf16
bash scripts/run_m4.sh longsana20 smoke bf16
bash scripts/run_m4.sh longsana20 pilot bf16
```

If successful and the owner approves continuation, run the comparison:

```bash
bash scripts/run_m4.sh longsana7 matched bf16
bash scripts/run_m4.sh longsana20 matched bf16
```

The **matched** profile is `512x288 / 81 frames / 16 fps / batch 1`: one first
clip, six warm clips (three prompts, two repeats), and one separately
synchronized block pass. LongSANA should make ten DiT calls including two cache
updates. If FP16 smoke passes, repeat smoke/pilot/matched in FP16 for both
checkpoints under the same settings. Keep the FP16 and BF16 tables separate.

## 3. Add SANA-LTX and SV2

Run each line only if its prerequisite passes and the owner has approved the
resources. Use the same precision as the LongSANA pair for a matched table.
Two-step smoke results for these models are not speed/quality comparisons.
SV2 here is the pinned **50-step base**, not the four-step preview.

```bash
.venv/bin/python -m apple_bench plan sana-ltx
HF_HOME="$PWD/.hf-cache" HF_HUB_DISABLE_XET=1 .venv/bin/python -m apple_bench fetch sana-ltx
bash scripts/run_m4.sh sana-ltx smoke bf16
bash scripts/run_m4.sh sana-ltx pilot bf16
bash scripts/run_m4.sh sana-ltx matched bf16
```

Try SV2 last and **skip before download if RAM is below 24 GiB**. Do not
override the low-RAM guard. A completed LongSANA pair is still useful if SV2 or
LTX cannot run on this device. Label skips and failures explicitly.

```bash
.venv/bin/python -m apple_bench plan sv2
HF_HOME="$PWD/.hf-cache" HF_HUB_DISABLE_XET=1 .venv/bin/python -m apple_bench fetch sv2
bash scripts/run_m4.sh sv2 smoke bf16
bash scripts/run_m4.sh sv2 pilot bf16
bash scripts/run_m4.sh sv2 matched bf16
```

## 4. Core ML FP16 vs W8 block probe

This is an optional **one-block** diagnostic, not whole-model INT8. Use the
existing LongSANA cache. The exporter captures real first-chunk activations at
block 0, before history/cache updates. Both packages must pass a numerical
comparison against the same Torch reference before the report counts as a pass.

```bash
.venv/bin/python -m pip install -r requirements-coreml.txt
.venv/bin/python -m pip check
.venv/bin/python -m pip freeze > results/environment-coreml.txt
HF_HUB_OFFLINE=1 .venv/bin/python -m apple_bench.coreml_block export --out results/coreml-block-smoke-assets
.venv/bin/python -m apple_bench.coreml_block measure --artifact results/coreml-block-smoke-assets \
  --out results/coreml-block-smoke-all
```

If successful and time allows, repeat `export --profile matched` into a new
folder, then `measure` that artifact. `--units all` allows CPU/GPU/Neural Engine;
it doesn't certify placement. If Xcode is available, optionally export the
device mapping from its Performance tab. W8 here means weight-only INT8; **do
not claim W8A8, ANE execution, iPhone performance, or full-model INT8**.

## Return the results

Use only successful matched summaries with the same precision and workload.
Append LTX/SV2 paths if those runs completed:

```bash
.venv/bin/python -m apple_bench summarize \
  results/m4/longsana7-bf16-matched/summary.json \
  results/m4/longsana20-bf16-matched/summary.json > results/comparison-bf16.md
```

Return `doctor.json`, software versions, `comparison-*.md`, matched
`summary.json` and `block_summary.json`, any Core ML timing JSONs, and a note on
power/heat/swap, skipped work, and failures. The MPS driver maximum is sampled at
stage boundaries, not the true peak. Previews are optional. Do not return
packages, `inputs.npz`, weights, model caches, venvs, or credentials. Inspect
paths in logs for personal information before sharing.

If a run fails, return its `.log` and `failure.json` when present. Stop on high
memory pressure, swapping, or an unresponsive machine. Don't enable CPU fallback
or remove the memory cap. For an approved retry, add a unique suffix (for
example `bash scripts/run_m4.sh longsana7 smoke bf16 retry1`).
