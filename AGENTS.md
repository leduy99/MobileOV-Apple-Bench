# On-device benchmark handoff

**Current task: [MAC_ROUND3.md](MAC_ROUND3.md).** Follow that file only.
Run both new MPS students and the full two-chunk Core ML DiT comparison.
The Round 2 and original instructions below are historical.

**Round 2 / student and decoder / scripts/student_m4.sh:** Read [MAC_NEXT.md](MAC_NEXT.md)
first and follow only that workflow. Do not rerun the four-model handoff.

**MacBook Pro M4:** Follow [M4_HANDOFF.md](M4_HANDOFF.md) instead of the generic
commands below. It defines the agreed order, M4 launcher, optional Core ML
probe and first checkpoint to send back. Do not run both workflows.

You are collecting Apple Silicon **Mac** latency for Duy. Do not train, use
cloud compute, install system packages, run anything with `sudo`, change OS
settings, upload results, or delete model caches without the Mac owner's request.
Use a single local process. A failed model is a useful result: return the log
instead of repeatedly launching it or changing checkpoints, geometry or dtype.
This port has been prepared on Linux; the first Mac smoke is its device check.

## 1. Check the Mac and set up the isolated environment

Open Terminal in the folder that contains this `AGENTS.md`. Use native arm64
Python 3.11 (3.10 also supported; the `mmcv` dependency is pinned). If `python3.11`
is absent, find the existing `python3` version or ask the owner to provision it.
Don't run these commands in a Rosetta terminal. Confirm sufficient free disk
and get the owner's go-ahead for each download, which can be many gigabytes.

```bash
uname -m
sw_vers
sysctl -n hw.model hw.memsize machdep.cpu.brand_string
df -h .
git --version
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
export PYTHONNOUSERSITE=1
export PYTORCH_ENABLE_MPS_FALLBACK=0
export PIP_CACHE_DIR="$PWD/.venv/pip-cache"
export HF_HOME="$PWD/.hf-cache"
export HF_HUB_DISABLE_XET=1
mkdir -p results
python -m pip install -r requirements.txt > results/setup.log 2>&1
python -m pip check
python -m pip freeze > results/environment.txt
python -m apple_bench doctor > results/doctor.json
cat results/doctor.json
```

Stop if setup, `pip check`, or `doctor` fails. For the default commands the
output must say `mps_bf16_smoke: passed`. Keep `results/setup.log`. If using a new Terminal later,
activate `.venv` and re-run the four `export` commands. All benchmark weights
are public; do not ask for HF tokens or use third-party checkpoint mirrors.

## 2. Run LongSANA 7 blocks first

With the Mac idle, on AC power and out of Low Power Mode if the owner permits,
record these operating conditions plus Air/Pro and whether it was already warm.
Close heavy apps only with the owner's consent. Set aside the machine while a
run is active. Start with the small clip; do not launch full benchmarks first.

```bash
python -m apple_bench plan longsana7
python -m apple_bench fetch longsana7 > results/fetch-long.log 2>&1
HF_HUB_OFFLINE=1 python -u -m apple_bench run longsana7 --out results/ls7-smoke \
  --blocks --previews > results/ls7-smoke.log 2>&1
cat results/ls7-smoke/summary.json
```

BF16 is the default, not a silent fallback. To test the advisor's FP16
configuration separately, run a fresh smoke with `--dtype fp16`:

```bash
HF_HUB_OFFLINE=1 python -u -m apple_bench run longsana7 --dtype fp16 \
  --out results/ls7-fp16-smoke > results/ls7-fp16-smoke.log 2>&1
```

Only proceed to the same FP16 matched commands if this is finite. If it fails,
send that failure as a finding; keep reporting BF16 separately. Do not relabel
BF16 as FP16. The FP16 option changes text and DiT weights, not the FP32 WanVAE.

The download includes the **20-block teacher**: the runner retains only seven
blocks when loading the student, so both sizes share the same disk cache.
After smoke, check `preview.mp4` plays. Poor visuals are expected for the pruned
student. A missing/truncated/non-finite video or missing `summary.json` is not a
pass. Check that the smoke has five calls per clip including one cache update,
and that `blocks-0-0.json` contains all seven blocks with times and shapes.

Run one matched clip plus one repeat to estimate cost before requesting the
full sample set. The commands create new output folders and never overwrite an
earlier run.

```bash
HF_HUB_OFFLINE=1 python -u -m apple_bench run longsana7 --profile matched \
  --out results/ls7-pilot > results/ls7-pilot.log 2>&1
cat results/ls7-pilot/summary.json
```

If the pilot runs acceptably, cool the Mac to its starting condition and use
the same three prompts and two repeats for all final runs (one first clip,
six warm clips, and one block diagnostic). Use fewer repeats only if you use
the same repeat count for all models being compared. LongSANA at 81 frames
must report ten forwards, two of them cache updates.

```bash
HF_HUB_OFFLINE=1 python -u -m apple_bench run longsana7 --profile matched \
  --prompts 3 --repeats 2 --blocks --previews --out results/ls7-matched > results/ls7-matched.log 2>&1
```

## 3. Add the larger and alternative models

Run each command only after the previous one exits. Check the log and summary
before moving on. Skip any full run whose smoke fails, whose memory pressure
is unacceptable, or whose estimated wall-clock exceeds what the owner approves.

```bash
HF_HUB_OFFLINE=1 python -u -m apple_bench run longsana20 --out results/ls20-smoke \
  --blocks --previews > results/ls20-smoke.log 2>&1
HF_HUB_OFFLINE=1 python -u -m apple_bench run longsana20 --profile matched \
  --prompts 3 --repeats 2 --blocks --previews --out results/ls20-matched > results/ls20-matched.log 2>&1
```

```bash
python -m apple_bench plan sana-ltx
python -m apple_bench fetch sana-ltx > results/fetch-ltx.log 2>&1
HF_HUB_OFFLINE=1 python -u -m apple_bench run sana-ltx --out results/ltx-smoke \
  --blocks --previews > results/ltx-smoke.log 2>&1
HF_HUB_OFFLINE=1 python -u -m apple_bench run sana-ltx --profile matched \
  --out results/ltx-pilot > results/ltx-pilot.log 2>&1
HF_HUB_OFFLINE=1 python -u -m apple_bench run sana-ltx --profile matched \
  --prompts 3 --repeats 2 --blocks --previews --out results/ltx-matched > results/ltx-matched.log 2>&1
```

Try SV2 last (prefer 32 GB or more). Don't bypass the low-RAM guard on a
borrowed machine. Its matched profile uses 50 calls, versus 2 for its smoke;
use the matched pilot before estimating full runtime.

```bash
python -m apple_bench plan sv2
python -m apple_bench fetch sv2 > results/fetch-sv2.log 2>&1
HF_HUB_OFFLINE=1 python -u -m apple_bench run sv2 --out results/sv2-smoke \
  --blocks --previews > results/sv2-smoke.log 2>&1
HF_HUB_OFFLINE=1 python -u -m apple_bench run sv2 --profile matched \
  --out results/sv2-pilot > results/sv2-pilot.log 2>&1
HF_HUB_OFFLINE=1 python -u -m apple_bench run sv2 --profile matched \
  --prompts 3 --repeats 2 --blocks --previews --out results/sv2-matched > results/sv2-matched.log 2>&1
```

## 4. Compare and return the results

Pass only paths that exist. For example, if the LongSANA pair completes:

```bash
python -m apple_bench summarize results/ls7-matched/summary.json \
  results/ls20-matched/summary.json > results/comparison.md
cat results/comparison.md
```

Append the completed LTX and SV2 matched summaries to that command when
available. Send Duy the `results/` contents (or the JSON/logs without MP4s),
plus model of Mac, power mode, whether it got hot, any unusual background load,
and which runs were skipped and why. Do not include `.venv`, `.hf-cache`,
`.sources`, credentials, or weights. If zipping `results/`, inspect log paths
for personal names before sharing. This repo has no automatic uploads.

## If something fails

- First look at `tail -n 80 results/<run>.log` and `results/<run>/failure.json`.
  `contract.json` and `loaded.json` tell whether it reached inference. A
  process killed by macOS may not produce `failure.json`. Keep all partial logs.
- No progress during a download: `tail -f` the fetch log in another Terminal;
  `Ctrl+C` there stops the log viewer, not the benchmark. To stop the actual
  run, use `Ctrl+C` in its own Terminal. Never disable the MPS memory limit.
- MPS unsupported op or OOM: report exact model, profile, macOS, torch and
  traceback. **Do not enable CPU fallback** or use a random replacement VAE.
  Watch Activity Monitor Memory Pressure and Swap Used. Stop if the machine
  becomes unresponsive or begins swapping heavily.
- If an approved retry is warranted, use a different `--out` path. Small smoke
  numbers cannot replace the matched numbers. Never compare runs across changes
  to geometry, software, backend, precision, or Mac without labeling them.
- Do not report compiled/INT8/ANE/iPhone numbers from this workflow. Those need
  separate artifacts and a physical-device measurement as described in README.
