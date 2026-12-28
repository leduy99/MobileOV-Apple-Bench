# Round 2: LongSANA on the Mac

**Agent: start here.** This replaces the first-round M4 checklist for this task.
Use the existing Apple Silicon checkout, weights and Python 3.11 environment.
Do not rerun SV2, LTX, Core ML, training or VBench. No iPhone estimates.
The owner controls downloads, power settings, time and memory limits. Never
use sudo, change global settings, enable CPU fallback, override swap protection,
delete caches, or publish data without approval. Run one process at a time.

## 0. Preflight

Record the chip, RAM, OS, charger wattage, power mode, other workloads and
whether charge is falling. Prefer a properly powered, cool, idle Mac. Do not
combine timings from the previous 15 W run with this new code. If the existing
checkout has changes, preserve them and stop before changing branches.

```bash
git status -sb
git fetch origin
git switch feature/mac-student-decoder
git pull --ff-only
git rev-parse HEAD
uname -m
sw_vers
sysctl -n hw.model hw.memsize machdep.cpu.brand_string
df -h .
pmset -g batt
pmset -g therm
system_profiler SPPowerDataType | grep -i wattage
```

If starting fresh, run `bash scripts/setup_m4.sh` and see the old handoff
sections 1–2 **only for setup / asset planning and fetch**, not the old runs.
With the previous checkout, reuse its .venv and .hf-cache. Inspect prior external
import shims: no fake kernels or silent CPU execution. The runner now disables
the unused CUDA-only DC-AE import when Triton is absent. If imports still fail,
report the exact traceback and shim requirements; do not edit pinned sources.

```bash
export PYTHONNOUSERSITE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
.venv/bin/python -m pip check
.venv/bin/python -m apple_bench doctor | tee "results/doctor-round2-$(date +%Y%m%d-%H%M%S).json"
SANA_TEST_ROOT="$PWD/.sources/longsana" .venv/bin/python -m unittest discover -s tests -v
```

Require BF16 smoke passed and the optional upstream test **not skipped**.
If the earlier run used a separate environment or explicit PYTHONPATH, record
that before proceeding. Do not reinstall CUDA packages on this machine.
The previous full FP16 pipeline produced non-finite latents; do not retry it.
Ask before fetching [TAEHV](https://github.com/madebyollin/taehv) source and
Wan 2.1 safetensors (~23 MB combined). The script checks pinned SHA-256 digests.
No additional Gemma / DiT weights are required if cached.

```bash
.venv/bin/python -m apple_bench.tiny
export TAG="round2-$(date +%Y%m%d-%H%M%S)"
echo "$TAG"
export MPS_FRACTION=0.70
bash scripts/student_m4.sh "$TAG" smoke
```

**Stop and send back this checkpoint first.** Return both logs, pair-smoke.json,
summaries, and whether both 41-frame previews play and look sensible. Do not
push previews automatically. The teacher (20 blocks) should generate recognizable
content. A failure or different latent hash is a finding, not a reason to
disable the check. On the 36 GB M4 Max, Wan may exceed 0.70. Only if the owner
explicitly approves, choose 0.90 before the first run in a **new tag**, as
in the earlier report. Use the same cap for the entire tag. Stop if memory
pressure turns red, swap increases substantially, or the machine gets hot.

## 1. Decoder decision

After smoke review and approval, run each command separately. Keep the same
tag, commit, power mode, Python environment and cap. Allow the Mac to cool
between commands. Pilot = one cold + one warm 81-frame clip per decoder.

```bash
bash scripts/student_m4.sh "$TAG" pilot
bash scripts/student_m4.sh "$TAG" teacher
```

Inspect pilot before teacher. Matched = 512×288, 81 frames at 16 FPS, BF16
text and DiT, FP32 decoder, 4 steps per chunk, 2 chunks (10 calls including
cache writes). One cold clip, then three fixed prompts twice each. Times
exclude loading and MP4. TAEW2.1 runs sequentially to reduce memory; Wan waits
after decoder layers as in round 1. This compares implementations, not FLOPs.

Read `results/student/$TAG/pair-matched.json`. Require six identical latent pairs.
Compare matching prompt-0/1/2.mp4 in both matched folders for blur, detail, color,
flicker, motion and the frame 41/42 boundary. Hashes compare denoiser output,
not decoder quality. If the preview is broken or the pilot cannot fit, report
it before proceeding. If only Wan is blocked, obtain approval to screen students
with tiny alone; report the missing paired result, not a speedup.

## 2. Student latency screen (only after approval)

```bash
bash scripts/student_m4.sh "$TAG" students
# Optional if the owner approves one extra native-decoder series:
bash scripts/student_m4.sh "$TAG" control7
bash scripts/student_m4.sh "$TAG" report
bash scripts/student_m4.sh "$TAG" prefix
```

Each student runs smoke, pilot, then matched sequentially. All use TAEW2.1.
The optional control7 repeats the depth-only student with native Wan in this
same checkout and checks its latents. Never use this noisy pair to judge fidelity.
Compare denoising and total, not just parameters. These are geometry probes
using real sliced weights, NOT recovered models. Noise is expected. Do not
rank visual quality or recommend training solely from this test.

| ID | Blocks | Self-attention heads | FFN | DiT parameters |
| --- | ---: | ---: | ---: | ---: |
| longsana7 | 7 | 20 | 6720 | 749,927,424 |
| longsana10 | 10 | 14 | 4608 | 848,912,064 |
| longsana12 | 12 | 12 | 4096 | 943,943,104 |

The residual width (2240), cross-attention, temporal conv and 112-channel
head size stay fixed. Uniform selection is for speed testing only. The
separate prefix test uses 41 frames at 512×288, not the smaller smoke size.
Report first_latent_chunk (through the last denoise, before cache update) and
prompt_to_rgb (all 41 RGB frames with cache write and decode). Neither is
time to first displayed frame or sustained streaming throughput.

## 3. Return to Duy

Use `results/student/$TAG/`. Send the comparison.md, pair JSONs, all
summary.json files, logs for failures, and a short visual review. Include
commit, power/thermal notes, any import workarounds and skipped runs. Retain
per-clip JSON locally for checking stage memory samples and swap. Do not add
RSS to MPS driver allocation or report a sampled maximum as a measured peak.
Use a fresh tag for changed settings; completed folders are skipped and partial
folders are never overwritten. No automatic upload. With explicit approval
only, share reviewed summaries without paths, credentials, weights or caches.

Not included: learned pixel head, recovery, SV2 4-step, 30–60s streaming,
whole-model INT8 or iPhone deployment. Do not simulate these by changing
sampler settings, repeating a clip or extrapolating from the Mac.
