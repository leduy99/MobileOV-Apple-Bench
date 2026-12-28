# Benchmark report: MacBook Pro M4 Max

Measured 27-28 December 2026, following [M4_HANDOFF.md](M4_HANDOFF.md). These are
**Mac** measurements. They are not iPhone, Neural Engine, or whole-model INT8
results. The only iPhone figures here are estimates, in [section 7](#7-iphone-estimate-not-measured).

## 1. Summary

Time from text prompt to decoded RGB for one 5-second clip (`matched` profile:
512x288, 81 frames, 16 fps, batch 1, BF16):

| Model | DiT parameters | First clip | **Warm median (6 clips)** | Warm range | Slowest stage | Preview |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| LongSANA-7 | 0.750B | 54.2 s | **66.3 s** | 57.5-73.0 s | VAE, 80% | Noise: pruned, no recovery training |
| LongSANA-20 | 2.057B | 75.8 s | **100.7 s** | 79.4-118.0 s | VAE, 57% | Matches the prompt |
| SANA-LTX 2B | 2.057B | 93.3 s | **123.8 s** | 123.1-135.7 s | Denoising, 92% | **Broken** at 512x288 |
| SV2 5B | 4.467B | 183.7 s | **222.6 s** | 217.9-230.7 s | Denoising, 93% | Matches the prompt |

- All four models completed the matched profile in BF16.
- LongSANA-7 failed its FP16 smoke with non-finite output, so no other FP16 run was made.
- Medians moved 3-15% between two full runs. Do not read meaning into smaller differences.
- The Mac drew only 15 W from its charger and ran mostly on battery. Warm clips
  were 21-33% slower than the first clip (section 6).

## 2. Setup

| Item | Value |
| --- | --- |
| Machine | MacBook Pro, Mac16,6, Apple M4 Max, 32-core GPU, 36 GB unified memory |
| System | macOS 15.3.1, automatic power mode |
| Power | Connected to AC, but the adapter supplied only 15 W |
| Software | Python 3.11.18, PyTorch 2.9.1, Diffusers 0.38.0, Transformers 4.57.3, Core ML Tools 9.0 |
| GPU memory cap | `--mps-fraction 0.9` (24.3 GiB), raised with the owner's approval; CPU fallback off |
| Precision | Text encoder and DiT in BF16. VAE in FP32 for LongSANA and SANA-LTX, BF16 for SV2 |
| Samples per model | 1 first clip, 6 warm clips (3 prompts x 2 repeats), 1 separate block-timing clip |
| Base commit | `17fd456` plus the changes in section 8 |

| Model | Checkpoint (revision) | Sampler | CFG | DiT calls per clip |
| --- | --- | --- | ---: | ---: |
| LongSANA-7 | `SANA-Video_2B_480p_LongLive` (`3ae329e6`), 7 of 20 blocks | LongLive flow Euler | 1 | 10, including 2 cache updates |
| LongSANA-20 | `SANA-Video_2B_480p_LongLive` (`3ae329e6`) | LongLive flow Euler | 1 | 10, including 2 cache updates |
| SANA-LTX 2B | `SANA-Video_2B_720p_diffusers` (`2f1a17c7`) | DPM-Solver multistep | 6 | 50 |
| SV2 5B | `SANA-Video_2.0_5B_720p` (`f2d95fa0`) | Native DPM-Solver | 8 | 50 |

The samplers and step counts differ, so section 1 does not compare architectures
in isolation. Only the LongSANA-7/20 pair shares a sampler.

## 3. End-to-end results

### Stage breakdown (warm median)

| Model | Text encoder | Denoising | VAE decode | Total |
| --- | ---: | ---: | ---: | ---: |
| LongSANA-7 | 0.3 s | 13.0 s | 52.9 s | 66.3 s |
| LongSANA-20 | 0.4 s | 42.9 s | 57.2 s | 100.7 s |
| SANA-LTX 2B | 0.6 s | 113.8 s | 9.3 s | 123.8 s |
| SV2 5B | 0.6 s | 207.8 s | 14.2 s | 222.6 s |

Each column is its own median, so rows need not add up exactly.

### Every warm clip, in run order (seconds)

| Model | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LongSANA-7 | 57.6 | 57.5 | 62.4 | 73.0 | 71.7 | 70.1 |
| LongSANA-20 | 79.4 | 118.0 | 102.3 | 100.3 | 100.7 | 100.6 |
| SANA-LTX 2B | 131.4 | 135.7 | 123.1 | 123.5 | 123.4 | 124.1 |
| SV2 5B | 230.7 | 217.9 | 220.9 | 222.0 | 223.2 | 223.6 |

### Load time and memory

| Model | Model load | Highest sampled MPS driver memory | Process RSS high-water |
| --- | ---: | ---: | ---: |
| LongSANA-7 | 8.4 s | 15.8 GiB | 1.2 GiB |
| LongSANA-20 | 6.2 s | 17.9 GiB | 1.2 GiB |
| SANA-LTX 2B | 17.9 s | 19.0 GiB | 11.2 GiB |
| SV2 5B | 25.3 s | 17.7 GiB | 17.3 GiB |

MPS memory is sampled only at stage boundaries, so the true peak may be higher.
Do not add the two memory columns. Swap grew by at most 0.25 MiB in any clip.

### Repeatability

The full matched set was run twice. This report uses run 2, in which all four
models share one implementation hash (`d1cd63823ede`).

| Model | First clip, run 1 | First clip, run 2 | Median, run 1 | Median, run 2 | Median change |
| --- | ---: | ---: | ---: | ---: | ---: |
| LongSANA-7 | 55.8 s | 54.2 s | 77.2 s | 66.3 s | -14.2% |
| LongSANA-20 | 76.7 s | 75.8 s | 118.1 s | 100.7 s | -14.7% |
| SANA-LTX 2B | 93.9 s | 93.3 s | 127.2 s | 123.8 s | -2.6% |
| SV2 5B | 211.6 s | 183.7 s | 236.7 s | 222.6 s | -6.0% |

### Smoke profile (256x160, 41 frames)

One warm clip each. This is a functional check, not a ranking: SANA-LTX and SV2
take only two steps here.

| Model | DiT calls | Text encoder | Denoising | VAE decode | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| LongSANA-7 | 5 | 0.33 s | 1.46 s | 5.80 s | 7.59 s |
| LongSANA-20 | 5 | 0.48 s | 4.15 s | 6.03 s | 10.67 s |
| SANA-LTX 2B | 2 | 0.46 s | 0.66 s | 0.94 s | 2.06 s |
| SV2 5B | 2 | 0.57 s | 1.09 s | 1.50 s | 3.16 s |

The two LongSANA smokes predate the VAE memory change in section 8.

## 4. DiT block timings on MPS

These come from a separate clip with GPU synchronization around every block. They
do not add up to clean end-to-end latency. Each value is the median across blocks.

| Model | Blocks | Input shape | Normal call | Cache-update call |
| --- | ---: | --- | ---: | ---: |
| LongSANA-7 | 7 | 1x5760x2240 | 196.2 ms | 195.4 ms |
| LongSANA-7 | 7 | 1x6336x2240 | 213.5 ms | 212.1 ms |
| LongSANA-20 | 20 | 1x5760x2240 | 206.0 ms | 205.0 ms |
| LongSANA-20 | 20 | 1x6336x2240 | 225.2 ms | 224.7 ms |
| SANA-LTX 2B | 20 | 2x1584x2240 | 114.1 ms | - |
| SV2 5B | 32 | 2x1584x2560 | 129.8 ms (122.8-151.0) | - |

An SV2 sample is its attention half plus its MLP half; the residual mixing
between them is excluded.

## 5. Core ML probe: one LongSANA block

Block 0, first chunk, no history or cache update, 10 warm predictions. FP16 is
201 MB and W8 (weight-only INT8) is about 101 MB. Error is relative RMSE against
the PyTorch FP32 block. Every row passed the parity check.

| Size | Requested compute units | FP16 | Error | W8 | Error |
| --- | --- | ---: | ---: | ---: | ---: |
| 256x160 | CPU + GPU | 33.9 ms | 0.05% | 34.7 ms | 0.50% |
| 256x160 | CPU + Neural Engine | 55.6 ms | 0.44% | 45.5 ms | 0.61% |
| 256x160 | CPU only | 115.1 ms | 0.72% | 116.7 ms | 0.89% |
| 512x288 | CPU + GPU | 121.2 ms | 0.05% | 120.4 ms | 0.49% |
| 512x288 | CPU + Neural Engine | 203.2 ms | 0.43% | 164.6 ms | 0.59% |
| 512x288 | CPU only | 429.7 ms | 0.96% | 434.9 ms | 1.02% |

- W8 halves the package. It is no faster on CPU + GPU, and about 18-19% faster
  with CPU + Neural Engine.
- `--units all` fails at 256x160 with Core ML error -5. The cause is unknown, and
  it was not tried at 512x288.
- Compute units are what was requested. Actual placement was not verified.

## 6. Reading these numbers

- **Sustained slowdown.** Warm medians are 21-33% slower than the first clip.
  In every run, battery draw fell from about 6 A to 3-4 A within minutes. For the
  models that followed, it was high again after a rest even though the charge was
  lower. That points to sustained load, possibly heat, rather than charge level.
  macOS logged no thermal warning, so this is not confirmed.
- **Weak power supply.** Charge fell from 60% to 20% over the first three models
  and from 50% to 21% during SV2. No run used a full-power charger, so its effect
  is unknown.
- **Rest between models was short**, two minutes or more, not a verified return to
  the starting temperature.
- **SANA-LTX timing is valid, but its picture is not.** Its transformer agrees
  with the CPU on MPS. At 1280x704 (17 frames, 20 steps) the car is recognizable
  but oversaturated, so the low resolution is a main cause. The oversaturation is
  unexplained. Do not use this run to judge quality.
- **LongSANA-7 noise is expected.** It keeps 7 of 20 blocks with no recovery
  training. LongSANA-20 gives a correct picture through the same code.

## 7. iPhone estimate (not measured)

No iPhone was used. This scales the Mac warm medians by a slowdown factor. The
lower bound compares Geekbench 6 Metal scores and the upper bound compares memory
bandwidth.

| | M4 Max | iPhone 17 Pro Max | iPhone 18 Pro Max |
| --- | ---: | ---: | ---: |
| Geekbench 6 Metal score | ~160,000 (a) | ~45,700 | ~64,000 |
| Memory bandwidth | 410 GB/s | 76.8 GB/s | ~115 GB/s (b) |
| **Slowdown factor** | 1 | **3.5-5.3x** | **2.5-3.6x** |

(a) From the lowest M4 Max results found; the source does not state the GPU core
count. (b) Derived from Apple's stated 50% increase.

| Model | Clip | Mac, measured | 17 Pro Max, estimate | 18 Pro Max, estimate |
| --- | --- | ---: | ---: | ---: |
| LongSANA-7 | 256x160, 41 frames | 7.6 s | 27-41 s | 19-27 s |
| LongSANA-20 | 256x160, 41 frames | 10.7 s | 37-57 s | 27-38 s |
| LongSANA-7 | 512x288, 81 frames | 66.3 s | 4-6 min | 3-4 min |
| LongSANA-20 | 512x288, 81 frames | 100.7 s | 6-9 min | 4-6 min |
| SANA-LTX 2B | 512x288, 81 frames | 123.8 s | 7-11 min | 5-7.5 min |
| SV2 5B | 512x288, 81 frames | 222.6 s | 13-20 min | 9-13 min |

Real results may fall outside these ranges. Heat would slow a phone down, while
GPU neural accelerators could speed it up. The estimate also assumes the models
can run on an iPhone, which they cannot yet: they use 16-19 GiB of GPU memory
here, and there is no whole-pipeline Core ML export.

To replace the estimate, run the same Core ML block package on the Mac and on a
physical iPhone, then divide the two times. That calibrates the DiT only; the VAE
needs its own probe.

## 8. Differences from the original code

At matched size, the LongSANA and SANA-LTX pilots did not complete on this Mac
with the original VAE code. The following changes were used. They are committed on the same
branch as this report; `17fd456` alone will not reproduce it.

| Change | Reason | Check |
| --- | --- | --- |
| Wait for the GPU after each VAE decoder layer | LongSANA decode exceeded the 24.3 GiB cap; SANA-LTX tripped the swap guard | Output bitwise identical in isolated FP32 tests. Peak memory 23.4 to 7.9 GiB (Wan), 15.6 to 10.7 GiB (LTX). About 7% slower for Wan, no slowdown for LTX |
| Time SV2 blocks through their attention and MLP halves | SV2 bypasses module hooks, which left the block summary empty | New unit test; all 32 blocks reported |
| Rescale the Core ML block's norms and attention | FP16 overflow gave invalid output | Rewrite differs from upstream by 3e-6 relative RMSE in FP32 |
| Quantize W8 per channel instead of per tensor | W8 output failed parity | Error at most 1.02% |

All 15 unit tests pass with these changes. macOS also needed import stand-ins for
the CUDA-only `triton` and `fla` packages. They are kept outside the repo and
raise an error if a run actually calls them.

## 9. Coverage

| Handoff item | Status |
| --- | --- |
| BF16 smoke, pilot, matched: all four models | Done; matched run twice |
| FP16 smoke, LongSANA-7 | **Failed**: non-finite video or latents |
| FP16 for the other models | Skipped after that failure |
| Core ML FP16 and W8 block probe | Done for three compute-unit settings; `all` failed |
| iPhone, W8A8, whole-model Core ML | Not measured; outside the handoff |

Raw JSON, logs, and previews stay in the git-ignored `results/` folder on the
test machine.
