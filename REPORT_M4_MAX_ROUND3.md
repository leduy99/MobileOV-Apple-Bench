# Round 3 | MacBook Pro M4 Max results

Two unrecovered 850M LongSANA slices: prompt to RGB on MPS, then the full cached
DiT on Core ML. Mac results only: no iPhone estimate and no visual quality claim.

**Status:** MPS is complete. On Core ML only 10 FFN with mixed FP16 passed smoke, so it
is the only 512x288 timing. 8 (mixed FP16) and 10 FFN (W8) failed the numeric checks.
No error limit was relaxed.

## 1. Prompt to RGB on MPS

512x288, 81 frames at 16 FPS, BF16 Gemma and DiT, FP32 TAEW2.1 decoder, cap 0.70.
Measured at `1d94a68`.

| Student | First clip | Warm prompt to RGB | DiT | Decode | First latent | Prefix RGB | Observed driver GiB | RSS GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 11.79 s | 13.08 s (12.28-13.23) | 12.30 s | 0.50 s | 5.01 s | 6.50 s | 8.60 | 0.77 |
| 10 FFN | 12.11 s | 16.67 s (13.05-17.54) | 15.73 s | 0.62 s | 4.89 s | 6.32 s | 8.61 | 2.57 |

- Medians of six warm clips; prefix is the median of three 41-frame clips. Do not add driver and RSS.
- **Do not rank the students from the warm medians.** 10 FFN ran right after 8 and slowed
  from 13.1 to 17.5 s during the run. First clip and prefix times are about equal. Heat is
  a possible cause, but was not measured.
- Previews are noise, as expected for unrecovered slices, with a visible change at frames
  40/41 that is stronger in 10 FFN.

## 2. Full DiT on Core ML, smoke only

256x160, 81 frames, CPU + GPU, Core ML Tools 9.0, with the reciprocal fix below.

| Student / precision | Worst same-input error | Closed-loop latent error | Limit | Result |
| --- | ---: | ---: | ---: | --- |
| 8 / mixed FP16 | 0.76% | **21.5%** | 5% | Failed |
| 8 / W8 | not run | not run | 15% | |
| 10 FFN / mixed FP16 | 0.10% | 0.23% | 5% | **Passed** |
| 10 FFN / W8 | **38.2%** | not run | 15% | Failed |

The FP32 rewrite passed for both students (worst 2.2e-6; limit 1%).

### 512x288 timing, 10 FFN mixed FP16

81 frames, ten full DiT calls per run, measured at `19a7977` (local commit `ad9ead7`, same files), which adds an FP16-only
option to the launcher. One warmup, then three warm runs.

| Student / precision | Load both graphs | Both packages MiB | Sampler | Predict | Worst flow/cache error | Worst latent error | RSS GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 FFN / mixed FP16 | 8.2 s | 3245 | 10.99 s (10.84-11.13) | 10.94 s (10.79-11.08) | 1.88% | 2.16% | 5.87 |

- Sampler covers ten DiT calls, scheduling and cache transfer. It **excludes Gemma, decoding
  and loading**, so it is not a prompt to video time and must not be compared with one.
- Run times rose slightly in order: 10.42 (warmup), 10.84, 10.99, 11.13 s.
- CPU + GPU was requested; actual device placement was not measured.

### Reciprocal fix

Core ML Tools converts `1 / x` to `inverse`, which computes `1 / (x + 1e-4)` by default.
LongSANA linear attention divides by values as small as about 1e-8, so the result was
wrong. The first pass at `1d94a68` failed mixed FP16 with 40.0% (8) and 17.8% (10 FFN).
Adding 1e-4 in PyTorch reproduced the error. The exporter now uses `real_div`, the graph
audit rejects `inverse`, and a regression test fails without the fix. 29/29 tests pass.

### Why 8 still fails mixed FP16

- PyTorch FP32 through the same adapter and scheduler gives zero latent error, so the
  sampler wiring and cache handling are correct.
- On the inputs of each call, Core ML differs from PyTorch by at most 0.76%.
- The error grows over the ten calls. Adding white noise to the PyTorch FP32 flow does the
  same: 0.1% noise gives 0.33% latent error, and 0.76% noise gives 11.1%.

This unrecovered slice is very sensitive to small errors. Whether a trained checkpoint
behaves the same way is unknown.

### Why W8 fails

PyTorch FP32 with only its weights rounded to per-channel INT8 gives nearly the same flow
errors as Core ML (10 FFN, five calls of chunk 0), so the loss comes from weight
quantization, not conversion:

| | Flow error per call |
| --- | --- |
| Core ML W8 | 0.162, 0.156, 0.172, 0.382, 0.030 |
| PyTorch with INT8 weights | 0.160, 0.159, 0.172, 0.354, 0.030 |

Keeping some layers unquantized, **PyTorch simulation only, chunk 0, same inputs**
(worst flow error; limit 15%):

| Not quantized | Share of weights, 10 FFN / 8 | 10 FFN | 8 |
| --- | ---: | ---: | ---: |
| nothing | 0% | 35.4% | 81.7% |
| `time_mlp`, `t_block` | 4% / 4% | 18.9% | 81.2% |
| plus `t_conv` | 22% / 18% | 12.6% | 78.7% |
| plus `qkv` and cross-attention `q_linear` | 46% / 37% | 9.8% | 78.9% |

This has not been tried on Core ML, on chunk 1 or in a closed loop.

## 3. Conditions

Mac16,6, M4 Max, 36 GB, macOS 15.3.1, 94 W supply, Low Power Mode off, PyTorch 2.9.1.
In every benchmark stage there was no swap growth, memory pressure or thermal warning.
Raw outputs are not committed.
