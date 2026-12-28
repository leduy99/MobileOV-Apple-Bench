# Round 2: LongSANA on a MacBook Pro M4 Max

Paired Wan vs TAEW2.1 decoding, then latency of the 7/10/12-block students,
following [MAC_NEXT.md](MAC_NEXT.md). These are Mac PyTorch MPS timings, not
iPhone, Core ML, ANE or INT8 results. Do not combine them with
[round 1](REPORT_M4_MAX.md), which ran on a 15 W charger.

## Matched results (512x288, 81 frames, 16 FPS)

Median of six warm clips, with the range in parentheses. Model loading and MP4
encoding are excluded.

| Model | Decoder | DiT parameters | Denoise | Decode | Prompt to RGB | First clip | Observed MPS driver |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LongSANA-20 | Wan (native) | 2.057B | 38.2 s | 52.2 s | **91.7 s** (77.1-94.6) | 74.2 s | 17.9 GiB |
| LongSANA-20 | TAEW2.1 | 2.057B | 36.8 s | 0.59 s | **37.7 s** (37.3-38.6) | 35.2 s | 11.6 GiB |
| LongSANA-12 | TAEW2.1 | 0.944B | 15.5 s | 0.58 s | **16.4 s** (16.4-16.8) | 14.7 s | 9.5 GiB |
| LongSANA-10 | TAEW2.1 | 0.849B | 14.9 s | 0.60 s | **15.9 s** (15.2-16.1) | 12.7 s | 8.6 GiB |
| LongSANA-7 | TAEW2.1 | 0.750B | 10.7 s | 0.49 s | **11.5 s** (10.6-11.6) | 10.5 s | 8.6 GiB |

Memory is the largest stage-boundary sample, not a measured peak.

## Decoder comparison

- All six latent pairs are identical, so the differences come from the decoder.
- TAEW2.1 decodes about 89x faster, which makes the whole clip 2.43x faster.
  This compares implementations, not FLOPs: Wan waits for the GPU after each
  decoder layer.
- Wan slowed under sustained load, from 77 s to 90-95 s per clip, and ran before
  TAEW2.1. The pilot, with one warm clip per decoder, gave 2.17x.

### Visual review

Based on still frames 0, 40, 41 and 80 of the car, red panda and paper boat
clips. The videos were not reviewed in motion, so flicker still needs a viewer.

- Layout, objects and positions match. No broken frames were seen.
- TAEW2.1 gives the panda's face a slight cool tint and adds a few small odd
  details on the water in the first boat frame.
- PSNR between the two compressed MP4s is 31.1, 30.8 and 27.6 dB. Mean image
  gradient is 1-2% lower with TAEW2.1.
- Both decoders show a larger than usual step at frames 41/42 (for the car, 6.3
  and 5.2 against a typical 2.4 and 2.3), so it is not specific to TAEW2.1.

## Student latency

- Against LongSANA-20 with TAEW2.1, the whole clip is 3.29x faster with 7
  blocks, 2.38x with 10 and 2.30x with 12.
- The 10 and 12-block medians differ by only about 3%, but the 12-block first
  clip took 16% longer. The 10-block model slowed from 12.7 s to about 16 s and
  the 12-block one from 14.7 s to 16.4 s. The students ran back to back in the
  order 7, 10, 12, so heat may have skewed this comparison.
- These are unrecovered weight slices for timing only. Noisy output is expected
  and says nothing about quality after training.

### Prefix probe (512x288, 41 frames, median of three warm clips)

| Model | first_latent_chunk | prompt_to_rgb |
| --- | ---: | ---: |
| LongSANA-7 | 4.31 s | 5.64 s |
| LongSANA-10 | 4.75 s | 6.14 s |
| LongSANA-12 | 5.30 s | 6.85 s |

Neither is time to first displayed frame or streaming throughput.

## Conditions

- Mac16,6, M4 Max, 36 GB RAM, macOS 15.3.1, Python 3.11.18, PyTorch 2.9.1.
  BF16 text encoder and DiT, FP32 decoder, CPU fallback off.
- Measured at commit `676aba5` with `MPS_FRACTION=0.90` for every run, approved
  by the owner before the first one.
- 94 W charger, battery at 100%, Low Power Mode off. macOS recorded no thermal
  warning before or after any stage. The Claude desktop app was open.
- 67 clips, no failures and no swap growth.

## Cross-attention fix

At `676aba5` LongSANA-20 stopped on MPS with `RuntimeError: view size is not
compatible with input tensor's size and stride`. The timed runs used an external
`sitecustomize.py` that changed `x.view(B, -1, C)` to `x.reshape(B, -1, C)` in
the three cross-attention classes; `contract.json` does not record it. The same
change is now in `apple_bench/portable.py`, with a regression test. It does not
edit the pinned sources. A smoke run with the committed fix and no external shim
gave the same latent hash as the timed setup. The matched runs were not repeated.

## Not run

The optional `control7` series was not requested. FP16, SV2, LTX, Core ML and
iPhone are outside this round.
