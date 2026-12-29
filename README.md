# Mobile-OV Apple Benchmark

**Current Mac session: [MAC_ROUND3.md](MAC_ROUND3.md)**. Compare two
~850M students with TAEW2.1, then the full two-chunk DiT in Core ML
(mixed FP16 vs W8 weight compression). See the [Round 2 report](REPORT_M4_MAX_ROUND2.md)
for the earlier decoder and student results.

Measure **text prompt to decoded RGB video** and transformer block timings on a
real Apple Silicon Mac. This is a performance benchmark, not VBench, training,
or a claim about iPhone latency. No credentials or private checkpoints are needed.

**The original [M4 handoff](M4_HANDOFF.md) is for first-time setup only.**
Generic instructions are in
[AGENTS.md](AGENTS.md). Run one model at a time. Xcode is optional for the
PyTorch/MPS benchmark.

| Runner | What it measures |
| --- | --- |
| `longsana8` | 8 blocks, 20 heads, original FFN (850,460,864 parameters) |
| `longsana10ffn` | 10 blocks, 20 heads, FFN 3712 (848,728,384 parameters); not Round 2 `longsana10` |
| `longsana7` | 7 retained blocks from the released LongSANA teacher (0.750B DiT); **no recovery**, output may be poor |
| `longsana20` | Native-size LongSANA (2.057B), four denoise calls plus one cache update per chunk |
| `sana-ltx` | Released SANA-Video-2B 720p Diffusers pipeline with LTX VAE; no refiner |
| `sv2` | Released SV2 base 5B checkpoint (4.467B), 50-step DPM in the matched profile; **not** the four-step preview |

`smoke` uses 256x160, 41 frames, 16 fps (two steps for the non-LongSANA
runners). `matched` uses 512x288, 81 frames, 16 fps, batch 1. The matched output
geometry is deliberately lower than some native release settings. These are not
paper-score reproductions. The matched profile keeps each measured checkpoint's
sampler family and reports the actual DiT forward count, including cache calls;
it does **not** isolate architecture from sampler or CFG. Compare the 7/20 block
LongSANA pair for a same-sampler depth ablation.

## Measurement boundaries

- BF16 model weights for text/DiT by default; `--dtype fp16` is an explicit
  experiment. LongSANA and SANA-LTX use an FP32 VAE; SV2 uses the selected dtype.
  In a small CPU check LongSANA-7 overflowed with FP16 but passed with BF16;
  this is not a Mac result. Do not substitute BF16 numbers for FP16 numbers.
  Native runners use PyTorch attention, packed real-valued RoPE, and FP32 math
  for LongSANA's x0 conversion. These ports are not bit-identical to CUDA/BF16.
- `model_load_seconds` excludes download and includes moving the models to MPS.
  `prompt_to_rgb` includes tokenization, text encoding, sampling, VAE and moving
  decoded RGB to CPU. Optional MP4 encoding and output validation are separately
  timed or outside this total. SANA-LTX's denoise bucket includes pipeline
  preparation after excluding its measured text stage.
- `cold` is the first clip after loading in that process, not an uncached OS
  boot. Every warm clip runs the encoder again. Warm min/median/max are reported;
  no p95 claim from a handful of samples.
- `--blocks` adds a separate diagnostic clip with synchronization at each block
  boundary. Report this separately; its block times do not sum to clean E2E
  latency. `--signposts` additionally marks MPS operations in that diagnostic
  pass if Instruments is attached. `blocks-0-0.json` includes block input shape
  and corresponding forward index; `block_summary.json` groups median latency
  by layer, shape and cache-update status.
- MPS driver memory is sampled at stage boundaries, so the maximum observed
  value is **not** the true instantaneous peak. Process RSS high-water is a
  separate metric; do not add it to GPU allocation on unified memory. Use
  Instruments VM Tracker/Metal traces for richer footprint data.

## iPhone and INT8

The optional `apple_bench.coreml_block` probe exports the first LongSANA block
from the same pinned checkpoint in both Core ML FP16 and W8 (weight-only INT8).
It captures inputs before the first cache update and only accepts timings if
both packages pass an output parity check. W8 compresses eligible linear and
convolution weights. This repo does not contain a working iOS app or a
whole-pipeline Core ML/INT8 export. Never label MPS measurements as iPhone, ANE,
or INT8 results; never label block-probe measurements as end-to-end.
For a cross-device follow-up, export the **same** trained graph/state layout as
Core ML packages, validate per-component numerical parity first, then run the
same packages and input shapes on the Mac and a physical iPhone in a release
harness. Use Xcode Performance reports for Core ML prediction/load and device
mapping; use wall-clock app timings for prompt-to-RGB, Instruments for memory,
and capture thermal state before and after. Weight-only eight-bit compression
and actual W8A8 execution should be distinct rows; do not infer execution dtype
or iPhone latency from the package size or the Mac MPS result.

- [Apple Core ML device profiling](https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode)
- [Apple Core ML quantization](https://apple.github.io/coremltools/docs-guides/source/opt-overview.html)
- [LongSANA upstream](https://github.com/NVlabs/Sana/blob/95c9e7c4a9f4645646b48fb81273af6b30a14246/asset/docs/longsana.md)
- [SANA-Video LTX checkpoint](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_720p_diffusers)
- [SV2 checkpoint](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.0_5B_720p)
