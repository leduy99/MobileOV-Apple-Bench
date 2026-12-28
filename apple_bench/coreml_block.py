"""Fixed-shape LongSANA block probe; never an end-to-end INT8 benchmark."""

import argparse
import json
from pathlib import Path
import statistics
import time
import traceback

import numpy as np
import torch

from . import assets
from .__main__ import PROMPTS, ROOT, dump, host, implementation_hash, require_apple, workload
from .models import Native
from .portable import rotate_pairs


INPUTS = ("hidden", "condition", "t_mod", "text_mask", "rope")
VARIANTS = ("fp16", "w8_weights_only")


class FixedBlock(torch.nn.Module):
    def __init__(self, block, thw):
        super().__init__()
        self.block = block
        self.thw = thw

    def forward(self, hidden, condition, t_mod, text_mask, rope):
        return self.block(hidden, condition, t_mod, text_mask, self.thw, rope,
                          kv_cache=[None, None, None], save_kv_cache=False)[0]


class ScaledRMSNorm(torch.nn.Module):
    """RMSNorm without squaring raw activations, whose squares exceed the FP16 range.

    Dividing by the per-token peak cancels out, so this equals upstream for any peak.
    """

    def __init__(self, norm):
        super().__init__()
        if norm.norm_dim != -1:
            raise ValueError("Only last-dimension RMSNorm is supported")
        self.weight = norm.weight
        self.root_eps = norm.eps ** .5

    def forward(self, x):
        peak = x.abs().amax(-1, keepdim=True).clamp_min(self.root_eps)
        y = x / peak
        eps = self.root_eps / peak
        return self.weight * (y * torch.rsqrt((y * y).mean(-1, keepdim=True) + eps * eps))


class ScaledInputLinear(torch.nn.Module):
    """Linear layer returning SCALE times its original output, for use before an RMSNorm.

    With W8 weights the Neural Engine result is only correct if the input is scaled down;
    scaling the weights does not help. This is consistent with it accumulating
    input * int8 before applying the weight scale, which exceeds FP16 for inputs near 8000.
    The following RMSNorm cancels SCALE, except for its epsilon, negligible at these magnitudes.
    """

    SCALE = 1 / 64

    def __init__(self, linear):
        super().__init__()
        self.linear = torch.nn.Linear(linear.in_features, linear.out_features, bias=linear.bias is not None,
                                      device="meta")
        self.linear.weight = linear.weight
        if linear.bias is not None:
            self.linear.bias = torch.nn.Parameter(linear.bias.detach() * self.SCALE, requires_grad=False)

    def forward(self, x):
        return self.linear(x * self.SCALE)


class ScaledLinearAttention(torch.nn.Module):
    """First-chunk linear attention whose token sums stay within the FP16 range.

    Numerator and denominator both carry a factor 1/N, which cancels. The factor is
    split around the matmul so neither the inputs nor the accumulated sums get extreme.
    """

    PRE = 1 / 64
    EPS = 1e-4  # Upstream's 1e-15 is zero in FP16; 1/EPS must stay finite.

    def __init__(self, attn):
        super().__init__()
        self.qkv, self.q_norm, self.k_norm = attn.qkv, attn.q_norm, attn.k_norm
        self.kernel_func, self.proj, self.dim = attn.kernel_func, attn.proj, attn.dim

    def forward(self, x, HW=None, rotary_emb=None, save_kv_cache=False, kv_cache=None):
        # Cached sums are unscaled upstream, so mixing them in would be wrong.
        if save_kv_cache or any(value is not None for value in kv_cache):
            raise ValueError("The FP16-safe attention does not support history or cache updates")
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, c).unbind(2)
        q, k, v = (t.transpose(-1, -2).reshape(b, c // self.dim, self.dim, n)
                   for t in (self.q_norm(q), self.k_norm(k), v))
        q, k = self.kernel_func(q), self.kernel_func(k) * self.PRE
        q_rotated, k_rotated = (rotate_pairs(t.transpose(-2, -1), rotary_emb).transpose(-2, -1) for t in (q, k))
        post = 1 / (n * self.PRE)
        k_mean = k.sum(dim=-1, keepdim=True).transpose(-2, -1) * post
        vk = torch.matmul(v, k_rotated.transpose(-1, -2)) * post
        out = torch.matmul(vk, q_rotated) * (1 / (k_mean @ q + self.EPS))
        return self.proj(out.reshape(b, c, n).permute(0, 2, 1)), kv_cache


def make_fp16_safe(block):
    """Swap the overflowing operations of a captured block without modifying its weights."""
    if not (type(block.attn).__name__ == "CachedCausalAttention"
            and all(type(m).__name__ == "RMSNorm" for m in
                    (block.attn.q_norm, block.attn.k_norm, block.cross_attn.q_norm, block.cross_attn.k_norm))):
        raise ValueError("Unrecognized upstream block; FP16 rewrite not applied")
    for attention in (block.attn, block.cross_attn):
        attention.q_norm = ScaledRMSNorm(attention.q_norm)
        attention.k_norm = ScaledRMSNorm(attention.k_norm)
    block.attn = ScaledLinearAttention(block.attn)
    block.cross_attn.q_linear = ScaledInputLinear(block.cross_attn.q_linear)


class BlockCaptured(Exception):
    pass


def capture(native, cfg):
    """Use the actual projected inputs to block zero at the first denoising call."""
    block = native.blocks[0]
    captured = {}

    def stop(_block, args, kwargs):
        hidden, condition, t_mod, mask, thw, rope = args
        if any(value is not None for value in kwargs["kv_cache"]) or kwargs["save_kv_cache"]:
            raise ValueError("Probe must be captured before the first cache update")
        captured["thw"] = tuple(thw)
        captured["inputs"] = tuple(x.detach().float().cpu().contiguous()
                                   for x in (hidden, condition, t_mod, mask, rope))
        raise BlockCaptured

    handle = block.register_forward_pre_hook(stop, with_kwargs=True)
    try:
        with torch.no_grad():
            condition, _, mask = native.text_condition(PROMPTS[0])
            noise = torch.randn((1, 16, 11, cfg.height // 8, cfg.width // 8),
                                generator=torch.Generator(device="cpu").manual_seed(2026))
            native.dit.forward_long(noise, torch.tensor([1000.]), condition, mask=mask, start_f=0, end_f=11,
                                    save_kv_cache=False, kv_cache=[[None, None, None] for _ in native.blocks])
    except BlockCaptured:
        pass
    finally:
        handle.remove()
    if not captured or not all(torch.isfinite(t).all() for t in captured["inputs"]):
        raise ValueError("Failed to capture finite upstream activations")
    return FixedBlock(block.float(), captured["thw"]).eval(), captured["inputs"]


def count_compressed_ops(model):
    def count(block):
        return sum((op.type in {"constexpr_affine_dequantize", "constexpr_blockwise_shift_scale"})
                   + sum(count(child) for child in op.blocks) for op in block.operations)

    return sum(count(block) for fn in model.get_spec().mlProgram.functions.values()
               for block in fn.block_specializations.values())


def export_probe(out, profile, repo, files):
    torch.set_num_threads(4)
    cfg = workload("longsana7", profile)
    native = Native("longsana7", repo, files, torch.device("cpu"), torch.bfloat16, load_decoder=False)
    block, inputs = capture(native, cfg)
    del native
    with torch.no_grad():
        ref = block(*inputs)
        if not torch.isfinite(ref).all():
            raise ValueError("Non-finite Torch FP32 reference")
        # The reference above is the untouched upstream block.
        make_fp16_safe(block.block)
        rewrite_error = relative_rmse(block(*inputs).numpy(), ref.numpy())
        if rewrite_error > 1e-3:
            raise ValueError(f"FP16-safe rewrite differs from upstream in FP32: relative RMSE {rewrite_error:.2e}")
        traced = torch.jit.trace(block, inputs)
    # The legacy SANA/mmcv imports must finish before Core ML Tools imports
    # optional frameworks and registers their lazy modules.
    import coremltools as ct
    import coremltools.optimize.coreml as opt

    np.savez(out / "inputs.npz", **{name: t.numpy() for name, t in zip(INPUTS, inputs)}, reference=ref.numpy())
    converted = ct.convert(traced, source="pytorch", convert_to="mlprogram",
                           inputs=[ct.TensorType(name=name, shape=tuple(t.shape), dtype=np.float32)
                                   for name, t in zip(INPUTS, inputs)],
                           outputs=[ct.TensorType(name="output", dtype=np.float32)],
                           compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.iOS18,
                           skip_model_load=True)
    converted.save(str(out / "fp16.mlpackage"))
    quantizer = opt.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel",
                                            weight_threshold=512)
    quantized = opt.linear_quantize_weights(converted, config=opt.OptimizationConfig(
        op_type_configs={"linear": quantizer, "conv": quantizer}))
    quantized.save(str(out / "w8_weights_only.mlpackage"))
    num_compressed = count_compressed_ops(quantized)
    if not num_compressed:
        raise ValueError("No compressed weight operations found in the W8 ML Program")
    dump(out / "contract.json", {"scope": "one LongSANA DiT block, no history/cache update", "block_original_index": 0,
         "profile": profile, "clip_width": cfg.width, "clip_height": cfg.height, "latent_frames_in_chunk": 11,
         "visual_token_grid": list(block.thw), "diffusion_timestep": 1000, "seed": 2026, "prompt": PROMPTS[0],
         "input_shapes": {name: list(t.shape) for name, t in zip(INPUTS, inputs)},
         "asset": assets.LONG_DIT[:2], "upstream_commit": assets.SOURCES["longsana"],
         "implementation_sha256": implementation_hash(), "coremltools": ct.__version__,
         "compressed_ops": num_compressed, "weight_policy": "per-channel int8 on linear and conv weights",
         "minimum_deployment_target": "iOS18/macOS15",
         "fp16_rewrite": ("peak-scaled RMSNorm, token-mean linear attention, scaled cross-attention "
                          "query input; equivalent up to epsilon terms"),
         "fp16_rewrite_fp32_relative_rmse": rewrite_error,
         "reference": "PyTorch FP32 block, input activations captured from native BF16 first chunk"})


def relative_rmse(actual, expected):
    if actual.shape != expected.shape or not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        raise ValueError("Output is non-finite or does not match the reference shape")
    actual, expected = actual.astype(np.float64), expected.astype(np.float64)
    return float(np.linalg.norm(actual - expected) / max(float(np.linalg.norm(expected)), 1e-8))


def measure(artifact, out, units, repeats):
    require_apple()
    import coremltools as ct

    contract = json.loads((artifact / "contract.json").read_text())
    if contract["implementation_sha256"] != implementation_hash() or contract["coremltools"] != ct.__version__:
        raise ValueError("Benchmark implementation or Core ML Tools version changed; re-export")
    compute_units = {"all": ct.ComputeUnit.ALL, "cpu-gpu": ct.ComputeUnit.CPU_AND_GPU,
                     "cpu-ne": ct.ComputeUnit.CPU_AND_NE, "cpu": ct.ComputeUnit.CPU_ONLY}[units]
    with np.load(artifact / "inputs.npz", allow_pickle=False) as items:
        feeds = {name: items[name] for name in INPUTS}
        ref = items["reference"]
    results = []
    for variant in VARIANTS:
        package = artifact / f"{variant}.mlpackage"
        start = time.perf_counter()
        model = ct.models.MLModel(str(package), compute_units=compute_units)
        load_time = time.perf_counter() - start
        compressed = count_compressed_ops(model)
        if (variant == "w8_weights_only" and compressed != contract["compressed_ops"]) or (variant == "fp16" and compressed):
            raise ValueError(f"Unexpected compression graph for {variant}")
        elapsed = []
        for _ in range(repeats + 1):
            start = time.perf_counter()
            pred = model.predict(feeds)["output"]
            elapsed.append(time.perf_counter() - start)
            if not np.isfinite(pred).all():
                raise ValueError(f"{variant}: non-finite Core ML result")
        error = relative_rmse(pred, ref)
        threshold = .05 if variant == "fp16" else .15
        row = {"variant": variant, "package_bytes": sum(f.stat().st_size for f in package.rglob("*") if f.is_file()),
               "compressed_ops": compressed, "load_seconds": load_time, "first_seconds": elapsed[0],
               "warm_seconds": elapsed[1:], "warm_median_seconds": statistics.median(elapsed[1:]),
               "relative_rmse_vs_torch": error, "diagnostic_threshold": threshold, "parity_passed": error <= threshold}
        dump(out / f"{variant}.json", row)
        if not row["parity_passed"]:
            raise ValueError(f"{variant}: relative RMSE {error:.4f} exceeds probe threshold {threshold}")
        results.append(row)
        del model
    dump(out / "summary.json", {**contract, "host": host(), "backend": "Core ML",
         "compute_units_requested": units, "warm_repeats": repeats, "results": results,
         "claim": "Single first-chunk block only. W8 weight compression; no W8A8/ANE-placement claim."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    make = modes.add_parser("export")
    make.add_argument("--profile", choices=("smoke", "matched"), default="smoke")
    make.add_argument("--cache", type=Path, default=ROOT / ".hf-cache")
    run = modes.add_parser("measure")
    run.add_argument("--artifact", type=Path, required=True)
    run.add_argument("--units", choices=("all", "cpu-gpu", "cpu-ne", "cpu"), default="all")
    run.add_argument("--repeats", type=int, choices=range(1, 101), default=10, metavar="1-100")
    for p in (make, run):
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        if args.action == "export":
            export_probe(args.out, args.profile, assets.source(ROOT, "longsana7"),
                         assets.paths_for(args.cache, "longsana7", "offline"))
        else:
            measure(args.artifact, args.out, args.units, args.repeats)
    except (Exception, KeyboardInterrupt) as error:
        dump(args.out / "failure.json", {"type": type(error).__name__, "error": str(error),
                                         "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
