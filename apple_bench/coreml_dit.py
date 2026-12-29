"""Round 3: full LongSANA student DiT, not text encoding or decoding."""

import argparse
import json
from pathlib import Path
import resource
import shutil
import statistics
import time
import traceback

import numpy as np
import psutil
import torch

from . import assets
from .__main__ import PROMPTS, ROOT, dump, host, implementation_hash, require_apple, workload
from .coreml_block import count_compressed_ops
from .dit_graph import Chunk, OUTPUTS, STUDENTS, TIMES
from .dit_rollout import CoreMLDiT, Reference, array, compare, example, sample
from .models import Native, load_native_dit, native_imports
from .student import COUNTS, SHAPES

SEED = 2026
LIMITS = {"fp16_mixed": .05, "w8_weights_only": .15}


@torch.no_grad()
def reference(out, name, cfg, repo, files):
    native = Native(name, repo, files, torch.device("cpu"), torch.bfloat16, load_decoder=False)
    y, _, mask = native.text_condition(PROMPTS[0])
    del native.text
    y, mask = y.float(), mask.float()
    noise = torch.randn((1, 16, 21, cfg.height // 8, cfg.width // 8),
                        generator=torch.Generator().manual_seed(SEED))
    ref = Reference(native.dit.float())
    latent = sample(ref, y, mask, noise, SEED)
    data = dict(ref.data, noise=array(noise), condition=array(y), mask=array(mask), latent=array(latent))
    if ref.calls != 10 or not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Incomplete or non-finite PyTorch reference")
    np.savez(out / "reference.npz", **data)
    return {"prompt": PROMPTS[0], "seed": SEED, "kept_blocks": native.info["kept_original_blocks"],
            "reference": "CPU FP32 operations on BF16-loaded student, BF16 text and sampler times"}


def check_errors(rows, limit, stage):
    worst = max(value for row in rows for value in row.values())
    if not np.isfinite(worst) or worst > limit:
        raise ValueError(f"{stage}: worst relative RMSE {worst:.5f} exceeds {limit}; inspect parity.json")


def to_coreml(traced, feeds, outputs):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.frontend.torch.ops import _get_inputs
    from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op

    # Core ML Tools 9.0 maps 1/x to inverse, i.e. 1/(x + 1e-4). LongSANA attention
    # denominators reach about 1e-8, so that hidden epsilon changes the result.
    @register_torch_op(override=True)
    def reciprocal(context, node):
        x = _get_inputs(context, node, expected=1)[0]
        context.add(mb.real_div(x=1., y=x, name=node.name))

    mixed = ct.transform.FP16ComputePrecision(op_selector=lambda op: op.op_type in {"linear", "conv"})
    return ct.convert(traced, source="pytorch", convert_to="mlprogram",
                      inputs=[ct.TensorType(name=k, shape=v.shape, dtype=np.float32) for k, v in feeds.items()],
                      outputs=[ct.TensorType(name=k, dtype=np.float32) for k in outputs],
                      compute_precision=mixed, minimum_deployment_target=ct.target.iOS18,
                      skip_model_load=True)


@torch.no_grad()
def export(out, name, cfg, repo, files, data, index):
    dit = load_native_dit(name, *native_imports(repo, "longsana")[:4], files["dit"],
                          torch.device("cpu"), torch.bfloat16).float()
    graph = Chunk(dit, cfg.height, cfg.width, index).eval()
    pairs = []
    for i in range(index * 5, index * 5 + 5):
        feeds = example(data, i)
        args = tuple(torch.from_numpy(v) for v in feeds.values())
        pred = graph(*args)
        pairs.append(compare(data, i, dict(zip(OUTPUTS, map(array, pred)))))
    dump(out / "parity.json", pairs)
    check_errors(pairs, .01, "Torch FP32 rewrite")
    traced = torch.jit.trace(graph, args, check_trace=False)

    import coremltools as ct

    converted = to_coreml(traced, feeds, OUTPUTS)
    converted.save(str(out / "fp16.mlpackage"))
    return {"chunk": index, "inputs": {k: list(v.shape) for k, v in feeds.items()},
            "coremltools": ct.__version__, "fp32_rewrite_errors": pairs}


def quantize(out, fp16):
    import coremltools as ct
    import coremltools.optimize.coreml as opt

    model = ct.models.MLModel(str(fp16), skip_model_load=True)
    quantizer = opt.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel",
                                            weight_threshold=512)
    result = opt.linear_quantize_weights(model, config=opt.OptimizationConfig(
        op_type_configs={"linear": quantizer, "conv": quantizer}))
    count = count_compressed_ops(result)
    if not count:
        raise ValueError("No compressed ops in W8 graph")
    result.save(str(out / "w8_weights_only.mlpackage"))
    return {"compressed_ops": count, "coremltools": ct.__version__}


def read_contract(root, stage, expected):
    meta = json.loads((root / stage / "summary.json").read_text())
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Different contract at {stage}; use a new tag")
    return meta


def graph_audit(model, depth):
    from coremltools.proto import MIL_pb2 as mil

    expected = {"linear": mil.FLOAT16, "conv": mil.FLOAT16, "matmul": mil.FLOAT32,
                "layer_norm": mil.FLOAT32, "scaled_dot_product_attention": mil.FLOAT32}
    counts = dict.fromkeys(expected, 0)
    for fn in model.get_spec().mlProgram.functions.values():
        for block in fn.block_specializations.values():
            for op in block.operations:
                if op.type == "inverse":
                    raise ValueError("Core ML inverse adds a hidden epsilon; convert 1/x as real_div")
                if op.type not in counts:
                    continue
                if op.outputs[0].type.tensorType.dataType != expected[op.type]:
                    raise ValueError(f"Unexpected Core ML precision for {op.type}")
                counts[op.type] += 1
    if counts["scaled_dot_product_attention"] != depth or min(counts.values()) == 0:
        raise ValueError(f"Unexpected full DiT graph for depth {depth}: {counts}")
    return counts


@torch.no_grad()
def measure(out, repo, variant, data, units, contract, check_swap):
    native_imports(repo, "longsana")
    import coremltools as ct

    compute = {"cpu-gpu": ct.ComputeUnit.CPU_AND_GPU, "all": ct.ComputeUnit.ALL}[units]
    models, loaded = [], []
    for idx in range(2):
        stage = f"export{idx}" if variant == "fp16_mixed" else f"w8-{idx}"
        meta = read_contract(out.parent, stage, contract)
        package = out.parent / stage / ("fp16.mlpackage" if variant == "fp16_mixed" else "w8_weights_only.mlpackage")
        start = time.perf_counter()
        model = ct.models.MLModel(str(package), compute_units=compute)
        seconds = time.perf_counter() - start
        compressed = count_compressed_ops(model)
        if compressed != meta.get("compressed_ops", 0) or bool(compressed) != (variant == "w8_weights_only"):
            raise ValueError(f"Wrong compression in {package}")
        loaded.append({"chunk": idx, "package_bytes": sum(p.stat().st_size for p in package.rglob("*") if p.is_file()),
                       "graph_ops": graph_audit(model, SHAPES[contract["student"]][0]),
                       "load_seconds": seconds, "compressed_ops": compressed})
        models.append(model)
        check_swap()
    errors = []
    for i in range(10):
        prediction = models[i // 5].predict(example(data, i))
        errors.append(compare(data, i, prediction))
        dump(out / "parity.json", errors)
        check_swap()
    check_errors(errors, LIMITS[variant], variant)
    del prediction
    check_swap()
    adapter = CoreMLDiT(models, SHAPES[contract["student"]][0], data)
    rows = []
    repeats = 1 if contract["profile"] == "smoke" else 3
    for i in range(repeats + 1):
        row = adapter.run(SEED)
        dump(out / f"run{i}.json", row)
        check_swap()
        if row["latent_relative_rmse"] > LIMITS[variant]:
            raise ValueError(f"Closed-loop {variant} latent error {row['latent_relative_rmse']:.5f}; see run{i}.json")
        rows.append(row)
    return {"variant": variant, "compute_units_requested": units, "graphs": loaded, "parity": errors,
            "precision": "mixed: FP16 linear/conv, FP32 attention math and residuals",
            "diagnostic_limit": LIMITS[variant], "parity_passed": True, "warmup_after_parity": rows[0],
            "warm": rows[1:], "warm_sampler_seconds": statistics.median(r["sampler_seconds"] for r in rows[1:]),
            "warm_predict_seconds": statistics.median(r["predict_seconds"] for r in rows[1:]),
            "scope": "10 full DiT calls; sampler includes host and cache transfer, excludes Gemma, VAE and loading",
            "claim": "Mac only; W8 compresses weights, not activations. Device placement not measured."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("reference", "export0", "export1", "w8-0", "w8-1", *LIMITS))
    parser.add_argument("student", choices=STUDENTS)
    parser.add_argument("profile", choices=("smoke", "matched"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--units", choices=("cpu-gpu", "all"), default="cpu-gpu")
    args = parser.parse_args()
    require_apple()
    out = args.root / args.action
    out.mkdir(parents=True, exist_ok=False)
    try:
        from importlib.metadata import version

        if psutil.virtual_memory().total < 32 * 2**30 or shutil.disk_usage(out).free < 18 * 2**30:
            raise ValueError("Need at least 32 GiB RAM and 18 GiB free disk for this stage")
        swap = psutil.swap_memory().used

        def check_swap():
            if psutil.swap_memory().used - swap > 512 * 2**20:
                raise RuntimeError("Swap growth above 512 MiB; stop and review memory pressure")

        torch.set_num_threads(4)
        cfg = workload(args.student, args.profile)
        repo = assets.source(ROOT, args.student)
        contract = {"student": args.student, "parameters": COUNTS[args.student], "profile": args.profile,
                    "width": cfg.width, "height": cfg.height, "latent_frames": 21, "times_per_chunk": list(TIMES),
                    "implementation_sha256": implementation_hash(), "coremltools": version("coremltools"),
                    "torch": str(torch.__version__), "upstream": assets.SOURCES["longsana"],
                    "benchmark_commit": assets.git("-C", ROOT, "rev-parse", "HEAD"),
                    "checkpoint": list(assets.LONG_DIT[:2]), "text": list(assets.GEMMA[:2]), "host": host()}
        action = args.action
        if action == "reference" or action.startswith("export"):
            files = assets.paths_for(ROOT / ".hf-cache", args.student, "offline")
        if action == "reference":
            result = reference(out, args.student, cfg, repo, files)
        else:
            read_contract(args.root, "reference", contract)
            if action.startswith("w8-"):
                stage = f"export{action[-1]}"
                read_contract(args.root, stage, contract)
                result = quantize(out, args.root / stage / "fp16.mlpackage")
            else:
                with np.load(args.root / "reference" / "reference.npz", allow_pickle=False) as archive:
                    data = dict(archive)
                if action.startswith("export"):
                    result = export(out, args.student, cfg, repo, files, data, int(action[-1]))
                else:
                    result = measure(out, repo, action, data, args.units, contract, check_swap)
        check_swap()
        dump(out / "summary.json", {**contract, **result, "stage": action,
             "rss_high_water_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             "system_swap_change_bytes": psutil.swap_memory().used - swap})
    except (Exception, KeyboardInterrupt) as error:
        dump(out / "failure.json", {"type": type(error).__name__, "error": str(error),
                                    "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
