from contextlib import nullcontext
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
import traceback

from . import assets
from .measure import Meter, aggregate, aggregate_blocks, memory_sample


ROOT = Path(__file__).resolve().parents[1]
PROMPTS = (
    "A red toy car drives across a wooden table while the camera stays still.",
    "A red panda walks along a branch in a misty forest.",
    "Two colorful paper boats pass each other on a calm stream.",
)


@dataclass(frozen=True)
class Workload:
    width: int
    height: int
    frames: int
    fps: int
    steps: int


def workload(model, profile):
    if profile == "prefix":
        if not model.startswith("longsana"):
            raise ValueError("Single-chunk probe is LongSANA only")
        return Workload(512, 288, 41, 16, 4)
    steps = 4 if model.startswith("longsana") else (2 if profile == "smoke" else 50)
    return Workload(256, 160, 41, 16, steps) if profile == "smoke" else Workload(512, 288, 81, 16, steps)


def require_apple():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("Model runs require Apple Silicon and native arm64 Python (not Rosetta or a Linux VM)")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise ValueError("Unset PYTORCH_ENABLE_MPS_FALLBACK; CPU fallback is not a valid MPS result")


def command(*cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def build_preflight(model, repo):
    from .models import native_imports

    if model == "sana-ltx":
        from diffusers import AutoencoderKLLTX2Video, SanaVideoPipeline

        return f"Import OK: {SanaVideoPipeline.__name__}/{AutoencoderKLLTX2Video.__name__}"
    family = "longsana" if model.startswith("longsana") else "sv2"
    config, *_ = native_imports(repo, family)
    return f"Import OK: {config.model.model}/{config.vae.vae_type}"


def host():
    ram = command("sysctl", "-n", "hw.memsize")
    return {"machine": platform.machine(), "system": platform.system(), "os": platform.mac_ver()[0],
            "mac_model": command("sysctl", "-n", "hw.model") if ram else None,
            "chip": command("sysctl", "-n", "machdep.cpu.brand_string") if ram else None,
            "ram_bytes": int(ram) if ram and ram.isdigit() else None,
            "python": platform.python_version()}


def implementation_hash():
    digest = sha256()
    for path in [ROOT / "requirements.txt", *sorted((ROOT / "apple_bench").glob("*.py"))]:
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def dump(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def check_dtype(torch, dtype):
    a = torch.ones((8, 8), device="mps", dtype=dtype)
    if (a @ a).max().item() != 8:
        raise RuntimeError(f"Unexpected MPS {dtype} matmul result")
    torch.mps.synchronize()


def doctor():
    require_apple()
    import torch

    if not torch.backends.mps.is_available():
        raise ValueError("PyTorch MPS is not available in this environment")
    checks = {}
    for label, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        try:
            check_dtype(torch, dtype)
            checks[f"mps_{label}_smoke"] = "passed"
        except (TypeError, RuntimeError, NotImplementedError) as error:
            checks[f"mps_{label}_smoke"] = str(error)
    return {**host(), "torch": torch.__version__, **checks,
            "mps_recommended_bytes": torch.mps.recommended_max_memory(),
            "disk_free_bytes": shutil.disk_usage(ROOT).free}


def record_video(path, frames, fps):
    import imageio.v2 as imageio

    with imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=None,
                            ffmpeg_log_level="error") as writer:
        for frame in frames:
            writer.append_data(frame)


def validate_calls(model, cfg, calls):
    expected_counts = [4 + 1] * ((cfg.frames - 1) // 40) if model.startswith("longsana") else [cfg.steps]
    if len(calls) != sum(expected_counts) or any(c["device"] != "mps" for c in calls):
        raise ValueError(f"Unexpected DiT forward count/device: {calls}")
    expected_updates = ([False] * 4 + [True]) * len(expected_counts) if model.startswith("longsana") else [False] * cfg.steps
    if [c["cache_update"] for c in calls] != expected_updates:
        raise ValueError("Sampler cache-update sequence differs")


def run(args, out):
    require_apple()
    import psutil
    import torch

    from .models import DiffusersLTX, Native

    if not torch.backends.mps.is_available():
        raise ValueError("No MPS device")
    check = host()
    if args.model == "sv2" and (check["ram_bytes"] or 0) < 24 * 2**30 and not args.allow_low_memory_sv2:
        raise ValueError("SV2 is blocked below 24 GiB by default; try LongSANA first")
    torch.set_num_threads(4)
    torch.mps.set_per_process_memory_fraction(args.mps_fraction)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    check_dtype(torch, dtype)
    params = workload(args.model, args.profile)
    repo = assets.source(ROOT, args.model)
    files = assets.paths_for(args.cache, args.model, "offline")
    tiny = None
    if args.decoder == "taew2_1":
        from . import tiny as tiny_module
        tiny = tiny_module.prepare(ROOT)
    manifest = {"host": check, "backend": "pytorch-mps", "model": args.model, "profile": args.profile,
                "workload": asdict(params), "batch": 1, "precision": f"mixed_{args.dtype}_fp32_not_int8",
                "software": {k: version(k) for k in ("torch", "diffusers", "transformers", "huggingface-hub")},
                "benchmark_commit": command("git", "-C", str(ROOT), "rev-parse", "HEAD"),
                "implementation_sha256": implementation_hash(),
                "source_commit": command("git", "-C", str(repo), "rev-parse", "HEAD") if repo else None,
                "assets": assets.requirements(args.model), "prompt_set": list(PROMPTS[:args.prompts]),
                "repeats": args.repeats, "seed_base": 2026, "mps_fraction": args.mps_fraction,
                "cpu_fallback": False, "previews": args.previews, "block_profile": args.blocks,
                "thermal_state_before_run": command("pmset", "-g", "therm"),
                "memory_note": "Process RSS high-water and stage-boundary MPS samples; do not add them."}
    manifest.update(decoder=args.decoder, save_pairs=args.save_pairs)
    if tiny is not None:
        manifest["tiny_revision"] = tiny_module.REV
        manifest["assets"].pop("vae")
        manifest["assets"]["tiny"] = tiny_module.FILES
    dump(out / "contract.json", manifest)
    sync = torch.mps.synchronize

    def sample_mem():
        return memory_sample(torch, psutil)

    base_mem = sample_mem()
    sync()
    started = time.perf_counter()
    adapter = (DiffusersLTX(files, torch.device("mps"), dtype) if args.model == "sana-ltx" else
               Native(args.model, repo, files, torch.device("mps"), dtype, tiny=tiny))
    sync()
    load_time = time.perf_counter() - started
    load_mem = sample_mem()
    dump(out / "loaded.json", {"model": adapter.info, "load_seconds": load_time, "memory": load_mem})
    print(f"Loaded {args.model} ({load_time:.1f} s); beginning {args.profile}", flush=True)

    def one(kind, prompt_index, repeat):
        seed = 2026 + prompt_index
        torch.mps.manual_seed(seed)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        meter = Meter(sync, sample_mem, adapter.blocks if kind == "blocks" else ())
        meter.prefix_probe = args.profile == "prefix"
        with torch.inference_mode(), meter.stage("prompt_to_rgb"):
            latent, decoded = adapter.generate(PROMPTS[prompt_index], params, generator, meter)
            with meter.stage("rgb_transfer"):
                if tuple(decoded.shape) != (1, 3, params.frames, params.height, params.width):
                    raise ValueError(f"Wrong decoded video shape: {tuple(decoded.shape)}")
                rgb = ((decoded[0].permute(1, 2, 3, 0).float() * 127.5 + 127.5)
                       .clamp(0, 255).to(torch.uint8).cpu().numpy())
        validate_calls(args.model, params, meter.calls)
        if meter.prefix_probe and "first_latent_chunk" not in meter.times:
            raise ValueError("First latent boundary not observed")
        # Outside the latency interval; compare raw latents, not lossy MP4 files.
        if args.model.startswith("longsana"):
            latent_hash = sha256(latent.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()
        if not bool(torch.isfinite(decoded).all().item()) or not bool(torch.isfinite(latent).all().item()):
            raise ValueError(f"Non-finite video or latents with {args.dtype}; no latency summary emitted")
        if args.previews and (kind == "cold" or (args.save_pairs and kind == "warm" and repeat == 0)):
            with meter.stage("mp4_encode"):
                preview = "preview.mp4" if kind == "cold" else f"prompt-{prompt_index}.mp4"
                record_video(out / preview, rgb, params.fps)
        end_mem = sample_mem()
        swap_growth = end_mem["system_swap_used_bytes"] - base_mem["system_swap_used_bytes"]
        row = {"kind": kind, "prompt_index": prompt_index, "repeat": repeat, "seed": seed,
               "seconds": meter.times, "forwards": meter.calls, "blocks": dict(meter.block_times),
               "memory_samples": meter.memory_samples, "memory_after": end_mem,
               "system_swap_growth_bytes": swap_growth}
        if args.model.startswith("longsana"):
            row["latent_sha256"] = latent_hash
        dump(out / f"{kind}-{repeat}-{prompt_index}.json", row)
        print(f"{kind} {repeat}/{prompt_index}: {meter.times['prompt_to_rgb']:.2f}s, "
              f"{len(meter.calls)} DiT calls", flush=True)
        if swap_growth > 512 * 2**20:
            raise ValueError("System swap grew above 512 MiB; stop and rerun on an idle/larger Mac")
        return row

    rows = [one("cold", 0, 0)]
    trace = torch.mps.profiler.profile() if args.signposts else nullcontext()
    for repeat in range(args.repeats):
        for index in range(args.prompts):
            rows.append(one("warm", index, repeat))
    if args.blocks:
        with trace:
            rows.append(one("blocks", 0, 0))
        dump(out / "block_summary.json", aggregate_blocks(rows[-1]))
    result = {**manifest, **aggregate(rows), "model_info": adapter.info, "model_load_seconds": load_time,
              "cold_seconds": rows[0]["seconds"], "forwards_per_clip": len(rows[0]["forwards"]),
              "cache_updates_per_clip": sum(c["cache_update"] for c in rows[0]["forwards"]),
              "mps_driver_max_observed_bytes": max(s["mps_driver_allocated_bytes"] for s in
                  [load_mem] + [s for row in rows for s in row["memory_samples"]]),
              "rss_high_water_bytes": max(row["memory_after"]["process_rss_high_water_bytes"] for row in rows),
              "thermal_state_after_run": command("pmset", "-g", "therm"),
              "claim": "Apple Silicon Mac measurement; not iPhone; smoke is not a ranking"}
    dump(out / "summary.json", result)


def summarize(paths):
    rows = [json.loads(path.read_text()) for path in paths]
    first = rows[0]

    def geometry(row):
        return tuple(row["workload"][key] for key in ("width", "height", "frames", "fps"))

    if any(r["profile"] != "matched" or geometry(r) != geometry(first) or r["host"] != first["host"]
           or r["backend"] != first["backend"] or r["software"] != first["software"]
           or r["prompt_set"] != first["prompt_set"] or r["repeats"] != first["repeats"]
           or r["implementation_sha256"] != first["implementation_sha256"]
           or r["precision"] != first["precision"] or r["mps_fraction"] != first["mps_fraction"]
           for r in rows):
        raise ValueError("Compare only matching non-smoke runs on the same host/backend/software/workload")
    print("| Model / decoder | Steps | DiT calls (cache) | Load (s) | First clip (s) | Warm median (s) | "
          "Denoise (s) | Decode (s) | Observed MPS driver GiB |\n"
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        seconds = r["warm_latency_seconds"]["prompt_to_rgb"]["median"]

        def stage(key):
            item = r["warm_latency_seconds"].get(key)
            return f"{item['median']:.2f}" if item else "n/a"

        print(f"| {r['model']} / {r.get('decoder', 'native')} | {r['workload']['steps']} | {r['forwards_per_clip']} ({r['cache_updates_per_clip']}) | "
              f"{r['model_load_seconds']:.2f} | {r['cold_seconds']['prompt_to_rgb']:.2f} | {seconds:.2f} | "
              f"{stage('denoise')} | {stage('vae')} | {r['mps_driver_max_observed_bytes'] / 2**30:.2f} |")


def main():
    parser = argparse.ArgumentParser(description="Mobile-OV Apple Silicon performance benchmark")
    parser.add_argument("--cache", type=Path, default=ROOT / ".hf-cache")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("doctor")
    for command_name in ("plan", "fetch", "run"):
        sub.add_parser(command_name).add_argument("model", choices=assets.MODELS)
    report = sub.add_parser("summarize")
    report.add_argument("summary", type=Path, nargs="+")
    launch = sub.choices["run"]
    launch.add_argument("--out", required=True, type=Path)
    launch.add_argument("--profile", choices=("smoke", "matched", "prefix"), default="smoke")
    launch.add_argument("--decoder", choices=("native", "taew2_1"), default="native")
    launch.add_argument("--save-pairs", action="store_true", help="Save first warm previews for each prompt")
    launch.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    launch.add_argument("--prompts", type=int, choices=(1, 2, 3), default=1)
    launch.add_argument("--repeats", type=int, choices=range(1, 11), default=1)
    launch.add_argument("--blocks", action="store_true")
    launch.add_argument("--signposts", action="store_true")
    launch.add_argument("--previews", action="store_true")
    launch.add_argument("--mps-fraction", type=float, default=0.70)
    launch.add_argument("--allow-low-memory-sv2", action="store_true")
    args = parser.parse_args()
    if args.action == "run":
        if args.decoder != "native" and not args.model.startswith("longsana"):
            parser.error("Tiny Wan 2.1 decoder requires LongSANA")
        if args.save_pairs and not args.previews:
            parser.error("--save-pairs requires --previews")
    if args.action == "doctor":
        print(json.dumps(doctor(), indent=2))
    elif args.action == "summarize":
        summarize(args.summary)
    elif args.action in {"plan", "fetch"}:
        args.cache.mkdir(parents=True, exist_ok=True)
        if args.action == "fetch":
            require_apple()
            repo = assets.source(ROOT, args.model, fetch=True)
            print(build_preflight(args.model, repo), flush=True)
        print(json.dumps(assets.paths_for(args.cache, args.model, args.action), default=str, indent=2))
    else:
        if not 0.1 <= args.mps_fraction <= 0.9 or (args.signposts and not args.blocks):
            parser.error("Use 0.1 <= --mps-fraction <= 0.9; --signposts requires --blocks")
        require_apple()
        args.out.mkdir(parents=True, exist_ok=False)
        try:
            run(args, args.out)
        except (Exception, KeyboardInterrupt) as error:
            dump(args.out / "failure.json", {"type": type(error).__name__, "error": str(error),
                                             "traceback": traceback.format_exc()})
            raise


if __name__ == "__main__":
    main()
