"""Exact upstream assets; no implicit downloads during a benchmark run."""

from pathlib import Path
import shutil
import subprocess


SOURCES = {"longsana": "95c9e7c4a9f4645646b48fb81273af6b30a14246",
           "sv2": "1920740ae3b16d82f89b8592a2c3677068ebe956"}
MODELS = ("longsana7", "longsana8", "longsana10ffn", "longsana10", "longsana12", "longsana20", "sana-ltx", "sv2")
GEMMA = ("Efficient-Large-Model/gemma-2-2b-it", "569d9809d0c8b6722d4d31b5a77a2ec7a400650a",
         ("*.json", "*.safetensors", "tokenizer.model", "chat_template.jinja"))
LONG_DIT = ("Efficient-Large-Model/SANA-Video_2B_480p_LongLive",
            "3ae329e6195c5184114e4dd18cb9a3f391197500", ("checkpoints/SANA_Video_2B_480p_LongLive.pth",))
WAN = ("Efficient-Large-Model/SANA-Video_2B_480p", "7dd4f2fcddc7db57597238d728e1f430129827ff",
       ("vae/Wan2.1_VAE.pth",))
SV2_DIT = ("Efficient-Large-Model/SANA-Video_2.0_5B_720p", "f2d95fa06400f186fd1b077d12c69c8ac58aba48",
           ("checkpoints/SANA_Video_2.0_5B_720p.pth",))
SV2_VAE = ("Efficient-Large-Model/LTX-2.3-Diffusers", "362acdf779d42e785fb26910c32254e9458e78c2",
           ("vae/config.json", "vae/diffusion_pytorch_model.safetensors"))
SANA_LTX = ("Efficient-Large-Model/SANA-Video_2B_720p_diffusers", "2f1a17c7a93f5695f1af550330ba2116bf3bf777",
            ("model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"))


def requirements(model):
    if model == "sana-ltx":
        return {"pipeline": SANA_LTX}
    if model == "sv2":
        return {"dit": SV2_DIT, "vae": SV2_VAE, "gemma": GEMMA}
    return {"dit": LONG_DIT, "vae": WAN, "gemma": GEMMA}


def git(*args):
    return subprocess.check_output(["git", *map(str, args)], text=True).strip()


def source(root, model, fetch=False):
    family = "longsana" if model.startswith("longsana") else model
    if family not in SOURCES:
        return None
    path = root / ".sources" / family
    pin = SOURCES[family]
    if fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        git("clone", "--filter=blob:none", "--no-checkout", "https://github.com/NVlabs/Sana.git", path)
        git("-C", path, "checkout", "--detach", pin)
    if not (path / ".git").exists():
        raise ValueError(f"Missing pinned source {path}; run fetch first")
    if git("-C", path, "rev-parse", "HEAD") != pin or git("-C", path, "status", "--porcelain"):
        raise ValueError(f"Refusing modified source: {path}; expected clean {pin}")
    return path


def paths_for(cache, model, mode):
    from huggingface_hub import HfApi, snapshot_download, try_to_load_from_cache
    from huggingface_hub.utils import filter_repo_objects

    specs = requirements(model)
    if mode in ("plan", "fetch"):
        missing_bytes = 0
        sizes = {}
        api = HfApi()
        for name, (repo, revision, patterns) in specs.items():
            info = api.model_info(repo, revision=revision, files_metadata=True)
            matched = set(filter_repo_objects([f.rfilename for f in info.siblings], allow_patterns=patterns))
            if info.sha != revision or not matched:
                raise ValueError(f"Pinned manifest not found: {repo}@{revision}")
            files = [f for f in info.siblings if f.rfilename in matched]
            if any(f.size is None for f in files):
                raise ValueError(f"Cannot estimate disk use for {repo}")
            need = sum(f.size for f in files if not isinstance(try_to_load_from_cache(
                repo, f.rfilename, cache_dir=cache, revision=revision), str))
            missing_bytes += need
            sizes[name] = {"total_bytes": sum(f.size for f in files), "download_bytes": need, "repo": repo}
        free = shutil.disk_usage(cache).free
        plan = {"assets": sizes, "missing_bytes": missing_bytes, "disk_free_bytes": free,
                "minimum_free_bytes": missing_bytes + 10 * 2**30}
        if mode == "plan":
            return plan
        if free < plan["minimum_free_bytes"]:
            raise ValueError(f"Insufficient free disk: {plan}")
    result = {}
    for name, (repo, revision, patterns) in specs.items():
        snapshot = Path(snapshot_download(repo, revision=revision, allow_patterns=patterns, cache_dir=cache,
                                          max_workers=2, local_files_only=mode != "fetch"))
        result[name] = snapshot / patterns[0] if len(patterns) == 1 and "*" not in patterns[0] else snapshot
        if not result[name].exists():
            raise FileNotFoundError(result[name])
    return result
