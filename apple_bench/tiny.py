"""Explicit, pinned Wan 2.1 tiny decoder. Never fetch during inference."""

from hashlib import sha256
import subprocess
from types import ModuleType

import torch


REV = "9055eee0391548d1787938d040a161cbe396bf98"
FILES = {"taehv.py": "99545f093b36c16297ad182ce18a5dce2ebc98bb611f5e8dfa2dce431ba39ce2",
         "safetensors/taew2_1.safetensors": "04766eac0221b5390b985ae3fdcca652cbb4b1e8b82b28ea7ff89dfad1b1a93f"}


def prepare(root, fetch=False):
    folder = root / ".sources" / "taehv" / REV
    for name, digest in FILES.items():
        path = folder / name
        if not path.exists() and fetch:
            path.parent.mkdir(exist_ok=True, parents=True)
            data = subprocess.check_output(["curl", "--fail", "--silent", "--show-error", "--location",
                                            "--proto", "=https", "--max-time", "180",
                                            f"https://raw.githubusercontent.com/madebyollin/taehv/{REV}/{name}"])
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected download: {name}")
            path.write_bytes(data)
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Missing or changed {path}. Run python -m apple_bench.tiny first.")
    return folder


def load_tiny(folder, device):
    path = folder / "taehv.py"
    source = path.read_bytes()
    if sha256(source).hexdigest() != FILES["taehv.py"]:
        raise ValueError("Refusing unverified decoder implementation")
    module = ModuleType("taehv")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    model = module.TAEHV(str(folder / "safetensors/taew2_1.safetensors"))
    del model.encoder
    return model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)


def decode(name, model, latent):
    if "WanVAE" not in name or latent.ndim != 5 or latent.shape[1] != 16:
        raise ValueError("Expected normalized Wan 2.1 NCTHW latents")
    video = model.decode_video(latent.transpose(1, 2).contiguous(), parallel=False, show_progress_bar=False)
    return video.transpose(1, 2).mul(2).sub(1)


if __name__ == "__main__":
    from pathlib import Path

    print(prepare(Path(__file__).resolve().parents[1], fetch=True))
