"""Reject unmatched decoder runs before interpreting their previews."""

import argparse
import json
from pathlib import Path


def compare(native, tiny):
    def read(folder, name):
        return json.loads((folder / name).read_text())

    a, b = (read(folder, "summary.json") for folder in (native, tiny))
    if a["decoder"] != "native" or b["decoder"] != "taew2_1" or not a["model"].startswith("longsana"):
        raise ValueError("Expected native then taew2_1 LongSANA runs")
    for key in ("model", "implementation_sha256", "source_commit", "host", "software", "workload",
                "profile", "precision", "mps_fraction", "prompt_set", "repeats", "seed_base"):
        if a[key] != b[key]:
            raise ValueError(f"Mismatched {key}")
    for key in ("dit", "gemma"):
        if a["assets"][key] != b["assets"][key]:
            raise ValueError(f"Mismatched {key}")
    pairs = 0
    for repeat in range(a["repeats"]):
        for index in range(len(a["prompt_set"])):
            path = f"warm-{repeat}-{index}.json"
            x, y = (read(folder, path) for folder in (native, tiny))
            if x["seed"] != y["seed"] or x["latent_sha256"] != y["latent_sha256"]:
                raise ValueError(f"Different denoiser output: {path}; do not compare fidelity")
            pairs += 1
    result = {"model": a["model"], "profile": a["profile"], "identical_latent_pairs": pairs}
    result["observed_driver_gib"] = {
        s["decoder"]: s["mps_driver_max_observed_bytes"] / 2**30 for s in (a, b)
    }
    for stage in ("vae", "prompt_to_rgb"):
        left, right = (s["warm_latency_seconds"][stage]["median"] for s in (a, b))
        result[stage] = {"native_s": left, "tiny_s": right, "speedup": left / right}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("tiny", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.native, args.tiny), indent=2))
