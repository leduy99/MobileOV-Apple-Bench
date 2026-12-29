from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import torch

from apple_bench.__main__ import validate_calls, workload
from apple_bench.assets import MODELS, requirements
from apple_bench.pair import compare
from apple_bench.measure import Meter
from apple_bench.student import SHAPES, positions
from apple_bench.tiny import decode, prepare


class StudentTests(unittest.TestCase):
    def test_first_chunk_probe_only_counts_first_update(self):
        class Generator(torch.nn.Module):
            def forward(self, x, save_kv_cache):
                return x

        model = Generator()
        meter = Meter(lambda: None, lambda: {})
        meter.prefix_probe = True
        with meter.stage("prompt_to_rgb"):
            meter.count_calls(model, lambda: [model(torch.zeros(1), save_kv_cache=i) for i in (False, True, True)])
        self.assertEqual([s["after"] for s in meter.memory_samples], ["first_latent_chunk", "prompt_to_rgb"])
        self.assertLessEqual(meter.times["first_latent_chunk"], meter.times["prompt_to_rgb"])

    def test_students_reuse_teacher_and_preserve_block_order(self):
        for name, (depth, heads, ffn) in SHAPES.items():
            self.assertEqual(requirements(name), requirements("longsana20"))
            indices = positions(20, depth)
            self.assertEqual((indices[0], indices[-1]), (0, 19))
            self.assertEqual(len(set(indices)), depth)
            self.assertEqual(sorted(indices), list(indices))
            self.assertIn(name, MODELS)
            self.assertLessEqual(heads, 20)
            self.assertLessEqual(ffn, 6720)
            cfg = workload(name, "prefix")
            self.assertEqual((cfg.width, cfg.height, cfg.frames), (512, 288, 41))
            validate_calls(name, cfg, [{"device": "mps", "cache_update": i == 4} for i in range(5)])
        with self.assertRaises(ValueError):
            workload("sv2", "prefix")

    def test_round3_preserves_all_heads(self):
        self.assertEqual(SHAPES["longsana8"], (8, 20, 6720))
        self.assertEqual(SHAPES["longsana10ffn"], (10, 20, 3712))
        self.assertEqual(SHAPES["longsana10"], (10, 14, 4608))

    def test_decoder_layout_range_and_offline_guard(self):
        class Fake:
            def decode_video(self, x, **kwargs):
                self.shape = x.shape
                return torch.tensor([0., .5, 1.]).view(1, 1, 3, 1, 1)

        model = Fake()
        result = decode("WanVAE", model, torch.zeros(1, 16, 11, 5, 7))
        self.assertEqual(model.shape, (1, 11, 16, 5, 7))
        self.assertEqual(result.flatten().tolist(), [-1., 0., 1.])
        with self.assertRaises(ValueError):
            decode("WanVAE", model, torch.zeros(1, 128, 11, 5, 7))
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            prepare(Path(tmp))

    def test_paired_latents(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for decoder, latency in (("native", 2.), ("taew2_1", 1.)):
                out = root / decoder
                out.mkdir()
                row = dict(model="longsana20", decoder=decoder, implementation_sha256="code", source_commit="abc",
                           host={}, software={}, workload={}, profile="matched", precision="bf16", mps_fraction=.7,
                           prompt_set=["abc"], repeats=1, seed_base=2026, assets={"dit": "a", "gemma": "b"},
                           warm_latency_seconds={"vae": {"median": latency}, "prompt_to_rgb": {"median": 5.}})
                row["mps_driver_max_observed_bytes"] = 2**30
                (out / "summary.json").write_text(json.dumps(row))
                sample = dict(seed=2026, latent_sha256="same")
                (out / "warm-0-0.json").write_text(json.dumps(sample))
            self.assertEqual(compare(root / "native", out)["vae"]["speedup"], 2.)
            (out / "warm-0-0.json").write_text(json.dumps(dict(sample, latent_sha256="other")))
            with self.assertRaisesRegex(ValueError, "denoiser"):
                compare(root / "native", out)
