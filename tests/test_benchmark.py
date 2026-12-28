import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

import torch

from apple_bench.__main__ import summarize, validate_calls, workload
from apple_bench.assets import requirements
from apple_bench.measure import Meter, aggregate, aggregate_blocks
from apple_bench.models import KEEP, sliced_weights
from apple_bench.portable import drain_after, rotate_pairs


class BenchmarkTests(unittest.TestCase):
    def test_rope_matches_complex_arithmetic(self):
        gen = torch.Generator().manual_seed(3)
        x = torch.randn(1, 3, 7, 16, generator=gen) * 3
        angles = torch.randn(1, 1, 7, 8, generator=gen).double()
        complex_freqs = torch.polar(torch.ones_like(angles), angles)
        reference = torch.view_as_real(torch.view_as_complex(x.double().unflatten(-1, (-1, 2)))
                                       * complex_freqs).flatten(-2).float()
        actual = rotate_pairs(x, torch.view_as_real(complex_freqs).flatten(-2).float())
        torch.testing.assert_close(reference, actual)

    def test_drain_waits_after_each_layer_without_changing_output(self):
        layers = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.SiLU())
        x = torch.ones(2, 4)
        reference, waits = layers(x), []
        drain_after(layers, lambda: waits.append(1))
        self.assertTrue(torch.equal(reference, layers(x)))
        self.assertEqual(len(waits), 2)

    def test_pruning_remaps_only_selected_layers(self):
        state = {f"blocks.{index}.weight": index for index in range(20)} | {"shared": -1}
        result = dict(sliced_weights(state, KEEP))
        self.assertEqual(result.pop("shared"), -1)
        self.assertEqual(result, {f"blocks.{i}.weight": original for i, original in enumerate(KEEP)})
        self.assertEqual(requirements("longsana7"), requirements("longsana20"))

    def test_workload_and_cache_validation(self):
        cfg = workload("longsana7", "matched")
        calls = [{"device": "mps", "cache_update": i % 5 == 4} for i in range(10)]
        validate_calls("longsana7", cfg, calls)
        with self.assertRaises(ValueError):
            validate_calls("longsana7", cfg, calls[:-1])
        calls[0]["device"] = "cpu"
        with self.assertRaises(ValueError):
            validate_calls("longsana7", cfg, calls)
        self.assertEqual(workload("sv2", "matched").steps, 50)

    def test_diagnostic_records_calls_and_does_not_leave_hooks(self):
        module = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Identity())
        meter = Meter(lambda: None, lambda: {}, list(module))
        value = torch.ones(1, 2, 3)
        with meter.stage("denoise"):
            meter.count_calls(module, lambda: module(value))
        module(value)
        self.assertEqual(len(meter.calls), 1)
        self.assertEqual(meter.block_times[1][0]["shape"], [1, 2, 3])
        self.assertEqual(meter.block_times[1][0]["forward"], 0)
        self.assertEqual(len(meter.block_times[1]), 1)

    def test_block_aggregate_separates_cache_and_shape(self):
        row = {"forwards": [{"cache_update": False}, {"cache_update": False}, {"cache_update": True}],
               "blocks": {"0": [{"shape": [1, 4, 8], "forward": i, "seconds": seconds}
                                for i, seconds in enumerate([.002, .004, .006])]}}
        a, b = aggregate_blocks(row)
        self.assertEqual((a["calls"], a["median_ms"], a["cache_update"]), (2, 3., False))
        self.assertEqual((b["calls"], b["median_ms"], b["cache_update"]), (1, 6., True))

    def test_meter_times_blocks_called_through_sublayers(self):
        class Block(torch.nn.Module):
            def forward_attn_sublayer(self, x):
                return x + 1

            def forward_mlp_sublayer(self, x):
                return x * 2

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList([Block(), Block()])

            def forward(self, x):
                for block in self.blocks:
                    x = block.forward_mlp_sublayer(block.forward_attn_sublayer(x))
                return x

        model = Model()
        meter = Meter(lambda: None, lambda: {}, model.blocks)
        out = meter.count_calls(model, lambda: [model(torch.ones(1, 3)) for _ in range(2)][-1])
        self.assertTrue(torch.equal(out, torch.full((1, 3), 10.)))
        self.assertEqual({k: [r["forward"] for r in v] for k, v in meter.block_times.items()}, {0: [0, 1], 1: [0, 1]})
        self.assertNotIn("forward_attn_sublayer", vars(model.blocks[0]))

    def test_compute_median_excludes_cold_and_block_pass(self):
        metrics = aggregate([{"kind": kind, "seconds": {"total": n}}
                             for kind, n in [("cold", 100), ("warm", 5), ("blocks", 50), ("warm", 7)]])
        self.assertEqual(metrics["warm_latency_seconds"]["total"], {"median": 6, "min": 5, "max": 7})

    def test_summary_refuses_mixing_dtypes(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as captured:
            one, two = (Path(tmp) / name for name in ("a.json", "b.json"))
            row = {"model": "longsana7", "profile": "matched", "host": {}, "backend": "pytorch-mps",
                   "software": {}, "prompt_set": ["a"], "precision": "bf16", "repeats": 1,
                   "implementation_sha256": "same", "mps_fraction": .7,
                   "workload": workload("longsana7", "matched").__dict__, "forwards_per_clip": 10,
                   "cache_updates_per_clip": 2, "model_load_seconds": 5., "cold_seconds": {"prompt_to_rgb": 9.},
                   "warm_latency_seconds": {"prompt_to_rgb": {"median": 8.}}, "mps_driver_max_observed_bytes": 0}
            one.write_text(json.dumps(row))
            two.write_text(json.dumps(row | {"model": "longsana20"}))
            summarize([one, two])
            self.assertIn("longsana20", captured.getvalue())
            two.write_text(json.dumps(row | {"precision": "fp16"}))
            with self.assertRaises(ValueError):
                summarize([one, two])


if __name__ == "__main__":
    unittest.main()
