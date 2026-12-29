from pathlib import Path
from tempfile import TemporaryDirectory
import json
import platform
import unittest

import numpy as np
import torch

from apple_bench.coreml_dit import check_errors, read_contract, to_coreml
from apple_bench.dit_graph import (HISTORY, OUTPUTS, SEGMENTS, TIMES, RangeSafeLinear,
                                   pack_cache, unpack_cache, unpatchify)
from apple_bench.dit_rollout import CoreMLDiT, call_id, compare, example


class FullDiTTests(unittest.TestCase):
    def test_tokens_to_video(self):
        f, h, w = 2, 3, 4
        x = torch.arange(f*h*w*64, dtype=torch.float32).view(1, f*h*w, 64)
        expected = torch.einsum("nfhwopqc->ncfohpwq", x.reshape(1, f, h, w, 1, 2, 2, 16))
        torch.testing.assert_close(unpatchify(x, (f, h, w)), expected.reshape(1, 16, f, 2*h, 2*w))

    def test_no_clipping_extreme_projections(self):
        torch.manual_seed(7)
        for bias in (False, True):
            layer = torch.nn.Linear(6, 8, bias=bias)
            wrapped = RangeSafeLinear(layer)
            x = torch.randn(1, 3, 6) * torch.tensor([0., .01, 3.9e6]).reshape(1, 3, 1)
            torch.testing.assert_close(wrapped(x), layer(x))
            self.assertTrue(torch.isinf(x.half()).any())

    @unittest.skipUnless(platform.system() == "Darwin", "Core ML prediction needs macOS")
    def test_small_reciprocal_keeps_its_value(self):
        import coremltools as ct

        class Reciprocal(torch.nn.Module):
            def forward(self, x):
                return 1 / (x + 1e-8)

        x = torch.tensor([[0., 1e-6, 1e-4, 1.]])
        expected = Reciprocal()(x).numpy()
        model = to_coreml(torch.jit.trace(Reciprocal(), x), {"x": x.numpy()}, ["y"])
        ops = [op.type for fn in model.get_spec().mlProgram.functions.values()
               for block in fn.block_specializations.values() for op in block.operations]
        self.assertNotIn("inverse", ops)
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "reciprocal.mlpackage")
            model.save(path)
            for units in (ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.CPU_AND_GPU):
                actual = ct.models.MLModel(path, compute_units=units).predict({"x": x.numpy()})["y"]
                np.testing.assert_allclose(actual, expected, rtol=1e-3)

    def test_cache_layout_and_validation(self):
        history = [torch.randn(8, 20, 2, 2), torch.randn(8, 20, 1, 2), torch.randn(8, 16, 1, 4)]
        torch.testing.assert_close(pack_cache(unpack_cache(history, 8)), tuple(history))
        with self.assertRaises(ValueError):
            unpack_cache(history, 10)
        with self.assertRaises(ValueError):
            call_id(5, 0, 11, torch.tensor([1000]), False)
        with self.assertRaises(ValueError):
            call_id(4, 0, 11, torch.tensor([0]), False)
        with self.assertRaises(ValueError):
            check_errors([{"flow": .01}, {"key_out": .17}], .15, "test")

    def test_only_cache_update_is_forwarded(self):
        class Model:
            def predict(self, feed):
                frame_count = feed["noisy"].shape[2]
                if frame_count == 10:
                    for k in HISTORY:
                        np.testing.assert_array_equal(feed[k], np.full((8, 1), 5))
                else:
                    assert not set(feed).intersection(HISTORY)
                return dict(flow=feed["noisy"], **{k: np.full((8, 1), feed["time_features"].item(),
                            dtype=np.float32) for k in OUTPUTS[1:]})

        data = {f"time{t}": np.array([i+1], dtype=np.float32) for i, t in enumerate(TIMES)}
        dit = CoreMLDiT([Model(), Model()], 8, data)
        cache = [[None]*3 for _ in range(8)]
        for start, end in SEGMENTS:
            for step in TIMES:
                x = torch.zeros(1, 16, end-start, 2, 2)
                _, cache = dit(x, torch.tensor([step]), x, start_f=start, end_f=end, mask=x,
                               save_kv_cache=step == 0, kv_cache=cache)
        self.assertEqual(len(dit.trace), 10)
        self.assertEqual(sum(row["cache_update"] for row in dit.trace), 2)

    def test_reference_history_and_parity(self):
        data = {"mask": np.ones(1), "condition": np.ones(2), "noisy5": np.ones(3), "time1000": np.ones(4)}
        for k in OUTPUTS:
            data[k+"4"] = np.ones(5)
        feed = example(data, 5)
        self.assertIs(feed["vk_in"], data["vk_out4"])
        pred = {k: data[k+"4"] for k in OUTPUTS}
        self.assertEqual(max(compare(data, 4, pred).values()), 0.)
        pred["key_out"] = np.full(5, np.nan)
        with self.assertRaises(ValueError):
            compare(data, 4, pred)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference"
            path.mkdir()
            (path / "summary.json").write_text(json.dumps({"student": "longsana8"}))
            with self.assertRaises(ValueError):
                read_contract(path.parent, "reference", {"student": "longsana10ffn"})
