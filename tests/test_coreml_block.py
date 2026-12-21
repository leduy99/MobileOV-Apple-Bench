from types import SimpleNamespace
import unittest

import numpy as np
import torch

from apple_bench.coreml_block import FixedBlock, count_compressed_ops, relative_rmse


class CoreMLBlockTests(unittest.TestCase):
    def test_wrapper_preserves_geometry_and_empty_cache(self):
        class Block(torch.nn.Module):
            def forward(self, x, y, t, mask, thw, rope, *, kv_cache, save_kv_cache):
                assert thw == (1, 2, 2)
                assert kv_cache == [None, None, None] and not save_kv_cache
                return x + y + t + mask + rope, kv_cache

        wrapped = FixedBlock(Block(), (1, 2, 2)).eval()
        x = torch.ones(1, 4, 8)
        traced = torch.jit.trace(wrapped, (x,) * 5)
        torch.testing.assert_close(traced(x, x, x, x, x), 5 * x)

    def test_parity_rejects_bad_outputs(self):
        expected = np.ones(4, dtype=np.float32)
        self.assertEqual(relative_rmse(expected, expected), 0.)
        self.assertAlmostEqual(relative_rmse(1.1 * expected, expected), .1, places=6)
        with self.assertRaises(ValueError):
            relative_rmse(expected[:3], expected)
        with self.assertRaises(ValueError):
            relative_rmse(np.full(4, np.inf), expected)

    def test_weight_count_includes_nested_blocks(self):
        leaf = SimpleNamespace(type="constexpr_blockwise_shift_scale", blocks=[])
        sub = SimpleNamespace(operations=[leaf])
        parent = SimpleNamespace(type="other", blocks=[sub])
        fn = SimpleNamespace(block_specializations={"main": SimpleNamespace(operations=[parent])})
        spec = SimpleNamespace(mlProgram=SimpleNamespace(functions={"main": fn}))
        self.assertEqual(count_compressed_ops(SimpleNamespace(get_spec=lambda: spec)), 1)


if __name__ == "__main__":
    unittest.main()
