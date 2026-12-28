from types import SimpleNamespace
import unittest

import numpy as np
import torch

from apple_bench.coreml_block import (FixedBlock, ScaledInputLinear, ScaledLinearAttention, ScaledRMSNorm,
                                      count_compressed_ops, relative_rmse)
from apple_bench.portable import rotate_pairs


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

    def test_scaled_rms_norm_matches_and_survives_fp16(self):
        norm = SimpleNamespace(norm_dim=-1, eps=1e-6, weight=torch.nn.Parameter(torch.full((64,), .5)))
        x = torch.randn(3, 64, generator=torch.Generator().manual_seed(1)) * torch.tensor([[1e-4], [1.], [5000.]])
        expected = .5 * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        scaled = ScaledRMSNorm(norm)
        torch.testing.assert_close(scaled(x), expected)
        self.assertFalse(torch.isfinite(x.half().pow(2)).all())
        torch.testing.assert_close(scaled.half()(x.half())[1:].float(), expected[1:], rtol=.02, atol=.01)

    def test_scaled_input_cancels_in_rms_norm(self):
        gen = torch.Generator().manual_seed(4)
        linear = torch.nn.Linear(32, 64)
        original = linear.bias.detach().clone()
        norm = ScaledRMSNorm(SimpleNamespace(norm_dim=-1, eps=1e-6, weight=torch.nn.Parameter(torch.ones(64))))
        x = torch.randn(5, 32, generator=gen) * 2000
        with torch.no_grad():
            scaled = ScaledInputLinear(linear)
            torch.testing.assert_close(scaled(x), linear(x) / 64)
            torch.testing.assert_close(norm(scaled(x)), norm(linear(x)))
        torch.testing.assert_close(linear.bias.detach(), original)

    def test_scaled_attention_matches_and_survives_fp16(self):
        gen = torch.Generator().manual_seed(2)
        n, c, dim = 1760, 16, 8
        qkv = torch.nn.Linear(c, 3 * c)
        torch.nn.init.normal_(qkv.weight, std=3., generator=gen)
        torch.nn.init.zeros_(qkv.bias)
        attn = SimpleNamespace(qkv=qkv, q_norm=torch.nn.Identity(), k_norm=torch.nn.Identity(),
                               kernel_func=torch.nn.ReLU(), proj=torch.nn.Identity(), dim=dim)
        x = torch.randn(1, n, c, generator=gen)
        angles = torch.randn(1, 1, n, dim // 2, generator=gen)
        rope = torch.stack((angles.cos(), angles.sin()), -1).flatten(-2)
        with torch.no_grad():
            q, k, v = (t.transpose(1, 2).reshape(1, c // dim, dim, n) for t in qkv(x).chunk(3, -1))
            q, k = q.relu(), k.relu()
            qr, kr = (rotate_pairs(t.transpose(-2, -1), rope).transpose(-2, -1) for t in (q, k))
            raw = v @ kr.transpose(-1, -2) @ qr
            expected = (raw / (k.sum(-1, keepdim=True).transpose(-2, -1) @ q + 1e-15)).reshape(1, c, n).transpose(1, 2)
            self.assertGreater(raw.abs().max().item(), 65504)
            scaled = ScaledLinearAttention(attn)
            empty = [None, None, None]
            self.assertLess(relative_rmse(scaled(x, rotary_emb=rope, kv_cache=empty)[0].numpy(), expected.numpy()), 1e-3)
            half = scaled.half()(x.half(), rotary_emb=rope.half(), kv_cache=empty)[0]
            self.assertLess(relative_rmse(half.float().numpy(), expected.numpy()), .02)
            with self.assertRaises(ValueError):
                scaled(x.half(), rotary_emb=rope.half(), kv_cache=[x, None, None])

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
