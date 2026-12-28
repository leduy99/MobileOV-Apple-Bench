"""Optional CPU geometry test: pinned upstream sources, no pretrained weights."""

from copy import deepcopy
import os
from pathlib import Path
import unittest

import torch

from apple_bench import assets
from apple_bench.models import native_imports
from apple_bench.student import COUNTS, SHAPES, prune


@unittest.skipUnless(os.environ.get("SANA_TEST_ROOT"), "Set SANA_TEST_ROOT to a pinned LongSANA checkout")
class PinnedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The substitutions can only be installed once per process.
        cls.repo = Path(os.environ["SANA_TEST_ROOT"]).resolve()
        cls.native = native_imports(cls.repo, "longsana")

    def test_student_shapes_and_cache(self):
        self.assertEqual(assets.git("-C", self.repo, "rev-parse", "HEAD"), assets.SOURCES["longsana"])
        cfg, build, init, empty, *_ = self.native
        with empty():
            teacher = build(cfg.model.model, use_fp32_attention=cfg.model.fp32_attention,
                            **init(cfg, latent_size=cfg.model.image_size // 8))
        for name, (_, heads, _) in SHAPES.items():
            student = deepcopy(teacher)
            prune(student, name)
            self.assertEqual(sum(p.numel() for p in student.parameters()), COUNTS[name])
            block = student.blocks[0]
            for module in (block.attn, block.mlp):
                module.to_empty(device="cpu").requires_grad_(False)
                for param in module.parameters():
                    param.uniform_(-.01, .01)
            x = torch.randn(1, 8, 2240)
            state = [None] * 3
            for _ in range(2):
                out, state = block.attn(x, rotary_emb=torch.zeros(1, 1, 8, 112),
                                        kv_cache=state, save_kv_cache=True)
                y, state = block.mlp(out, HW=(2, 2, 2), kv_cache=state, save_kv_cache=True)
                self.assertEqual(y.shape, x.shape)
                self.assertTrue(torch.isfinite(y).all())
                self.assertEqual(state[0].shape[1], heads)
                self.assertIsNotNone(state[2])

    @unittest.skipUnless(torch.backends.mps.is_available(), "Needs an Apple GPU")
    def test_cross_attention_runs_on_mps(self):
        # The upstream view fails here: MPS attention output is not contiguous.
        from diffusion.model.nets.sana_blocks import MultiHeadCrossAttention

        layer = MultiHeadCrossAttention(2240, 20, qk_norm=True).eval().requires_grad_(False)
        x, cond = torch.randn(1, 720, 2240), torch.randn(1, 300, 2240)
        mask = torch.ones(1, 300)
        expected = layer(x, cond, mask)
        actual = layer.to("mps")(x.to("mps"), cond.to("mps"), mask.to("mps")).cpu()
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
