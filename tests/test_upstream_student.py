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
    def test_student_shapes_and_cache(self):
        repo = Path(os.environ["SANA_TEST_ROOT"]).resolve()
        self.assertEqual(assets.git("-C", repo, "rev-parse", "HEAD"), assets.SOURCES["longsana"])
        cfg, build, init, empty, *_ = native_imports(repo, "longsana")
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
