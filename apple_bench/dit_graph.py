"""Fixed LongSANA DiT graphs, one per chunk. No scheduler, Gemma or decoder here."""

import torch
from torch import nn
from torch.nn import functional as F

from .models import TIMESTEPS

STUDENTS = ("longsana8", "longsana10ffn")
SEGMENTS = ((0, 11), (11, 21))
INPUTS = ("noisy", "time_features", "condition", "text_mask")
HISTORY = ("vk_in", "key_in", "temporal_in")
OUTPUTS = ("flow", "vk_out", "key_out", "temporal_out")
# The upstream BF16 sampler rounds the time sent to the DiT, not the noise schedule.
TIMES = tuple(int(v) for v in torch.tensor((*TIMESTEPS, 0), dtype=torch.bfloat16))


def pack_cache(cache):
    return tuple(torch.cat(group) for group in zip(*cache))


def unpack_cache(tensors, depth):
    if len(tensors) != 3 or any(t.shape[0] != depth for t in tensors):
        raise ValueError("Incorrect history layout")
    return [[t[i:i+1] for t in tensors] for i in range(depth)]


def unpatchify(tokens, grid):
    # Equivalent to the upstream rank-8 einsum, using only rank <= 5 on Core ML.
    f, h, w = grid
    patches = tokens.reshape(f, h*w, 4, 16).permute(0, 3, 2, 1).reshape(f, 64, h, w)
    return F.pixel_shuffle(patches, 2).transpose(0, 1).unsqueeze(0)


class RangeSafeLinear(nn.Module):
    """Rescale before FP16 projection, then restore in FP32, including the original bias."""

    def __init__(self, linear):
        super().__init__()
        self.weight, self.bias = linear.weight, linear.bias

    def forward(self, x):
        # The pruned DiT can exceed 1e6 on the residual stream. Powers of two
        # avoid rounding the mantissa before projection. Never clamp the output.
        peak = x.abs().amax(-1, keepdim=True)
        scale = torch.exp2(torch.ceil(torch.log2((peak / 64).clamp_min(1.0))))
        y = F.linear(x / scale, self.weight) * scale
        return y if self.bias is None else y + self.bias


class Chunk(nn.Module):
    def __init__(self, dit, height, width, index):
        super().__init__()
        if (tuple(dit.patch_size) != (1, 2, 2) or dit.pack_latents or not dit.use_pe
                or dit.pos_embed_type != "casual_wan_rope" or not dit.y_norm
                or dit.timestep_norm_scale_factor != 1 or dit.out_channels != 16
                or dit.t_embedder.frequency_embedding_size != 256
                or any(block.attn.heads != 20 for block in dit.blocks)):
            raise ValueError("Unexpected LongSANA architecture")
        start, end = SEGMENTS[index]
        h, w = height // 16, width // 16
        self.grid = (end - start, h, w)
        self.register_buffer("rotation", dit.rope(((start, end), h, w), torch.device("cpu")))
        self.x_embedder = dit.x_embedder
        self.time_mlp, self.t_block = dit.t_embedder.mlp, dit.t_block
        self.y_embedder, self.y_norm = dit.y_embedder, dit.attention_y_norm
        self.blocks, self.final_layer = dit.blocks, dit.final_layer
        for block in self.blocks:
            block.attn.proj = RangeSafeLinear(block.attn.proj)
            block.cross_attn.q_linear = RangeSafeLinear(block.cross_attn.q_linear)

    def forward(self, noisy, time_features, condition, text_mask, *past):
        x = self.x_embedder(noisy)
        t = self.time_mlp(time_features)
        t_mod = self.t_block(t)
        y = self.y_norm(self.y_embedder(condition, False, mask=text_mask))
        updates = []
        for i, block in enumerate(self.blocks):
            state = [v[i:i+1] for v in past] if past else [None] * 3
            x, state = block(x, y, t_mod, text_mask, self.grid, self.rotation,
                             kv_cache=state, save_kv_cache=True)
            updates.append(state)
        return (unpatchify(self.final_layer(x, t), self.grid), *pack_cache(updates))
