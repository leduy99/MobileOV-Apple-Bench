"""Physical structured slices for timing only, not recovered checkpoints."""

import torch
from torch import nn


# Keep the residual and cross-attention widths. Select a reproducible uniform
# subset, not a claim about which channels are most important for motion.
SHAPES = {"longsana10": (10, 14, 4608), "longsana12": (12, 12, 4096),
          "longsana8": (8, 20, 6720), "longsana10ffn": (10, 20, 3712)}
COUNTS = {"longsana10": 848_912_064, "longsana12": 943_943_104,
          "longsana8": 850_460_864, "longsana10ffn": 848_728_384}


def positions(total, keep):
    if not 2 <= keep <= total:
        raise ValueError("Invalid slice size")
    return tuple(round(i * (total - 1) / (keep - 1)) for i in range(keep))


def narrow(block, heads, ffn):
    attn, mlp = block.attn, block.mlp
    width = attn.qkv.in_features
    if width != attn.dim * attn.heads or attn.qkv.out_features != 3 * width:
        raise ValueError("Unexpected teacher attention layout")
    idx = torch.tensor(positions(attn.heads, heads))
    channels = (idx[:, None] * attn.dim + torch.arange(attn.dim)).flatten()
    attn.heads = heads
    attn.qkv.out_features = 3 * len(channels)
    qkv = torch.cat([channels + i * width for i in range(3)])
    attn.qkv.weight = nn.Parameter(attn.qkv.weight.index_select(0, qkv))
    if attn.qkv.bias is not None:
        attn.qkv.bias = nn.Parameter(attn.qkv.bias.index_select(0, qkv))
    for norm in (attn.q_norm, attn.k_norm):
        if not isinstance(norm, nn.Identity):
            norm.weight = nn.Parameter(norm.weight.index_select(0, channels))
    attn.proj.weight = nn.Parameter(attn.proj.weight.index_select(1, channels))
    attn.proj.in_features = len(channels)

    old = mlp.point_conv.conv.in_channels
    select = torch.tensor(positions(old, ffn))
    paired = torch.cat([select, select + old])
    for layer in (mlp.inverted_conv, mlp.depth_conv):
        conv = layer.conv
        conv.weight = nn.Parameter(conv.weight.index_select(0, paired))
        if conv.bias is not None:
            conv.bias = nn.Parameter(conv.bias.index_select(0, paired))
        layer.out_dim = conv.out_channels = 2 * ffn
    depth = mlp.depth_conv
    depth.in_dim = depth.conv.in_channels = depth.groups = depth.conv.groups = 2 * ffn
    point = mlp.point_conv
    point.in_dim = point.conv.in_channels = ffn
    point.conv.weight = nn.Parameter(point.conv.weight.index_select(1, select))


def prune(model, name):
    depth, heads, ffn = SHAPES[name]
    if len(model.blocks) != 20:
        raise ValueError("Student screen requires the original 20 blocks")
    keep = positions(20, depth)
    model.blocks = nn.ModuleList([model.blocks[i] for i in keep])
    if (heads, ffn) != (20, 6720):
        for block in model.blocks:
            narrow(block, heads, ffn)
    return list(keep)
