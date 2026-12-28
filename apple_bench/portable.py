"""Small, scoped substitutions for the two pinned upstream PyTorch runners."""

import inspect
from importlib.util import find_spec
import sys
import textwrap
from types import ModuleType

import torch


def skip_unused_dc_ae():
    """The pinned builder eagerly imports a CUDA-only codec we never select."""
    if find_spec("triton") is not None:
        return

    class DisabledCodec:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("DC-AE needs Triton and is not a benchmark decoder")

    name = "diffusion.model.dc_ae.efficientvit.ae_model_zoo"
    stub = ModuleType(name)
    stub.DCAE_HF = stub.DCAEWithTemporal_HF = DisabledCodec
    sys.modules.setdefault(name, stub)


def rotate_pairs(values, packed):
    a, b = values.float().unflatten(-1, (-1, 2)).unbind(-1)
    c, s = packed.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2).to(values.dtype)


def replace_function(fn, old, new):
    source = textwrap.dedent(inspect.getsource(fn))
    if source.count(old) != 1:
        raise ValueError(f"Unrecognized upstream function: {fn.__qualname__}")
    namespace = fn.__globals__.copy()
    if fn.__qualname__ == "CachedCausalAttention.forward":
        # Residual width stays fixed. A narrowed QKV has fewer complete heads.
        line = "B, N, C = x.shape"
        if source.count(line) != 1:
            raise ValueError("Unexpected cached attention layout")
        source = source.replace(line, "B, N, _ = x.shape\n    C = self.qkv.out_features // 3")
    namespace["_bench_rotate_pairs"] = rotate_pairs
    # Do not mutate the checkout or replace torch APIs globally.
    exec(compile(source.replace(old, new), inspect.getfile(fn), "exec"), namespace)
    return namespace[fn.__name__]


def install(family):
    from diffusion.model.nets import sana_blocks as blocks

    if family == "sv2":
        from diffusion.model.nets import sana_video2_blocks as sv2

        def channel_first(x, freqs):
            return rotate_pairs(x.transpose(-2, -1), freqs).transpose(-2, -1)

        def token_first(x, freqs):
            return rotate_pairs(x.transpose(1, 2), freqs).transpose(1, 2)

        sv2._apply_rope_channel_first = channel_first
        sv2._apply_rope_token_first = token_first
        return

    from diffusion.scheduler import longlive_flow_euler_sampler as sampler

    # Only this attention path consumes the packed float32 RoPE table.
    cls = blocks.CachedCausalAttention
    cls.forward = replace_function(
        cls.forward,
        'x_rotated = torch.view_as_complex(hidden_states.permute(0, 1, 3, 2).to(torch.float64).unflatten(3, (-1, 2)))\n'
        '        x_out = torch.view_as_real(x_rotated * freqs).flatten(3, 4).permute(0, 1, 3, 2)\n'
        '        return x_out.type_as(hidden_states)',
        'return _bench_rotate_pairs(hidden_states.transpose(-2, -1), freqs).transpose(-2, -1)',
    )
    # MPS attention can return a non-contiguous layout, which view rejects.
    for cls in (blocks.MultiHeadCrossAttention, blocks.MultiHeadCrossAttentionImageEmbed,
                blocks.MultiHeadCrossVallinaAttention):
        cls.forward = replace_function(cls.forward, "x = x.view(B, -1, C)", "x = x.reshape(B, -1, C)")
    cls = sampler.SanaModelWrapper
    cls._convert_flow_pred_to_x0 = replace_function(
        cls._convert_flow_pred_to_x0, "lambda x: x.double().to(flow_pred.device)",
        "lambda x: x.to(device=flow_pred.device, dtype=torch.float32)",
    )


def pack_rope(model):
    # Keep the split point dimensions [axis_length, complex_pairs, 2]. Upstream
    # flattens the final two dimensions when it assembles each token's table.
    tables = [m for m in model.modules()
              if type(m).__name__ in {"WanRotaryPosEmbed", "CausalWanRotaryPosEmbed"}]
    if not tables or any(not m.freqs.is_complex() or m.freqs.device.type != "cpu" for m in tables):
        raise ValueError("Unexpected native RoPE table layout")
    for module in tables:
        module.freqs = torch.view_as_real(module.freqs).float()


def ltx_decoder_layers(vae):
    kinds = {"LTX2VideoResnetBlock3d", "LTX2VideoUpsampler3d"}
    layers = [m for m in vae.decoder.modules() if type(m).__name__ in kinds]
    if {type(m).__name__ for m in layers} != kinds:
        raise ValueError("Unrecognized LTX decoder layout")
    return layers


def drain_after(modules, sync=None):
    """Wait for the GPU after each module so queued Metal scratch memory is released.

    This changes neither operations nor outputs, but its waits are part of the
    timed latency. Without it a 512x288 Wan decode queues over 20 GiB of scratch.
    """
    sync = sync or torch.mps.synchronize
    return [module.register_forward_hook(lambda *_: sync()) for module in modules]
