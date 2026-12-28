"""Text-to-video adapters. No CUDA wheels, anchor, refiner, or CPU offloading."""

import ast
from dataclasses import make_dataclass
import os
import re
import sys

import torch

from . import portable
from .student import COUNTS, SHAPES, positions, prune


KEEP = (0, 3, 6, 10, 13, 16, 19)
EXPECTED = {"longsana7": 749_927_424, "longsana20": 2_056_862_144, "sv2": 4_466_980_960}
LONG_CONFIG = "configs/sana_video_config/Sana_2000M_480px_adamW_fsdp_longsana.yaml"
SV2_CONFIG = "configs/sana_video2/SanaVideo2_5B_720p.yaml"
TIMESTEPS = (1000, 960, 889, 727)
SV2_MOTION = 20
LTX_NEGATIVE = ("A chaotic sequence with misshapen, deformed limbs in heavy motion blur, sudden disappearance, "
                "jump cuts, jerky movements, rapid shot changes, inconsistent character shapes, temporal artifacts, "
                "jitter, and ghosting effects, creating a disorienting visual experience.")


def native_imports(repo, family):
    os.environ["DISABLE_XFORMERS"] = "1"
    sys.path.insert(0, str(repo))
    portable.skip_unused_dc_ae()
    import pyrallis
    import diffusion.model.nets  # noqa: F401 (registers the pinned DiTs)
    from diffusion.model.builder import build_model, get_vae, vae_decode
    from diffusion.utils.config import SanaVideoConfig, model_video_init_config
    from accelerate import init_empty_weights

    portable.install(family)
    is_long = family == "longsana"
    cls = make_dataclass("LongSanaInferenceConfig", [("sampling_algo", str, "longlive_flow_euler"),
                         ("cfg_scale", float, 1.)], bases=(SanaVideoConfig,)) if is_long else SanaVideoConfig
    with (repo / (LONG_CONFIG if is_long else SV2_CONFIG)).open() as stream:
        config = pyrallis.load(cls, stream)
    return config, build_model, model_video_init_config, init_empty_weights, get_vae, vae_decode


def sliced_weights(state, keep):
    indices = {old: new for new, old in enumerate(keep)}
    for key, value in state.items():
        match = re.fullmatch(r"blocks\.(\d+)\.(.+)", key)
        if not match:
            yield key, value
        elif int(match[1]) in indices:
            yield f"blocks.{indices[int(match[1])]}.{match[2]}", value


def load_native_dit(name, config, build, init_config, empty, path, device, dtype):
    is_long = name.startswith("longsana")
    with empty():
        model = build(config.model.model, use_fp32_attention=config.model.fp32_attention,
                      **init_config(config, latent_size=config.model.image_size // (8 if is_long else 32)))
    for module in model.modules():
        for key, value in list(module.named_buffers(recurse=False)):
            if isinstance(value, torch.nn.Parameter):
                module.register_buffer(key, value.detach(), persistent=key not in module._non_persistent_buffers_set)
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if "generator" in payload:
        if not is_long:
            raise ValueError("Unexpected generator payload for SV2")
        payload = payload["generator"]
    payload = payload.get("state_dict_ema", payload)
    payload = payload.get("state_dict", payload)
    state = {key.removeprefix("model."): v for key, v in payload.items()
             if key.removeprefix("model.") != "pos_embed"}
    if name == "longsana7":
        if len(model.blocks) != 20:
            raise ValueError("Pruning requires the 20-block LongSANA teacher")
        model.blocks = torch.nn.ModuleList([model.blocks[i] for i in KEEP])
        state = dict(sliced_weights(state, KEEP))
    # The older SanaMSVideo override is for transplanting mismatched widths and
    # does not support assign=True. Here all retained tensors must match exactly.
    missing, unexpected = torch.nn.Module.load_state_dict(model, state, strict=False, assign=True)
    if set(missing) - {"pos_embed"} or unexpected or any(p.is_meta for p in model.parameters()):
        raise ValueError(f"Checkpoint mismatch: missing={missing}; unexpected={unexpected}")
    count = sum(p.numel() for p in model.parameters())
    expected = EXPECTED["longsana20" if name in SHAPES else name]
    if count != expected:
        raise ValueError(f"Parameter count mismatch: {count:,} != {expected:,}")
    del payload, state
    if name in SHAPES:
        prune(model, name)
        if sum(p.numel() for p in model.parameters()) != COUNTS[name]:
            raise ValueError("Unexpected student tensor layout")
    portable.pack_rope(model)
    return model.eval().requires_grad_(False).to(device=device, dtype=dtype)


def source_negative(repo):
    tree = ast.parse((repo / "inference_video_scripts/inference_sana_video.py").read_text())
    cls = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "SanaInference")
    return ast.literal_eval(next(n.value for n in cls.body
                            if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", None) == "negative_prompt"))


class Native:
    def __init__(self, name, repo, assets, device, dtype, *, load_decoder=True, tiny=None):
        from transformers import AutoModel, AutoTokenizer

        self.is_long = name.startswith("longsana")
        self.device = device
        self.config, build, init_config, empty, get_vae, self.decode_vae = native_imports(
            repo, "longsana" if self.is_long else "sv2")
        self.dit = load_native_dit(name, self.config, build, init_config, empty, assets["dit"], device, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(assets["gemma"], local_files_only=True)
        self.tokenizer.padding_side = "right"
        self.text = AutoModel.from_pretrained(assets["gemma"], local_files_only=True, dtype=dtype,
                                               attn_implementation="eager").eval().to(device)
        self.config.vae.vae_pretrained = str(assets["vae"])
        self.vae_dtype = torch.float32 if self.is_long else dtype
        if not self.is_long:
            self.config.vae.use_causal_encode = False
        self.tiny = tiny is not None
        if self.tiny:
            if not self.is_long or not load_decoder:
                raise ValueError("TAEW2.1 requires LongSANA decoding")
            from .tiny import load_tiny, decode
            self.vae = load_tiny(tiny, device)
            self.decode_vae = decode
        elif load_decoder:
            self.vae = get_vae(self.config.vae.vae_type, str(assets["vae"]), device=device,
                               dtype=self.vae_dtype, config=self.config.vae)
            decoder = self.vae.model.decoder if self.is_long else None
            portable.drain_after([*decoder.middle, *decoder.upsamples, decoder.head] if self.is_long
                                 else portable.ltx_decoder_layers(self.vae))
        else:
            self.vae = None
        self.negative_prompt = None if self.is_long else source_negative(repo)
        self.chi = "\n".join(self.config.text_encoder.chi_prompt)
        self.length = self.config.text_encoder.model_max_length
        self.selection = [0] + list(range(1 - self.length, 0))
        self.info = {
            "dit_parameters": sum(p.numel() for p in self.dit.parameters()), "blocks": len(self.dit.blocks),
            "kept_original_blocks": (list(positions(20, SHAPES[name][0])) if name in SHAPES else
                                     list(KEEP) if name == "longsana7" else None),
            "unrecovered": name in SHAPES or name == "longsana7",
            "student_depth_heads_ffn": SHAPES.get(name),
            "dit_dtype": str(dtype), "text_dtype": str(dtype), "vae_dtype": str(self.vae_dtype),
            "sampler": "LongLive flow Euler" if self.is_long else "native DPM Solver (base SV2 checkpoint)",
            "cfg": 1 if self.is_long else 8, "motion_score": 10 if self.is_long else SV2_MOTION,
            "vae_gpu_drain": "sequential TAEW2.1" if self.tiny else "after each decoder layer",
        }

    @property
    def blocks(self):
        return self.dit.blocks

    def text_condition(self, prompt):
        suffix = f" motion score: {self.info['motion_score']}."
        tokens = self.tokenizer([self.chi + prompt + suffix], padding="max_length", truncation=True,
                                max_length=len(self.tokenizer.encode(self.chi)) + self.length - 2,
                                return_tensors="pt").to(self.device)
        condition = self.text(**tokens, use_cache=False)[0][:, None, self.selection]
        mask = tokens.attention_mask[:, self.selection]
        if self.is_long:
            return condition, None, mask
        negative = self.tokenizer([self.negative_prompt], padding="max_length", truncation=True,
                                  max_length=self.length, return_tensors="pt").to(self.device)
        empty = self.text(**negative, use_cache=False)[0][:, None]
        return condition, empty, torch.cat((negative.attention_mask, mask))

    def generate(self, prompt, cfg, generator, meter):
        hw = torch.tensor([[cfg.height, cfg.width]], dtype=torch.float32, device=self.device)
        with meter.stage("text"):
            condition, negative, mask = self.text_condition(prompt)
        with meter.stage("denoise"):
            channels, t_stride, hw_stride = (16, 4, 8) if self.is_long else (128, 8, 32)
            noise = torch.randn((1, channels, (cfg.frames - 1) // t_stride + 1,
                                 cfg.height // hw_stride, cfg.width // hw_stride),
                                generator=generator, device="cpu", dtype=torch.float32).to(self.device)
            kwargs = {"data_info": {"img_hw": hw}, "mask": mask}
            if self.is_long:
                from diffusion.scheduler.longlive_flow_euler_sampler import LongLiveFlowEuler

                solver = LongLiveFlowEuler(self.dit, condition=condition, model_kwargs=kwargs, flow_shift=7.,
                                           base_chunk_frames=10, num_cached_blocks=-1,
                                           denoising_step_list=list(TIMESTEPS))
                latent = meter.count_calls(solver.generator, lambda: solver.sample(noise, steps=4))
            else:
                from diffusion.scheduler.dpm_solver import DPMS

                solver = DPMS(self.dit, condition=condition, uncondition=negative, cfg_scale=8., model_type="flow",
                              guidance_type="classifier-free", model_kwargs=kwargs, schedule="FLOW",
                              apg=None, stg_applied_layers=[], stg_scale=0.)
                latent = meter.count_calls(self.dit, lambda: solver.sample(
                    noise, steps=cfg.steps, order=2, skip_type="time_uniform_flow", method="multistep", flow_shift=12.))
        with meter.stage("vae"):
            decoded = self.decode_vae(self.config.vae.vae_type, self.vae, latent.to(self.vae_dtype))
            if isinstance(decoded, list):
                decoded = torch.stack(decoded)
        return latent, decoded


class DiffusersLTX:
    def __init__(self, assets, device, dtype):
        from diffusers import AutoencoderKLLTX2Video, SanaVideoPipeline

        self.pipe = SanaVideoPipeline.from_pretrained(assets["pipeline"], local_files_only=True,
                                                      torch_dtype=dtype)
        if not isinstance(self.pipe.vae, AutoencoderKLLTX2Video):
            raise ValueError("This run requires the SANA 720p LTX VAE, not the 480p WanVAE")
        self.pipe.vae.to(dtype=torch.float32)
        self.pipe.to(device)
        portable.drain_after(portable.ltx_decoder_layers(self.pipe.vae))
        self.pipe.set_progress_bar_config(disable=True)
        self.info = {"dit_parameters": sum(p.numel() for p in self.pipe.transformer.parameters()),
                     "blocks": len(self.blocks), "dit_dtype": str(dtype), "text_dtype": str(dtype),
                     "vae_dtype": "torch.float32", "sampler": type(self.pipe.scheduler).__name__,
                     "cfg": 6, "motion_score": 30,
                     "vae_gpu_drain": "after each decoder layer"}

    @property
    def blocks(self):
        return self.pipe.transformer.transformer_blocks

    def generate(self, prompt, cfg, generator, meter):
        original = self.pipe.encode_prompt

        def encode(*args, **kwargs):
            with meter.stage("text"):
                return original(*args, **kwargs)

        self.pipe.encode_prompt = encode
        try:
            with meter.stage("pipeline_to_latent"):
                latent = meter.count_calls(self.pipe.transformer, lambda: self.pipe(
                    prompt=prompt + " motion score: 30.", negative_prompt=LTX_NEGATIVE, width=cfg.width,
                    height=cfg.height, frames=cfg.frames, num_inference_steps=cfg.steps, guidance_scale=6.,
                    generator=generator, use_resolution_binning=False, output_type="latent").frames)
        finally:
            del self.pipe.encode_prompt
        meter.times["denoise"] = meter.times["pipeline_to_latent"] - meter.times["text"]
        vae = self.pipe.vae
        with meter.stage("vae"):
            x = latent.to(vae.dtype)
            mean = vae.latents_mean.view(1, -1, 1, 1, 1).to(x)
            std = vae.latents_std.view(1, -1, 1, 1, 1).to(x)
            decoded = vae.decode(x / (1 / std) + mean, return_dict=False)[0]
        return latent, decoded
