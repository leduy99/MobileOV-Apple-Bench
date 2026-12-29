"""Compare a real two-chunk trajectory and run the native scheduler with Core ML."""

import time

import numpy as np
import torch
from torch import nn

from .coreml_block import relative_rmse
from .dit_graph import HISTORY, INPUTS, OUTPUTS, SEGMENTS, TIMES, pack_cache, unpack_cache
from .models import TIMESTEPS


def sample(model, condition, mask, noise, seed):
    from diffusion.scheduler.longlive_flow_euler_sampler import LongLiveFlowEuler

    solver = LongLiveFlowEuler(model, condition=condition, model_kwargs={"mask": mask}, flow_shift=7.,
                               base_chunk_frames=10, num_cached_blocks=-1, denoising_step_list=list(TIMESTEPS))
    solver.model_device, solver.model_dtype = torch.device("cpu"), torch.bfloat16
    torch.manual_seed(seed)
    return solver.sample(noise, steps=4)


def call_id(i, start, end, step, update):
    if (i >= 10 or (start, end) != SEGMENTS[i // 5] or int(step.item()) != TIMES[i % 5]
            or update != (i % 5 == 4)):
        raise ValueError(f"Unexpected sampler call {i}: {start}:{end}, {step}, save={update}")
    return i // 5


def array(tensor):
    return tensor.detach().float().contiguous().numpy()


class Reference(nn.Module):
    def __init__(self, dit):
        super().__init__()
        self.dit, self.calls, self.data = dit, 0, {}

    @property
    def blocks(self):
        return self.dit.blocks

    def forward(self, x, step, y, *, start_f, end_f, save_kv_cache, mask, kv_cache):
        i = self.calls
        call_id(i, start_f, end_f, step, save_kv_cache)
        print(f"Reference forward {i+1}/10", flush=True)
        self.data[f"noisy{i}"] = array(x).copy()
        self.data[f"time{int(step.item())}"] = array(self.dit.t_embedder.timestep_embedding(step.float(), 256))
        flow, state = self.dit.forward_long(x, step, y, mask=mask, start_f=start_f, end_f=end_f,
                                            kv_cache=kv_cache, save_kv_cache=save_kv_cache)
        self.data[f"flow{i}"] = array(flow)
        if save_kv_cache:
            for key, tensor in zip(OUTPUTS[1:], pack_cache(state)):
                self.data[f"{key}{i}"] = array(tensor)
        self.calls += 1
        return flow, state


def example(data, i):
    feed = [data[f"noisy{i}"], data[f"time{TIMES[i % 5]}"], data["condition"], data["mask"]]
    if i >= 5:
        feed.extend(data[f"{k}4"] for k in OUTPUTS[1:])
    return dict(zip(INPUTS + (HISTORY if i >= 5 else ()), feed))


def compare(data, i, pred):
    keys = OUTPUTS if i % 5 == 4 else ("flow",)
    return {k: relative_rmse(pred[k], data[f"{k}{i}"]) for k in keys}


class CoreMLDiT(nn.Module):
    """The scheduler owns cache commits. Only the fifth call of each chunk may update it."""

    def __init__(self, models, depth, data):
        super().__init__()
        self.models, self.data = models, data
        self.blocks = nn.ModuleList(nn.Identity() for _ in range(depth))
        self.trace = []

    def forward(self, x, step, y, *, start_f, end_f, save_kv_cache, mask, kv_cache):
        chunk = call_id(len(self.trace), start_f, end_f, step, save_kv_cache)
        feed = dict(zip(INPUTS, (array(x), self.data[f"time{int(step.item())}"], array(y), array(mask))))
        if chunk:
            for key, group in zip(HISTORY, zip(*kv_cache)):
                feed[key] = array(torch.cat(group))
        start = time.perf_counter()
        pred = self.models[chunk].predict(feed)
        elapsed = time.perf_counter() - start
        self.trace.append({"chunk": chunk, "time": int(step.item()), "cache_update": save_kv_cache,
                           "predict_seconds": elapsed})
        if save_kv_cache:
            kv_cache = unpack_cache([torch.from_numpy(pred[k]) for k in OUTPUTS[1:]], len(self.blocks))
        return torch.from_numpy(pred["flow"]), kv_cache

    def run(self, seed):
        self.trace = []
        condition, mask, noise = (torch.from_numpy(self.data[k]) for k in ("condition", "mask", "noise"))
        start = time.perf_counter()
        latent = sample(self, condition, mask, noise, seed)
        elapsed = time.perf_counter() - start
        if len(self.trace) != 10:
            raise ValueError("Incomplete sampling trajectory")
        return {"sampler_seconds": elapsed, "predict_seconds": sum(r["predict_seconds"] for r in self.trace),
                "calls": self.trace, "latent_relative_rmse": relative_rmse(array(latent), self.data["latent"])}
