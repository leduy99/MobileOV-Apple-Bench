"""Wall-clock timing, lightweight memory samples, and an opt-in block diagnostic."""

from collections import defaultdict
from contextlib import contextmanager
import resource
import statistics
import time


class Meter:
    def __init__(self, sync, memory, blocks=()):
        self.sync = sync
        self.memory = memory
        self.times = {}
        self.memory_samples = []
        self.blocks = blocks
        self.block_times = defaultdict(list)
        self.calls = []

    @contextmanager
    def stage(self, name):
        self.sync()
        start = time.perf_counter()
        if name == "prompt_to_rgb":
            self.clip_start = start
        yield
        self.sync()
        self.times[name] = self.times.get(name, 0.) + time.perf_counter() - start
        self.memory_samples.append({"after": name, **self.memory()})

    def count_calls(self, module, operation):
        def observe(_module, args, kwargs):
            # Probe only: the sampler has produced x0 just before the cache write.
            if (getattr(self, "prefix_probe", False) and kwargs.get("save_kv_cache", False)
                    and "first_latent_chunk" not in self.times):
                self.sync()
                self.times["first_latent_chunk"] = time.perf_counter() - self.clip_start
                self.memory_samples.append({"after": "first_latent_chunk", **self.memory()})
            value = args[0] if args else next((kwargs.get(key) for key in
                        ("hidden_states", "noisy_image_or_video", "x") if kwargs.get(key) is not None), None)
            self.calls.append({"shape": list(value.shape) if value is not None else None,
                               "device": value.device.type if value is not None else None,
                               "cache_update": bool(kwargs.get("save_kv_cache", False))})

        handle = module.register_forward_pre_hook(observe, with_kwargs=True)
        timings, patched = [], []
        try:
            for index, block in enumerate(self.blocks):
                if hasattr(block, "forward_attn_sublayer"):
                    # SV2 inference calls the two halves directly, so module hooks never
                    # fire. One sample is their sum; residual mixing between is excluded.
                    for name in ("forward_attn_sublayer", "forward_mlp_sublayer"):
                        setattr(block, name, self._timed_half(getattr(block, name), index, "attn" in name))
                        patched.append((block, name))
                    continue

                def begin(_module, _args, i=index):
                    self.sync()
                    self.block_times[i].append({"start": time.perf_counter()})

                def end(_module, args, _result, i=index):
                    self.sync()
                    row = self.block_times[i][-1]
                    row["seconds"] = time.perf_counter() - row.pop("start")
                    row["shape"] = list(args[0].shape) if args and hasattr(args[0], "shape") else None
                    row["forward"] = len(self.calls) - 1

                timings.append(block.register_forward_pre_hook(begin))
                timings.append(block.register_forward_hook(end))
            return operation()
        finally:
            handle.remove()
            for hook in timings:
                hook.remove()
            for block, name in patched:
                delattr(block, name)

    def _timed_half(self, method, index, first):
        def timed(hidden, *args, **kwargs):
            self.sync()
            start = time.perf_counter()
            result = method(hidden, *args, **kwargs)
            self.sync()
            seconds = time.perf_counter() - start
            if first:
                self.block_times[index].append({"seconds": seconds, "shape": list(hidden.shape),
                                                "forward": len(self.calls) - 1})
            else:
                self.block_times[index][-1]["seconds"] += seconds
            return result
        return timed


def memory_sample(torch, psutil):
    # On Darwin ru_maxrss is bytes. This is not an additive GPU+CPU estimate.
    return {"process_rss_high_water_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "process_rss_bytes": psutil.Process().memory_info().rss,
            "mps_driver_allocated_bytes": torch.mps.driver_allocated_memory(),
            "mps_tensor_allocated_bytes": torch.mps.current_allocated_memory(),
            "system_swap_used_bytes": psutil.swap_memory().used}


def aggregate(rows):
    warm = [row for row in rows if row["kind"] == "warm"]
    return {"warm_samples": len(warm), "warm_latency_seconds": {
        key: {"median": statistics.median(times), "min": min(times), "max": max(times)}
        for key in sorted(set.intersection(*(set(row["seconds"]) for row in warm)))
        if (times := [row["seconds"][key] for row in warm])
    } if warm else {}}


def aggregate_blocks(row):
    grouped = defaultdict(list)
    for block, samples in row["blocks"].items():
        for sample in samples:
            call = row["forwards"][sample["forward"]]
            grouped[(int(block), call["cache_update"], tuple(sample["shape"] or []))].append(sample["seconds"])
    return [{"block": index, "cache_update": cache, "input_shape": list(shape), "calls": len(times),
             "median_ms": 1000 * statistics.median(times)}
            for (index, cache, shape), times in sorted(grouped.items())]
