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
        yield
        self.sync()
        self.times[name] = self.times.get(name, 0.) + time.perf_counter() - start
        self.memory_samples.append({"after": name, **self.memory()})

    def count_calls(self, module, operation):
        def observe(_module, args, kwargs):
            value = args[0] if args else next((kwargs.get(key) for key in
                        ("hidden_states", "noisy_image_or_video", "x") if kwargs.get(key) is not None), None)
            self.calls.append({"shape": list(value.shape) if value is not None else None,
                               "device": value.device.type if value is not None else None,
                               "cache_update": bool(kwargs.get("save_kv_cache", False))})

        handle = module.register_forward_pre_hook(observe, with_kwargs=True)
        timings = []
        try:
            for index, block in enumerate(self.blocks):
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
