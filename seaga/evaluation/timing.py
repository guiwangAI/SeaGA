"""Shared CUDA timing utilities for SeaGA."""

import gc

import numpy as np
import torch

from seaga.training.medium import sync


def clear():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def clock(draw, cams, loops):
    for c, pose in cams.values():
        draw(c, pose)
    clear()
    ms = {v: [] for v in cams}
    for _ in range(loops):
        for v, (c, pose) in cams.items():
            start = sync()
            img = draw(c, pose)
            ms[v].append((sync() - start) * 1000)
            del img
    return dict(ms=ms, peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                median_ms=float(np.median(list(ms.values()))) if loops else None)
