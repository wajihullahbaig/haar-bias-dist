from __future__ import annotations

import time

import torch
import torch.nn as nn
from torch import Tensor


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def benchmark_inference(
    model: nn.Module,
    sample_input: Tensor,
    device: torch.device,
    warmup: int = 5,
    iters: int = 20,
) -> tuple[float, float]:
    """Returns (latency_ms_per_batch, peak_vram_mb) for eval-mode forward passes."""
    was_training = model.training
    model.eval()
    x = sample_input.to(device)
    is_cuda = device.type == "cuda"
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if is_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(iters):
            model(x)
        if is_cuda:
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0 / max(iters, 1)
        peak_mb = (
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if is_cuda else 0.0
        )
    model.train(was_training)
    return elapsed_ms, peak_mb
