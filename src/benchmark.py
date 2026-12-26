"""Mesure de la latence, du debit et de la memoire."""
from __future__ import annotations

import statistics
import time
from pathlib import Path

from src.pipeline import generate
from src.utils import get_device, percentile


def compute_latency_stats(times: list[float]) -> dict:
    mean = statistics.fmean(times)
    return {
        "latency_mean_s": mean,
        "latency_p95_s": percentile(times, 95),
        "latency_std_s": statistics.pstdev(times),
        "throughput_img_s": 1.0 / mean,
    }


def peak_ram_gb() -> float:
    """RAM maximale du processus (Linux/Colab : ru_maxrss en Ko ; Windows : psutil)."""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except ImportError:
        try:
            import psutil
            return psutil.Process().memory_info().rss / 1e9
        except ImportError:
            return float("nan")


def run_benchmark(pipe, cfg: dict, prompts: list[str], save_dir: str | Path | None = None):
    """Warm-up, puis mesure sur chaque prompt (seed = seed_base + index).

    Retourne (resultats, images).
    """
    import torch

    cuda = get_device(cfg["device"]) == "cuda"
    for _ in range(cfg["warmup_runs"]):
        generate(pipe, prompts[0], cfg, seed=10_000)

    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    out_dir = None
    if save_dir:
        out_dir = Path(save_dir) / cfg["name"]
        out_dir.mkdir(parents=True, exist_ok=True)

    times, images = [], []
    for i, prompt in enumerate(prompts):
        t0 = time.perf_counter()
        img = generate(pipe, prompt, cfg, seed=cfg["seed_base"] + i)
        if cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        images.append(img)
        if out_dir:
            img.save(out_dir / f"{i:03d}.png")

    result = {
        "config": cfg["name"],
        "n_images": len(prompts),
        **compute_latency_stats(times),
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
        "peak_ram_gb": peak_ram_gb(),
    }
    return result, images
