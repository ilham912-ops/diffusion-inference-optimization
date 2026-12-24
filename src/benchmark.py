"""Mesure de la latence, du débit et de la mémoire."""

from __future__ import annotations

import gc
import statistics
import time
from pathlib import Path

from src.pipeline import generate
from src.utils import percentile


def compute_latency_stats(times: list[float]) -> dict:
    """Calcule les statistiques de latence et le débit."""
    if not times:
        raise ValueError("La liste des temps est vide.")

    mean = statistics.fmean(times)

    return {
        "latency_mean_s": mean,
        "latency_p95_s": percentile(times, 95),
        "latency_std_s": statistics.pstdev(times),
        "throughput_img_s": 1.0 / mean if mean > 0 else 0.0,
    }


def peak_ram_gb() -> float | None:
    """Retourne une estimation de la mémoire du processus en Go."""
    try:
        import resource

        # ru_maxrss est exprimé en Ko sous Linux.
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6

    except (ImportError, AttributeError):
        try:
            import psutil

            process = psutil.Process()
            # Sous Windows, il s'agit de la RAM actuelle, pas du pic historique.
            return process.memory_info().rss / 1e9

        except ImportError:
            return None


def run_benchmark(
    pipe,
    cfg: dict,
    prompts: list[str],
    save_dir: str | Path | None = None,
):
    """
    Exécute un warm-up puis mesure chaque génération.

    Retourne un tuple : (résultats, images).
    """
    import torch

    if not prompts:
        raise ValueError("Aucun prompt fourni pour le benchmark.")

    device = str(cfg.get("device", "cuda")).lower()
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()

    warmup_runs = int(cfg.get("warmup_runs", 1))

    # Warm-up
    for _ in range(warmup_runs):
        generate(pipe, prompts[0], cfg, seed=10_000)

    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    output_dir = None

    if save_dir is not None:
        output_dir = Path(save_dir) / cfg["name"]
        output_dir.mkdir(parents=True, exist_ok=True)

    times = []
    images = []

    seed_base = int(cfg.get("seed_base", cfg.get("seed", 42)))

    for i, prompt in enumerate(prompts):
        if use_cuda:
            torch.cuda.synchronize()

        start = time.perf_counter()

        image = generate(
            pipe,
            prompt,
            cfg,
            seed=seed_base + i,
        )

        if use_cuda:
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        times.append(elapsed)
        images.append(image)

        if output_dir is not None:
            image.save(output_dir / f"{i:03d}.png")

        print(f"Image {i + 1}/{len(prompts)} : {elapsed:.2f} s")

    result = {
        "config": cfg["name"],
        "n_images": len(prompts),
        **compute_latency_stats(times),
        "peak_vram_gb": (
            torch.cuda.max_memory_allocated() / 1e9
            if use_cuda
            else None
        ),
        "peak_ram_gb": peak_ram_gb(),
    }

    gc.collect()

    return result, images