"""Etape 3 : benchmark + qualite + MLflow pour une configuration."""
from __future__ import annotations

import gc

from src.benchmark import run_benchmark
from src.metrics import evaluate_images
from src.pipeline import load_pipeline
from src.tracking import log_run
from src.utils import ROOT, load_config, load_prompts


def run_experiment(name: str, n_prompts: int = 10) -> dict:
    """Lancer 'baseline' en premier : ses images servent de reference a LPIPS et SSIM."""
    import torch
    from PIL import Image

    cfg = load_config(ROOT / "configs" / f"{name}.yaml")
    cfg["n_prompts"] = n_prompts
    prompts = load_prompts(n=n_prompts)

    refs = None
    if name != "baseline":
        paths = [ROOT / "results" / "images" / "baseline" / f"{i:03d}.png" for i in range(n_prompts)]
        if not all(p.exists() for p in paths):
            raise FileNotFoundError("Lancez d'abord run_experiment('baseline') avec le meme n_prompts")
        refs = [Image.open(p).convert("RGB") for p in paths]

    pipe = load_pipeline(cfg)
    result, images = run_benchmark(pipe, cfg, prompts, save_dir=ROOT / "results" / "images")
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    result.update(evaluate_images(images, prompts, refs))
    log_run(cfg, result, images)
    return result