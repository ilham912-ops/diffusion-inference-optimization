
"""Benchmark, évaluation de qualité et suivi MLflow."""

from __future__ import annotations

import gc

from PIL import Image

from src.benchmark import run_benchmark
from src.metrics import evaluate_images
from src.pipeline import load_pipeline
from src.tracking import log_run
from src.utils import ROOT, load_config, load_prompts


def run_experiment(
    name: str,
    n_prompts: int = 10,
) -> dict:
    """Exécute une expérience et enregistre ses résultats."""

    import torch

    if n_prompts <= 0:
        raise ValueError(
            "Le nombre de prompts doit être positif."
        )

    config_path = ROOT / "configs" / f"{name}.yaml"

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration introuvable : {config_path}"
        )

    cfg = load_config(config_path)
    cfg["n_prompts"] = n_prompts

    prompts = load_prompts(n=n_prompts)

    refs = None

    try:
        # La baseline sert de référence pour LPIPS et SSIM.
        if name != "baseline":
            baseline_dir = (
                ROOT / "results" / "images" / "baseline"
            )

            paths = [
                baseline_dir / f"{index:03d}.png"
                for index in range(n_prompts)
            ]

            if not all(path.exists() for path in paths):
                raise FileNotFoundError(
                    "Les images de référence sont absentes. "
                    "Exécutez d'abord la baseline avec "
                    "le même nombre de prompts."
                )

            refs = [
                Image.open(path).convert("RGB")
                for path in paths
            ]

        pipe = load_pipeline(cfg)

        try:
            result, images = run_benchmark(
                pipe,
                cfg,
                prompts,
                save_dir=ROOT / "results" / "images",
            )

        finally:
            del pipe
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        quality_metrics = evaluate_images(
            images,
            prompts,
            refs,
        )

        result.update(quality_metrics)

        log_run(cfg, result, images)

        return result

    finally:
        if refs is not None:
            for ref in refs:
                ref.close()
