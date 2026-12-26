"""Suivi des experiences avec MLflow (base SQLite locale dans results/mlflow.db)."""
from __future__ import annotations

import math
import platform
from importlib.metadata import PackageNotFoundError, version

import mlflow

from src.utils import ROOT

DB_PATH = ROOT / "results" / "mlflow.db"
TRACKING_URI = f"sqlite:///{DB_PATH.as_posix()}"
EXPERIMENT = "diffusion-inference"


def _version(pkg: str) -> str:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "absent"


def _gpu_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def make_grid(images, cols: int = 4, size: int = 256):
    from PIL import Image

    images = images[:8]
    rows = math.ceil(len(images) / cols)
    grid = Image.new("RGB", (cols * size, rows * size), "white")
    for i, im in enumerate(images):
        grid.paste(im.resize((size, size)), ((i % cols) * size, (i // cols) * size))
    return grid


def log_run(cfg: dict, metrics: dict, images=None) -> str:
    """Enregistre parametres, metriques, config et grille d'images. Retourne l'id du run."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=cfg["name"]) as run:
        params = {k: str(v) for k, v in cfg.items() if v is not None}
        if params:
            mlflow.log_params(params)
        mlflow.set_tags({
            "gpu": _gpu_name(),
            "python": platform.python_version(),
            "torch": _version("torch"),
            "diffusers": _version("diffusers"),
        })
        clean_metrics = {
            k: float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and not math.isnan(v)
        }
        if clean_metrics:
            mlflow.log_metrics(clean_metrics)
        mlflow.log_dict(cfg, "config.yaml")
        if images:
            mlflow.log_image(make_grid(images), "grid.png")
        return run.info.run_id
