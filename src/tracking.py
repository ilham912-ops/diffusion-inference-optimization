"""Suivi des expériences avec MLflow."""

from __future__ import annotations

import tempfile
from pathlib import Path

import mlflow

from src.utils import ROOT


def log_run(cfg: dict, result: dict, images=None) -> None:
    """Enregistre la configuration, les métriques et les images dans MLflow."""

    tracking_db = ROOT / "results" / "mlflow.db"
    tracking_db.parent.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(
        f"sqlite:///{tracking_db.as_posix()}"
    )

    mlflow.set_experiment("diffusion-inference-optimization")

    with mlflow.start_run(run_name=cfg["name"]):

        # Enregistrement des paramètres
        params = {
            key: str(value)
            for key, value in cfg.items()
            if value is not None
        }

        mlflow.log_params(params)

        # Enregistrement des métriques numériques
        metrics = {}

        for key, value in result.items():
            if isinstance(value, (int, float)):
                if value is not None:
                    metrics[key] = float(value)

        if metrics:
            mlflow.log_metrics(metrics)

        # Enregistrement des images comme artefacts
        if images:
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_path = Path(temp_dir)

                for index, image in enumerate(images):
                    image_path = temp_path / f"image_{index:03d}.png"
                    image.save(image_path)

                mlflow.log_artifacts(
                    temp_dir,
                    artifact_path="generated_images",
                )

        print("Expérience enregistrée dans MLflow.")