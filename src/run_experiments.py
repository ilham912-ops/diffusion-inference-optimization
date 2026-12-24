"""Exécution des expériences de benchmark."""

from __future__ import annotations

import argparse
import gc
import csv
from datetime import datetime
from pathlib import Path

from src.benchmark import run_benchmark
from src.pipeline import load_pipeline
from src.utils import ROOT, load_config, load_prompts


FIELDS = [
    "timestamp",
    "config",
    "n_images",
    "latency_mean_s",
    "latency_p95_s",
    "latency_std_s",
    "throughput_img_s",
    "peak_vram_gb",
    "peak_ram_gb",
]


def append_row(csv_path: str | Path, result: dict) -> None:
    """Ajoute les résultats à un fichier CSV."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    is_new = not csv_path.exists()

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        **result,
    }

    with csv_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS,
            extrasaction="ignore",
        )

        if is_new:
            writer.writeheader()

        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--configs",
        nargs="+",
        required=True,
        help="Chemins des fichiers YAML de configuration.",
    )

    parser.add_argument(
        "--n-prompts",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--out",
        default=str(ROOT / "results"),
    )

    args = parser.parse_args()

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    for config_path in args.configs:
        cfg = load_config(config_path)

        if args.n_prompts is not None:
            cfg["n_prompts"] = args.n_prompts

        print(
            f"\n=== {cfg['name']} "
            f"({cfg['n_prompts']} prompts) ==="
        )

        pipe = load_pipeline(cfg)

        try:
            prompts = load_prompts(n=cfg["n_prompts"])

            result, _ = run_benchmark(
                pipe,
                cfg,
                prompts,
                save_dir=output_dir / "images",
            )

            append_row(output_dir / "metrics.csv", result)

            print("\nRésultats :")
            for key, value in result.items():
                if isinstance(value, float):
                    print(f"{key}: {value:.4f}")
                else:
                    print(f"{key}: {value}")

        finally:
            del pipe
            gc.collect()

            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass


if __name__ == "__main__":
    main()