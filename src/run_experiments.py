"""Execute une ou plusieurs configurations et ajoute les resultats a results/metrics.csv.

Exemple : python -m src.run_experiments --configs configs/baseline.yaml --n-prompts 10
(Le suivi MLflow sera ajoute a l'etape 3.)
"""
from __future__ import annotations

import argparse
import csv
import gc
from datetime import datetime
from pathlib import Path

from src.benchmark import run_benchmark
from src.pipeline import load_pipeline
from src.utils import ROOT, load_config, load_prompts

FIELDS = ["timestamp", "config", "n_images", "latency_mean_s", "latency_p95_s", "latency_std_s",
          "throughput_img_s", "peak_vram_gb", "peak_ram_gb"]


def append_row(csv_path: str | Path, result: dict) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), **result}
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--n-prompts", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.out)

    for path in args.configs:
        cfg = load_config(path)
        if args.n_prompts:
            cfg["n_prompts"] = args.n_prompts
        print(f"=== {cfg['name']} ({cfg['n_prompts']} prompts) ===")
        pipe = load_pipeline(cfg)
        result, _ = run_benchmark(pipe, cfg, load_prompts(n=cfg["n_prompts"]), save_dir=out / "images")
        append_row(out / "metrics.csv", result)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in result.items()})
        del pipe
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass


if __name__ == "__main__":
    main()
