"""Fonctions utilitaires : configuration, prompts, graines, device."""
from __future__ import annotations

import json
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_KEYS = {
    "name", "model", "device", "dtype", "steps", "scheduler", "guidance_scale",
    "height", "width", "attention", "compile", "quantization", "lora",
    "vae_slicing", "cpu_offload", "seed_base", "n_prompts", "warmup_runs",
}
VALID_DTYPES = {"float32", "float16", "bfloat16"}
VALID_SCHEDULERS = {"default", "dpmpp_2m", "unipc", "euler_a", "lcm"}
VALID_ATTENTION = {"default", "sdpa", "xformers", "slicing"}


def load_config(path: str | Path) -> dict:
    """Charge et valide un fichier de configuration YAML."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    missing = REQUIRED_KEYS - set(cfg)
    if missing:
        raise ValueError(f"{path}: cles manquantes {sorted(missing)}")
    if cfg["dtype"] not in VALID_DTYPES:
        raise ValueError(f"{path}: dtype invalide '{cfg['dtype']}'")
    if cfg["scheduler"] not in VALID_SCHEDULERS:
        raise ValueError(f"{path}: scheduler invalide '{cfg['scheduler']}'")
    if cfg["attention"] not in VALID_ATTENTION:
        raise ValueError(f"{path}: attention invalide '{cfg['attention']}'")
    if cfg["steps"] < 1:
        raise ValueError(f"{path}: steps doit etre >= 1")
    return cfg


def load_prompts(path: str | Path | None = None, n: int | None = None) -> list[str]:
    """Retourne la liste des prompts (les n premiers si n est donne)."""
    path = Path(path) if path else ROOT / "prompts" / "prompts.json"
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    prompts = [it["prompt"] for it in items]
    return prompts[:n] if n else prompts


def set_seed(seed: int) -> None:
    """Fixe les graines pour la reproductibilite."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(requested: str = "auto") -> str:
    """Resout le device : 'auto' choisit cuda si disponible, sinon cpu."""
    if requested != "auto":
        return requested
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def percentile(values: list[float], q: float) -> float:
    """Percentile q (0-100) avec interpolation lineaire, sans dependance."""
    if not values:
        raise ValueError("liste vide")
    s = sorted(values)
    k = (len(s) - 1) * q / 100
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)
