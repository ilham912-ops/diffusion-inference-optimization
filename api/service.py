"""Service d'inference partage entre l'API FastAPI et l'interface Gradio.

Point cle (etape 5) : `safety_checker` est active par defaut pour la demo
(`ENABLE_SAFETY_CHECKER=1`), contrairement aux benchmarks (etape 4).
"""
from __future__ import annotations

import gc
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from src.benchmark import peak_ram_gb
from src.pipeline import generate_with_safety, load_pipeline
from src.utils import ROOT, get_device, load_config

CONFIGS_DIR = ROOT / "configs"


def env_flag(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def list_configs() -> list[dict[str, Any]]:
    """Retourne les metadonnees des configurations YAML disponibles."""
    items = []
    for path in sorted(CONFIGS_DIR.glob("*.yaml")):
        cfg = load_config(path)
        items.append({
            "name": cfg["name"],
            "dtype": cfg["dtype"],
            "steps": cfg["steps"],
            "scheduler": cfg["scheduler"],
            "attention": cfg["attention"],
            "guidance_scale": cfg["guidance_scale"],
            "height": cfg["height"],
            "width": cfg["width"],
            "compile": cfg["compile"],
            "quantization": cfg["quantization"],
            "lora": cfg["lora"],
        })
    return items


def resolve_config(
    config_name: str,
    device_override: str | None = None,
    steps: int | None = None,
    guidance_scale: float | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Charge une config YAML et applique les ajustements d'execution pour la demo."""
    path = CONFIGS_DIR / f"{config_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Configuration introuvable : '{config_name}'")

    cfg = load_config(path)
    warnings: list[str] = []

    requested_device = device_override or os.getenv("DEFAULT_DEVICE", "auto")
    if requested_device != "auto":
        cfg["device"] = requested_device

    device = get_device(cfg["device"])
    if device == "cpu" and cfg["dtype"] == "float16":
        cfg["dtype"] = "float32"
        warnings.append("float16 non supporte sur CPU : bascule automatique en float32.")

    if steps is not None:
        cfg["steps"] = steps
    if guidance_scale is not None:
        cfg["guidance_scale"] = guidance_scale

    return cfg, warnings


class PipelineManager:
    """Charge, met en cache (LRU) et execute les pipelines de diffusion."""

    def __init__(
        self,
        enable_safety_checker: bool | None = None,
        max_cached: int | None = None,
    ) -> None:
        self.enable_safety_checker = (
            env_flag("ENABLE_SAFETY_CHECKER", True)
            if enable_safety_checker is None
            else enable_safety_checker
        )
        self.max_cached = max_cached or int(os.getenv("MAX_CACHED_PIPELINES", "2"))
        self._cache: OrderedDict[tuple[str, str, bool], Any] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def loaded_configs(self) -> list[str]:
        return [name for name, _, _ in self._cache]

    def _evict_if_needed(self) -> None:
        while len(self._cache) >= self.max_cached and self._cache:
            _, old_pipe = self._cache.popitem(last=False)
            del old_pipe
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def get_pipeline(self, cfg: dict[str, Any]):
        device = get_device(cfg["device"])
        key = (cfg["name"], f"{device}:{cfg['dtype']}", self.enable_safety_checker)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        self._evict_if_needed()
        pipe = load_pipeline(cfg, enable_safety_checker=self.enable_safety_checker)
        self._cache[key] = pipe
        return pipe

    def generate(
        self,
        prompt: str,
        config_name: str,
        steps: int | None = None,
        seed: int = 42,
        guidance_scale: float | None = None,
        device_override: str | None = None,
    ) -> dict[str, Any]:
        """Genere une image et retourne l'image PIL ainsi que les mesures."""
        cfg, warnings = resolve_config(
            config_name,
            device_override=device_override,
            steps=steps,
            guidance_scale=guidance_scale,
        )
        device = get_device(cfg["device"])
        cuda = device == "cuda"

        with self._lock:
            pipe = self.get_pipeline(cfg)

            if cuda:
                import torch
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            t0 = time.perf_counter()
            image, nsfw_detected = generate_with_safety(pipe, prompt, cfg, seed=seed)
            if cuda:
                import torch
                torch.cuda.synchronize()
                peak_mem = torch.cuda.max_memory_allocated() / 1e9
                mem_unit = "VRAM"
            else:
                peak_mem = peak_ram_gb()
                mem_unit = "RAM"
            latency_s = time.perf_counter() - t0

        return {
            "image": image,
            "config": cfg["name"],
            "prompt": prompt,
            "seed": seed,
            "steps": cfg["steps"],
            "guidance_scale": cfg["guidance_scale"],
            "device": device,
            "dtype_effective": cfg["dtype"],
            "latency_s": latency_s,
            "peak_memory_gb": peak_mem,
            "memory_unit": mem_unit,
            "safety_checker_enabled": self.enable_safety_checker,
            "nsfw_content_detected": nsfw_detected,
            "warnings": warnings,
        }


def config_path(config_name: str) -> Path:
    return CONFIGS_DIR / f"{config_name}.yaml"
