"""Verifie l'environnement : Python, librairies, GPU, configs, prompts."""
import importlib
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import ROOT, load_config, load_prompts

print(f"Python {platform.python_version()} sur {platform.system()}")
for lib in ["torch", "diffusers", "transformers", "mlflow", "gradio", "fastapi", "lpips"]:
    try:
        m = importlib.import_module(lib)
        print(f"[ok] {lib} {getattr(m, '__version__', '')}")
    except ImportError:
        print(f"[manquant] {lib}")

try:
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU : {p.name}, {p.total_memory / 1e9:.1f} Go VRAM")
    else:
        print("Pas de GPU : utiliser configs/baseline_cpu.yaml")
except ImportError:
    pass

cfgs = sorted((ROOT / "configs").glob("*.yaml"))
for c in cfgs:
    load_config(c)
print(f"[ok] {len(cfgs)} configs valides, {len(load_prompts())} prompts")
