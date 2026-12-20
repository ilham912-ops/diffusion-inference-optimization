"""Chargement du pipeline de diffusion et application des optimisations.

Point methodologique important : avec PyTorch 2, `diffusers` utilise deja SDPA
par defaut (AttnProcessor2_0). Pour que la baseline soit une vraie reference,
`attention: default` force l'attention classique (AttnProcessor) ; seul
`attention: sdpa` active SDPA. Sinon l'experience SDPA ne montrerait aucun gain.
"""
from __future__ import annotations

from src.utils import get_device


def _set_scheduler(pipe, name: str) -> None:
    if name == "default":
        return
    from diffusers import (
        DPMSolverMultistepScheduler,
        EulerAncestralDiscreteScheduler,
        LCMScheduler,
        UniPCMultistepScheduler,
    )
    classes = {
        "dpmpp_2m": DPMSolverMultistepScheduler,
        "unipc": UniPCMultistepScheduler,
        "euler_a": EulerAncestralDiscreteScheduler,
        "lcm": LCMScheduler,
    }
    pipe.scheduler = classes[name].from_config(pipe.scheduler.config)


def _set_attention(pipe, mode: str) -> None:
    from diffusers.models.attention_processor import AttnProcessor, AttnProcessor2_0
    if mode == "default":
        pipe.unet.set_attn_processor(AttnProcessor())
        pipe.vae.set_attn_processor(AttnProcessor())
    elif mode == "sdpa":
        pipe.unet.set_attn_processor(AttnProcessor2_0())
        pipe.vae.set_attn_processor(AttnProcessor2_0())
    elif mode == "xformers":
        pipe.enable_xformers_memory_efficient_attention()
    elif mode == "slicing":
        pipe.unet.set_attn_processor(AttnProcessor())
        pipe.enable_attention_slicing()


def load_pipeline(cfg: dict):
    """Construit le pipeline decrit par la configuration."""
    import torch
    from diffusers import StableDiffusionPipeline

    device = get_device(cfg["device"])
    dtype = getattr(torch, cfg["dtype"])
    if device == "cpu" and cfg["dtype"] == "float16":
        raise ValueError("float16 n'est pas supporte sur CPU : utiliser float32 ou bfloat16")
    if cfg["quantization"] != "none":
        raise NotImplementedError("Quantification : a implementer a l'etape 4")

    pipe = StableDiffusionPipeline.from_pretrained(
        cfg["model"], torch_dtype=dtype, safety_checker=None, requires_safety_checker=False
    )
    _set_scheduler(pipe, cfg["scheduler"])
    if cfg["lora"] != "none":
        pipe.load_lora_weights(cfg["lora"])
        pipe.fuse_lora()

    if cfg["cpu_offload"]:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)

    _set_attention(pipe, cfg["attention"])
    if cfg["vae_slicing"]:
        pipe.enable_vae_slicing()
    if cfg["compile"]:
        pipe.unet = torch.compile(pipe.unet)

    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate(pipe, prompt: str, cfg: dict, seed: int):
    """Genere une image de facon reproductible (meme seed = meme bruit initial)."""
    import torch
    device = get_device(cfg["device"])
    gen = torch.Generator(device="cuda" if device == "cuda" else "cpu").manual_seed(seed)
    return pipe(
        prompt,
        num_inference_steps=cfg["steps"],
        guidance_scale=cfg["guidance_scale"],
        height=cfg["height"],
        width=cfg["width"],
        generator=gen,
    ).images[0]
