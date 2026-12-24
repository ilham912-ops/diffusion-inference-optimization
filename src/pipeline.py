
"""Chargement du pipeline de diffusion et application des optimisations."""

from __future__ import annotations

from src.utils import get_device


def _set_scheduler(pipe, name: str) -> None:
    """Configure le scheduler du pipeline."""
    if name == "default":
        return

    from diffusers import (
        DPMSolverMultistepScheduler,
        EulerAncestralDiscreteScheduler,
        LCMScheduler,
        UniPCMultistepScheduler,
    )

    schedulers = {
        "dpmpp_2m": DPMSolverMultistepScheduler,
        "unipc": UniPCMultistepScheduler,
        "euler_a": EulerAncestralDiscreteScheduler,
        "lcm": LCMScheduler,
    }

    if name not in schedulers:
        raise ValueError(f"Scheduler inconnu : {name}")

    pipe.scheduler = schedulers[name].from_config(
        pipe.scheduler.config
    )


def _set_attention(pipe, mode: str) -> None:
    """Configure le mécanisme d'attention."""
    from diffusers.models.attention_processor import (
        AttnProcessor,
        AttnProcessor2_0,
    )

    if mode == "default":
        processor = AttnProcessor()
        pipe.unet.set_attn_processor(processor)
        pipe.vae.set_attn_processor(AttnProcessor())

    elif mode == "sdpa":
        processor = AttnProcessor2_0()
        pipe.unet.set_attn_processor(processor)
        pipe.vae.set_attn_processor(AttnProcessor2_0())

    elif mode == "xformers":
        pipe.enable_xformers_memory_efficient_attention()

    elif mode == "slicing":
        pipe.unet.set_attn_processor(AttnProcessor())
        pipe.enable_attention_slicing()

    else:
        raise ValueError(f"Mode d'attention inconnu : {mode}")


def load_pipeline(cfg: dict):
    """Construit le pipeline décrit par la configuration."""
    import torch
    from diffusers import StableDiffusionPipeline

    device = get_device(cfg["device"])
    device = str(device)

    dtype_name = cfg["dtype"]

    if not hasattr(torch, dtype_name):
        raise ValueError(f"Type PyTorch inconnu : {dtype_name}")

    dtype = getattr(torch, dtype_name)

    if device == "cpu" and dtype == torch.float16:
        raise ValueError(
            "float16 n'est pas supporté sur CPU. "
            "Utiliser float32 ou un GPU compatible."
        )

    if cfg["quantization"] != "none":
        raise NotImplementedError(
            "Quantification : à implémenter."
        )

    pipe = StableDiffusionPipeline.from_pretrained(
        cfg["model"],
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )

    _set_scheduler(pipe, cfg["scheduler"])

    if cfg["lora"] != "none":
        pipe.load_lora_weights(cfg["lora"])
        pipe.fuse_lora()

    if cfg["cpu_offload"]:
        if device == "cpu":
            raise ValueError(
                "cpu_offload nécessite un GPU CUDA."
            )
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


def generate(
    pipe,
    prompt: str,
    cfg: dict,
    seed: int,
):
    """Génère une image de façon reproductible."""
    import torch

    device = str(get_device(cfg["device"]))

    generator = torch.Generator(
        device=device
    ).manual_seed(seed)

    with torch.inference_mode():
        result = pipe(
            prompt,
            num_inference_steps=cfg["steps"],
            guidance_scale=cfg["guidance_scale"],
            height=cfg["height"],
            width=cfg["width"],
            generator=generator,
        )

    return result.images[0]
