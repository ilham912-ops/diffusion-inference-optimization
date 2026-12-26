"""Chargement du pipeline de diffusion et application des optimisations.

Point methodologique important : avec PyTorch 2, `diffusers` utilise deja SDPA
par defaut (AttnProcessor2_0). Pour que la baseline soit une vraie reference,
`attention: default` force l'attention classique (AttnProcessor) ; seul
`attention: sdpa` active SDPA. Sinon l'experience SDPA ne montrerait aucun gain.
"""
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
    pipe.scheduler = schedulers[name].from_config(pipe.scheduler.config)


def _set_attention(pipe, mode: str) -> None:
    """Configure le mecanisme d'attention."""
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
    else:
        raise ValueError(f"Mode d'attention inconnu : {mode}")


def _load_int8_unet(model_id: str, dtype):
    """Charge un UNet quantifie en int8 (bitsandbytes) sur CUDA."""
    from diffusers import BitsAndBytesConfig, UNet2DConditionModel

    try:
        import bitsandbytes  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Le paquet 'bitsandbytes' est requis pour quantization: int8 sur GPU "
            "(pip install bitsandbytes)."
        ) from exc

    bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
    return UNet2DConditionModel.from_pretrained(
        model_id,
        subfolder="unet",
        quantization_config=bnb_cfg,
        torch_dtype=dtype,
    )


def load_pipeline(cfg: dict, enable_safety_checker: bool = False):
    """Construit le pipeline decrit par la configuration.

    `enable_safety_checker` reste False par defaut pour ne pas biaiser les
    benchmarks (etape 4), et doit etre active (True) pour l'API et Gradio (etape 5).
    """
    import torch
    from diffusers import StableDiffusionPipeline

    device = str(get_device(cfg["device"]))
    dtype_name = cfg["dtype"]
    if not hasattr(torch, dtype_name):
        raise ValueError(f"Type PyTorch inconnu : {dtype_name}")
    dtype = getattr(torch, dtype_name)

    quant = cfg["quantization"]
    if device == "cpu" and dtype == torch.float16:
        raise ValueError("float16 n'est pas supporte sur CPU : utiliser float32 ou bfloat16")
    if quant not in {"none", "int8"}:
        raise ValueError(f"Quantification non supportee : '{quant}' (attendu : 'none' ou 'int8')")

    extra_kwargs = {}
    if quant == "int8" and device == "cuda":
        extra_kwargs["unet"] = _load_int8_unet(cfg["model"], dtype)
    if not enable_safety_checker:
        extra_kwargs["safety_checker"] = None
        extra_kwargs["requires_safety_checker"] = False

    pipe = StableDiffusionPipeline.from_pretrained(
        cfg["model"],
        torch_dtype=dtype,
        **extra_kwargs,
    )
    _set_scheduler(pipe, cfg["scheduler"])
    if cfg["lora"] != "none":
        pipe.load_lora_weights(cfg["lora"])
        pipe.fuse_lora()

    if quant == "int8" and device == "cuda":
        # Un UNet quantifie via bitsandbytes est deja place sur GPU : ne pas appeler pipe.to(device).
        pipe.text_encoder.to(device)
        pipe.vae.to(device)
        if pipe.safety_checker is not None:
            pipe.safety_checker.to(device)
    elif cfg["cpu_offload"]:
        if device == "cpu":
            raise ValueError("cpu_offload necessite un GPU CUDA.")
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)

    _set_attention(pipe, cfg["attention"])
    if quant == "int8" and device == "cpu":
        pipe.unet = torch.ao.quantization.quantize_dynamic(
            pipe.unet, {torch.nn.Linear}, dtype=torch.qint8
        )
    if cfg["vae_slicing"]:
        pipe.enable_vae_slicing()
    if cfg["compile"]:
        pipe.unet = torch.compile(pipe.unet)

    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate_with_safety(pipe, prompt: str, cfg: dict, seed: int):
    """Genere une image et retourne `(image, nsfw_content_detected)`."""
    import torch

    device = str(get_device(cfg["device"]))
    gen_device = "cuda" if device.startswith("cuda") else "cpu"
    generator = torch.Generator(device=gen_device).manual_seed(seed)

    with torch.inference_mode():
        out = pipe(
            prompt,
            num_inference_steps=cfg["steps"],
            guidance_scale=cfg["guidance_scale"],
            height=cfg["height"],
            width=cfg["width"],
            generator=generator,
        )

    nsfw_flags = getattr(out, "nsfw_content_detected", None)
    nsfw_detected = bool(nsfw_flags and nsfw_flags[0])
    return out.images[0], nsfw_detected


def generate(pipe, prompt: str, cfg: dict, seed: int):
    """Genere une image de facon reproductible (meme seed = meme bruit initial)."""
    img, _ = generate_with_safety(pipe, prompt, cfg, seed)
    return img
