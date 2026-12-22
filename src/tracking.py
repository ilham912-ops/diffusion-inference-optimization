"""Metriques de qualite : CLIP score, LPIPS, SSIM (calculees sur CPU pour ne pas fausser la VRAM)."""
from __future__ import annotations

import numpy as np


def ssim_score(img, ref) -> float:
    """Similarite structurelle entre deux images PIL de meme taille (1 = identiques)."""
    from skimage.metrics import structural_similarity
    a, b = np.asarray(img.convert("RGB")), np.asarray(ref.convert("RGB"))
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def clip_score(images, prompts) -> float:
    """100 x similarite cosinus image/texte, moyenne sur toutes les images."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(name).eval()
    processor = CLIPProcessor.from_pretrained(name)
    scores = []
    with torch.no_grad():
        for img, prompt in zip(images, prompts, strict=True):
            inputs = processor(text=[prompt], images=img, return_tensors="pt",
                               padding=True, truncation=True)
            out = model(**inputs)
            sim = torch.nn.functional.cosine_similarity(out.image_embeds, out.text_embeds)
            scores.append(100 * max(sim.item(), 0.0))
    return float(np.mean(scores))


def lpips_score(images, refs) -> float:
    """Distance perceptuelle moyenne a la baseline (0 = identiques)."""
    import lpips
    import torch

    model = lpips.LPIPS(net="alex", verbose=False).eval()

    def to_tensor(im):
        a = np.array(im.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        return float(np.mean([model(to_tensor(a), to_tensor(b)).item()
                              for a, b in zip(images, refs, strict=True)]))


def evaluate_images(images, prompts, refs=None) -> dict:
    """CLIP score toujours ; LPIPS et SSIM seulement si des images de reference sont donnees."""
    result = {"clip_score": clip_score(images, prompts)}
    if refs:
        result["lpips"] = lpips_score(images, refs)
        result["ssim"] = float(np.mean([ssim_score(a, b) for a, b in zip(images, refs, strict=True)]))
    return result