
"""Métriques de qualité des images générées."""

from __future__ import annotations

import numpy as np


def ssim_score(img, ref) -> float:
    """Calcule la similarité structurelle entre deux images."""
    from skimage.metrics import structural_similarity

    image_a = np.asarray(img.convert("RGB"))
    image_b = np.asarray(ref.convert("RGB"))

    if image_a.shape != image_b.shape:
        raise ValueError(
            "Les deux images doivent avoir la même taille."
        )

    return float(
        structural_similarity(
            image_a,
            image_b,
            channel_axis=2,
            data_range=255,
        )
    )


def clip_score(images, prompts) -> float:
    """
    Calcule une similarité cosinus image-texte moyenne,
    multipliée par 100.
    """
    import torch
    from transformers import CLIPModel, CLIPProcessor

    if len(images) != len(prompts):
        raise ValueError(
            "Le nombre d'images et de prompts doit correspondre."
        )

    model_name = "openai/clip-vit-base-patch32"

    model = CLIPModel.from_pretrained(model_name).eval()
    processor = CLIPProcessor.from_pretrained(model_name)

    scores = []

    try:
        with torch.inference_mode():
            for image, prompt in zip(
                images,
                prompts,
                strict=True,
            ):
                inputs = processor(
                    text=[prompt],
                    images=image.convert("RGB"),
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )

                outputs = model(**inputs)

                similarity = torch.nn.functional.cosine_similarity(
                    outputs.image_embeds,
                    outputs.text_embeds,
                )

                scores.append(
                    max(similarity.item(), 0.0) * 100
                )

    finally:
        del model

    return float(np.mean(scores))


def lpips_score(images, refs) -> float:
    """Calcule la distance perceptuelle moyenne à la référence."""
    import lpips
    import torch

    if len(images) != len(refs):
        raise ValueError(
            "Le nombre d'images et de références doit correspondre."
        )

    model = lpips.LPIPS(
        net="alex",
        verbose=False,
    ).eval()

    def to_tensor(image):
        array = np.asarray(
            image.convert("RGB"),
            dtype=np.float32,
        ) / 127.5 - 1.0

        return (
            torch.from_numpy(array)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )

    scores = []

    try:
        with torch.inference_mode():
            for image, ref in zip(
                images,
                refs,
                strict=True,
            ):
                score = model(
                    to_tensor(image),
                    to_tensor(ref),
                )

                scores.append(score.item())

    finally:
        del model

    return float(np.mean(scores))


def evaluate_images(
    images,
    prompts,
    refs=None,
) -> dict:
    """Évalue la qualité des images générées."""

    if len(images) != len(prompts):
        raise ValueError(
            "Le nombre d'images et de prompts doit correspondre."
        )

    result = {
        "clip_score": clip_score(images, prompts),
    }

    if refs is not None:
        if len(images) != len(refs):
            raise ValueError(
                "Le nombre d'images et de références doit correspondre."
            )

        result["lpips"] = lpips_score(images, refs)

        result["ssim"] = float(
            np.mean([
                ssim_score(image, ref)
                for image, ref in zip(
                    images,
                    refs,
                    strict=True,
                )
            ])
        )

    return result
