"""API FastAPI pour la generation d'images et le suivi de performance (etape 5)."""
from __future__ import annotations

import base64
import io

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from api.service import PipelineManager, list_configs
from src.utils import get_device

app = FastAPI(
    title="Diffusion Inference Optimization API",
    description=(
        "API REST de generation Text-to-Image (Stable Diffusion 1.5) permettant "
        "de comparer les configurations optimisees avec filtre de contenu active."
    ),
    version="1.0.0",
)

manager = PipelineManager()


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000, description="Description textuelle")
    config: str = Field("baseline_cpu", description="Nom de configuration YAML (sans .yaml)")
    steps: int | None = Field(None, ge=1, le=100, description="Nombre de steps (optionnel)")
    seed: int = Field(42, ge=0, description="Graine pour la reproductibilite")
    guidance_scale: float | None = Field(None, ge=0.0, le=20.0, description="Guidance scale (CFG)")


class GenerateResponse(BaseModel):
    config: str
    prompt: str
    seed: int
    steps: int
    guidance_scale: float
    device: str
    dtype_effective: str
    latency_s: float
    peak_memory_gb: float
    memory_unit: str
    safety_checker_enabled: bool
    nsfw_content_detected: bool
    warnings: list[str]
    image_base64: str


def _encode_png_base64(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/health")
def health() -> dict:
    """Verifie que l'API est operationnelle et indique l'etat du filtre de contenu."""
    return {
        "status": "ok",
        "device": get_device("auto"),
        "loaded_configs": manager.loaded_configs,
        "safety_checker_enabled": manager.enable_safety_checker,
    }


@app.get("/configs")
def configs() -> dict:
    """Liste les configurations d'inference disponibles."""
    return {"configs": list_configs()}


@app.post("/generate", response_model=GenerateResponse)
def generate_image(req: GenerateRequest) -> GenerateResponse:
    """Genere une image pour un prompt et une configuration donnes."""
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="Le prompt ne peut pas etre vide.")

    try:
        out = manager.generate(
            prompt=prompt,
            config_name=req.config,
            steps=req.steps,
            seed=req.seed,
            guidance_scale=req.guidance_scale,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, ImportError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Erreur d'inference : {exc}") from exc

    image = out.pop("image")
    return GenerateResponse(**out, image_base64=_encode_png_base64(image))
