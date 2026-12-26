"""Tests de l'API FastAPI et du filtre de contenu (sans telecharger le modele)."""
from __future__ import annotations

import base64
import io
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import api.main as api_main
from src import pipeline as sd_pipeline


class _FakeManager:
    def __init__(self, nsfw: bool = False) -> None:
        self.enable_safety_checker = True
        self.loaded_configs = ["baseline_cpu"]
        self._nsfw = nsfw

    def generate(self, prompt, config_name, steps=None, seed=42, guidance_scale=None):
        if config_name == "inconnue":
            raise FileNotFoundError("Configuration introuvable : 'inconnue'")
        img = Image.new("RGB", (64, 64), color=(100, 150, 200))
        return {
            "image": img,
            "config": config_name,
            "prompt": prompt,
            "seed": seed,
            "steps": steps or 25,
            "guidance_scale": guidance_scale if guidance_scale is not None else 7.5,
            "device": "cpu",
            "dtype_effective": "float32",
            "latency_s": 0.42,
            "peak_memory_gb": 1.23,
            "memory_unit": "RAM",
            "safety_checker_enabled": True,
            "nsfw_content_detected": self._nsfw,
            "warnings": [],
        }


def test_health():
    with patch.object(api_main, "manager", _FakeManager()):
        client = TestClient(api_main.app)
        resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["safety_checker_enabled"] is True


def test_list_configs():
    client = TestClient(api_main.app)
    resp = client.get("/configs")
    assert resp.status_code == 200
    names = {item["name"] for item in resp.json()["configs"]}
    for expected in ("baseline", "baseline_25", "fp16", "sdpa", "fast_scheduler",
                     "compile", "int8", "lcm", "combined"):
        assert expected in names


def test_generate_success_and_safety_flag():
    with patch.object(api_main, "manager", _FakeManager(nsfw=False)):
        client = TestClient(api_main.app)
        resp = client.post("/generate", json={"prompt": "A serene lake", "config": "baseline_cpu"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["safety_checker_enabled"] is True
    assert data["nsfw_content_detected"] is False
    raw = base64.b64decode(data["image_base64"])
    img = Image.open(io.BytesIO(raw))
    assert img.size == (64, 64)


def test_generate_nsfw_flag_propagated():
    with patch.object(api_main, "manager", _FakeManager(nsfw=True)):
        client = TestClient(api_main.app)
        resp = client.post("/generate", json={"prompt": "Test", "config": "baseline_cpu"})
    assert resp.status_code == 200
    assert resp.json()["nsfw_content_detected"] is True


def test_generate_unknown_config():
    with patch.object(api_main, "manager", _FakeManager()):
        client = TestClient(api_main.app)
        resp = client.post("/generate", json={"prompt": "A cat", "config": "inconnue"})
    assert resp.status_code == 404


def test_generate_blank_prompt():
    with patch.object(api_main, "manager", _FakeManager()):
        client = TestClient(api_main.app)
        resp = client.post("/generate", json={"prompt": "   ", "config": "baseline_cpu"})
    assert resp.status_code == 422


def test_load_pipeline_safety_checker_toggle():
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    captured_kwargs = []

    class _FakePipe:
        def __init__(self):
            self.unet = SimpleNamespace(set_attn_processor=lambda _: None)
            self.vae = SimpleNamespace(set_attn_processor=lambda _: None)
            self.text_encoder = SimpleNamespace(to=lambda _: None)
            self.safety_checker = object()

        def to(self, _):
            return self

        def set_progress_bar_config(self, **_):
            pass

    def _fake_from_pretrained(_model_id, **kwargs):
        captured_kwargs.append(kwargs)
        return _FakePipe()

    from src.utils import ROOT, load_config
    cfg = load_config(ROOT / "configs" / "baseline_cpu.yaml")

    with patch("diffusers.StableDiffusionPipeline.from_pretrained", side_effect=_fake_from_pretrained):
        sd_pipeline.load_pipeline(cfg, enable_safety_checker=False)
        sd_pipeline.load_pipeline(cfg, enable_safety_checker=True)

    assert captured_kwargs[0]["safety_checker"] is None
    assert captured_kwargs[0]["requires_safety_checker"] is False
    assert "safety_checker" not in captured_kwargs[1]
    assert "requires_safety_checker" not in captured_kwargs[1]
