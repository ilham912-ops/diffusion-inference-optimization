"""Interface web Gradio pour tester et comparer les configurations (etape 5).

Le filtre de contenu (`safety_checker`) est active par defaut pour la demo
via `api.service.PipelineManager` (`ENABLE_SAFETY_CHECKER=1`).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr

from api.service import PipelineManager, list_configs
from src.utils import get_device, load_prompts

manager = PipelineManager()


def _config_choices() -> list[str]:
    return [item["name"] for item in list_configs()]


def _format_metrics(res: dict) -> str:
    safety = "filtré (NSFW détecté)" if res["nsfw_content_detected"] else "OK"
    if not res["safety_checker_enabled"]:
        safety = "désactivé"
    lines = [
        f"**Config :** `{res['config']}` | **Device :** `{res['device']}` (`{res['dtype_effective']}`)",
        f"**Steps :** {res['steps']} | **Guidance :** {res['guidance_scale']} | **Seed :** {res['seed']}",
        f"**Latence :** {res['latency_s']:.2f} s | **Pic {res['memory_unit']} :** {res['peak_memory_gb']:.2f} Go",
        f"**Filtre contenu :** {safety}",
    ]
    for w in res["warnings"]:
        lines.append(f"⚠️ {w}")
    return "\n\n".join(lines)


def generate_single(prompt: str, config_name: str, steps: int, seed: int):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Veuillez saisir un prompt.")
    res = manager.generate(
        prompt=prompt,
        config_name=config_name,
        steps=int(steps) if steps and steps > 0 else None,
        seed=int(seed),
    )
    return res["image"], _format_metrics(res)


def generate_compare(prompt: str, config_a: str, config_b: str, seed: int):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Veuillez saisir un prompt.")
    res_a = manager.generate(prompt=prompt, config_name=config_a, seed=int(seed))
    res_b = manager.generate(prompt=prompt, config_name=config_b, seed=int(seed))

    speedup = res_a["latency_s"] / res_b["latency_s"] if res_b["latency_s"] > 0 else float("nan")
    mem_diff = res_b["peak_memory_gb"] - res_a["peak_memory_gb"]
    summary = (
        f"### Comparaison `{config_a}` vs `{config_b}`\n\n"
        f"- **Gain vitesse ({config_b} vs {config_a}) :** **{speedup:.2f}×** "
        f"({res_a['latency_s']:.2f} s → {res_b['latency_s']:.2f} s)\n"
        f"- **Écart mémoire :** {mem_diff:+.2f} Go "
        f"({res_a['peak_memory_gb']:.2f} Go → {res_b['peak_memory_gb']:.2f} Go)"
    )
    return res_a["image"], _format_metrics(res_a), res_b["image"], _format_metrics(res_b), summary


def build_ui() -> gr.Blocks:
    choices = _config_choices()
    device = get_device("auto")
    default_a = "baseline" if device == "cuda" else "baseline_cpu"
    default_b = "combined" if device == "cuda" else "fast_scheduler"
    if default_a not in choices:
        default_a = choices[0]
    if default_b not in choices:
        default_b = choices[0]

    example_prompts = load_prompts(n=4)
    safety_label = "activé" if manager.enable_safety_checker else "désactivé"

    with gr.Blocks(title="Diffusion Inference Optimization") as demo:
        gr.Markdown(
            "# Stable Diffusion 1.5 — Optimisation de l'inférence\n"
            f"Démo interactive • **Device détecté :** `{device}` • "
            f"**Filtre de contenu (`safety_checker`) :** `{safety_label}`"
        )

        with gr.Tab("Génération simple"):
            with gr.Row():
                with gr.Column(scale=1):
                    prompt = gr.Textbox(
                        label="Prompt",
                        value=example_prompts[0],
                        lines=3,
                        placeholder="Décrivez l'image à générer...",
                    )
                    config_dd = gr.Dropdown(
                        label="Configuration",
                        choices=choices,
                        value=default_b,
                    )
                    steps_sl = gr.Slider(
                        label="Steps (0 = valeur par défaut de la config)",
                        minimum=0,
                        maximum=60,
                        step=1,
                        value=0,
                    )
                    seed_num = gr.Number(label="Seed", value=42, precision=0)
                    btn = gr.Button("Générer", variant="primary")
                    gr.Examples(examples=[[p] for p in example_prompts], inputs=[prompt])
                with gr.Column(scale=1):
                    img_out = gr.Image(label="Image générée", type="pil")
                    metrics_out = gr.Markdown()

            btn.click(
                fn=generate_single,
                inputs=[prompt, config_dd, steps_sl, seed_num],
                outputs=[img_out, metrics_out],
            )

        with gr.Tab("Comparaison côte à côte"):
            with gr.Row():
                cmp_prompt = gr.Textbox(
                    label="Prompt (identique pour les deux configs)",
                    value=example_prompts[1],
                    lines=2,
                    scale=3,
                )
                cmp_seed = gr.Number(label="Seed partagée", value=42, precision=0, scale=1)
            with gr.Row():
                cfg_a = gr.Dropdown(label="Configuration A (référence)", choices=choices, value=default_a)
                cfg_b = gr.Dropdown(label="Configuration B (optimisée)", choices=choices, value=default_b)
            cmp_btn = gr.Button("Comparer", variant="primary")
            cmp_summary = gr.Markdown()
            with gr.Row():
                with gr.Column():
                    img_a = gr.Image(label="Résultat A", type="pil")
                    met_a = gr.Markdown()
                with gr.Column():
                    img_b = gr.Image(label="Résultat B", type="pil")
                    met_b = gr.Markdown()

            cmp_btn.click(
                fn=generate_compare,
                inputs=[cmp_prompt, cfg_a, cfg_b, cmp_seed],
                outputs=[img_a, met_a, img_b, met_b, cmp_summary],
            )

    return demo


def main() -> None:
    host = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")
    port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    demo = build_ui()
    demo.launch(server_name=host, server_port=port)


if __name__ == "__main__":
    main()
