"""Etape 6 : generation des tableaux comparatifs, courbes et grilles d'images.

Execution :
    python -m src.analyze
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import ROOT

RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
IMAGES_DIR = RESULTS_DIR / "images"
PROMPTS_PATH = ROOT / "prompts" / "prompts.json"

ORDERED_CONFIGS = [
    "baseline",
    "int8",
    "compile",
    "sdpa",
    "int8_fp16",
    "baseline_25",
    "fast_scheduler",
    "fp16",
    "combined_no_compile",
    "combined",
    "lcm",
]


def load_results() -> pd.DataFrame:
    df = pd.read_csv(RESULTS_DIR / "comparaison.csv")
    df = df.sort_values("latency_mean_s", ascending=False).reset_index(drop=True)
    return df


def compute_pareto_front(df: pd.DataFrame, x_col: str, y_col: str) -> pd.DataFrame:
    """Points non domines : minimiser x_col (latence), maximiser y_col (CLIP score)."""
    sub = df.dropna(subset=[x_col, y_col]).sort_values([x_col, y_col], ascending=[True, False])
    best_y = -np.inf
    keep = []
    for idx, row in sub.iterrows():
        if row[y_col] >= best_y:
            keep.append(idx)
            best_y = row[y_col]
    return df.loc[keep].sort_values(x_col)


def plot_pareto(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    pareto = compute_pareto_front(df, "latency_mean_s", "clip_score")
    pareto_names = set(pareto["config"])

    # Tailles proportionnelles a la VRAM
    vram = df["peak_vram_gb"].fillna(df["peak_vram_gb"].median())
    sizes = 90 + 55 * vram

    for _, row in df.iterrows():
        is_p = row["config"] in pareto_names
        color = "#d62728" if is_p else "#1f77b4"
        marker = "D" if is_p else "o"
        ax.scatter(
            row["latency_mean_s"],
            row["clip_score"],
            s=sizes.loc[row.name],
            c=color,
            marker=marker,
            alpha=0.88,
            edgecolors="white",
            linewidths=1.2,
            zorder=4 if is_p else 3,
        )

    ax.plot(
        pareto["latency_mean_s"],
        pareto["clip_score"],
        linestyle="--",
        color="#d62728",
        linewidth=1.6,
        alpha=0.8,
        label="Front de Pareto (latence min, CLIP max)",
        zorder=2,
    )

    # Decallages manuels pour eviter tout chevauchement d'etiquettes
    offsets = {
        "baseline": (-8, -18),
        "int8": (6, -15),
        "compile": (6, 9),
        "sdpa": (6, -15),
        "int8_fp16": (8, 8),
        "baseline_25": (8, 8),
        "fast_scheduler": (-12, -19),
        "fp16": (-36, 9),
        "combined_no_compile": (9, -15),
        "combined": (9, 8),
        "lcm": (9, -4),
    }
    for _, row in df.iterrows():
        dx, dy = offsets.get(row["config"], (6, 6))
        ax.annotate(
            f"{row['config']}\n({row['speedup_vs_baseline']:.1f}×)",
            (row["latency_mean_s"], row["clip_score"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if row["config"] in pareto_names else "normal",
            color="#222222",
        )

    ax.set_xlabel("Latence moyenne par image (s) — plus bas = mieux", fontsize=11)
    ax.set_ylabel("CLIP score (alignement texte-image) — plus haut = mieux", fontsize=11)
    ax.set_title(
        "Courbe de Pareto vitesse / qualité (Stable Diffusion 1.5, Tesla T4, N = 10 prompts)\n"
        "Taille des points proportionnelle au pic de VRAM",
        fontsize=12.5,
        pad=12,
    )
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.set_xlim(0, df["latency_mean_s"].max() * 1.15)
    ax.set_ylim(df["clip_score"].min() - 0.35, df["clip_score"].max() + 0.35)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_latency_vram(df: pd.DataFrame, out_path: Path) -> None:
    d = df.sort_values("latency_mean_s", ascending=True).reset_index(drop=True)
    y = np.arange(len(d))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)

    colors_lat = ["#2ca02c" if "combined" in c or c == "lcm" else "#1f77b4" for c in d["config"]]
    ax1.barh(y, d["latency_mean_s"], color=colors_lat, alpha=0.88, edgecolor="white")
    ax1.scatter(d["latency_p95_s"], y, color="#d62728", s=32, zorder=4, label="p95")
    for i, row in d.iterrows():
        ax1.text(
            row["latency_p95_s"] + 0.5,
            i,
            f"{row['latency_mean_s']:.2f} s ({row['speedup_vs_baseline']:.2f}×)",
            va="center",
            fontsize=8.5,
        )
    ax1.set_yticks(y)
    ax1.set_yticklabels(d["config"], fontsize=9.5)
    ax1.set_xlabel("Latence moyenne et p95 (s)")
    ax1.set_title("Latence par image (barres = moy., points = p95)")
    ax1.set_xlim(0, d["latency_p95_s"].max() * 1.28)
    ax1.grid(axis="x", linestyle=":", alpha=0.55)
    ax1.legend(loc="lower right")

    colors_mem = ["#ff7f0e" if v < 4.0 else "#7f7f7f" for v in d["peak_vram_gb"]]
    ax2.barh(y, d["peak_vram_gb"], color=colors_mem, alpha=0.88, edgecolor="white")
    for i, row in d.iterrows():
        ax2.text(
            row["peak_vram_gb"] + 0.1,
            i,
            f"{row['peak_vram_gb']:.2f} Go ({row['vram_delta_pct']:+.1f}%)",
            va="center",
            fontsize=8.5,
        )
    ax2.set_xlabel("Pic de VRAM (Go)")
    ax2.set_title("Consommation mémoire GPU (VRAM)")
    ax2.set_xlim(0, d["peak_vram_gb"].max() * 1.32)
    ax2.grid(axis="x", linestyle=":", alpha=0.55)

    fig.suptitle(
        "Comparaison latence et VRAM — Stable Diffusion 1.5 sur Tesla T4 (N = 10)",
        fontsize=13,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_image_grid(out_path: Path, configs: list[str], prompt_indices: list[int], thumb: int = 224) -> None:
    prompts_raw = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    prompts_by_id = {p["id"]: p for p in prompts_raw}

    header_h = 42
    label_w = 185
    pad = 6
    cols = len(configs)
    rows = len(prompt_indices)

    canvas_w = label_w + cols * (thumb + pad) + pad
    canvas_h = header_h + rows * (thumb + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    # En-tetes colonnes (configs)
    for c_idx, cfg_name in enumerate(configs):
        x = label_w + c_idx * (thumb + pad) + pad
        draw.rectangle([x, 4, x + thumb, header_h - 6], fill=(240, 244, 248))
        draw.text((x + 8, 14), cfg_name, fill=(20, 20, 20), font=font)

    # Lignes (prompts)
    for r_idx, p_id in enumerate(prompt_indices):
        y = header_h + r_idx * (thumb + pad) + pad
        info = prompts_by_id[p_id]
        snippet = info["prompt"][:65] + ("..." if len(info["prompt"]) > 65 else "")
        wrapped = [snippet[i:i + 24] for i in range(0, len(snippet), 24)]
        draw.text((10, y + 10), f"#{p_id} ({info['category']})", fill=(20, 70, 140), font=font)
        for li, line in enumerate(wrapped):
            draw.text((10, y + 30 + li * 14), line, fill=(40, 40, 40), font=font)

        for c_idx, cfg_name in enumerate(configs):
            x = label_w + c_idx * (thumb + pad) + pad
            img_path = IMAGES_DIR / cfg_name / f"{p_id:03d}.png"
            if img_path.exists():
                im = Image.open(img_path).convert("RGB").resize((thumb, thumb), Image.Resampling.LANCZOS)
                canvas.paste(im, (x, y))
            else:
                draw.rectangle([x, y, x + thumb, y + thumb], outline=(200, 200, 200))
                draw.text((x + 12, y + thumb // 2), "absent", fill=(150, 150, 150), font=font)

    canvas.save(out_path)


def write_markdown_table(df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "| Configuration | Précision | Steps | Scheduler | Attention | Latence moy. (s) | p95 (s) | Débit (img/s) | VRAM (Go) | ΔVRAM | Gain × | CLIP | LPIPS | SSIM |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        lpips_s = "—" if pd.isna(r["lpips"]) else f"{r['lpips']:.4f}"
        ssim_s = "—" if pd.isna(r["ssim"]) else f"{r['ssim']:.4f}"
        lines.append(
            f"| `{r['config']}` | {r['dtype']} | {int(r['steps'])} | {r['scheduler']} | "
            f"{r['attention']} | {r['latency_mean_s']:.2f} | {r['latency_p95_s']:.2f} | "
            f"{r['throughput_img_s']:.3f} | {r['peak_vram_gb']:.2f} | {r['vram_delta_pct']:+.1f}% | "
            f"**{r['speedup_vs_baseline']:.2f}×** | {r['clip_score']:.2f} | {lpips_s} | {ssim_s} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_results()

    plot_pareto(df, PLOTS_DIR / "pareto_vitesse_qualite.png")
    plot_latency_vram(df, PLOTS_DIR / "latence_vram_barres.png")
    grid_configs = [
        "baseline", "fp16", "sdpa", "baseline_25",
        "fast_scheduler", "int8_fp16", "combined", "lcm",
    ]
    grid_configs = [c for c in grid_configs if (IMAGES_DIR / c).is_dir()]
    plot_image_grid(PLOTS_DIR / "grille_images.png", grid_configs, [0, 2, 7, 9])
    write_markdown_table(df, PLOTS_DIR / "tableau_comparatif.md")

    print("Artefacts générés dans", PLOTS_DIR)
    for f in sorted(PLOTS_DIR.iterdir()):
        if f.is_file() and f.name != ".gitkeep":
            print(f" - {f.name} ({f.stat().st_size / 1024:.1f} Ko)")


if __name__ == "__main__":
    main()
