# Modèles de diffusion : optimisation de l'inférence et MLOps

Projet de fin de module *Machine Learning*.

Ce projet ne se limite pas à une application qui génère des images. Il construit une **solution ML complète** autour d'un modèle de diffusion pré-entraîné (Stable Diffusion) : une configuration de référence (baseline), des optimisations d'inférence mesurables, un suivi des expériences avec MLflow, une interface de démonstration et une démarche MLOps (Docker, tests, CI).

## Problématique

> Comment exploiter un modèle de diffusion pour générer des images à partir de descriptions textuelles, tout en optimisant le temps d'inférence, la consommation mémoire et les ressources nécessaires à son exécution ?

## Objectifs

1. Comprendre et exploiter un modèle de diffusion pré-entraîné.
2. Développer un système de génération Text-to-Image.
3. Établir une configuration de référence (baseline).
4. Appliquer et comparer différentes techniques d'optimisation.
5. Mesurer les gains (vitesse, mémoire) **et** l'impact sur la qualité.
6. Suivre toutes les expériences avec MLflow.
7. Fournir une interface (Gradio) et une API (FastAPI) pour tester le système.
8. Organiser, tester et documenter le projet sur GitHub.

## Architecture

![Architecture globale](docs/architecture.png)

Le flux se lit de haut en bas :

1. **Utilisateur et interfaces** : l'utilisateur saisit un prompt via Gradio (Web UI) ou FastAPI (API REST).
2. **Gestion des configurations (YAML)** : chaque expérience est décrite par un fichier versionné (modèle, optimisations, métriques).
3. **Pipeline d'inférence (diffusers)** : Text Encoder, puis UNet + Scheduler (débruitage itératif), puis VAE Decoder (génération de l'image).
4. **Module d'optimisation** : réduction des steps, attention SDPA, gestion mémoire (offload, CPU), précision (FP32 et autres).
5. **Évaluation et suivi** : benchmark (temps, RAM, débit, qualité) et tracking MLflow (paramètres, métriques, artefacts).
6. **Socle MLOps transversal** : Docker, CI/CD, tests, configs YAML, GitHub.
7. **Résultats stockés** : images générées, rapports et logs, données de benchmark.

## Structure du dépôt

```
├── configs/          # une configuration YAML par expérience
├── src/
│   ├── pipeline.py       # chargement du modèle + optimisations
│   ├── benchmark.py      # latence, mémoire, débit
│   ├── metrics.py        # CLIP score, LPIPS, SSIM
│   ├── tracking.py       # intégration MLflow
│   ├── run_experiments.py
│   └── utils.py          # config, prompts, seeds, device, percentile
├── api/main.py       # API FastAPI
├── app/gradio_app.py # interface de démonstration
├── prompts/          # 40 prompts fixes (6 catégories)
├── results/          # métriques, images, graphiques
├── notebooks/        # colab_01_baseline.ipynb, analyse
├── tests/            # tests pytest
├── scripts/check_env.py
├── docs/             # rapport, présentation, schéma
├── Dockerfile · docker-compose.yml · Makefile
└── .github/workflows/ci.yml
```

## Installation

```bash
git clone https://github.com/ilham912-ops/diffusion-inference-optimization.git
cd diffusion-inference-optimization

python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate

make install                     # ou : pip install -r requirements.txt -r requirements-dev.txt
make check                       # vérifie Python, librairies, GPU, configs, prompts
```

**Sans GPU ?** Utilisez `configs/baseline_cpu.yaml` (384 px, 10 prompts). Google Colab ou Kaggle (GPU gratuit) fonctionnent aussi très bien.

## Utilisation avec Google Colab (recommandé)

Colab offre un GPU T4 gratuit (15 Go de VRAM), suffisant pour Stable Diffusion 1.5 en 512 px.

1. Ouvrir `notebooks/colab_01_baseline.ipynb` dans Colab (*Fichier > Importer un notebook*, ou depuis GitHub).
2. *Exécution > Modifier le type d'exécution > GPU T4*.
3. Exécuter les cellules dans l'ordre : le notebook installe les dépendances, récupère le projet (upload du zip ou `git clone`), génère une image, mesure la baseline et sauvegarde les résultats sur Google Drive.

Points d'attention sur Colab :

- Les fichiers sont **supprimés à la fin de la session** : copier `results/` sur Drive (cellule prévue dans le notebook).
- Le GPU T4 ne supporte pas bfloat16 nativement : utiliser `configs/fp16.yaml` plutôt que `bf16.yaml`.
- Une session gratuite peut se déconnecter après une longue inactivité ou une utilisation prolongée : lancer les configurations par petits lots avec `--n-prompts 10`.
- Ne pas réinstaller PyTorch : il est déjà présent dans Colab.


Pour lancer une seule expérience :

```bash
python -m src.run_experiments --configs configs/baseline.yaml
```

## Protocole expérimental

Pour que les comparaisons soient équitables, toutes les configurations partagent :

- le même modèle (`stable-diffusion-v1-5`) ;
- les mêmes 40 prompts (`prompts/prompts.json`) et les mêmes seeds (`seed_base + index du prompt`) ;
- un warm-up avant la mesure, `torch.cuda.synchronize()` autour du chronomètre ;
- plusieurs images par configuration, avec latence moyenne et p95.

Une seule variable change par expérience (sauf la configuration `combined`).

**Remarque sur l'attention** : avec PyTorch 2, `diffusers` active SDPA par défaut. Pour que la baseline soit une vraie référence, `attention: default` force l'attention classique ; seule la configuration `sdpa` active SDPA. Sans cela, l'expérience SDPA ne montrerait aucun gain.

## Configurations

| Fichier | Technique | Idée |
|---|---|---|
| `baseline.yaml` | fp32, 50 steps, scheduler par défaut | Référence |
| `baseline_cpu.yaml` | idem, 384 px, 10 prompts | Référence sans GPU |
| `fp16.yaml` | float16 | Moins de mémoire, calcul plus rapide (GPU T4) |
| `bf16.yaml` | bfloat16 | Idem, pour GPU récents (A100, L4) ou CPU |
| `sdpa.yaml` | Scaled Dot-Product Attention | Attention optimisée de PyTorch 2 (la baseline utilise l'attention classique, voir ci-dessous) |
| `fast_scheduler.yaml` | DPM++ 2M, 25 steps | Moitié moins d'étapes de débruitage |
| `compile.yaml` | `torch.compile` sur le UNet | Graphe compilé |
| `int8.yaml` | Quantification int8 | Modèle plus léger |
| `lcm.yaml` | LCM-LoRA, 4 steps | Modèle distillé |
| `combined.yaml` | fp16 + DPM++ 25 steps + SDPA + compile | Compromis final |

## Métriques

**Performance** : latence moyenne et p95, images par seconde, pic de mémoire (VRAM ou RAM), taille du modèle.

**Qualité** : CLIP score (alignement texte-image), LPIPS et SSIM par rapport à la baseline, comparaison visuelle côte à côte. Le FID est calculé si le nombre d'images le permet.

## Suivi avec MLflow

Chaque configuration correspond à un *run* contenant :

- **paramètres** : modèle, dtype, scheduler, steps, résolution, techniques activées ;
- **métriques** : latence, mémoire, CLIP score, LPIPS, SSIM ;
- **artefacts** : grille d'images, fichier de configuration, tableau CSV.

## Résultats

*À compléter après les expériences (étapes 3 et 4).*

| Configuration | Latence moy. (s) | p95 (s) | Mémoire (Go) | CLIP score | LPIPS | Gain |
|---|---|---|---|---|---|---|
| baseline | | | | | | 1.0x |
| bf16 | | | | | | |
| sdpa | | | | | | |
| fast_scheduler | | | | | | |
| compile | | | | | | |
| int8 | | | | | | |
| lcm | | | | | | |
| combined | | | | | | |

Les graphiques (courbe de Pareto vitesse/qualité, barres latence et mémoire) sont dans `results/plots/`.

## Avancement

- [x] **Étape 1 : Cadrage** : dépôt, structure, 40 prompts, configurations YAML, tests, CI
- [ ] Étape 2 : Baseline (code et notebook Colab prêts : `pipeline.py`, `benchmark.py`, `colab_01_baseline.ipynb` ; reste à exécuter et noter les résultats)
- [ ] Étape 3 : Mesure (benchmark, métriques de qualité, MLflow)
- [ ] Étape 4 : Optimisations (une par une, puis combinées)
- [ ] Étape 5 : Application (FastAPI, Gradio, Docker)
- [ ] Étape 6 : Analyse des résultats
- [ ] Étape 7 : Finalisation (rapport, présentation, tag `v1.0`)

## Équipe

| Rôle | Responsabilités | Membre |
|---|---|---|
| Pipeline et optimisation | `pipeline.py`, configs, techniques | |
| Mesure et qualité | `benchmark.py`, `metrics.py`, prompts | |
| MLOps | MLflow, Docker, CI, tests | |
| Application et documentation | API, Gradio, README, rapport | |

Workflow Git : branches `feature/...`, pull requests relues par un autre membre, commits fréquents.

## Références

- Ho et al., *Denoising Diffusion Probabilistic Models* (2020)
- Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models* (2022)
- Ho & Salimans, *Classifier-Free Diffusion Guidance* (2022)
- Luo et al., *Latent Consistency Models* (2023)
- Documentation : Hugging Face `diffusers`, PyTorch 2, MLflow

## Licence

Projet académique. Les poids du modèle Stable Diffusion sont soumis à leur propre licence (CreativeML Open RAIL-M).
