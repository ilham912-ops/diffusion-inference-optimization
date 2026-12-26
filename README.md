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
| `baseline_25.yaml` | fp32, 25 steps, scheduler par défaut | Isole l'effet du nombre de steps (`50 → 25`) |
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

## Lancer la démo (Étape 5 : Gradio, FastAPI, MLflow)

Le filtre de contenu **`safety_checker`** est **activé par défaut** pour la démo (`ENABLE_SAFETY_CHECKER=1`). Il reste désactivé pendant les benchmarks (`load_pipeline(..., enable_safety_checker=False)`) afin de ne pas biaiser les mesures de performance.

### Option A : avec Docker (recommandé pour reproduire la démo)

Prérequis : Docker Desktop démarré.

```bash
docker compose up --build
```

Une fois les conteneurs démarrés :

| Service | URL | Description |
|---|---|---|
| Interface Gradio | http://localhost:7860 | Génération simple et comparaison côte à côte |
| API FastAPI (Swagger) | http://localhost:8000/docs | Routes `GET /health`, `GET /configs`, `POST /generate` |
| MLflow UI | http://localhost:5000 | Consultation des runs stockés dans `results/mlflow.db` |

> **Note matériel :** l'image Docker utilise PyTorch CPU par défaut pour rester légère et portable (bascule automatique `float16 → float32` sur CPU). Pour activer un build CUDA : `docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 .`. Le premier appel télécharge les poids Stable Diffusion 1.5 dans le volume persistant `hf_cache`.

### Option B : en local (sans Docker)

```bash
# 1. API FastAPI
uvicorn api.main:app --reload --port 8000

# 2. Interface Gradio (dans un second terminal)
python app/gradio_app.py

# 3. Interface MLflow (dans un troisième terminal)
mlflow ui --backend-store-uri sqlite:///results/mlflow.db --port 5000
```

Exemple d'appel API :

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "A misty mountain valley at dawn", "config": "baseline_cpu", "seed": 42}'
```

## Résultats

Expériences exécutées sur **Google Colab (Tesla T4, 15 Go VRAM)** avec le même modèle (`stable-diffusion-v1-5`), **`N = 10` prompts fixes** et les mêmes seeds (`seed_base + i`). Reproductible via `python -m src.analyze`.

| Configuration | Précision | Steps | Scheduler | Attention | Latence moy. (s) | p95 (s) | Débit (img/s) | VRAM (Go) | ΔVRAM | Gain × | CLIP | LPIPS | SSIM |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | float32 | 50 | default | default | 33.40 | 35.02 | 0.030 | 6.56 | +0.0% | **1.00×** | 33.37 | — | — |
| `int8` | float32 | 50 | default | default | 28.02 | 28.35 | 0.036 | 5.74 | -12.6% | **1.19×** | 33.34 | 0.0649 | 0.9059 |
| `compile` | float32 | 50 | default | default | 27.62 | 27.77 | 0.036 | 6.54 | -0.3% | **1.21×** | 33.37 | ~0.0000 | 1.0000 |
| `sdpa` | float32 | 50 | default | sdpa | 24.31 | 24.93 | 0.041 | 5.11 | -22.2% | **1.37×** | 33.37 | ~0.0000 | 1.0000 |
| `int8_fp16` | float16 | 50 | default | default | 15.71 | 15.95 | 0.064 | 3.03 | -53.9% | **2.13×** | 33.51 | 0.0602 | 0.9084 |
| `baseline_25` | float32 | 25 | default | default | 14.22 | 14.44 | 0.070 | 6.57 | +0.0% | **2.35×** | 33.76 | 0.1556 | 0.8084 |
| `fast_scheduler` | float32 | 25 | dpmpp_2m | default | 13.59 | 13.69 | 0.074 | 6.57 | +0.0% | **2.46×** | 33.38 | 0.1447 | 0.8029 |
| `fp16` | float16 | 50 | default | default | 12.54 | 13.29 | 0.080 | 3.30 | -49.8% | **2.66×** | 33.42 | 0.0010 | 0.9973 |
| `combined_no_compile` | float16 | 25 | dpmpp_2m | sdpa | 3.99 | 4.03 | 0.251 | 2.81 | -57.3% | **8.37×** | 33.31 | 0.1443 | 0.8037 |
| `combined` | float16 | 25 | dpmpp_2m | sdpa | 3.44 | 3.48 | 0.291 | 2.81 | -57.3% | **9.72×** | 33.38 | 0.1442 | 0.8039 |
| `lcm` | float32 | 4 | lcm | default | 1.64 | 1.65 | 0.610 | 5.71 | -13.1% | **20.38×** | 32.31 | 0.6170 | 0.3089 |

Les graphiques et la grille d'images sont générés dans `results/plots/` :
- **Courbe de Pareto vitesse / qualité** : `results/plots/pareto_vitesse_qualite.png`
- **Latence et VRAM** : `results/plots/latence_vram_barres.png`
- **Grille comparative (mêmes prompts et seeds)** : `results/plots/grille_images.png`

### Verdict des hypothèses (Étape 4)

- **`fp16` — Confirmée** : **2,66×** plus rapide, VRAM **−49,8 %** (`6,56 → 3,30 Go`), perte négligeable (`LPIPS = 0,0010`, `SSIM = 0,9973`, `ΔCLIP = +0,05`).
- **`sdpa` — Confirmée** : **1,37×** plus rapide, VRAM **−22,2 %** (`6,56 → 5,11 Go`), sorties quasiment identiques à la baseline (`LPIPS = 3,6e-7`, `SSIM = 0,999998`).
- **Steps vs scheduler (`baseline_25` vs `fast_scheduler`) — Nuancée** : la réduction `50 → 25` steps explique l'essentiel du gain de vitesse (**2,35×**). À 25 steps constants, `dpmpp_2m` n'apporte que **1,05×** de vitesse supplémentaire (`14,22 → 13,59 s`), mais rapproche légèrement les images de la baseline (`LPIPS : 0,1556 → 0,1447`).
- **`torch.compile` — Confirmée sous réserve d'amortissement** : **1,21×** vs `baseline` (warm-up `230,3 s` → rentable dès **~40 images**) et **1,16×** vs `combined_no_compile` (warm-up `147,1 s` → rentable dès **~265 images**).
- **`int8` — Rejetée pour la vitesse face à `fp16`** : `int8` (`fp32`) accélère modestement (**1,19×**, VRAM **−12,6 %**). En `float16`, `int8_fp16` est **plus lent que `fp16`** (`15,71 s` vs `12,54 s`, soit **0,80×**) à cause du coût de déquantification sur T4, pour seulement `0,27 Go` de VRAM gagnés et une dégradation visible (`LPIPS = 0,0602`, `SSIM = 0,9084`).
- **`lcm` — Confirmée sur la vitesse, compromis fort sur la fidélité** : **20,38×** plus rapide (`1,64 s`), mais forte dérive de composition (`LPIPS = 0,6170`, `SSIM = 0,3089`, `ΔCLIP = −1,05`).
- **`combined` — Confirmée** : **9,72×** plus rapide (`3,44 s`), VRAM minimale (**2,81 Go, −57,3 %**) et CLIP score préservé (`33,38` vs `33,37`).

### Limites méthodologiques (Étape 6)

- **Taille de l'échantillon (FID non fiable)** : même les **40 prompts** complets (et a fortiori `N = 10` sur cette série) sont très insuffisants pour estimer un **FID** statistiquement fiable (qui requiert typiquement des milliers d'images).
- **Interprétation de LPIPS et SSIM** : ces métriques mesurent l'**écart à la baseline** et **non la qualité absolue**. Une image esthétiquement réussie mais composée différemment (ex. `baseline_25`, `lcm`) obtient un LPIPS élevé et un SSIM bas.
- **Bruit statistique sur CLIP** : à `N = 10`, un écart de `±0,3–0,4` point (ex. `baseline_25` à `33,76` vs `baseline` à `33,37`) peut relever de la variance d'échantillonnage.
- **Environnement partagé & coût fixe** : les temps mesurés sur Colab T4 peuvent varier selon la charge matérielle partagée ; `torch.compile` n'est rentable que sur des lots dépassant le seuil d'amortissement.

### Recommandations par usage

| Cas d'usage | Configuration recommandée | Justification |
|---|---|---|
| **Référence qualité maximale** | `fp16` (+ `sdpa`) | Quasi indiscernable de `baseline` (`LPIPS ≤ 0,001`), VRAM divisée par 2, démarrage instantané |
| **Démo interactive / API (faible volume)** | `combined_no_compile` | **8,37×** plus rapide (`3,99 s`), VRAM minimale (`2,81 Go`), aucun coût de compilation |
| **Production par lots (≥ 265 images)** | `combined` | **9,72×** plus rapide (`3,44 s`), VRAM minimale (`2,81 Go`), warm-up amorti |
| **Prototypage ultra-rapide / aperçus** | `lcm` | **20,38×** plus rapide (`1,64 s`), acceptable si la fidélité stricte au prompt n'est pas critique |
| **GPU très contraint en VRAM** | `combined_no_compile` | Plus basse consommation mesurée (**2,81 Go**), préférable à `int8_fp16` (`3,03 Go`, plus lent) |

## Avancement

- [x] **Étape 1 : Cadrage** : dépôt, structure, 40 prompts, configurations YAML, tests, CI
- [x] **Étape 2 : Baseline** : pipeline Diffusers, première génération, première mesure
- [x] **Étape 3 : Mesure** : benchmark, métriques de qualité, MLflow (`baseline`, `fp16` sur Tesla T4)
- [x] **Étape 4 : Optimisations** : 11 configurations exécutées sur Tesla T4 (`baseline`, `fp16`, `sdpa`, `baseline_25`, `fast_scheduler`, `compile`, `int8`, `int8_fp16`, `lcm`, `combined_no_compile`, `combined`)
- [x] **Étape 5 : Application** : API FastAPI, interface Gradio (comparaison côte à côte, `safety_checker` activé), Docker Compose, README
- [x] **Étape 6 : Analyse des résultats** : tableau comparatif, courbe de Pareto, barres latence/VRAM, grille d'images (`src/analyze.py`), limites et recommandations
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
