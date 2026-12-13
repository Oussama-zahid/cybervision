# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # CyberVision Gen — le projet complet, de A à Z
#
# **Fiche 11 — Synthèse de matrices de caractéristiques d'intrusion par WGAN-GP sur CIC-IDS2017**
# **Groupe ZAHID · ZITOUNI · KELLAL**
#
# Ce notebook contient **tout le projet dans un seul fichier** : chaque fonction du projet y est écrite et expliquée,
# et chaque étape est exécutée **depuis les fichiers CSV bruts** jusqu'aux résultats finaux. Il ne dépend d'aucun
# module du dossier `src/`.
#
# ### La question étudiée
#
# Un détecteur d'intrusion apprend mal les attaques **rares**. Si une classe d'attaque n'a que **50 ou 200 exemples**
# d'entraînement, des flux réseau **synthétiques** produits par un GAN aident-ils le détecteur à mieux la reconnaître
# sur un **test réel, postérieur dans le temps** ? Ces flux sont-ils **fidèles**, **physiquement plausibles** et
# **non recopiés** des exemples d'entraînement ?
#
# ### Les méthodes comparées
#
# | Méthode | Description |
# |---|---|
# | **réel seul** | aucune augmentation (référence basse) |
# | **SMOTE** | interpolation entre voisins de la même classe (référence classique) |
# | **A** | WGAN-GP conditionnel (générateur et critique : perceptrons multicouches) |
# | **B** | A + pénalité différentiable de **plausibilité** (contraintes physiques des flux), poids λ choisi sur la validation |
# | **C** | B + **tirage équilibré** des classes à l'entraînement + **tête auxiliaire** de classification (AC-GAN) |
#
# ### Règle de protocole (non négociable)
#
# Le jeu de **test** n'est **jamais** utilisé pour entraîner un générateur ni pour choisir un hyperparamètre, un
# seuil, un nombre d'itérations ou un checkpoint : **toutes les sélections se font sur la validation**. Une seule
# exception est déclarée dans l'article (section « Déclarations ») : lors du diagnostic d'une divergence de LightGBM
# au Jour 1, la répartition des prédictions sur le test a été affichée ; le correctif a été choisi sur un critère de
# convergence à l'entraînement.
#
# ### Ce qui est recalculé, et comment c'est vérifié
#
# Tout ce que produit ce notebook est écrit dans un **espace de travail séparé** (`runs/notebook_complet/`, non
# versionné) : les fichiers livrés du projet ne sont jamais écrasés. À chaque étape, le résultat recalculé est
# **comparé** au fichier livré correspondant ; le bilan de toutes ces vérifications est donné à la section 20.
#
# Trois calculs très longs ne sont pas refaits par défaut (interrupteur `RECALCUL_COMPLET` ci-dessous) :
#
# - les **12 entraînements complets** des GAN (20 000 itérations chacun, ≈ 6 h 30 de GPU au total) : le notebook
#   fait un **mini-entraînement en direct** qui passe par **exactement la même fonction** (entraînement, instantanés,
#   sélection sur la validation), puis utilise les poids livrés (`runs/gan/`) ;
# - les **exécutions MLP** de la grille d'utilité (≈ 1 h 40 de CPU) : leurs prédictions livrées
#   (`runs/utility_preds/`) sont relues ; toutes les exécutions **LightGBM** et **forêt aléatoire** sont refaites ;
# - les **112 réentraînements décalés d'un ulp** de l'étude de robustesse (≈ 1 h 30 de CPU, section 18.1) : relus,
#   8 d'entre eux étant refaits en direct comme contrôle.
#
# Avec `RECALCUL_COMPLET = True`, tout est refait (≈ 11 h sur la machine du projet). Les entraînements GAN sur
# GPU ne sont pas déterministes au bit près : les chiffres obtenus seraient alors proches, mais pas identiques, à
# ceux de l'article.
#
# Le texte de ce notebook ne contient **aucun chiffre de résultat saisi à la main** : tous les nombres apparaissent
# dans les sorties des cellules.
#
# *Déclaration : le code de ce projet a été développé avec l'assistance de Claude Code (Anthropic) ; les choix
# expérimentaux ont été validés par le groupe.*
#
# ### Sommaire
#
# 0. Environnement, interrupteurs et configuration
# 1. Ingestion des CSV bruts
# 2. Audit des données
# 3. Nettoyage et partition temporelle figée
# 4. Sélection des variables, normalisation, encodage 8×8
# 5. Contraintes de plausibilité et post-traitement
# 6. Partitions de travail et régimes réduits
# 7. Protocole d'utilité et références (réel seul, SMOTE)
# 8. Le modèle WGAN-GP (A, B, C) et la pénalité de plausibilité
# 9. Entraînement
# 10. Sélection du checkpoint et du poids λ (validation)
# 11. Génération des données synthétiques
# 12. Contrôle visuel : réel vs synthétique
# 13. Utilité pour la détection : grille complète (test réel)
# 14. Comparaisons appariées et correction de Holm
# 15. Fidélité et plausibilité
# 16. Mémorisation
# 17. Ablation de la variante C
# 18. Robustesse numérique en régime N50
# 19. Temps de calcul
# 20. Bilan des vérifications
# 21. Analyse des échecs, limites et conclusion

# %% [markdown]
# ## 0. Environnement, interrupteurs et configuration
#
# ### 0.1 Bibliothèques et matériel

# %%
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import lightgbm
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import torch.nn.functional as F
import yaml
from IPython.display import Markdown, display
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from torch import nn

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 220)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("interpréteur : environnement du projet (.venv)" if ".venv" in sys.executable else "interpréteur : Python du système")
print(f"python {sys.version.split()[0]} | numpy {np.__version__} | pandas {pd.__version__} | scipy {scipy.__version__}")
print(f"scikit-learn {sklearn.__version__} | lightgbm {lightgbm.__version__} | torch {torch.__version__} | "
      f"matplotlib {matplotlib.__version__}")
print("GPU :", torch.cuda.get_device_name(0) if DEV == "cuda" else "aucun (CPU)")

# %% [markdown]
# ### 0.2 Interrupteurs et dossiers
#
# - `ROOT` : dossier du projet. On y lit les **CSV bruts** (`data/raw/…`), les **poids livrés** des générateurs
#   (`runs/gan/`), les **journaux d'entraînement** (`results/gan/`) et, pour comparaison, les fichiers livrés.
# - `WORK` : espace de travail du notebook ; tout ce qui est produit ici y est écrit.

# %%
RECALCUL_COMPLET = False   # True : refait aussi les 12 entraînements GAN complets et les exécutions MLP (≈ 9-10 h)

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
os.chdir(ROOT)
WORK = ROOT / "runs" / "notebook_complet"
WORK.mkdir(parents=True, exist_ok=True)
T_START = time.time()
print("projet :", ROOT.name)
print("espace de travail :", WORK.relative_to(ROOT))
print("mode :", "RECALCUL COMPLET" if RECALCUL_COMPLET else "standard (GAN complets et MLP relus)")

# %% [markdown]
# ### 0.3 Petits outils communs
#
# Empreintes SHA256, écriture JSON, fusion récursive de configurations (une configuration de variante hérite de la
# configuration de base et n'en change que quelques clés), graines aléatoires, et un **registre des vérifications**
# qui sera résumé à la section 20.

# %%
def sha256_file(path: str | Path) -> str:
    """Empreinte SHA256 d'un fichier."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def content_sha256(df: pd.DataFrame) -> str:
    """Empreinte du contenu d'un tableau (noms de colonnes + valeurs), indépendante du format de fichier."""
    h = hashlib.sha256("|".join(df.columns).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
    """Écrit un objet JSON (UTF-8, indenté), en créant le dossier."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def deep_merge(a: dict, b: dict) -> dict:
    """Fusion récursive : b écrase a."""
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def set_seed(seed: int) -> None:
    """Fixe les graines random / numpy / torch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


CHECKS: list[dict[str, Any]] = []


def check(etape: str, ok: bool, detail: str = "") -> None:
    """Enregistre et affiche une vérification « recalculé = livré »."""
    CHECKS.append({"étape": etape, "identique au livré": bool(ok), "détail": detail})
    print(("OK   " if ok else "ÉCART") + f" | {etape}" + (f" — {detail}" if detail else ""))


# %% [markdown]
# ### 0.4 Configuration (copie intégrale des fichiers `configs/`)
#
# Toute la configuration du projet est écrite ci-dessous, en YAML. On vérifie ensuite qu'elle est identique aux
# fichiers du dossier `configs/`.
#
# **Données** : chemins, colonnes d'identification (jamais utilisées comme variables), regroupement des labels,
# sous-échantillonnage, règle de partition temporelle, sélection des variables, classes rares.

# %%
DATA_YAML = """
seed: 42
paths:
  raw_dir: data/raw/cic_generated_labelled_flows
ingest:
  encoding: latin-1
  id_columns: [Flow ID, Source IP, Source Port, Destination IP, Destination Port, Timestamp]
  pm_threshold: 8
labels:
  rename:
    "Web Attack - Brute Force": Web Attack
    "Web Attack - XSS": Web Attack
    "Web Attack - Sql Injection": Web Attack
  exclude: [Infiltration, Heartbleed]
clean:
  drop_duplicate_columns: [Fwd Header Length.1]
  negative_allowed: [Init_Win_bytes_forward, Init_Win_bytes_backward]
subsample:
  benign_total: 200000
  cap:
    DoS Hulk: 30000
    DDoS: 30000
split:
  window_keys: [file, Label]
  test_frac: 0.30
  val_frac_of_train: 0.15
  time_unit: min
features:
  max_features: 64
  min_unique_train: 2
  redundancy_spearman: 0.99
  priority: [Flow Duration, Total Fwd Packets, Total Backward Packets, Total Length of Fwd Packets,
             Total Length of Bwd Packets, Fwd Packet Length Max, Fwd Packet Length Min, Fwd Packet Length Mean,
             Bwd Packet Length Max, Bwd Packet Length Min, Bwd Packet Length Mean, Min Packet Length,
             Max Packet Length, Packet Length Mean, Flow IAT Mean, Flow IAT Max, Flow IAT Min,
             Fwd IAT Total, Fwd IAT Mean, Fwd IAT Max, Fwd IAT Min, Bwd IAT Total, Bwd IAT Mean, Bwd IAT Max,
             Bwd IAT Min, Flow Bytes/s, Flow Packets/s]
  heavy_tail_ratio: 10.0
  scaler: standard
reduced:
  rare_classes: [DoS GoldenEye, FTP-Patator, DoS slowloris, DoS Slowhttptest, SSH-Patator, PortScan, Bot, Web Attack]
  n_per_class: [200, 50]
classes: [BENIGN, DoS Hulk, DDoS, DoS GoldenEye, FTP-Patator, DoS slowloris, DoS Slowhttptest,
          SSH-Patator, PortScan, Bot, Web Attack]
fit_set: reduced_N50_train_ids
"""
DCFG = yaml.safe_load(DATA_YAML)

# %% [markdown]
# **Contraintes de plausibilité candidates** (unités CICFlowMeter : microsecondes, octets, paquets). Une contrainte
# n'est **conservée** que si les données réelles la respectent (section 5).

# %%
CONSTRAINTS_YAML = """
keep:
  min_rate: 0.999
  min_class_rate: 0.99
tolerance:
  atol: 1.0
  rtol: 0.01
order_eps: 1.0e-6
nonneg_except: [Init_Win_bytes_forward, Init_Win_bytes_backward]
integer: [Flow Duration, Total Fwd Packets, Total Backward Packets, Total Length of Fwd Packets,
          Total Length of Bwd Packets, Fwd Packet Length Max, Fwd Packet Length Min, Bwd Packet Length Max,
          Bwd Packet Length Min, Min Packet Length, Max Packet Length, Flow IAT Max, Flow IAT Min, Fwd IAT Total,
          Fwd IAT Max, Fwd IAT Min, Bwd IAT Total, Bwd IAT Max, Bwd IAT Min, Protocol, Fwd PSH Flags,
          Fwd URG Flags, Fwd Header Length, Bwd Header Length, FIN Flag Count, RST Flag Count, PSH Flag Count,
          ACK Flag Count, URG Flag Count, Down/Up Ratio, Init_Win_bytes_forward, Init_Win_bytes_backward,
          act_data_pkt_fwd, min_seg_size_forward]
binary: [Fwd PSH Flags, Fwd URG Flags, FIN Flag Count, RST Flag Count, PSH Flag Count, ACK Flag Count,
         URG Flag Count]
in_set:
  Protocol: [0, 6, 17]
ge_bound:
  Total Fwd Packets: 1
order:
  - [Fwd Packet Length Min, Fwd Packet Length Mean]
  - [Fwd Packet Length Mean, Fwd Packet Length Max]
  - [Bwd Packet Length Min, Bwd Packet Length Mean]
  - [Bwd Packet Length Mean, Bwd Packet Length Max]
  - [Min Packet Length, Packet Length Mean]
  - [Packet Length Mean, Max Packet Length]
  - [Flow IAT Min, Flow IAT Mean]
  - [Flow IAT Mean, Flow IAT Max]
  - [Fwd IAT Min, Fwd IAT Mean]
  - [Fwd IAT Mean, Fwd IAT Max]
  - [Bwd IAT Min, Bwd IAT Mean]
  - [Bwd IAT Mean, Bwd IAT Max]
  - [Fwd Packet Length Max, Max Packet Length]
  - [Bwd Packet Length Max, Max Packet Length]
  - [Min Packet Length, Fwd Packet Length Min]
  - [Flow IAT Max, Flow Duration]
  - [Fwd IAT Total, Flow Duration]
  - [Bwd IAT Total, Flow Duration]
  - [Fwd IAT Max, Fwd IAT Total]
  - [Bwd IAT Max, Bwd IAT Total]
  - [act_data_pkt_fwd, Total Fwd Packets]
equality:
  - name: total_fwd_bytes
    lhs: "{Total Length of Fwd Packets}"
    rhs: "{Total Fwd Packets} * {Fwd Packet Length Mean}"
  - name: total_bwd_bytes
    lhs: "{Total Length of Bwd Packets}"
    rhs: "{Total Backward Packets} * {Bwd Packet Length Mean}"
  - name: flow_bytes_rate
    lhs: "{Flow Bytes/s}"
    rhs: "({Total Length of Fwd Packets} + {Total Length of Bwd Packets}) * 1e6 / {Flow Duration}"
    when: "{Flow Duration} > 0"
  - name: flow_packets_rate
    lhs: "{Flow Packets/s}"
    rhs: "({Total Fwd Packets} + {Total Backward Packets}) * 1e6 / {Flow Duration}"
    when: "{Flow Duration} > 0"
  - name: bwd_packets_rate
    lhs: "{Bwd Packets/s}"
    rhs: "{Total Backward Packets} * 1e6 / {Flow Duration}"
    when: "{Flow Duration} > 0"
  - name: flow_iat_mean
    lhs: "{Flow IAT Mean}"
    rhs: "{Flow Duration} / ({Total Fwd Packets} + {Total Backward Packets} - 1)"
    when: "{Total Fwd Packets} + {Total Backward Packets} > 1"
  - name: fwd_iat_mean
    lhs: "{Fwd IAT Mean}"
    rhs: "{Fwd IAT Total} / ({Total Fwd Packets} - 1)"
    when: "{Total Fwd Packets} > 1"
  - name: no_bwd_no_bwd_bytes
    lhs: "{Total Length of Bwd Packets}"
    rhs: "0 * {Total Backward Packets}"
    when: "{Total Backward Packets} == 0"
"""
SPEC = yaml.safe_load(CONSTRAINTS_YAML)

# %% [markdown]
# **Protocole d'utilité** : classifieurs aux hyperparamètres **fixés a priori** (aucun réglage sur le test),
# SMOTE, graines, régimes, ratios, comparaisons appariées **pré-spécifiées**, bootstrap.

# %%
UTILITY_YAML = """
seeds: [0, 1, 2]
smote:
  k_neighbors: 5
classifiers:
  rf: {n_estimators: 300, max_features: sqrt, n_jobs: -1}
  lgbm: {n_estimators: 300, learning_rate: 0.1, num_leaves: 63, min_child_samples: 10,
         min_sum_hessian_in_leaf: 1.0e-2, reg_lambda: 1.0, n_jobs: -1, verbose: -1}
  mlp: {hidden_layer_sizes: [256, 128], alpha: 1.0e-4, batch_size: 512, learning_rate_init: 1.0e-3,
        max_iter: 100, early_stopping: true, validation_fraction: 0.1, n_iter_no_change: 10}
bootstrap: {n: 1000, alpha: 0.05, seed: 12345}
baselines:
  regimes: [reduced_N200, reduced_N50]
  ratios: [1, 4]
  augmenters: [none, smote]
  models: [rf, lgbm, mlp]
main:
  regimes: [reduced_N50, reduced_N200]
  ratios: [1, 4]
  augmenters: [none, smote, A, B, C]
  models: [lgbm, mlp]
  generators:
    reduced_N50: {A: A_N50, B: auto, C: C_N50}
    reduced_N200: {A: A_N200, B: auto, C: C_N200}
  comparisons: [[C, none], [C, smote], [C, B], [B, A], [A, none], [smote, none]]
"""
UCFG = yaml.safe_load(UTILITY_YAML)

# %% [markdown]
# **Générateurs** : configuration de base commune (même architecture, même budget d'entraînement pour toutes les
# variantes), puis ce que chaque run change. Le λ de B est balayé sur {0,1 ; 1 ; 10} ; C reprend le λ retenu pour
# B sur la validation. Deux runs d'**ablation** retirent chacun un ingrédient de C.

# %%
GAN_BASE_YAML = """
seed: 0
model: {z_dim: 64, emb_dim: 16, g_hidden: [256, 256, 256], d_hidden: [256, 256, 256]}
train: {iters: 20000, batch: 512, n_critic: 5, gp_lambda: 10.0, lr_g: 2.0e-4, lr_d: 2.0e-4, betas: [0.5, 0.9],
        sampler: empirical, grad_clip: 10.0, amp: false, log_every: 100, snapshot_every: 1000, ckpt_every: 1000}
plaus: {lambda: 0.0}
aux: {weight: 0.0}
select: {ratio: 4, seed: 1234}
"""
GAN_BASE = yaml.safe_load(GAN_BASE_YAML)
GAN_RUNS_OVERRIDES = {
    "A_N50":       {"variant": "A", "regime": "reduced_N50"},
    "B_N50_l0.1":  {"variant": "B", "regime": "reduced_N50", "plaus": {"lambda": 0.1}},
    "B_N50_l1":    {"variant": "B", "regime": "reduced_N50", "plaus": {"lambda": 1}},
    "B_N50_l10":   {"variant": "B", "regime": "reduced_N50", "plaus": {"lambda": 10}},
    "C_N50":       {"variant": "C", "regime": "reduced_N50", "plaus": {"lambda": 10.0},
                    "train": {"sampler": "balanced"}, "aux": {"weight": 1.0}},
    "C_N50_noaux": {"variant": "C", "regime": "reduced_N50", "plaus": {"lambda": 10.0},
                    "train": {"sampler": "balanced"}, "aux": {"weight": 0.0}},
    "C_N50_nobal": {"variant": "C", "regime": "reduced_N50", "plaus": {"lambda": 10.0},
                    "train": {"sampler": "empirical"}, "aux": {"weight": 1.0}},
    "A_N200":      {"variant": "A", "regime": "reduced_N200"},
    "B_N200_l0.1": {"variant": "B", "regime": "reduced_N200", "plaus": {"lambda": 0.1}},
    "B_N200_l1":   {"variant": "B", "regime": "reduced_N200", "plaus": {"lambda": 1}},
    "B_N200_l10":  {"variant": "B", "regime": "reduced_N200", "plaus": {"lambda": 10}},
    "C_N200":      {"variant": "C", "regime": "reduced_N200", "plaus": {"lambda": 0.1},
                    "train": {"sampler": "balanced"}, "aux": {"weight": 1.0}},
}
SWEEP_B = {"lambdas": [0.1, 1, 10], "regimes": ["reduced_N50", "reduced_N200"]}


def gan_config(run: str) -> dict:
    """Configuration effective d'un run : base + modifications propres au run."""
    return deep_merge(GAN_BASE, {"name": run, **GAN_RUNS_OVERRIDES[run]})


display(pd.DataFrame({r: {"variante": c["variant"], "régime": c["regime"], "λ plausibilité": c["plaus"]["lambda"],
                          "tirage": c["train"]["sampler"], "poids tête aux.": c["aux"]["weight"]}
                      for r, c in ((r, gan_config(r)) for r in GAN_RUNS_OVERRIDES)}).T)

# %% [markdown]
# **Vérification** : la configuration ci-dessus est identique à celle du dossier `configs/` (lu avec l'héritage
# `base:` des fichiers de runs).

# %%
def load_yaml_with_base(p: Path) -> dict:
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if "base" in cfg:
        cfg = deep_merge(load_yaml_with_base(p.parent / cfg.pop("base")), cfg)
    return cfg


if (ROOT / "configs").exists():
    ref_data = yaml.safe_load((ROOT / "configs/data.yaml").read_text(encoding="utf-8"))
    same_data = all(ref_data[k] == DCFG[k] for k in DCFG if k != "paths") and ref_data["paths"]["raw_dir"] == DCFG["paths"]["raw_dir"]
    check("configuration des données", same_data)
    check("catalogue de contraintes", yaml.safe_load((ROOT / "configs/constraints.yaml").read_text(encoding="utf-8")) == SPEC)
    b = load_yaml_with_base(ROOT / "configs/baselines.yaml")
    u = load_yaml_with_base(ROOT / "configs/utility.yaml")
    same_u = (all(b[k] == UCFG[k] for k in ("seeds", "smote", "classifiers", "bootstrap"))
              and all(b[k] == UCFG["baselines"][k] for k in UCFG["baselines"])
              and all(u[k] == UCFG["main"][k] for k in UCFG["main"]))
    check("protocole d'utilité", same_u)
    same_g = all({k: v for k, v in load_yaml_with_base(ROOT / f"configs/gan/{r}.yaml").items()} == gan_config(r)
                 for r in GAN_RUNS_OVERRIDES)
    check("configurations des 12 générateurs", same_g)

CLASSES = DCFG["classes"]
K = len(CLASSES)
RARE_NAMES = DCFG["reduced"]["rare_classes"]
RARE = [CLASSES.index(c) for c in RARE_NAMES]
print("classes :", CLASSES)
print("classes rares :", RARE_NAMES)

# %% [markdown]
# ## 1. Ingestion des CSV bruts
#
# CIC-IDS2017, version *TrafficLabelling* : un fichier CSV par demi-journée de capture (lundi à vendredi), une
# ligne par **flux réseau** décrit par CICFlowMeter (durée, nombre et taille des paquets, temps inter-arrivées,
# drapeaux TCP, débits…) et un **label** (BENIGN ou le nom de l'attaque).
#
# Normalisations de **format** appliquées à la lecture (aucune décision de nettoyage ici) :
# - noms de colonnes débarrassés des espaces ;
# - lignes entièrement vides supprimées ;
# - labels : l'octet `0x96` (tiret en latin-1, dans « Web Attack – … ») est remplacé par « - » ;
# - horodatage converti : deux formats coexistent et les heures sont sur 12 h **sans AM/PM** (une heure < 8 est de
#   l'après-midi) ;
# - lecture des nombres en conversion décimale **exacte** (`float_precision="round_trip"`) : le lecteur par défaut
#   de pandas peut différer au dernier bit selon sa version, ce qui suffisait à changer la détection des doublons.

# %%
def parse_timestamp(ts: pd.Series, pm_threshold: int = 8) -> pd.Series:
    """Convertit les horodatages CIC-IDS2017 (« d/m/YYYY H:MM » ou « dd/mm/YYYY HH:MM:SS », 12 h sans AM/PM)."""
    parts = ts.astype(str).str.strip().str.extract(r"^(\d{1,2})/(\d{1,2})/(\d{4}) (\d{1,2}):(\d{2})(?::(\d{2}))?$")
    if parts[0].isna().any():
        raise ValueError(f"Timestamp non reconnu : {ts[parts[0].isna()].unique()[:5]}")
    day, month, year, hour, minute = (parts[i].astype(int) for i in range(5))
    second = pd.to_numeric(parts[5]).fillna(0).astype(int)
    hour = hour.where(hour >= pm_threshold, hour + 12)          # 1 h -> 13 h, etc.
    return pd.to_datetime(pd.DataFrame({"year": year, "month": month, "day": day,
                                        "hour": hour, "minute": minute, "second": second}))


def read_one_csv(path: Path, encoding: str, pm_threshold: int) -> pd.DataFrame:
    """Lit un CSV brut et applique les normalisations de format."""
    df = pd.read_csv(path, encoding=encoding, low_memory=False, float_precision="round_trip")
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(how="all").reset_index(drop=True)
    df["Label"] = df["Label"].astype(str).str.replace("\x96", "-", regex=False).str.strip()
    df["Timestamp_raw"] = df["Timestamp"].astype(str)
    df["Timestamp"] = parse_timestamp(df["Timestamp"], pm_threshold)
    df["file"] = path.name.split(".")[0]
    df["row_in_file"] = np.arange(len(df), dtype=np.int64)
    return df


def ingest_all(raw_dir: Path, encoding: str = "latin-1", pm_threshold: int = 8) -> pd.DataFrame:
    """Concatène tous les CSV (ordre alphabétique) ; raw_id = numéro de ligne global, identifiant stable d'un flux."""
    files = sorted(Path(raw_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Aucun CSV dans {raw_dir}")
    df = pd.concat([read_one_csv(f, encoding, pm_threshold) for f in files], ignore_index=True)
    df["raw_id"] = np.arange(len(df), dtype=np.int64)
    return df


# %% [markdown]
# **[Exécution]** Lecture des 8 fichiers (quelques minutes). Les colonnes d'identification (adresses IP, ports,
# identifiant de flux) sont présentes dans les CSV bruts : elles **ne sont jamais affichées** et sont retirées dès
# la section 3 ; elles ne servent jamais de variables d'apprentissage.

# %%
RAW_DIR = ROOT / DCFG["paths"]["raw_dir"]
files = sorted(RAW_DIR.glob("*.csv"))
display(pd.DataFrame({"fichier": [f.name for f in files], "taille (Mo)": [round(f.stat().st_size / 2**20, 1) for f in files]}))
t0 = time.time()
RAW = ingest_all(RAW_DIR, DCFG["ingest"]["encoding"], DCFG["ingest"]["pm_threshold"])
print(f"{len(RAW):,} flux, {RAW.shape[1]} colonnes, lus en {time.time() - t0:.0f} s")
ID_COLS = DCFG["ingest"]["id_columns"]
display(RAW.head(5).drop(columns=ID_COLS + ["Timestamp_raw"]).iloc[:, :12])
display(RAW.groupby("file")["Timestamp"].agg(["min", "max", "size"]).rename(columns={"size": "flux"}))

# %% [markdown]
# ## 2. Audit des données
#
# **[Exécution]** Répartition des labels par fichier de capture : chaque attaque a lieu dans une fenêtre de temps
# précise d'une journée. Certaines classes sont extrêmement rares (Heartbleed, Infiltration) et seront exclues.

# %%
audit = RAW.groupby(["Label", "file"]).size().unstack(fill_value=0)
audit["total"] = audit.sum(axis=1)
display(audit.sort_values("total", ascending=False))
skip = set(ID_COLS) | {"Timestamp_raw", "Label", "file", "row_in_file", "raw_id"}
numcols = [col for col in RAW.columns if col not in skip and pd.api.types.is_numeric_dtype(RAW[col])]
nonfinite, negative = np.zeros(len(RAW), bool), np.zeros(len(RAW), bool)
with np.errstate(invalid="ignore"):
    for col in numcols:                       # colonne par colonne : pas de copie complète du tableau en mémoire
        v = RAW[col].to_numpy(np.float64)
        nonfinite |= ~np.isfinite(v)
        negative |= v < 0
print(f"variables numériques : {len(numcols)} | lignes avec NaN/inf : {int(nonfinite.sum()):,} | "
      f"lignes avec une valeur négative : {int(negative.sum()):,}")
del nonfinite, negative, v

# %% [markdown]
# ## 3. Nettoyage et partition temporelle figée
#
# ### 3.1 Nettoyage
#
# Règles appliquées **avant** la partition, sans jamais regarder les étiquettes de test pour décider :
# 1. **politique de labels** : les trois sous-types « Web Attack » sont regroupés ; Infiltration et Heartbleed
#    (quasi absentes) sont exclues ;
# 2. **lignes invalides** : valeurs non finies (débits indéfinis quand la durée du flux vaut 0) et valeurs négatives
#    physiquement impossibles (les fenêtres TCP initiales valent −1 quand elles sont inconnues : conservé) ;
# 3. **conflits de labels** : des flux aux variables identiques mais aux labels différents sont retirés ;
# 4. **doublons** (variables + label) : on garde la première occurrence chronologique.

# %%
META_COLUMNS = ["Timestamp", "file", "row_in_file", "raw_id", "Label"]


@dataclass
class CleanReport:
    """Nombre de lignes retirées à chaque étape, par label."""
    steps: list = field(default_factory=list)

    def add(self, name: str, removed: pd.Series) -> None:
        self.steps.append((name, removed.value_counts()))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({n: s for n, s in self.steps}).fillna(0).astype(int) if self.steps else pd.DataFrame()


def feature_columns(df: pd.DataFrame, id_columns: list[str], drop: list[str]) -> list[str]:
    """Colonnes numériques candidates (hors identifiants, méta-données et colonne dupliquée)."""
    excluded = set(id_columns) | set(META_COLUMNS) | set(drop) | {"Timestamp_raw"}
    return [c for c in df.columns if c not in excluded]


def apply_label_policy(df, rename, exclude, report):
    """Regroupe puis exclut des classes."""
    out = df.copy()
    out["Label"] = out["Label"].replace(rename)
    mask = out["Label"].isin(exclude)
    report.add("classe exclue", out.loc[mask, "Label"])
    return out.loc[~mask]


def drop_invalid_rows(df, feats, negative_allowed, report):
    """Supprime les lignes non finies et celles ayant une valeur négative impossible."""
    X = df[feats].to_numpy(dtype=np.float64)
    nonfinite = ~np.isfinite(X).all(axis=1)
    report.add("NaN/inf (Flow Duration = 0)", df.loc[nonfinite, "Label"])
    neg_cols = [i for i, c in enumerate(feats) if c not in negative_allowed]
    with np.errstate(invalid="ignore"):
        negative = (X[:, neg_cols] < 0).any(axis=1) & ~nonfinite
    report.add("valeur négative impossible", df.loc[negative, "Label"])
    return df.loc[~(nonfinite | negative)]


def deduplicate(df, feats, report):
    """Retire les conflits de labels, puis les doublons exacts (variables + label), en gardant le premier dans le temps."""
    out = df.sort_values(["Timestamp", "file", "row_in_file"], kind="stable")
    key = pd.util.hash_pandas_object(out[feats], index=False).to_numpy()   # clé 64 bits du vecteur de variables
    tmp = pd.DataFrame({"key": key, "Label": out["Label"].to_numpy()})
    conflict = tmp.groupby("key", sort=False)["Label"].transform("nunique").to_numpy() > 1
    report.add("conflit de labels", out.loc[conflict, "Label"])
    out, tmp = out.loc[~conflict], tmp.loc[~conflict]
    dup = tmp.duplicated(subset=["key", "Label"], keep="first").to_numpy()
    report.add("doublon (features + label)", out.loc[dup, "Label"])
    return out.loc[~dup]


# %% [markdown]
# ### 3.2 Sous-échantillonnage et partition temporelle
#
# - **Traitabilité** : BENIGN est ramené à un total fixe, réparti entre fichiers au prorata ; DoS Hulk et DDoS sont
#   plafonnés. Tirage uniforme, graine fixe.
# - **Partition temporelle** par fenêtre (fichier × label) : les flux sont regroupés **par minute** ; les derniers
#   30 % (en temps) vont au **test**, puis les derniers 15 % du reste à la **validation**. La coupure tombe sur une
#   frontière de minute : aucune minute n'est partagée entre deux parties. Le test est donc **postérieur** à
#   l'entraînement, comme en déploiement réel.
# - **Régimes réduits** : chaque classe rare est ramenée à **N = 200** ou **N = 50** exemples d'entraînement (les autres
#   classes restent complètes). Les sous-ensembles sont **emboîtés** (N50 ⊂ N200) ; la validation est réduite au
#   prorata ; le test reste complet.

# %%
def subsample_for_tractability(df, benign_total, caps, seed):
    """BENIGN réparti proportionnellement par fichier ; classes de ``caps`` plafonnées au prorata."""
    rng = np.random.default_rng(seed)
    keep = []
    for (file, label), g in df.groupby(["file", "Label"], sort=True):
        if label == "BENIGN":
            target = int(round(benign_total * len(g) / int((df["Label"] == "BENIGN").sum())))
        elif label in caps:
            target = int(round(caps[label] * len(g) / int((df["Label"] == label).sum())))
        else:
            target = len(g)
        idx = g.index.to_numpy()
        if target < len(g):
            idx = np.sort(rng.choice(idx, size=target, replace=False))
        keep.append(idx)
    return df.loc[np.concatenate(keep)]


def minute_cut(times, frac, unit="min"):
    """Dernière minute de la première partie (fraction cumulée la plus proche de ``frac``, jamais la dernière minute)."""
    counts = times.dt.floor(unit).value_counts().sort_index()
    cum = counts.cumsum().to_numpy() / counts.sum()
    if len(counts) == 1:
        return counts.index[0]
    return counts.index[int(np.argmin(np.abs(cum[:-1] - frac)))]


def temporal_split(df, keys, test_frac, val_frac_of_train, unit="min"):
    """Assigne 'train' / 'val' / 'test' à chaque ligne, fenêtre par fenêtre."""
    part = pd.Series(index=df.index, dtype=object)
    for _, g in df.groupby(keys, sort=True):
        t = g["Timestamp"]
        first = t.dt.floor(unit) <= minute_cut(t, 1.0 - test_frac, unit)
        part.loc[g.index[~first.to_numpy()]] = "test"
        tr = g.loc[first.to_numpy()]
        if tr["Timestamp"].dt.floor(unit).nunique() >= 2:
            cut_v = minute_cut(tr["Timestamp"], 1.0 - val_frac_of_train, unit)
            is_fit = (tr["Timestamp"].dt.floor(unit) <= cut_v).to_numpy()
        else:
            is_fit = np.ones(len(tr), dtype=bool)
        part.loc[tr.index[is_fit]] = "train"
        part.loc[tr.index[~is_fit]] = "val"
    return part


def reduce_rare(train, rare, n, seed):
    """raw_id du sous-ensemble réduit : n premiers éléments d'une permutation fixe par classe rare (emboîtement)."""
    rng = np.random.default_rng(seed)
    ids = []
    for label, g in train.groupby("Label", sort=True):
        r = g["raw_id"].to_numpy()
        perm = rng.permutation(r)
        if label in rare:
            r = perm[:n]
        ids.append(np.sort(r))
    return np.sort(np.concatenate(ids))


# %% [markdown]
# **[Exécution]** Nettoyage, sous-échantillonnage, partition et régimes réduits. Les listes d'identifiants
# (`raw_id`) de chaque partie sont enregistrées avec leur empreinte SHA256.

# %%
t0 = time.time()
FEATS_ALL = feature_columns(RAW, ID_COLS, DCFG["clean"]["drop_duplicate_columns"])
df = RAW[FEATS_ALL + ["Timestamp", "file", "row_in_file", "raw_id", "Label"]]   # IP / ports / Flow ID retirés ici
del RAW
import gc; gc.collect()
rep = CleanReport()
n0 = df["Label"].replace(DCFG["labels"]["rename"]).value_counts()
df = apply_label_policy(df, DCFG["labels"]["rename"], DCFG["labels"]["exclude"], rep)
df = drop_invalid_rows(df, FEATS_ALL, DCFG["clean"]["negative_allowed"], rep)
df = deduplicate(df, FEATS_ALL, rep)
n_clean = df["Label"].value_counts()
df = subsample_for_tractability(df, DCFG["subsample"]["benign_total"], DCFG["subsample"]["cap"], DCFG["seed"])
n_sub = df["Label"].value_counts()
sp = DCFG["split"]
df["part"] = temporal_split(df, sp["window_keys"], sp["test_frac"], sp["val_frac_of_train"], sp["time_unit"])
assert df["part"].notna().all()

SPLITS_DIR = WORK / "data" / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)
manifest = {"files": {}}


def save_ids(ids: np.ndarray, name: str) -> None:
    p = SPLITS_DIR / f"{name}.npy"
    np.save(p, np.sort(ids.astype(np.int64)))
    manifest["files"][p.name] = {"n": int(len(ids)), "sha256": sha256_file(p)}


for part in ("train", "val", "test"):
    save_ids(df.loc[df["part"] == part, "raw_id"].to_numpy(), f"{part}_ids")
val_ratio = sp["val_frac_of_train"] / (1 - sp["val_frac_of_train"])
for n in DCFG["reduced"]["n_per_class"]:
    save_ids(reduce_rare(df[df["part"] == "train"], RARE_NAMES, n, DCFG["seed"]), f"reduced_N{n}_train_ids")
    save_ids(reduce_rare(df[df["part"] == "val"], RARE_NAMES, int(np.ceil(n * val_ratio)), DCFG["seed"]), f"reduced_N{n}_val_ids")
write_json(manifest, SPLITS_DIR / "manifest.json")
counts = df.groupby(["Label", "part"]).size().unstack(fill_value=0)[["train", "val", "test"]]
summary = pd.DataFrame({"avant": n0}).join(rep.to_frame(), how="left").fillna(0).astype(int)
summary["après nettoyage"] = n_clean.reindex(summary.index).fillna(0).astype(int)
summary["après sous-échant."] = n_sub.reindex(summary.index).fillna(0).astype(int)
summary = summary.join(counts, how="left").fillna(0).astype(int)
print(f"durée : {time.time() - t0:.0f} s")
display(summary)
print("fractions effectives :", (counts.sum() / counts.values.sum()).round(3).to_dict())

# %% [markdown]
# **[Exécution]** Exemple de bornes temporelles des trois parties pour quelques fenêtres : la validation et le test
# viennent bien **après** l'entraînement.

# %%
win = df.groupby(sp["window_keys"] + ["part"]).agg(n=("raw_id", "size"), t_min=("Timestamp", "min"),
                                                   t_max=("Timestamp", "max")).reset_index()
display(win[win["Label"].isin(["DoS Slowhttptest", "Bot", "Web Attack"])].sort_values(["Label", "t_min"]))

# %% [markdown]
# **Vérification** : les 7 fichiers d'identifiants recalculés ont **la même empreinte SHA256** que la partition
# figée livrée (`data/splits/manifest.json`).

# %%
ref_manifest = read_json(ROOT / "data/splits/manifest.json")
rows = [{"fichier": k, "lignes": v["n"], "SHA256 identique": v["sha256"] == ref_manifest["files"][k]["sha256"]}
        for k, v in manifest["files"].items()]
display(pd.DataFrame(rows))
check("partition figée (7 fichiers d'identifiants, SHA256)", all(r["SHA256 identique"] for r in rows))

# %% [markdown]
# ## 4. Sélection des variables, normalisation, encodage 8×8
#
# Tout est ajusté sur l'**ensemble d'ajustement** = train réduit N50 (contenu dans tous les trains utilisés), jamais
# sur la validation ni sur le test.
#
# - **Sélection** : variables constantes retirées, puis élimination gloutonne des variables **redondantes**
#   (|corrélation de Spearman| ≥ 0,99). Les variables utilisées par les contraintes passent en premier et sont
#   exemptées de l'élagage. Au plus 64 variables (pour tenir dans une matrice 8×8).
# - **Transformation réversible** : décalage (valeurs ≥ 0), `log1p` pour les variables à queue lourde,
#   standardisation (moyenne 0, écart-type 1). L'inverse exacte permet de revenir en unités brutes.

# %%
@dataclass
class SelectionResult:
    selected: list
    dropped: dict = field(default_factory=dict)


def select_features(fit, cols, priority, max_features, min_unique, rho_max):
    """Retire les variables constantes puis les redondantes (|Spearman| ≥ rho_max), les prioritaires d'abord."""
    res = SelectionResult(selected=[])
    order = [c for c in priority if c in cols] + [c for c in cols if c not in priority]
    nun = fit[order].nunique()
    alive = []
    for c in order:
        if nun[c] < min_unique:
            res.dropped[c] = "constante sur l'ensemble d'ajustement"
        else:
            alive.append(c)
    rho = np.abs(np.corrcoef(fit[alive].rank(method="average").to_numpy(dtype=np.float64), rowvar=False))
    kept_idx = []
    for i, c in enumerate(alive):
        hit = [] if c in priority else [j for j in kept_idx if rho[i, j] >= rho_max]
        if hit:
            j = max(hit, key=lambda k: rho[i, k])
            res.dropped[c] = f"redondante avec '{alive[j]}' (|rho|={rho[i, j]:.4f})"
        elif len(kept_idx) >= max_features:
            res.dropped[c] = f"au-delà de {max_features} variables"
        else:
            kept_idx.append(i)
    res.selected = [alive[i] for i in kept_idx]
    return res


@dataclass
class FeatureTransformer:
    """z = (log1p(x + shift) si log, sinon x + shift, − moyenne) / écart-type ; inverse exacte."""
    features: list
    shift: list = field(default_factory=list)
    log: list = field(default_factory=list)
    mean: list = field(default_factory=list)
    std: list = field(default_factory=list)
    integer: list = field(default_factory=list)
    lo: list = field(default_factory=list)
    hi: list = field(default_factory=list)

    def fit(self, df, heavy_tail_ratio):
        X = df[self.features].to_numpy(dtype=np.float64)
        self.shift = [float(max(0.0, -m)) for m in X.min(axis=0)]
        Xs = X + np.asarray(self.shift)
        q50, q99, mx = np.quantile(Xs, 0.5, axis=0), np.quantile(Xs, 0.99, axis=0), Xs.max(axis=0)
        self.log = [bool(a / (m + 1) > heavy_tail_ratio or b / (a + 1) > heavy_tail_ratio) for a, m, b in zip(q99, q50, mx)]
        T = self._forward_unscaled(X)
        self.mean = T.mean(axis=0).tolist()
        sd = T.std(axis=0)
        self.std = np.where(sd > 0, sd, 1.0).tolist()
        self.integer = [bool(np.all(np.equal(np.mod(X[:, j], 1), 0))) for j in range(X.shape[1])]
        self.lo, self.hi = X.min(axis=0).tolist(), X.max(axis=0).tolist()
        return self

    def _forward_unscaled(self, X):
        Xs = X + np.asarray(self.shift)
        lg = np.asarray(self.log)
        out = Xs.copy()
        out[:, lg] = np.log1p(np.maximum(Xs[:, lg], 0.0))
        return out

    def transform(self, X):
        """Espace brut -> espace normalisé."""
        if isinstance(X, pd.DataFrame):
            X = X[self.features].to_numpy(dtype=np.float64)
        return (self._forward_unscaled(X) - np.asarray(self.mean)) / np.asarray(self.std)

    def inverse_transform(self, Z):
        """Espace normalisé -> espace brut (sans arrondi : le post-traitement est séparé)."""
        T = np.asarray(Z, dtype=np.float64) * np.asarray(self.std) + np.asarray(self.mean)
        lg = np.asarray(self.log)
        T[:, lg] = np.expm1(np.clip(T[:, lg], None, 50.0))
        return T - np.asarray(self.shift)


# %% [markdown]
# **[Exécution]** Sélection et ajustement, puis écriture des tables traitées (une par partie : variables retenues,
# label, identifiant ; plus aucune colonne d'identification réseau ni d'horodatage).

# %%
fc = DCFG["features"]
cols = feature_columns(df, ID_COLS + ["part"], DCFG["clean"]["drop_duplicate_columns"])
fit_ids = np.load(SPLITS_DIR / f"{DCFG['fit_set']}.npy")
fit_df = df[df["raw_id"].isin(fit_ids)]
assert (fit_df["part"] == "train").all(), "l'ensemble d'ajustement doit être dans le train"
sel = select_features(fit_df, cols, fc["priority"], fc["max_features"], fc["min_unique_train"], fc["redundancy_spearman"])
TF = FeatureTransformer(sel.selected).fit(fit_df, fc["heavy_tail_ratio"])
FEATURES = TF.features
PROC_DIR = WORK / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)
cid = {c: i for i, c in enumerate(CLASSES)}
PROC = {}
for part in ("train", "val", "test"):
    sub = df[df["part"] == part]
    out = sub[FEATURES].astype(np.float64).copy()
    out["label"] = sub["Label"].to_numpy()
    out["y"] = sub["Label"].map(cid).astype(np.int64).to_numpy()
    out["raw_id"] = sub["raw_id"].to_numpy()
    PROC[part] = out.reset_index(drop=True)
    PROC[part].to_parquet(PROC_DIR / f"{part}.parquet", index=False)
(PROC_DIR / "transformer.json").write_text(json.dumps(asdict(TF), indent=2), encoding="utf-8")
del df
print(f"{len(FEATURES)} variables retenues, {len(sel.dropped)} exclues ; log1p sur {sum(TF.log)}")
display(pd.DataFrame([{"variable exclue": f, "raison": r} for f, r in sel.dropped.items()]))
display(pd.DataFrame({"variable": FEATURES, "log1p": TF.log, "entière": TF.integer,
                      "moyenne (transformée)": np.round(TF.mean, 3), "écart-type": np.round(TF.std, 3)}).head(15))

# %% [markdown]
# **Vérification** : transformation identique au fichier livré, et contenu des tables traitées identique (empreinte
# des valeurs).

# %%
check("variables retenues et transformation (transformer.json)",
      read_json(ROOT / "data/processed/transformer.json") == json.loads(json.dumps(asdict(TF))))
for part in ("train", "val", "test"):
    ref = pd.read_parquet(ROOT / f"data/processed/{part}.parquet")
    check(f"table traitée « {part} » ({len(PROC[part]):,} lignes)", content_sha256(ref) == content_sha256(PROC[part]))

# %% [markdown]
# **[Exécution]** Aller-retour de la transformation sur l'ensemble d'ajustement : l'erreur doit être de l'ordre de
# la précision machine.

# %%
raw_fit = PROC["train"][PROC["train"]["raw_id"].isin(fit_ids)]
back = TF.inverse_transform(TF.transform(raw_fit))
rel = np.abs(back - raw_fit[FEATURES].to_numpy()) / np.maximum(np.abs(raw_fit[FEATURES].to_numpy()), 1.0)
print(f"erreur relative max de l'aller-retour : {rel.max():.2e}")

# %% [markdown]
# ### Encodage 8×8
#
# Les variables normalisées sont rangées ligne par ligne dans une matrice 8×8 ; les cases restantes sont du
# remplissage à 0. C'est le format « image » demandé par la fiche ; il ne crée **aucune relation spatiale réelle**
# entre variables voisines (d'où le choix d'un générateur MLP, et non convolutif).

# %%
SIDE = 8


def to_matrix(X: np.ndarray, side: int = SIDE) -> np.ndarray:
    """(n, d) -> (n, side, side), remplissage à 0."""
    n, d = X.shape
    out = np.zeros((n, side * side), dtype=X.dtype)
    out[:, :d] = X
    return out.reshape(n, side, side)


def from_matrix(M: np.ndarray, n_features: int) -> np.ndarray:
    """(n, side, side) -> (n, d) en ignorant le remplissage."""
    return M.reshape(M.shape[0], -1)[:, :n_features]


Zfit = TF.transform(raw_fit).astype(np.float32)
assert np.array_equal(from_matrix(to_matrix(Zfit), len(FEATURES)), Zfit)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # palette du projet
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#0f4a96", "#519ced", "#efefef", "#f18a59", "#b3262a"])
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})
fig, axes = plt.subplots(1, len(RARE), figsize=(2.1 * len(RARE), 2.6))
yfit = raw_fit["y"].to_numpy()
for ax, c in zip(axes, RARE):
    ax.imshow(to_matrix(Zfit[yfit == c].mean(0, keepdims=True))[0], cmap=DIVERGING, vmin=-3, vmax=3)
    ax.set_title(CLASSES[c], fontsize=8); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
fig.suptitle("Flux moyen par classe rare (train N50), encodage 8×8 — bleu : sous la moyenne, rouge : au-dessus", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5. Contraintes de plausibilité et post-traitement
#
# ### 5.1 Le catalogue
#
# Un flux réseau obéit à des lois simples. Le catalogue en écrit sept types :
#
# | Type | Exemple |
# |---|---|
# | `nonneg` | une durée, un nombre de paquets sont ≥ 0 |
# | `integer` | un nombre de paquets est entier |
# | `binary` | un drapeau TCP vaut 0 ou 1 |
# | `in_set` | le protocole vaut 0, 6 (TCP) ou 17 (UDP) |
# | `bound` | au moins un paquet aller |
# | `order` | taille min ≤ taille moyenne ≤ taille max |
# | `equality` | total d'octets = nombre de paquets × taille moyenne ; débit = quantité / durée |
#
# Chaque contrainte calcule un **résidu ≥ 0** (0 = respectée). Les mêmes formules fonctionnent sur des tableaux
# numpy **et** sur des tenseurs torch : le catalogue sert à la fois à **mesurer** les violations et à construire la
# **pénalité différentiable** de la variante B (section 8).

# %%
_COL = re.compile(r"\{([^}]+)\}")


def numpy_ops() -> SimpleNamespace:
    return SimpleNamespace(abs=np.abs, maximum=np.maximum, minimum=np.minimum, where=np.where,
                           round=np.round, relu=lambda x: np.maximum(x, 0.0))


@dataclass
class Constraint:
    """Une contrainte : nom, type, variables impliquées, fonction de résidu."""
    name: str
    kind: str
    features: list
    fn: Callable = field(repr=False)
    differentiable: bool = True
    params: dict = field(default_factory=dict)

    def residual(self, cols, ops=None):
        return self.fn(cols, ops or numpy_ops())


def _compile(expr: str):
    """Compile une expression « {Col} * 2 » en fonction (colonnes, opérations) -> valeur."""
    names = _COL.findall(expr)
    code = compile(_COL.sub(lambda m: f"c[{m.group(1)!r}]", expr), "<constraint>", "eval")

    def fn(c, ops):
        return eval(code, {"__builtins__": {}}, {"c": c, "abs": ops.abs, "maximum": ops.maximum,
                                                 "minimum": ops.minimum, "where": ops.where})
    return fn, names


def build_catalog(spec: dict, features: list[str]) -> list[Constraint]:
    """Toutes les contraintes candidates dont les variables sont disponibles."""
    cat, avail = [], set(features)
    tol, eps = spec["tolerance"], spec["order_eps"]
    for f in features:
        lo = -1.0 if f in spec["nonneg_except"] else 0.0
        cat.append(Constraint(f"ge{int(lo)}[{f}]", "nonneg", [f], lambda c, o, f=f, lo=lo: o.relu(lo - c[f]), params={"lo": lo}))
    for f in spec["integer"]:
        if f in avail:
            cat.append(Constraint(f"int[{f}]", "integer", [f], lambda c, o, f=f: o.abs(c[f] - o.round(c[f])) > 1e-6,
                                  differentiable=False))
    for f in spec["binary"]:
        if f in avail:
            cat.append(Constraint(f"bin[{f}]", "binary", [f], lambda c, o, f=f: o.minimum(o.abs(c[f]), o.abs(c[f] - 1.0))))
    for f, vals in spec["in_set"].items():
        if f in avail:
            def fn_set(c, o, f=f, vals=vals):
                d = o.abs(c[f] - float(vals[0]))
                for v in vals[1:]:
                    d = o.minimum(d, o.abs(c[f] - float(v)))
                return d
            cat.append(Constraint(f"set[{f}]", "in_set", [f], fn_set))
    for f, b in spec["ge_bound"].items():
        if f in avail:
            cat.append(Constraint(f"ge{b}[{f}]", "bound", [f], lambda c, o, f=f, b=b: o.relu(float(b) - c[f]), params={"lo": float(b)}))
    for a, b in spec["order"]:
        if a in avail and b in avail:
            cat.append(Constraint(f"{a} <= {b}", "order", [a, b],
                                  lambda c, o, a=a, b=b: o.relu(c[a] - c[b] - eps * (o.abs(c[b]) + 1.0)),
                                  params={"a": a, "b": b, "eps": eps}))
    for e in spec["equality"]:
        lhs, n1 = _compile(e["lhs"])
        rhs, n2 = _compile(e["rhs"])
        when, n3 = _compile(e["when"]) if e.get("when") else (None, [])
        names = sorted(set(n1 + n2 + n3))
        if not set(names) <= avail:
            continue

        def fn_eq(c, o, lhs=lhs, rhs=rhs, when=when):
            r = rhs(c, o)
            gap = o.relu(o.abs(lhs(c, o) - r) - (tol["atol"] + tol["rtol"] * o.abs(r)))
            return gap if when is None else o.where(when(c, o), gap, 0.0 * gap)
        cat.append(Constraint(e["name"], "equality", names, fn_eq, params={"lhs": lhs, "rhs": rhs, "when": when}))
    return cat


def violation_matrix(cat, df) -> pd.DataFrame:
    """Booléens (lignes × contraintes) : True = violée. Une entrée non finie viole toute contrainte qui l'utilise."""
    cols = {f: df[f].to_numpy(dtype=np.float64) for f in set().union(*(c.features for c in cat))}
    finite = {f: np.isfinite(v) for f, v in cols.items()}
    out = {}
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for c in cat:
            r = np.asarray(c.residual(cols), dtype=np.float64)
            bad_input = ~np.logical_and.reduce([finite[f] for f in c.features])
            out[c.name] = (np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0) > 0) | bad_input
    return pd.DataFrame(out, index=df.index)


def respect_table(cat, df, labels) -> pd.DataFrame:
    """Taux de respect global et minimum par classe de chaque contrainte."""
    V = violation_matrix(cat, df)
    per_class = (~V).groupby(labels.to_numpy()).mean()
    return pd.DataFrame({"kind": [c.kind for c in cat], "features": [" | ".join(c.features) for c in cat],
                         "rate": (~V).mean().to_numpy(), "min_class_rate": per_class.min().to_numpy(),
                         "worst_class": per_class.idxmin().to_numpy(),
                         "differentiable": [c.differentiable for c in cat]}, index=[c.name for c in cat])


# %% [markdown]
# **[Exécution]** On ne garde que les contraintes que le **réel** respecte sur l'ensemble d'ajustement (taux global
# ≥ 99,9 % et taux minimal par classe ≥ 99 %).

# %%
train_proc = PROC["train"]
fit_proc = train_proc[train_proc["raw_id"].isin(fit_ids)]
CAT_ALL = build_catalog(SPEC, FEATURES)
t_fit = respect_table(CAT_ALL, fit_proc, fit_proc["label"])
t_all = respect_table(CAT_ALL, train_proc, train_proc["label"])
CATALOG = t_fit.copy()
CATALOG["rate_full_train"] = t_all["rate"]
CATALOG["kept"] = (CATALOG["rate"] >= SPEC["keep"]["min_rate"]) & (CATALOG["min_class_rate"] >= SPEC["keep"]["min_class_rate"])
KEPT = CATALOG.index[CATALOG["kept"]].tolist()
CAT = [c for c in CAT_ALL if c.name in set(KEPT)]
display(CATALOG.groupby("kind").agg(candidates=("rate", "size"), retenues=("kept", "sum"), differentiables=("differentiable", "sum")))
print("contraintes rejetées (le réel ne les respecte pas assez) :")
display(CATALOG.loc[~CATALOG["kept"], ["kind", "rate", "min_class_rate", "worst_class", "rate_full_train"]].round(4))
check(f"contraintes retenues ({len(KEPT)})", read_json(ROOT / "data/processed/constraints_kept.json")["kept"] == KEPT)

# %% [markdown]
# ### 5.2 Post-traitement commun à tous les générateurs
#
# Les données générées par **toutes** les méthodes passent par le **même** post-traitement, volontairement minimal
# pour que l'apport de la pénalité de B reste mesurable :
# 1. retour en unités brutes ;
# 2. arrondi des variables entières ;
# 3. borne inférieure physique (0, ou −1 pour les fenêtres TCP inconnues) ;
# 4. drapeaux binaires ramenés dans [0, 1] ;
# 5. « zéro exact » : pour une variable décimale qui vaut souvent 0 dans le réel, une valeur inférieure à la moitié
#    de la plus petite valeur positive observée devient 0 ;
# 6. catégorie la plus proche (protocole ∈ {0, 6, 17}).
#
# **Aucune** contrainte d'ordre ou d'égalité n'est réparée.

# %%
def to_raw(Z, tf) -> pd.DataFrame:
    """Espace normalisé -> tableau brut (avant post-traitement)."""
    return pd.DataFrame(tf.inverse_transform(Z), columns=tf.features)


def zero_snap_thresholds(fit, tf, min_zero_mass=0.01) -> dict:
    """Seuils « zéro exact » (variables non entières ayant au moins 1 % de zéros sur l'ensemble d'ajustement)."""
    out = {}
    for f, is_int in zip(tf.features, tf.integer):
        v = fit[f].to_numpy(dtype=np.float64)
        if not is_int and (v == 0).mean() >= min_zero_mass and (v > 0).any():
            out[f] = float(v[v > 0].min() / 2.0)
    return out


def postprocess(raw, tf, spec, snap=None) -> pd.DataFrame:
    """Zéro exact, arrondi des entiers, bornes, binaires, catégorie la plus proche."""
    out = raw.copy()
    for f, thr in (snap or {}).items():
        v = out[f].to_numpy()
        out[f] = np.where(np.abs(v) < thr, 0.0, v)
    for f, is_int in zip(tf.features, tf.integer):
        if is_int:
            out[f] = np.round(out[f])
        out[f] = np.maximum(out[f], -1.0 if f in spec["nonneg_except"] else 0.0)
        if f in spec["binary"]:
            out[f] = np.minimum(out[f], 1.0)
    for f, vals in spec.get("in_set", {}).items():
        if f in out.columns:
            v = np.asarray(vals, dtype=np.float64)
            x = out[f].to_numpy(dtype=np.float64)
            out[f] = v[np.argmin(np.abs(x[:, None] - v[None, :]), axis=1)]
    return out


def violation_summary(cat, raw) -> dict:
    """Part des lignes violant au moins une contrainte, par type et au total."""
    V = violation_matrix(cat, raw)
    kinds = pd.Series({c.name: c.kind for c in cat})
    res = {f"rows_any[{k}]": float(V.loc[:, kinds[kinds == k].index].any(axis=1).mean()) for k in kinds.unique()}
    non_int = kinds[kinds != "integer"].index
    res["rows_any[all]"] = float(V.any(axis=1).mean())
    res["rows_any[all_but_integer]"] = float(V.loc[:, non_int].any(axis=1).mean())
    res["cell_rate[all_but_integer]"] = float(V.loc[:, non_int].to_numpy().mean())
    return res


SNAP = zero_snap_thresholds(fit_proc, TF)
check(f"seuils « zéro exact » ({len(SNAP)} variables)", read_json(ROOT / "data/processed/postprocess.json")["zero_snap"] == SNAP)
print("violations sur les données réelles (train N50), par type :")
display(pd.Series(violation_summary(CAT, fit_proc[FEATURES]), name="réel").to_frame().T.round(4))

# %% [markdown]
# ## 6. Partitions de travail et régimes réduits
#
# Une **partition de travail** regroupe le tableau brut, sa version normalisée `Z` (entrée des modèles) et les
# étiquettes `y`.

# %%
@dataclass
class Split:
    raw: pd.DataFrame
    Z: np.ndarray
    y: np.ndarray


def load_split(part: str, ids_name: str | None = None) -> Split:
    """Partie ``part`` (train/val/test), éventuellement restreinte à une liste d'identifiants."""
    d = PROC[part]
    if ids_name:
        d = d[d["raw_id"].isin(np.load(SPLITS_DIR / f"{ids_name}.npy"))].reset_index(drop=True)
    return Split(raw=d, Z=TF.transform(d).astype(np.float32), y=d["y"].to_numpy(dtype=np.int64))


TEST = load_split("test")
TRAIN_FULL, VAL_FULL = load_split("train"), load_split("val")
TRAINS = {r: load_split("train", f"{r}_train_ids") for r in ("reduced_N50", "reduced_N200")}
VALS = {r: load_split("val", f"{r}_val_ids") for r in ("reduced_N50", "reduced_N200")}
eff = pd.DataFrame({"train complet": pd.Series(TRAIN_FULL.y).value_counts(), "train N200": pd.Series(TRAINS["reduced_N200"].y).value_counts(),
                    "train N50": pd.Series(TRAINS["reduced_N50"].y).value_counts(), "val N50": pd.Series(VALS["reduced_N50"].y).value_counts(),
                    "val complète": pd.Series(VAL_FULL.y).value_counts(), "test": pd.Series(TEST.y).value_counts()}).sort_index()
eff.index = [CLASSES[i] + (" (rare)" if i in RARE else "") for i in eff.index]
eff.loc["Total"] = eff.sum()
display(eff)

# %% [markdown]
# ## 7. Protocole d'utilité et références (réel seul, SMOTE)
#
# ### 7.1 Métriques
#
# Matrice de confusion, puis précision, rappel et F1 par classe. Métriques principales : **F1 macro** (moyenne sur
# les 11 classes) et **rappel moyen des classes rares**. Intervalles de confiance à 95 % par **bootstrap** du test
# (mêmes rééchantillons pour toutes les graines).

# %%
def confusion(y, p, k):
    return np.bincount(y * k + p, minlength=k * k).reshape(k, k)


def per_class(cm):
    tp = np.diag(cm).astype(np.float64)
    pred, true = cm.sum(axis=0), cm.sum(axis=1)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return {"precision": prec, "recall": rec, "f1": f1}


def summary_metrics(y, p, k, rare):
    cm = confusion(y, p, k)
    m = per_class(cm)
    return {"f1_macro": float(m["f1"].mean()), "recall_rare": float(m["recall"][rare].mean()),
            "f1_rare": float(m["f1"][rare].mean()), "precision_macro": float(m["precision"].mean()),
            "accuracy": float(np.trace(cm) / cm.sum())}


def bootstrap_ci(y, preds, k, rare, n_boot, alpha, seed):
    """IC percentile des métriques moyennées sur les graines (mêmes rééchantillons du test pour chaque graine)."""
    rng = np.random.default_rng(seed)
    keys = ["f1_macro", "recall_rare", "f1_rare"]
    acc = {key: np.empty(n_boot) for key in keys}
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        vals = [summary_metrics(y[idx], p[idx], k, rare) for p in preds]
        for key in keys:
            acc[key][b] = np.mean([v[key] for v in vals])
    return {key: (float(np.quantile(a, alpha / 2)), float(np.quantile(a, 1 - alpha / 2))) for key, a in acc.items()}


def paired_bootstrap_diff(y, preds_a, preds_b, k, rare, n_boot, alpha, seed, keys=("f1_macro", "recall_rare")):
    """Différence appariée (a − b) sur les mêmes rééchantillons du test : écart observé, IC, p bootstrap bilatéral."""
    def stat(idx, preds):
        vals = [summary_metrics(y[idx], p[idx], k, rare) for p in preds]
        return {key: float(np.mean([v[key] for v in vals])) for key in keys}
    rng = np.random.default_rng(seed)
    full = np.arange(len(y))
    obs_a, obs_b = stat(full, preds_a), stat(full, preds_b)
    acc = {key: np.empty(n_boot) for key in keys}
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        sa, sb = stat(idx, preds_a), stat(idx, preds_b)
        for key in keys:
            acc[key][b] = sa[key] - sb[key]
    out = {}
    for key, d in acc.items():
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        out[key] = {"diff": obs_a[key] - obs_b[key], "ci_lo": float(np.quantile(d, alpha / 2)),
                    "ci_hi": float(np.quantile(d, 1 - alpha / 2)), "p_boot": float(min(1.0, p))}
    return out


def holm(pvals):
    """Correction de Holm-Bonferroni (p ajustées, monotones, plafonnées à 1)."""
    p = np.asarray(pvals, dtype=float)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


# %% [markdown]
# ### 7.2 Augmentation et classifieurs
#
# **Règle commune à toutes les augmentations** : pour chaque classe rare c, on ajoute **r × n_train(c)** lignes
# (r ∈ {1, 4}) — la même quantité pour SMOTE et pour A, B, C. Les classifieurs d'évaluation (forêt aléatoire,
# LightGBM, perceptron multicouche) sont **distincts** de tout réseau utilisé pour entraîner les générateurs.

# %%
def target_counts(y, rare_ids, ratio) -> dict:
    return {c: int(round(ratio * int((y == c).sum()))) for c in rare_ids}


def smote_augment(Z, y, rare_ids, ratio, k_neighbors, seed):
    """Réel + SMOTE (les lignes réelles d'abord, inchangées)."""
    strategy = {c: int((y == c).sum()) + n for c, n in target_counts(y, rare_ids, ratio).items()}
    Zr, yr = SMOTE(sampling_strategy=strategy, k_neighbors=k_neighbors, random_state=seed).fit_resample(Z, y)
    assert np.array_equal(Zr[: len(Z)], Z)
    return Zr.astype(np.float32), yr


def concat_synthetic(Z, y, Zs, ys):
    return np.concatenate([Z, Zs]).astype(np.float32), np.concatenate([y, ys])


def make_classifier(name, seed, params):
    p = dict(params)
    if name == "rf":
        return RandomForestClassifier(random_state=seed, **p)
    if name == "lgbm":
        return LGBMClassifier(random_state=seed, **p)
    if name == "mlp":
        p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
        return MLPClassifier(random_state=seed, **p)
    raise ValueError(name)


def run_tag(regime, aug, ratio, model, seed):
    return f"{regime}__{aug}__r{ratio:g}__{model}__s{seed}"


def per_run_row(tag, keys, y_true, pred, extra):
    """Ligne de résultats d'une exécution : résumé + métriques par classe."""
    row = {"tag": tag, **keys, **extra, **summary_metrics(y_true, pred, K, RARE)}
    m = per_class(confusion(y_true, pred, K))
    for i, c in enumerate(CLASSES):
        for name in ("recall", "precision", "f1"):
            row[f"{name}[{c}]"] = float(m[name][i])
    return row


def aggregate(runs, preds, y_test, boot, group):
    """Moyenne ± écart-type sur les graines et IC bootstrap du test."""
    rows = []
    for key, g in runs.groupby(group, sort=False):
        ci = bootstrap_ci(y_test, [preds[t] for t in g["tag"]], K, RARE, boot["n"], boot["alpha"], boot["seed"])
        row = dict(zip(group, key if isinstance(key, tuple) else (key,)))
        row["n_seeds"] = len(g)
        for m in ("f1_macro", "recall_rare", "f1_rare", "precision_macro"):
            row[f"{m}_mean"], row[f"{m}_std"] = g[m].mean(), g[m].std(ddof=1) if len(g) > 1 else 0.0
            if m in ci:
                row[f"{m}_ci_lo"], row[f"{m}_ci_hi"] = ci[m]
        for c in [col for col in g.columns if col.startswith(("recall[", "f1["))]:
            row[c] = g[c].mean()
        rows.append(row)
    return pd.DataFrame(rows)


# %% [markdown]
# ### 7.3 La boucle de la grille
#
# Une exécution = (régime, augmentation, ratio, classifieur, graine). Le classifieur est entraîné sur le train réduit
# (éventuellement augmenté) et prédit le **test réel complet**. Les exécutions déjà faites (même identifiant) ne
# sont pas refaites ; les exécutions **MLP** sont relues depuis les prédictions livrées, sauf en mode
# `RECALCUL_COMPLET`.

# %%
REF_PRED_DIR = ROOT / "runs" / "utility_preds"
RUNS: dict[str, dict] = {}         # tag -> ligne de résultats
PREDS: dict[str, np.ndarray] = {}  # tag -> prédictions sur le test
REF_RUNS = pd.concat([pd.read_csv(ROOT / "results/utility/baselines/runs.csv"),
                      pd.read_csv(ROOT / "results/utility/main/runs.csv")]).drop_duplicates("tag").set_index("tag")


def run_grid(regimes, augmenters, ratios, models, seeds, synth_loader=None, live_models=("rf", "lgbm")):
    """Exécute (ou relit) toutes les combinaisons ; renvoie la liste des identifiants."""
    tags = []
    for regime in regimes:
        train = TRAINS[regime]
        for aug in augmenters:
            for ratio in ([0] if aug == "none" else ratios):
                for model in models:
                    for seed in seeds:
                        tag = run_tag(regime, aug, ratio, model, seed)
                        tags.append(tag)
                        if tag in RUNS:
                            continue
                        keys = {"regime": regime, "augmenter": aug, "ratio": ratio, "model": model, "seed": seed}
                        if model in live_models or RECALCUL_COMPLET:
                            t0 = time.time()
                            set_seed(seed)
                            if aug == "none":
                                Z, y = train.Z, train.y
                            elif aug == "smote":
                                Z, y = smote_augment(train.Z, train.y, RARE, ratio, UCFG["smote"]["k_neighbors"], seed)
                            else:
                                Z, y = synth_loader(regime, aug, train, ratio, seed)
                            clf = make_classifier(model, seed, UCFG["classifiers"][model]).fit(Z, y)
                            PREDS[tag] = clf.predict(TEST.Z).astype(np.int64)
                            extra = {"n_train": int(len(y)), "n_added": int(len(y) - len(train.y)),
                                     "seconds": round(time.time() - t0, 1), "source": "recalculé"}
                        else:
                            PREDS[tag] = np.load(REF_PRED_DIR / f"{tag}.npz")["test"]
                            extra = {"n_train": int(REF_RUNS.loc[tag, "n_train"]), "n_added": int(REF_RUNS.loc[tag, "n_added"]),
                                     "seconds": float(REF_RUNS.loc[tag, "seconds"]), "source": "prédictions livrées"}
                        RUNS[tag] = per_run_row(tag, keys, TEST.y, PREDS[tag], extra)
    return tags


def compare_runs(tags, label):
    """Compare les F1 macro recalculés aux fichiers de résultats livrés."""
    d = pd.DataFrame([RUNS[t] for t in tags]).set_index("tag")
    d["F1 livré"] = REF_RUNS.loc[d.index, "f1_macro"]
    d["écart"] = (d["f1_macro"] - d["F1 livré"]).abs()
    live = d[d["source"] == "recalculé"]
    if len(live):
        check(f"{label} : {len(live)} exécutions recalculées (F1 macro)", bool((live["écart"] <= 1e-12).all()),
              f"écart max {live['écart'].max():.2e}")
    return d


# %% [markdown]
# ### 7.4 Références du Jour 1 : réel seul et SMOTE
#
# **[Exécution]** Grille des références : {réel seul, SMOTE r=1, SMOTE r=4} × {forêt aléatoire, LightGBM, MLP} ×
# 3 graines × {N200, N50}. Forêt aléatoire et LightGBM recalculés (≈ 10 min).

# %%
t0 = time.time()
B = UCFG["baselines"]
base_tags = run_grid(B["regimes"], B["augmenters"], B["ratios"], B["models"], UCFG["seeds"])
print(f"durée : {time.time() - t0:.0f} s")
d = compare_runs(base_tags, "références (réel seul, SMOTE)")
BASE_RUNS = pd.DataFrame([RUNS[t] for t in base_tags])
BASE_SUM = aggregate(BASE_RUNS, PREDS, TEST.y, UCFG["bootstrap"], ["regime", "augmenter", "ratio", "model"])
cols = ["regime", "augmenter", "ratio", "model", "f1_macro_mean", "f1_macro_ci_lo", "f1_macro_ci_hi", "recall_rare_mean"]
display(BASE_SUM[cols].sort_values(["regime", "model", "augmenter", "ratio"]).round(4).reset_index(drop=True))
ref_bs = pd.read_csv(ROOT / "results/utility/baselines/summary.csv")
m = BASE_SUM.merge(ref_bs, on=["regime", "augmenter", "ratio", "model"], suffixes=("", "_ref"))
check("références : résumé avec IC bootstrap", bool(np.allclose(m[["f1_macro_mean", "f1_macro_ci_lo", "f1_macro_ci_hi"]].to_numpy(),
                                                                m[["f1_macro_mean_ref", "f1_macro_ci_lo_ref", "f1_macro_ci_hi_ref"]].to_numpy(),
                                                                rtol=0, atol=1e-12)))

# %% [markdown]
# ## 8. Le modèle WGAN-GP (A, B, C) et la pénalité de plausibilité
#
# ### 8.1 Générateur, critique, pénalité de gradient
#
# - **Générateur** G(z, classe) : bruit gaussien (dimension 64) concaténé à un plongement appris de la classe →
#   perceptron à 3 couches cachées → les 53 variables normalisées.
# - **Critique** D(x, classe) : donne une note de « réalisme » (pas une probabilité). Pas de normalisation par lot
#   (incompatible avec la pénalité de gradient).
# - **Perte de Wasserstein** : D cherche à maximiser E[D(réel)] − E[D(faux)] ; G cherche à maximiser E[D(faux)].
# - **Pénalité de gradient** (Gulrajani et al., 2017) : on impose à D d'avoir une norme de gradient proche de 1 sur
#   des points interpolés entre réel et faux de même classe. 5 pas de D par pas de G.
# - **Tête auxiliaire** (variante C) : une branche de la critique apprend à **reconnaître la classe** d'un flux
#   (sans voir l'étiquette) ; G est récompensé quand ses flux sont reconnus comme appartenant à la classe demandée.
#
# Implémentation originale (aucun code tiers repris).

# %%
class ClassEmbedding(nn.Module):
    def __init__(self, n_classes, dim):
        super().__init__()
        self.emb = nn.Embedding(n_classes, dim)

    def forward(self, y):
        return self.emb(y)


def mlp(sizes, act, final_act=None):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act)
    if final_act is not None:
        layers.append(final_act)
    return nn.Sequential(*layers)


class Generator(nn.Module):
    """G(bruit, classe) -> vecteur de variables normalisées."""
    def __init__(self, n_features, n_classes, z_dim, emb_dim, hidden):
        super().__init__()
        self.z_dim = z_dim
        self.emb = ClassEmbedding(n_classes, emb_dim)
        self.net = mlp([z_dim + emb_dim, *hidden, n_features], nn.LeakyReLU(0.2))

    def forward(self, z, y):
        return self.net(torch.cat([z, self.emb(y)], dim=1))


class Critic(nn.Module):
    """D(x, classe) -> score ; ``aux_classes`` > 0 ajoute la tête auxiliaire de classification (C)."""
    def __init__(self, n_features, n_classes, emb_dim, hidden, aux_classes=0):
        super().__init__()
        self.emb = ClassEmbedding(n_classes, emb_dim)
        self.body = mlp([n_features + emb_dim, *hidden], nn.LeakyReLU(0.2), nn.LeakyReLU(0.2))
        self.head = nn.Linear(hidden[-1], 1)
        self.aux = nn.Linear(hidden[-1], aux_classes) if aux_classes else None
        self.aux_body = mlp([n_features, *hidden], nn.LeakyReLU(0.2), nn.LeakyReLU(0.2)) if aux_classes else None

    def forward(self, x, y):
        return self.head(self.body(torch.cat([x, self.emb(y)], dim=1))).squeeze(1)

    def classify(self, x):
        return self.aux(self.aux_body(x))


def gradient_penalty(critic, real, fake, y):
    """E[(||∇ D(x̂, y)||₂ − 1)²] sur des interpolations réel/faux de même classe."""
    eps = torch.rand(real.size(0), 1, device=real.device)
    xh = (eps * real + (1 - eps) * fake).requires_grad_(True)
    grad, = torch.autograd.grad(critic(xh, y).sum(), xh, create_graph=True)
    return ((grad.norm(2, dim=1) - 1.0) ** 2).mean()


def build_models(cfg, n_features, n_classes):
    m = cfg["model"]
    aux = n_classes if cfg.get("aux", {}).get("weight", 0) > 0 else 0
    return (Generator(n_features, n_classes, m["z_dim"], m["emb_dim"], m["g_hidden"]),
            Critic(n_features, n_classes, m["emb_dim"], m["d_hidden"], aux_classes=aux))


G, D = build_models(gan_config("C_N50"), len(FEATURES), K)
print(G)
print(D)
print(f"paramètres : G = {sum(p.numel() for p in G.parameters()):,} ; D (avec tête auxiliaire) = {sum(p.numel() for p in D.parameters()):,}")

# %% [markdown]
# ### 8.2 Tirage des lignes réelles : empirique (A, B) ou équilibré (C)
#
# - **empirique** : les lignes réelles sont tirées uniformément ; une classe rare (50 lignes) est donc presque
#   jamais vue par la critique ;
# - **équilibré** : on tire d'abord une classe uniformément, puis une ligne de cette classe : chaque classe rare est
#   vue aussi souvent que BENIGN.

# %%
class RowSampler:
    """Tire des mini-lots de lignes réelles (Z, y), selon le mode « empirical » ou « balanced »."""
    def __init__(self, Z, y, n_classes, device, mode, generator):
        self.Z = torch.as_tensor(Z, dtype=torch.float32, device=device)
        self.y = torch.as_tensor(np.asarray(y), dtype=torch.long, device=device)
        self.mode, self.g, self.device = mode, generator, device
        self.order = torch.argsort(self.y, stable=True)
        self.counts = torch.bincount(self.y, minlength=n_classes)
        self.starts = torch.cumsum(self.counts, 0) - self.counts
        self.present = torch.nonzero(self.counts > 0).flatten()

    def sample(self, n):
        if self.mode == "empirical":
            idx = torch.randint(0, len(self.y), (n,), device=self.device, generator=self.g)
            return self.Z[idx], self.y[idx]
        if self.mode == "balanced":
            cls = self.present[torch.randint(0, len(self.present), (n,), device=self.device, generator=self.g)]
            u = torch.rand(n, device=self.device, generator=self.g)
            off = torch.minimum((u * self.counts[cls]).long(), self.counts[cls] - 1)
            idx = self.order[self.starts[cls] + off]
            return self.Z[idx], self.y[idx]
        raise ValueError(self.mode)


demo = RowSampler(TRAINS["reduced_N50"].Z, TRAINS["reduced_N50"].y, K, torch.device("cpu"), "empirical",
                  torch.Generator().manual_seed(0))
share = {}
for mode in ("empirical", "balanced"):
    demo.mode = mode
    _, yb = demo.sample(100_000)
    share[mode] = pd.Series(yb.numpy()).value_counts(normalize=True).reindex(range(K), fill_value=0)
share = pd.DataFrame(share)
share.index = CLASSES
display(share.rename(columns={"empirical": "part tirée (empirique)", "balanced": "part tirée (équilibré)"}).round(4))

# %% [markdown]
# ### 8.3 Pénalité de plausibilité différentiable (variantes B et C)
#
# Le flux généré (espace normalisé) est ramené en **unités brutes par une inverse différentiable** de la
# transformation, puis chaque contrainte retenue (sauf l'intégralité, non différentiable) donne un résidu, rendu
# sans unité (divisé par l'écart-type de la variable, ou par l'ordre de grandeur des deux membres). La pénalité est
# la moyenne des résidus ; elle est ajoutée à la perte du générateur avec le poids λ. Pour les égalités
# conditionnelles (« débit = quantité / durée, si durée > 0 »), les lignes hors condition reçoivent des valeurs
# sûres pour éviter des gradients infinis.

# %%
def torch_ops():
    return SimpleNamespace(abs=torch.abs, maximum=torch.maximum, minimum=torch.minimum,
                           where=torch.where, round=torch.round, relu=torch.relu)


class TorchInverse(nn.Module):
    """Inverse différentiable de la transformation (z -> brut), z écrêté pour éviter les débordements."""
    def __init__(self, tf, clip_log=30.0, z_margin=3.0):
        super().__init__()
        lo = tf.transform(np.asarray([tf.lo], dtype=np.float64))[0]
        hi = tf.transform(np.asarray([tf.hi], dtype=np.float64))[0]
        self.register_buffer("zlo", torch.tensor(lo - z_margin, dtype=torch.float32))
        self.register_buffer("zhi", torch.tensor(hi + z_margin, dtype=torch.float32))
        self.register_buffer("mean", torch.tensor(tf.mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(tf.std, dtype=torch.float32))
        self.register_buffer("shift", torch.tensor(tf.shift, dtype=torch.float32))
        self.register_buffer("log", torch.tensor(tf.log, dtype=torch.bool))
        self.clip_log = clip_log

    def forward(self, z):
        z = torch.maximum(torch.minimum(z, self.zhi), self.zlo)
        t = z * self.std + self.mean
        t = torch.where(self.log, torch.expm1(torch.clamp(t, max=self.clip_log)), t)
        return t - self.shift


def _idx(names, index):
    return torch.tensor([index[f] for f in names], dtype=torch.long)


class PlausibilityPenalty(nn.Module):
    """Moyenne (contraintes × lignes) des résidus normalisés de violation."""
    def __init__(self, catalog, tf, raw_std, ref):
        super().__init__()
        self.inv = TorchInverse(tf)
        self.index = {f: i for i, f in enumerate(tf.features)}
        cons = [c for c in catalog if c.differentiable]
        self.lower = [c for c in cons if c.kind in ("nonneg", "bound")]
        self.binary = [c for c in cons if c.kind == "binary"]
        self.order = [c for c in cons if c.kind == "order"]
        self.other = [c for c in cons if c.kind not in ("nonneg", "bound", "binary", "order")]
        self.register_buffer("sd", torch.tensor([raw_std[f] + 1e-6 for f in tf.features], dtype=torch.float32))
        self.register_buffer("lo_idx", _idx([c.features[0] for c in self.lower], self.index))
        self.register_buffer("lo_val", torch.tensor([c.params["lo"] for c in self.lower], dtype=torch.float32))
        self.register_buffer("bin_idx", _idx([c.features[0] for c in self.binary], self.index))
        self.register_buffer("a_idx", _idx([c.params["a"] for c in self.order], self.index))
        self.register_buffer("b_idx", _idx([c.params["b"] for c in self.order], self.index))
        self.eps = self.order[0].params["eps"] if self.order else 0.0
        self.ops = torch_ops()
        self.safe = {}
        for c in self.other:            # valeurs sûres : une ligne réelle qui satisfait la condition « when »
            w = c.params.get("when")
            if w is None:
                continue
            with np.errstate(all="ignore"):
                ok = np.asarray(w({f: ref[f].to_numpy(dtype=np.float64) for f in c.features}, numpy_ops()), dtype=bool)
            row = ref.loc[ok].iloc[0]
            self.safe[c.name] = {f: float(row[f]) for f in c.features}

    def residuals(self, z):
        x = self.inv(z.float())
        xl = x[:, self.lo_idx]
        parts = [torch.relu(self.lo_val - xl) / self.sd[self.lo_idx]]
        xb = x[:, self.bin_idx]
        parts.append(torch.minimum(xb.abs(), (xb - 1.0).abs()) / self.sd[self.bin_idx])
        xa, xc = x[:, self.a_idx], x[:, self.b_idx]
        parts.append(torch.relu(xa - xc - self.eps * (xc.abs() + 1.0)) / (xa.abs() + xc.abs() + 1.0))
        cols = {f: x[:, i] for f, i in self.index.items()}
        for c in self.other:
            cc = cols
            if c.name in self.safe:
                with torch.no_grad():
                    ok = c.params["when"](cols, self.ops)
                cc = dict(cols)
                for f, v in self.safe[c.name].items():
                    cc[f] = torch.where(ok, cols[f], torch.full_like(cols[f], v))
            r = c.residual(cc, self.ops)
            if c.kind == "in_set":
                r = r / self.sd[self.index[c.features[0]]]
            else:
                lhs, rhs = c.params["lhs"](cc, self.ops), c.params["rhs"](cc, self.ops)
                r = r / (lhs.abs() + rhs.abs() + 1.0)
                if c.name in self.safe:
                    r = torch.where(ok, r, torch.zeros_like(r))
            parts.append(r.unsqueeze(1))
        return torch.nan_to_num(torch.cat(parts, dim=1), nan=0.0, posinf=0.0, neginf=0.0)

    def forward(self, z):
        return self.residuals(z).mean()


PENALTY = PlausibilityPenalty(CAT, TF, {f: float(fit_proc[f].std()) for f in FEATURES}, fit_proc[FEATURES])
z_real = torch.tensor(TF.transform(fit_proc[FEATURES]), dtype=torch.float32)
print(f"pénalité sur des flux réels : {float(PENALTY(z_real)):.2e} (≈ 0 attendu)")
print(f"pénalité sur du bruit gaussien : {float(PENALTY(torch.randn(2000, len(FEATURES)))):.3f}")

# %% [markdown]
# ## 9. Entraînement
#
# ### 9.1 La boucle d'entraînement
#
# À chaque itération : 5 pas de la critique (perte de Wasserstein + pénalité de gradient [+ tête auxiliaire
# entraînée sur les lignes réelles]), puis un pas du générateur (perte adverse [+ λ × plausibilité]
# [+ erreur de la tête auxiliaire sur les flux générés]). Optimiseur Adam, écrêtage des gradients. Un **instantané**
# du générateur est sauvegardé régulièrement (toutes les 1 000 itérations dans les runs complets) : c'est parmi eux
# que se fait la sélection sur la validation.

# %%
def train_gan(cfg, Z, y, n_classes, run_dir, penalty=None, device=None):
    """Entraîne un WGAN-GP conditionnel ; journal log.csv et instantanés du générateur dans run_dir."""
    dev = torch.device(device or DEV)
    tr, seed = cfg["train"], int(cfg["seed"])
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    snaps = run_dir / "snapshots"
    snaps.mkdir(parents=True, exist_ok=True)
    G, D = build_models(cfg, Z.shape[1], n_classes)
    G, D = G.to(dev), D.to(dev)
    oG = torch.optim.Adam(G.parameters(), lr=tr["lr_g"], betas=tuple(tr["betas"]))
    oD = torch.optim.Adam(D.parameters(), lr=tr["lr_d"], betas=tuple(tr["betas"]))
    sampler = RowSampler(Z, y, n_classes, dev, tr["sampler"], gen)
    lam_p, w_aux = float(cfg["plaus"]["lambda"]), float(cfg["aux"]["weight"])
    if penalty is not None:
        penalty = penalty.to(dev)
    fields = ["iter", "loss_D", "loss_G", "w_est", "gp", "plaus", "aux_D", "aux_G", "sec"]
    with open(run_dir / "log.csv", "w", newline="") as fh:
        csv.writer(fh).writerow(fields)
    Bsz, zdim, t0 = tr["batch"], cfg["model"]["z_dim"], time.time()
    acc = {k: [] for k in fields[1:-1]}
    for it in range(1, tr["iters"] + 1):
        for _ in range(tr["n_critic"]):                       # --- critique
            real, yb = sampler.sample(Bsz)
            with torch.no_grad():
                fake = G(torch.randn(Bsz, zdim, device=dev, generator=gen), yb)
            d_real, d_fake = D(real, yb), D(fake, yb)
            gp = gradient_penalty(D, real, fake, yb)
            loss_D = d_fake.mean() - d_real.mean() + tr["gp_lambda"] * gp
            aux_D = torch.zeros((), device=dev)
            if w_aux > 0:
                aux_D = F.cross_entropy(D.classify(real), yb)
                loss_D = loss_D + w_aux * aux_D
            oD.zero_grad(set_to_none=True); loss_D.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), tr["grad_clip"]); oD.step()
        _, yg = sampler.sample(Bsz)                            # --- générateur
        fake = G(torch.randn(Bsz, zdim, device=dev, generator=gen), yg)
        loss_G = -D(fake, yg).mean()
        plaus = penalty(fake) if penalty is not None else torch.zeros((), device=dev)
        aux_G = F.cross_entropy(D.classify(fake), yg) if w_aux > 0 else torch.zeros((), device=dev)
        total_G = loss_G + lam_p * plaus + w_aux * aux_G
        if not (torch.isfinite(total_G) and torch.isfinite(loss_D)):
            raise FloatingPointError(f"perte non finie à l'itération {it}")
        oG.zero_grad(set_to_none=True); total_G.backward()
        torch.nn.utils.clip_grad_norm_(G.parameters(), tr["grad_clip"]); oG.step()
        for k, v in [("loss_D", loss_D), ("loss_G", loss_G), ("w_est", d_real.mean() - d_fake.mean()), ("gp", gp),
                     ("plaus", plaus), ("aux_D", aux_D), ("aux_G", aux_G)]:
            acc[k].append(float(v.detach()))
        if it % tr["log_every"] == 0:
            with open(run_dir / "log.csv", "a", newline="") as fh:
                csv.writer(fh).writerow([it] + [np.mean(acc[k]) for k in fields[1:-1]] + [round(time.time() - t0, 1)])
            acc = {k: [] for k in fields[1:-1]}
        if it % tr["snapshot_every"] == 0:
            torch.save(G.state_dict(), snaps / f"G_{it:06d}.pt")
    return {"seconds": time.time() - t0, "iters": tr["iters"], "device": str(dev)}


@torch.no_grad()
def generate(G, counts, z_dim, seed, device="cpu", batch=8192):
    """Génère counts[c] flux (espace normalisé) pour chaque classe c, graine fixée."""
    G = G.to(device).eval()
    g = torch.Generator(device=device).manual_seed(seed)
    Zs, ys = [], []
    for c, n in counts.items():
        for s in range(0, n, batch):
            m = min(batch, n - s)
            yb = torch.full((m,), c, dtype=torch.long, device=device)
            Zs.append(G(torch.randn(m, z_dim, device=device, generator=g), yb).cpu().numpy())
            ys.append(np.full(m, c, dtype=np.int64))
    return np.concatenate(Zs).astype(np.float32), np.concatenate(ys)


# %% [markdown]
# ### 9.2 Sélection d'un instantané sur la validation
#
# Pour chaque instantané : on génère r × n_train(c) flux par classe rare, on applique le post-traitement commun,
# puis on mesure **sur la validation** (i) le F1 macro d'une forêt aléatoire entraînée sur train réduit +
# synthétique et (ii) l'écart de distribution (KS + W1)/2 entre synthétique et réel de validation. L'instantané
# retenu est celui de meilleur **rang moyen** (méthode de Borda) ; égalité → meilleur F1.

# %%
def ks_stat(a, b):
    """Statistique de Kolmogorov-Smirnov à deux échantillons."""
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a) - np.searchsorted(b, grid, side="right") / len(b))))


def ks_per_feature(X, Y):
    return np.array([ks_stat(X[:, j], Y[:, j]) for j in range(X.shape[1])])


def w1_per_feature(X, Y):
    return np.array([wasserstein_distance(X[:, j], Y[:, j]) for j in range(X.shape[1])])


def class_mean_ks(Zs, ys, Zr, yr, classes):
    return float(np.mean([ks_per_feature(Zs[ys == c], Zr[yr == c]).mean() for c in classes if (ys == c).any() and (yr == c).any()]))


def class_mean_w1(Zs, ys, Zr, yr, classes):
    return float(np.mean([w1_per_feature(Zs[ys == c], Zr[yr == c]).mean() for c in classes if (ys == c).any() and (yr == c).any()]))


def synth_postprocessed(Zs):
    """(Z post-traité, brut avant, brut après)."""
    before = to_raw(Zs, TF)
    after = postprocess(before, TF, SPEC, SNAP)
    return TF.transform(after).astype(np.float32), before, after


def evaluate_snapshot(sample_fn, train, val, ratio, seed):
    counts = target_counts(train.y, RARE, ratio)
    Zs, ys = sample_fn(counts, seed)
    Zpp, before, after = synth_postprocessed(Zs)
    clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0).fit(np.concatenate([train.Z, Zpp]),
                                                                                  np.concatenate([train.y, ys]))
    u = summary_metrics(val.y, clf.predict(val.Z), K, RARE)
    ks, w1 = class_mean_ks(Zpp, ys, val.Z, val.y, RARE), class_mean_w1(Zpp, ys, val.Z, val.y, RARE)
    return {"val_f1_macro": u["f1_macro"], "val_recall_rare": u["recall_rare"], "val_ks_rare": ks, "val_w1_rare": w1,
            "val_fid_rare": (ks + w1) / 2, "viol_before": violation_summary(CAT, before)["rows_any[all_but_integer]"],
            "viol_after": violation_summary(CAT, after)["rows_any[all_but_integer]"]}


def borda_select(df):
    """Indice de l'instantané retenu : rang moyen (F1 val décroissant, fidélité val croissante)."""
    r = (df["val_f1_macro"].rank(ascending=False) + df["val_fid_rare"].rank(ascending=True)) / 2
    return int(df.assign(_r=r).sort_values(["_r", "val_f1_macro"], ascending=[True, False]).index[0])


def select_and_save(cfg, run_dir, res_dir, info):
    """Évalue tous les instantanés d'un run, copie le meilleur (G_selected.pt), écrit les fichiers de résultats."""
    res_dir.mkdir(parents=True, exist_ok=True)
    train, val = TRAINS[cfg["regime"]], VALS[cfg["regime"]]
    G, _ = build_models(cfg, len(FEATURES), K)
    rows = []
    for snap in sorted((run_dir / "snapshots").glob("G_*.pt")):
        G.load_state_dict(torch.load(snap, map_location="cpu"))
        r = evaluate_snapshot(lambda counts, seed: generate(G, counts, cfg["model"]["z_dim"], seed, DEV), train, val,
                              cfg["select"]["ratio"], cfg["select"]["seed"])
        r["iter"] = int(snap.stem.split("_")[1])
        rows.append(r)
    sel = pd.DataFrame(rows).sort_values("iter").reset_index(drop=True)
    sel.to_csv(res_dir / "selection.csv", index=False)
    best = sel.loc[borda_select(sel)]
    best_it = int(best["iter"])
    shutil.copy(run_dir / "snapshots" / f"G_{best_it:06d}.pt", run_dir / "G_selected.pt")
    G.load_state_dict(torch.load(run_dir / "G_selected.pt", map_location="cpu"))
    Zs, ys = generate(G, target_counts(train.y, RARE, cfg["select"]["ratio"]), cfg["model"]["z_dim"], cfg["select"]["seed"], DEV)
    _, before, after = synth_postprocessed(Zs)
    write_json({"before": violation_summary(CAT, before), "after": violation_summary(CAT, after),
                "real_train_reference": violation_summary(CAT, train.raw[FEATURES])}, res_dir / "violations.json")
    write_json({"name": cfg["name"], "variant": cfg["variant"], "regime": cfg["regime"], "selected_iter": best_it,
                **{c: float(best[c]) for c in sel.columns if c != "iter"}, "train_info": info, "config": cfg},
               res_dir / "selected.json")
    shutil.copy(run_dir / "log.csv", res_dir / "log.csv")
    return sel, best_it


def train_and_select(run, iters=None, out_root=WORK / "gan"):
    """Pipeline complet d'un run : entraînement puis sélection sur la validation."""
    cfg = gan_config(run)
    if iters is not None:   # mini-entraînement : même code, budget réduit
        cfg = deep_merge(cfg, {"train": {"iters": iters, "log_every": max(iters // 6, 1), "snapshot_every": max(iters // 3, 1)}})
    run_dir, res_dir = out_root / "runs" / run, out_root / "results" / run
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    penalty = PENALTY if cfg["plaus"]["lambda"] > 0 else None
    info = train_gan(cfg, TRAINS[cfg["regime"]].Z, TRAINS[cfg["regime"]].y, K, run_dir, penalty)
    sel, best_it = select_and_save(cfg, run_dir, res_dir, info)
    return info, sel, best_it


# %% [markdown]
# ### 9.3 Mini-entraînement en direct
#
# **[Exécution]** Variante C, régime N50, **300 itérations** au lieu de 20 000, avec exactement les fonctions
# ci-dessus : entraînement, 3 instantanés, sélection sur la validation, copie du générateur retenu, fichiers de
# résultats. Lecture du journal : `loss_D` perte de la critique ; `loss_G` perte adverse du générateur ; `w_est`
# distance de Wasserstein estimée (doit baisser) ; `gp` pénalité de gradient ; `plaus` pénalité de plausibilité ;
# `aux_G` erreur de la tête auxiliaire sur les flux générés.

# %%
info, mini_sel, mini_best = train_and_select("C_N50", iters=300, out_root=WORK / "mini_gan")
print(f"{info['iters']} itérations en {info['seconds']:.0f} s sur {info['device']} ; instantané retenu : {mini_best}")
display(pd.read_csv(WORK / "mini_gan/runs/C_N50/log.csv").round(4))
display(mini_sel.round(4))

# %% [markdown]
# ### 9.4 Les 12 entraînements complets
#
# En mode standard, les générateurs livrés (`runs/gan/`, entraînés par cette même boucle : 7 runs N50 sur le GPU
# local, 5 runs N200 sur GPU Kaggle en notebook privé) sont utilisés. En mode `RECALCUL_COMPLET`, ils sont
# réentraînés ici.

# %%
GAN_RUNS = list(GAN_RUNS_OVERRIDES)
if RECALCUL_COMPLET:
    for run in GAN_RUNS:
        info, _, best = train_and_select(run)
        print(f"{run} : {info['seconds']:.0f} s, instantané retenu {best}", flush=True)
    GAN_WEIGHTS, GAN_RESULTS = WORK / "gan" / "runs", WORK / "gan" / "results"
else:
    GAN_WEIGHTS, GAN_RESULTS = ROOT / "runs" / "gan", ROOT / "results" / "gan"
print("poids des générateurs :", GAN_WEIGHTS.relative_to(ROOT))
print("journaux et sélections :", GAN_RESULTS.relative_to(ROOT))

# %% [markdown]
# **Courbes d'entraînement** des runs complets (moyenne glissante) : distance de Wasserstein estimée, pénalité de
# plausibilité (mesurée pour tous les runs, optimisée seulement par B et C), erreur de la tête auxiliaire (C).

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for i, (lab, run) in enumerate([("A", "A_N50"), ("B (λ=10)", "B_N50_l10"), ("C", "C_N50")]):
    log = pd.read_csv(GAN_RESULTS / run / "log.csv")
    for ax, col in zip(axes, ["w_est", "plaus", "aux_G"]):
        ax.plot(log["iter"], log[col].rolling(5, min_periods=1).mean(), label=lab, color=SERIES[i + 2], lw=1.5)
for ax, t in zip(axes, ["distance de Wasserstein estimée", "pénalité de plausibilité", "erreur de la tête auxiliaire sur G"]):
    ax.set_title(t); ax.set_xlabel("itération"); ax.legend()
fig.suptitle("Régime N50 — entraînements complets", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 10. Sélection du checkpoint et du poids λ (validation)
#
# ### 10.1 Re-sélection en direct d'un run complet
#
# **[Exécution]** On réévalue ici, avec la fonction de sélection ci-dessus, **les 20 instantanés** du run complet
# C_N50, et on compare au fichier de sélection livré.

# %%
t0 = time.time()
cfg = gan_config("C_N50")
G, _ = build_models(cfg, len(FEATURES), K)
rows = []
for snap in sorted((GAN_WEIGHTS / "C_N50" / "snapshots").glob("G_*.pt")):
    G.load_state_dict(torch.load(snap, map_location="cpu"))
    r = evaluate_snapshot(lambda counts, seed: generate(G, counts, cfg["model"]["z_dim"], seed, DEV),
                          TRAINS["reduced_N50"], VALS["reduced_N50"], cfg["select"]["ratio"], cfg["select"]["seed"])
    r["iter"] = int(snap.stem.split("_")[1])
    rows.append(r)
SEL_C = pd.DataFrame(rows).sort_values("iter").reset_index(drop=True)
best_c = int(SEL_C.loc[borda_select(SEL_C), "iter"])
ref_sel = pd.read_csv(GAN_RESULTS / "C_N50" / "selection.csv")
ref_best = read_json(GAN_RESULTS / "C_N50" / "selected.json")["selected_iter"]
print(f"durée : {time.time() - t0:.0f} s ; instantané retenu : {best_c} (livré : {ref_best})")
gap = (SEL_C[["val_f1_macro", "val_ks_rare", "val_w1_rare"]] - ref_sel[["val_f1_macro", "val_ks_rare", "val_w1_rare"]]).abs().max().max()
check("sélection du checkpoint C_N50 (20 instantanés, validation)", best_c == ref_best and gap < 1e-6, f"écart max {gap:.1e}")
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
for a, col, t in [(ax[0], SEL_C["val_f1_macro"], "F1 macro validation (↑)"),
                  (ax[1], SEL_C["val_fid_rare"], "(KS + W1)/2 validation (↓)")]:
    a.plot(SEL_C["iter"], col, marker="o", ms=3, color=SERIES[4])
    a.plot(best_c, col[SEL_C["iter"] == best_c].iloc[0], "*", ms=14, color="black")
    a.set_title(t); a.set_xlabel("itération")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 10.2 Synthèse des 12 générateurs et choix de λ
#
# Règle fixée **avant** les résultats : pour chaque régime, parmi les runs B (checkpoint déjà retenu), on garde le
# λ de meilleur rang moyen sur trois critères de **validation** : F1 macro (↑), fidélité (↓), part des lignes
# générées violant au moins une contrainte avant post-traitement (↓).

# %%
def active_seconds(log: Path, max_gap=120.0) -> float:
    """Temps d'entraînement actif (exclut les mises en veille de la machine)."""
    sec = pd.read_csv(log)["sec"]
    d = sec.diff().fillna(sec.iloc[0])
    return float(d[d < max_gap].sum())


def collect_gan_summary(res_root: Path) -> pd.DataFrame:
    rows = []
    for run in GAN_RUNS:
        s, v = read_json(res_root / run / "selected.json"), read_json(res_root / run / "violations.json")
        rows.append({"run": run, "variant": s["variant"], "regime": s["regime"], "lambda_plaus": s["config"]["plaus"]["lambda"],
                     "aux_weight": s["config"]["aux"]["weight"], "sampler": s["config"]["train"]["sampler"],
                     "selected_iter": s["selected_iter"], "val_f1_macro": s["val_f1_macro"], "val_recall_rare": s["val_recall_rare"],
                     "val_ks_rare": s["val_ks_rare"], "val_w1_rare": s["val_w1_rare"], "val_fid_rare": s["val_fid_rare"],
                     "viol_rows_before": v["before"]["rows_any[all_but_integer]"], "viol_rows_after": v["after"]["rows_any[all_but_integer]"],
                     "train_seconds": s.get("train_info", {}).get("seconds"), "device": s.get("train_info", {}).get("device"),
                     "active_train_seconds": active_seconds(res_root / run / "log.csv")})
    return pd.DataFrame(rows)


def choose_lambda(df: pd.DataFrame) -> dict:
    out = {}
    for regime in SWEEP_B["regimes"]:
        b = df[(df["variant"] == "B") & (df["regime"] == regime)].copy()
        b["rank"] = (b["val_f1_macro"].rank(ascending=False) + b["val_fid_rare"].rank() + b["viol_rows_before"].rank()) / 3
        b = b.sort_values(["rank", "val_f1_macro"], ascending=[True, False])
        out[regime] = {"chosen_run": b.iloc[0]["run"], "lambda": float(b.iloc[0]["lambda_plaus"]),
                       "ranks": b.set_index("run")["rank"].round(3).to_dict()}
    return out


GS = collect_gan_summary(GAN_RESULTS)
display(GS[["run", "regime", "lambda_plaus", "sampler", "aux_weight", "selected_iter", "val_f1_macro", "val_ks_rare",
            "val_w1_rare", "viol_rows_before", "viol_rows_after", "active_train_seconds", "device"]].round(4))
LAMBDA = choose_lambda(GS)
print(json.dumps(LAMBDA, indent=1, ensure_ascii=False))
ref_l = read_json(ROOT / "results/gan/lambda_choice.json")
check("choix de λ pour B (N50 et N200)", all(ref_l[r]["chosen_run"] == LAMBDA[r]["chosen_run"] for r in LAMBDA),
      ", ".join(f"{r} → {LAMBDA[r]['chosen_run']}" for r in LAMBDA))


def generator_run(regime: str, variant: str) -> str:
    name = UCFG["main"]["generators"][regime][variant]
    return LAMBDA[regime]["chosen_run"] if name == "auto" else name


GEN_RUNS = [generator_run(r, v) for r in ("reduced_N50", "reduced_N200") for v in ("A", "B", "C")]
print("générateurs utilisés pour les données livrables :", GEN_RUNS)

# %% [markdown]
# ## 11. Génération des données synthétiques
#
# Pour chaque générateur retenu (A, B au λ choisi, C ; N50 et N200), chaque ratio r ∈ {1, 4} et chaque graine
# s ∈ {0, 1, 2} : r × n_train(c) flux par classe rare, graine de génération 1000 + s, post-traitement commun, puis
# enregistrement en **unités brutes CICFlowMeter** avec le label. Soit 6 × 2 × 3 = **36 fichiers**.
#
# ### 11.1 Pas à pas, pour un fichier
#
# **[Exécution]** Fichier C_N50, r = 4, graine 0.

# %%
SYN_DIR = WORK / "data" / "synthetic"


def synthetic_path(run, ratio, seed):
    cfg = gan_config(run)
    return SYN_DIR / cfg["variant"] / cfg["regime"] / f"{run}_r{ratio:g}_s{seed}.parquet"


def load_generator(run):
    cfg = gan_config(run)
    G, _ = build_models(cfg, len(FEATURES), K)
    G.load_state_dict(torch.load(GAN_WEIGHTS / run / "G_selected.pt", map_location="cpu"))
    return G, cfg


G, cfg = load_generator("C_N50")
counts = target_counts(TRAINS["reduced_N50"].y, RARE, 4)            # 1) quantités : 4 × 50 par classe rare
print("flux à générer par classe :", {CLASSES[c]: n for c, n in counts.items()})
Zs, ys = generate(G, counts, cfg["model"]["z_dim"], 1000 + 0, "cpu")   # 2) génération (espace normalisé)
before = to_raw(Zs, TF)                                              # 3) retour en unités brutes
after = postprocess(before, TF, SPEC, SNAP)                          # 4) post-traitement commun
after["label"] = np.array(CLASSES)[ys]; after["y"] = ys
display(pd.DataFrame({"avant post-traitement": violation_summary(CAT, before),
                      "après post-traitement": violation_summary(CAT, after)}).T.round(3))

# %% [markdown]
# ### 11.2 Les 36 fichiers
#
# **[Exécution]** Génération de toutes les données synthétiques livrables, puis comparaison de leur contenu avec
# les fichiers livrés (empreinte `content_sha256` des métadonnées de `data/synthetic/`).

# %%
t0 = time.time()
rows = []
for run in GEN_RUNS:
    G, cfg = load_generator(run)
    train = TRAINS[cfg["regime"]]
    ref_meta = read_json(ROOT / "data/synthetic" / cfg["variant"] / cfg["regime"] / f"{run}_meta.json")
    meta_files = {}
    for r in (1, 4):
        counts = target_counts(train.y, RARE, r)
        for s in (0, 1, 2):
            Zs, ys = generate(G, counts, cfg["model"]["z_dim"], 1000 + s, "cpu")
            before = to_raw(Zs, TF)
            out = postprocess(before, TF, SPEC, SNAP)
            viol = {"before": violation_summary(CAT, before), "after": violation_summary(CAT, out)}
            out["label"] = np.array(CLASSES)[ys]; out["y"] = ys
            p = synthetic_path(run, r, s)
            p.parent.mkdir(parents=True, exist_ok=True)
            out.to_parquet(p, index=False)
            h = content_sha256(out)
            meta_files[p.name] = {"n": len(out), "ratio": r, "seed": s, "generation_seed": 1000 + s, "content_sha256": h, "violations": viol}
            rows.append({"run": run, "variante": cfg["variant"], "régime": cfg["regime"], "fichier": p.name, "lignes": len(out),
                         "viol. ordre après PP": viol["after"]["rows_any[order]"], "viol. égalité après PP": viol["after"]["rows_any[equality]"],
                         "contenu identique au livré": h == ref_meta["files"][p.name]["content_sha256"]})
    write_json({"run": run, "variant": cfg["variant"], "regime": cfg["regime"], "files": meta_files},
               p.parent / f"{run}_meta.json")
SYN_CATALOGUE = pd.DataFrame(rows)
print(f"durée : {time.time() - t0:.0f} s")
display(SYN_CATALOGUE.round(3))
check("données synthétiques (36 fichiers, contenu)", bool(SYN_CATALOGUE["contenu identique au livré"].all()))


def load_synthetic(run, ratio, seed):
    return pd.read_parquet(synthetic_path(run, ratio, seed))


# %% [markdown]
# ### 11.3 Les données générées
#
# **[Exécution]** Un flux synthétique par classe rare pour chaque variante (N50, r = 4, graine 0), en unités brutes
# CICFlowMeter. Une ligne = un flux réseau synthétique ; `label` = la classe demandée au générateur.

# %%
SYN = {v: load_synthetic(generator_run("reduced_N50", v), 4, 0) for v in ("A", "B", "C")}
show_cols = ["label", "Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets",
             "Fwd Packet Length Max", "Flow Bytes/s", "Flow Packets/s", "Protocol", "Init_Win_bytes_forward"]
for v, d in SYN.items():
    print(f"Variante {v} — {len(d)} flux, {d.shape[1] - 2} variables")
    display(d.groupby("label").head(1)[show_cols].reset_index(drop=True))

# %% [markdown]
# **[Exécution]** Effectifs par classe dans les fichiers générés (graine 0).

# %%
eff = {f"{r} r={ratio}": load_synthetic(r, ratio, 0)["label"].value_counts() for r in GEN_RUNS for ratio in (1, 4)}
display(pd.DataFrame(eff).fillna(0).astype(int))

# %% [markdown]
# **[Exécution]** Statistiques descriptives d'une classe rare (DoS Slowhttptest) : médianes du réel
# d'entraînement (50 flux), du réel de validation (jamais vu par les générateurs) et des trois générateurs.

# %%
CLS = "DoS Slowhttptest"
c = CLASSES.index(CLS)
med = {"réel train N50": TRAINS["reduced_N50"].raw[TRAINS["reduced_N50"].y == c][show_cols[1:]].median(),
       "réel validation": VAL_FULL.raw[VAL_FULL.y == c][show_cols[1:]].median()}
for v, d in SYN.items():
    med[f"synthétique {v}"] = d[d["label"] == CLS][show_cols[1:]].median()
display(pd.DataFrame(med).T.round(1))
display(SYN["C"][SYN["C"]["label"] == CLS][show_cols[1:]].describe().round(1))

# %% [markdown]
# ## 12. Contrôle visuel : réel vs synthétique
#
# **[Exécution]** Distributions (espace normalisé) de quelques variables pour DoS Slowhttptest : réel de validation
# (gris), les 50 flux réels d'entraînement (noir) et les flux de A, B, C.

# %%
feats = ["Flow Duration", "Total Fwd Packets", "Fwd Packet Length Max", "Flow IAT Mean", "Init_Win_bytes_forward"]
Zsyn = {v: TF.transform(d[d["y"] == c]) for v, d in SYN.items()}
Ztr = TRAINS["reduced_N50"].Z[TRAINS["reduced_N50"].y == c]
fig, axes = plt.subplots(1, len(feats), figsize=(3.2 * len(feats), 3))
bins = np.linspace(-3, 3, 31)
for ax, f in zip(axes, feats):
    j = FEATURES.index(f)
    ax.hist(VAL_FULL.Z[VAL_FULL.y == c][:, j], bins=bins, density=True, color="#d9d9d9", label="réel validation")
    ax.hist(Ztr[:, j], bins=bins, density=True, histtype="step", lw=2, color="black", label="réel train (50)")
    for i, v in enumerate(SYN):
        ax.hist(Zsyn[v][:, j], bins=bins, density=True, histtype="step", lw=1.3, color=SERIES[i + 2], label=v)
    ax.set_title(f)
axes[0].legend(fontsize=7)
fig.suptitle(f"{CLS} : distributions réelles et synthétiques (normalisées)", fontsize=10)
plt.tight_layout(); plt.show()

groups = [("réel", Ztr)] + [(f"synth. {v}", Zsyn[v]) for v in SYN]
fig, axes = plt.subplots(len(groups), 4, figsize=(6.5, 1.75 * len(groups)))
for i, (name, Z) in enumerate(groups):
    for k in range(4):
        axes[i, k].imshow(to_matrix(Z[k:k + 1])[0], cmap=DIVERGING, vmin=-3, vmax=3)
        axes[i, k].set_xticks([]); axes[i, k].set_yticks([]); axes[i, k].grid(False)
    axes[i, 0].set_ylabel(name, fontsize=8)
fig.suptitle(f"{CLS} : flux individuels en 8×8", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 13. Utilité pour la détection : grille complète (test réel)
#
# **[Exécution]** Grille principale : {réel seul, SMOTE, A, B, C} × r ∈ {1, 4} × {LightGBM, MLP} × 3 graines ×
# {N50, N200}. Réel seul et SMOTE sont repris des références (section 7, mêmes exécutions). Toutes les exécutions
# **LightGBM** sont recalculées (≈ 35 min) ; les MLP sont relues (`RECALCUL_COMPLET` pour les refaire).

# %%
def synth_loader(regime, aug, train, ratio, seed):
    syn = load_synthetic(generator_run(regime, aug), ratio, seed)
    return concat_synthetic(train.Z, train.y, TF.transform(syn).astype(np.float32), syn["y"].to_numpy(np.int64))


t0 = time.time()
M = UCFG["main"]
main_tags = run_grid(M["regimes"], M["augmenters"], M["ratios"], M["models"], UCFG["seeds"], synth_loader)
print(f"durée : {time.time() - t0:.0f} s")
d = compare_runs(main_tags, "grille principale")
MAIN_RUNS = pd.DataFrame([RUNS[t] for t in main_tags])
display(MAIN_RUNS.groupby(["model", "source"]).size().rename("exécutions").to_frame())
t0 = time.time()
MAIN_SUM = aggregate(MAIN_RUNS, PREDS, TEST.y, UCFG["bootstrap"], ["regime", "augmenter", "ratio", "model"])
print(f"agrégation et IC bootstrap : {time.time() - t0:.0f} s")
ref_ms = pd.read_csv(ROOT / "results/utility/main/summary.csv")
m = MAIN_SUM.merge(ref_ms, on=["regime", "augmenter", "ratio", "model"], suffixes=("", "_ref"))
cc = ["f1_macro_mean", "f1_macro_ci_lo", "f1_macro_ci_hi", "recall_rare_mean"]
check("grille principale : résumé avec IC bootstrap (36 configurations)",
      len(m) == len(ref_ms) and bool(np.allclose(m[cc].to_numpy(), m[[x + "_ref" for x in cc]].to_numpy(), rtol=0, atol=1e-12)))

# %% [markdown]
# **Résultats** : F1 macro moyen sur 3 graines [IC 95 % bootstrap du test], puis rappel moyen des classes rares.

# %%
us = MAIN_SUM.copy()
us["F1 macro [IC 95 %]"] = us.apply(lambda r: f"{r.f1_macro_mean:.4f} [{r.f1_macro_ci_lo:.4f} ; {r.f1_macro_ci_hi:.4f}]", axis=1)
us["méthode"] = us.apply(lambda r: "réel seul" if r.augmenter == "none" else f"{r.augmenter} r={r.ratio}", axis=1)
order = ["réel seul", "smote r=1", "smote r=4", "A r=1", "A r=4", "B r=1", "B r=4", "C r=1", "C r=4"]
for reg in M["regimes"]:
    print(f"--- {reg} : F1 macro")
    display(us[us["regime"] == reg].pivot(index="méthode", columns="model", values="F1 macro [IC 95 %]").reindex(order))
    print(f"--- {reg} : rappel moyen des classes rares")
    display(us[us["regime"] == reg].pivot(index="méthode", columns="model", values="recall_rare_mean").reindex(order).round(4))

# %%
AUGS = ["none", "smote", "A", "B", "C"]
AUG_LABEL = {"none": "réel seul", "smote": "SMOTE", "A": "A", "B": "B", "C": "C"}
fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharey="row")
for i, reg in enumerate(M["regimes"]):
    for j, mod in enumerate(M["models"]):
        ax = axes[i, j]
        for k, aug in enumerate(AUGS):
            for ratio, mk, dx in ((1, "o", -0.12), (4, "s", 0.12)):
                r = MAIN_SUM[(MAIN_SUM.regime == reg) & (MAIN_SUM.model == mod) & (MAIN_SUM.augmenter == aug)
                             & ((MAIN_SUM.ratio == ratio) | (aug == "none"))]
                if r.empty or (aug == "none" and ratio == 4):
                    continue
                r = r.iloc[0]
                x = k + (0 if aug == "none" else dx)
                ax.errorbar(x, r.f1_macro_mean, yerr=[[r.f1_macro_mean - r.f1_macro_ci_lo], [r.f1_macro_ci_hi - r.f1_macro_mean]],
                            fmt=mk, color=SERIES[k], ms=7, capsize=3, lw=1.5)
        ax.set_xticks(range(len(AUGS))); ax.set_xticklabels([AUG_LABEL[a] for a in AUGS])
        ax.set_title(f"{reg.replace('reduced_', '')} — {mod}")
        if j == 0:
            ax.set_ylabel("F1 macro (test)")
fig.suptitle("F1 macro sur le test réel (moyenne 3 graines, IC 95 %) — rond : r = 1, carré : r = 4", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **Rappel par classe rare** (r = 4, moyenne des graines et des deux classifieurs).

# %%
hm = MAIN_SUM[(MAIN_SUM.ratio == 4) | (MAIN_SUM.augmenter == "none")]
fig, axes = plt.subplots(1, 2, figsize=(13, 3.4))
for ax, reg in zip(axes, M["regimes"]):
    t = hm[hm.regime == reg].groupby("augmenter")[[f"recall[{c}]" for c in RARE_NAMES]].mean().reindex(AUGS)
    im = ax.imshow(t.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(AUGS))); ax.set_yticklabels([AUG_LABEL[a] for a in AUGS])
    ax.set_xticks(range(len(RARE_NAMES))); ax.set_xticklabels(RARE_NAMES, rotation=35, ha="right", fontsize=7)
    ax.grid(False); ax.set_title(reg.replace("reduced_", ""))
    for (a, b), v in np.ndenumerate(t.to_numpy()):
        ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else "#191919")
fig.colorbar(im, ax=axes, shrink=0.8, label="rappel (test)")
plt.show()

# %% [markdown]
# ## 14. Comparaisons appariées et correction de Holm
#
# **[Exécution]** Comparaisons **pré-spécifiées** (C − réel seul, C − SMOTE, C − B, B − A, A − réel seul,
# SMOTE − réel seul), par régime, classifieur et ratio : différence de F1 macro et de rappel des classes rares,
# **mêmes rééchantillons du test** pour les deux méthodes comparées (bootstrap apparié), IC 95 %, p-valeur
# bootstrap bilatérale, correction de **Holm** sur l'ensemble des 48 tests. Aucune sélection : évaluation finale.

# %%
def preds_for(regime, aug, ratio, model):
    rr = 0 if aug == "none" else ratio
    return [PREDS[run_tag(regime, aug, rr, model, s)] for s in UCFG["seeds"]]


t0 = time.time()
b = UCFG["bootstrap"]
rows = []
for regime in M["regimes"]:
    for model in M["models"]:
        for ratio in M["ratios"]:
            for a, cmp in M["comparisons"]:
                res = paired_bootstrap_diff(TEST.y, preds_for(regime, a, ratio, model), preds_for(regime, cmp, ratio, model),
                                            K, RARE, b["n"], b["alpha"], b["seed"])
                row = {"regime": regime, "model": model, "ratio": ratio, "a": a, "b": cmp}
                for key, r in res.items():
                    row.update({f"{key}_{k}": v for k, v in r.items()})
                rows.append(row)
PAIRED = pd.DataFrame(rows)
PAIRED["f1_macro_p_holm"] = holm(PAIRED["f1_macro_p_boot"].to_numpy())
PAIRED["recall_rare_p_holm"] = holm(PAIRED["recall_rare_p_boot"].to_numpy())
print(f"durée : {time.time() - t0:.0f} s")
ref_pr = pd.read_csv(ROOT / "results/utility/main/paired.csv")
cc = ["f1_macro_diff", "f1_macro_ci_lo", "f1_macro_ci_hi", "f1_macro_p_holm", "recall_rare_diff", "recall_rare_p_holm"]
check("comparaisons appariées (48 tests, Holm)", bool(np.allclose(PAIRED[cc].to_numpy(), ref_pr[cc].to_numpy(), rtol=0, atol=1e-12)))
PAIRED["comparaison"] = PAIRED["a"].map(lambda x: AUG_LABEL[x]) + " − " + PAIRED["b"].map(lambda x: AUG_LABEL[x])
display(PAIRED[["regime", "model", "ratio", "comparaison", "f1_macro_diff", "f1_macro_ci_lo", "f1_macro_ci_hi",
                "f1_macro_p_holm", "recall_rare_diff", "recall_rare_p_holm"]].round(4))

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True)
for ax, reg in zip(axes, M["regimes"]):
    sub = PAIRED[PAIRED.regime == reg].reset_index(drop=True)
    labels = [f"{r.comparaison}  ({r.model}, r={r.ratio})" for r in sub.itertuples()]
    for i, r in enumerate(sub.itertuples()):
        sig = r.f1_macro_p_holm < 0.05
        ax.errorbar(r.f1_macro_diff, i, xerr=[[r.f1_macro_diff - r.f1_macro_ci_lo], [r.f1_macro_ci_hi - r.f1_macro_diff]],
                    fmt="o", color=SERIES[0] if sig else "#999999", ms=5, capsize=2, lw=1.2)
    ax.axvline(0, color="#666666", lw=0.8)
    ax.set_yticks(range(len(sub))); ax.set_yticklabels(labels, fontsize=6.5); ax.invert_yaxis()
    ax.set_title(f"{reg.replace('reduced_', '')} : différence de F1 macro (a − b), IC 95 %")
fig.suptitle("Bleu : significatif après correction de Holm (p < 0,05) ; gris : non significatif", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 15. Fidélité et plausibilité
#
# **[Exécution]** Pour chaque régime, chaque méthode (SMOTE, A, B, C) au ratio r = 1 et chaque graine, contre deux
# références **réelles jamais utilisées pour une sélection** :
# - **heldout** (principale) : lignes rares du train temporel **non retenues** dans les régimes réduits (même
#   période, jamais vues par aucun générateur) ;
# - **test** : lignes rares du test (période ultérieure).
#
# Mesures : KS et W1 moyens par variable puis par classe rare ; écart des matrices de corrélation (norme de
# Frobenius) ; **AUC d'un discriminateur** LightGBM entraîné à distinguer réel et synthétique (0,5 = indiscernable,
# 1 = parfaitement séparable) ; violations des contraintes. Plancher : le train réduit réel lui-même.

# %%
CAP_REF = 1000


def corr_frobenius(X, Y):
    def corr(A):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.nan_to_num(np.corrcoef(A, rowvar=False))
    return float(np.linalg.norm(corr(X) - corr(Y)))


def discriminator_auc(Zr, Zs, seed=0, folds=5):
    """AUC (validation croisée 5 plis) d'un LightGBM distinguant réel (0) et synthétique (1)."""
    X = np.concatenate([Zr, Zs])
    t = np.r_[np.zeros(len(Zr)), np.ones(len(Zs))]
    clf = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=10, random_state=seed, n_jobs=4, verbose=-1)
    p = cross_val_predict(clf, X, t, cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    return float(roc_auc_score(t, p))


def cap_per_class(s, cap, seed):
    rng = np.random.default_rng(seed)
    idx = np.sort(np.concatenate([rng.permutation(np.flatnonzero(s.y == c))[:cap] for c in np.unique(s.y)]))
    return Split(s.raw.iloc[idx].reset_index(drop=True), s.Z[idx], s.y[idx])


def matched_real(ref, ys, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for c in np.unique(ys):
        pool = np.flatnonzero(ref.y == c)
        parts.append(rng.choice(pool, size=int((ys == c).sum()), replace=len(pool) < (ys == c).sum()))
    return ref.Z[np.concatenate(parts)]


def fidelity_row(Zs, ys, ref, seed):
    frob = [corr_frobenius(Zs[ys == c], ref.Z[ref.y == c]) for c in RARE if (ys == c).sum() > 2]
    return {"ks_rare": class_mean_ks(Zs, ys, ref.Z, ref.y, RARE), "w1_rare": class_mean_w1(Zs, ys, ref.Z, ref.y, RARE),
            "corr_frob_rare": float(np.mean(frob)), "disc_auc": discriminator_auc(matched_real(ref, ys, seed), Zs, seed)}


def smote_rows(train, ratio, seed):
    Z, y = smote_augment(train.Z, train.y, RARE, ratio, UCFG["smote"]["k_neighbors"], seed)
    return Z[len(train.Z):], y[len(train.y):]


ids200 = set(np.load(SPLITS_DIR / "reduced_N200_train_ids.npy"))
keep = (~TRAIN_FULL.raw["raw_id"].isin(ids200).to_numpy()) & np.isin(TRAIN_FULL.y, RARE)
HELDOUT = Split(TRAIN_FULL.raw[keep].reset_index(drop=True), TRAIN_FULL.Z[keep], TRAIN_FULL.y[keep])
mt = np.isin(TEST.y, RARE)
REFS = {"heldout": cap_per_class(HELDOUT, CAP_REF, 0),
        "test": cap_per_class(Split(TEST.raw[mt].reset_index(drop=True), TEST.Z[mt], TEST.y[mt]), CAP_REF, 0)}

t0 = time.time()
rows = []
for regime in M["regimes"]:
    train = TRAINS[regime]
    mr = np.isin(train.y, RARE)
    samples = {("real_reduced", -1): (train.Z[mr], train.y[mr], {"after": violation_summary(CAT, train.raw[mr])})}
    for s in UCFG["seeds"]:
        Zs, ys = smote_rows(train, 1, s)
        bf = to_raw(Zs, TF)
        samples[("smote", s)] = (Zs, ys, {"before": violation_summary(CAT, bf), "after": violation_summary(CAT, postprocess(bf, TF, SPEC, SNAP))})
    for v in ("A", "B", "C"):
        run = generator_run(regime, v)
        meta = read_json(synthetic_path(run, 1, 0).parent / f"{run}_meta.json")
        for s in UCFG["seeds"]:
            dsyn = load_synthetic(run, 1, s)
            samples[(v, s)] = (TF.transform(dsyn).astype(np.float32), dsyn["y"].to_numpy(np.int64), meta["files"][f"{run}_r1_s{s}.parquet"]["violations"])
    for (variant, s), (Zs, ys, viol) in samples.items():
        base = {"regime": regime, "variant": variant, "seed": s}
        for when, vv in viol.items():
            base.update({f"viol_{when}:{k}": x for k, x in vv.items() if k.startswith(("rows_any", "cell"))})
        for rname, ref in REFS.items():
            rows.append({**base, "reference": rname, **fidelity_row(Zs, ys, ref, max(s, 0))})
FID_RUNS = pd.DataFrame(rows)
fm = ["ks_rare", "w1_rare", "corr_frob_rare", "disc_auc", "viol_after:rows_any[order]", "viol_after:rows_any[equality]"]
FID = FID_RUNS.groupby(["regime", "reference", "variant"], sort=False)[fm].mean().reset_index()
print(f"durée : {time.time() - t0:.0f} s")
ref_f = pd.read_csv(ROOT / "results/fidelity/summary.csv")
mm = FID.merge(ref_f, on=["regime", "reference", "variant"], suffixes=("", "_ref"))
gap = np.nanmax(np.abs(mm[fm].to_numpy(float) - mm[[x + "_ref" for x in fm]].to_numpy(float)))
check("fidélité (KS, W1, corrélations, AUC, violations)", len(mm) == len(ref_f) and gap < 1e-9, f"écart max {gap:.1e}")
display(FID[FID.reference == "heldout"].round(3))

# %%
VAR_ORDER = ["real_reduced", "smote", "A", "B", "C"]
VAR_LABEL = {"real_reduced": "réel réduit (plancher)", "smote": "SMOTE", "A": "A", "B": "B", "C": "C"}
VAR_COLOR = {"real_reduced": SERIES[0], "smote": SERIES[1], "A": SERIES[2], "B": SERIES[3], "C": SERIES[4]}
fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
hd = FID[FID.reference == "heldout"]
for ax, met, t in zip(axes, ["ks_rare", "w1_rare", "corr_frob_rare", "disc_auc"],
                      ["KS moyen (↓)", "W1 moyen (↓)", "écart de corrélations (↓)", "AUC du discriminateur (↓, 0,5 idéal)"]):
    for i, reg in enumerate(M["regimes"]):
        for k, v in enumerate(VAR_ORDER):
            val = hd[(hd.regime == reg) & (hd.variant == v)][met]
            if len(val):
                ax.bar(i * (len(VAR_ORDER) + 1) + k, val.iloc[0], color=VAR_COLOR[v], label=VAR_LABEL[v] if i == 0 else None)
    ax.set_xticks([2, 2 + len(VAR_ORDER) + 1]); ax.set_xticklabels([r.replace("reduced_", "") for r in M["regimes"]])
    ax.set_title(t)
axes[0].legend(fontsize=7)
fig.suptitle("Fidélité des classes rares (référence : réel jamais vu de la même période)", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 16. Mémorisation
#
# Un générateur qui recopierait ses 50 exemples serait inutile (et dangereux pour la confidentialité).
#
# **[Exécution]** Pour chaque régime et méthode au ratio r = 4 (le plus gros volume synthétique, cas le plus
# défavorable) et chaque graine :
# - **DCR** : distance de chaque flux synthétique au flux réel d'entraînement le plus proche **de la même classe**,
#   comparée à la DCR de flux réels **jamais vus** vers ce même train ;
# - **quasi-doublons** : DCR sous un seuil τ = quantile 5 % des DCR de la **validation** (jamais du test) ;
# - **doublons exacts** (valeurs arrondies à 6 décimales) dans le train réduit, le train complet et le test.
#
# On contrôle aussi les recouvrements entre partitions.

# %%
TAU_Q = 0.05


def nn_distance(A, B):
    return NearestNeighbors(n_neighbors=1).fit(B).kneighbors(A, return_distance=True)[0][:, 0]


def dcr_by_class(Zq, yq, Zr, yr, classes):
    out = np.full(len(Zq), np.nan)
    for c in classes:
        q, r = yq == c, yr == c
        if q.any() and r.any():
            out[q] = nn_distance(Zq[q], Zr[r])
    return out


def row_keys(df, cols, decimals=6):
    return pd.util.hash_pandas_object(df[cols].astype(np.float64).round(decimals), index=False).to_numpy()


def dcr_summary(dcr_syn, dcr_ref, tau):
    s, r = dcr_syn[np.isfinite(dcr_syn)], dcr_ref[np.isfinite(dcr_ref)]
    return {"dcr_median_syn": float(np.median(s)), "dcr_median_ref": float(np.median(r)),
            "dcr_ratio_median": float(np.median(s) / max(np.median(r), 1e-12)),
            "near_dup_rate_syn": float((s <= tau).mean()), "near_dup_rate_ref": float((r <= tau).mean()),
            "dcr_zero_rate_syn": float((s <= 1e-9).mean())}


t0 = time.time()
parts = {"train": TRAIN_FULL.raw, "val": VAL_FULL.raw, "test": TEST.raw}
OVERLAP = {}
for a, bb in (("train", "test"), ("val", "test"), ("train", "val")):
    OVERLAP[f"{a}∩{bb}:raw_id"] = int(np.isin(parts[bb]["raw_id"], parts[a]["raw_id"]).sum())
    for dec, tag in ((12, "strict"), (6, "round6")):
        OVERLAP[f"{a}∩{bb}:features+label:{tag}"] = int(np.isin(row_keys(parts[bb], FEATURES + ["y"], dec), row_keys(parts[a], FEATURES + ["y"], dec)).sum())
        OVERLAP[f"{a}∩{bb}:features_only:{tag}"] = int(np.isin(row_keys(parts[bb], FEATURES, dec), row_keys(parts[a], FEATURES, dec)).sum())
check("recouvrements entre partitions", OVERLAP == {k: v for k, v in read_json(ROOT / "results/memorization/split_overlap.json").items() if k in OVERLAP})
display(pd.Series(OVERLAP, name="lignes communes").to_frame())

full_keys, test_keys = row_keys(TRAIN_FULL.raw, FEATURES), row_keys(TEST.raw, FEATURES)
rows, TAUS, DCR_SAMPLES, NN_CAND = [], {}, [], {}
for regime in M["regimes"]:
    train, val = TRAINS[regime], VALS[regime]
    mv = np.isin(val.y, RARE)
    tau = float(np.quantile((dv := dcr_by_class(val.Z[mv], val.y[mv], train.Z, train.y, RARE))[np.isfinite(dv)], TAU_Q))
    TAUS[regime] = tau
    dcr_ref = dcr_by_class(HELDOUT.Z, HELDOUT.y, train.Z, train.y, RARE)
    red_keys = row_keys(train.raw, FEATURES)
    cand = {}
    for s in UCFG["seeds"]:
        Zs, ys = smote_rows(train, 4, s)
        cand[("smote", s)] = (Zs, ys, postprocess(to_raw(Zs, TF), TF, SPEC, SNAP))
    for v in ("A", "B", "C"):
        for s in UCFG["seeds"]:
            dsyn = load_synthetic(generator_run(regime, v), 4, s)
            cand[(v, s)] = (TF.transform(dsyn).astype(np.float32), dsyn["y"].to_numpy(np.int64), dsyn)
    NN_CAND[regime] = {v: cand[(v, 0)] for v in ("smote", "A", "B", "C")}  # graine 0 : grille des plus proches voisins (16.1)
    for (variant, s), (Zs, ys, raw) in cand.items():
        dd = dcr_by_class(Zs, ys, train.Z, train.y, RARE)
        keys = row_keys(raw, FEATURES)
        rows.append({"regime": regime, "variant": variant, "seed": s, **dcr_summary(dd, dcr_ref, tau),
                     "exact_in_reduced_train": float(np.isin(keys, red_keys).mean()), "exact_in_full_train": float(np.isin(keys, full_keys).mean()),
                     "exact_in_test": float(np.isin(keys, test_keys).mean()), "internal_dup_rate": float(1 - len(np.unique(keys)) / len(keys))})
        if s == 0:
            DCR_SAMPLES.append(pd.DataFrame({"regime": regime, "variant": variant, "dcr": dd}))
    DCR_SAMPLES.append(pd.DataFrame({"regime": regime, "variant": "real_heldout", "dcr": dcr_ref}))
MEM_RUNS = pd.DataFrame(rows)
mmet = ["dcr_median_syn", "dcr_median_ref", "dcr_ratio_median", "near_dup_rate_syn", "near_dup_rate_ref", "dcr_zero_rate_syn",
        "exact_in_reduced_train", "exact_in_full_train", "exact_in_test", "internal_dup_rate"]
MEM = MEM_RUNS.groupby(["regime", "variant"], sort=False)[mmet].mean().reset_index()
print(f"durée : {time.time() - t0:.0f} s ; seuils τ (validation) :", {k: round(v, 4) for k, v in TAUS.items()})
ref_m = pd.read_csv(ROOT / "results/memorization/summary.csv")
mm = MEM.merge(ref_m, on=["regime", "variant"], suffixes=("", "_ref"))
gap = np.nanmax(np.abs(mm[mmet].to_numpy(float) - mm[[x + "_ref" for x in mmet]].to_numpy(float)))
check("mémorisation (DCR, quasi-doublons, doublons exacts)", len(mm) == len(ref_m) and gap < 1e-9, f"écart max {gap:.1e}")
display(MEM.round(4))

# %%
DS = pd.concat(DCR_SAMPLES)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
for ax, reg in zip(axes, M["regimes"]):
    for k, v in enumerate(["real_heldout", "smote", "A", "B", "C"]):
        x = np.sort(DS[(DS.regime == reg) & (DS.variant == v)]["dcr"].dropna().to_numpy())
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=SERIES[k], lw=2 if v == "real_heldout" else 1.5,
                label="réel jamais vu" if v == "real_heldout" else v)
    ax.axvline(TAUS[reg], color="#666666", ls="--", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("DCR (distance au plus proche flux d'entraînement, espace normalisé)")
    ax.set_title(f"{reg.replace('reduced_', '')} (pointillés : seuil τ)")
axes[0].set_ylabel("proportion cumulée"); axes[0].legend(fontsize=7)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 16.1 Grille des plus proches voisins
#
# Les statistiques de DCR résument des milliers de lignes ; on regarde aussi les **pires cas**.
#
# **[Exécution]** Pour chaque régime, méthode (r = 4, graine 0) et classe rare, on retient le flux synthétique le
# **plus proche** du train réduit (DCR minimale) et un flux de **DCR médiane**, chacun avec son plus proche voisin
# réel d'entraînement de la même classe. Le rapport DCR / τ dit à quelle distance du seuil de quasi-doublon on se
# trouve (< 1 : sous le seuil).

# %%
NN_ROWS, NN_MATS = [], {}
for regime in M["regimes"]:
    train, tau = TRAINS[regime], TAUS[regime]
    for v, (Zs, ys, _raw) in NN_CAND[regime].items():
        for c in RARE:
            q, r = np.flatnonzero(ys == c), np.flatnonzero(train.y == c)
            dist, idx = NearestNeighbors(n_neighbors=1).fit(train.Z[r]).kneighbors(Zs[q])
            dist, idx = dist[:, 0], r[idx[:, 0]]
            order = np.argsort(dist, kind="stable")
            for kind, i in (("min", order[0]), ("median", order[len(order) // 2])):
                NN_ROWS.append({"regime": regime, "variant": v, "class": CLASSES[c], "kind": kind, "dcr": float(dist[i]),
                                "tau": tau, "dcr_over_tau": float(dist[i]) / tau, "below_tau": bool(dist[i] <= tau)})
                if kind == "min":
                    NN_MATS[(regime, v, c)] = (Zs[q[i]], train.Z[idx[i]])
NN = pd.DataFrame(NN_ROWS)
ref_nn = pd.read_csv(ROOT / "results/memorization/nn_grid.csv")
check("grille des plus proches voisins (DCR min/médiane)", len(NN) == len(ref_nn)
      and bool(np.allclose(NN["dcr"], ref_nn["dcr"], rtol=1e-6, atol=1e-9)) and bool((NN["below_tau"] == ref_nn["below_tau"]).all()),
      f"écart max {np.abs(NN['dcr'] - ref_nn['dcr']).max():.1e}")
display(NN.groupby(["regime", "variant", "kind"], sort=False)
        .agg(paires=("dcr", "size"), sous_tau=("below_tau", "sum"), dcr_sur_tau_min=("dcr_over_tau", "min"),
             dcr_sur_tau_max=("dcr_over_tau", "max")).round(3))
print("paires sous τ :", int(NN["below_tau"].sum()), "/", len(NN))

# %%
for regime in M["regimes"]:
    fig, axes = plt.subplots(len(RARE), 8, figsize=(8.4, len(RARE) * 1.2))
    for i, c in enumerate(RARE):
        for j, v in enumerate(["smote", "A", "B", "C"]):
            zs, zr = NN_MATS[(regime, v, c)]
            d = NN[(NN.regime == regime) & (NN.variant == v) & (NN["class"] == CLASSES[c]) & (NN.kind == "min")]["dcr"].iloc[0]
            for k, (z, t) in enumerate([(zs, f"{AUG_LABEL[v]} synth."), (zr, "voisin réel")]):
                ax = axes[i, 2 * j + k]
                ax.imshow(to_matrix(z[None, :])[0], cmap=DIVERGING, vmin=-3, vmax=3)
                ax.set_xticks([]); ax.set_yticks([])
                if i == 0:
                    ax.set_title(t, fontsize=7)
                if k == 1:
                    ax.set_xlabel(f"DCR {d:.3g}", fontsize=6)
        axes[i, 0].set_ylabel(CLASSES[c], fontsize=6, rotation=0, ha="right", va="center")
    fig.suptitle(f"{regime.replace('reduced_', 'N = ')} : flux synthétique le plus proche du train et son voisin réel ; "
                 f"τ = {TAUS[regime]:.3g}", fontsize=8)
    plt.tight_layout(); plt.show()

# %% [markdown]
# **Lecture.** Seules les paires SMOTE de DCR minimale passent sous le seuil : interpoler entre deux exemples très
# proches redonne presque l'un d'eux. Sur l'ensemble des lignes, le taux de quasi-doublons de SMOTE reste pourtant du
# niveau de celui du réel jamais vu (tableau ci-dessus, section 16). Aucune paire GAN n'approche le seuil : même le
# flux C le plus proche reste à plusieurs centaines de fois τ, A et B à plusieurs milliers ; visuellement, les flux
# A et B diffèrent nettement de leur voisin, ceux de C en restent proches sans le reproduire.

# %% [markdown]
# ## 17. Ablation de la variante C
#
# C combine deux ingrédients. Deux runs supplémentaires retirent chacun l'un d'eux : **C sans tête auxiliaire**
# (`C_N50_noaux`) et **C sans tirage équilibré** (`C_N50_nobal`). Mesures sur la **validation** (aucun accès au test).

# %%
abl = GS[GS["run"].isin(["A_N50", "B_N50_l10", "C_N50", "C_N50_noaux", "C_N50_nobal"])].set_index("run")
display(abl[["sampler", "aux_weight", "lambda_plaus", "val_f1_macro", "val_ks_rare", "val_w1_rare", "viol_rows_before"]].round(4))
fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
for ax, met, t in zip(axes, ["val_ks_rare", "val_w1_rare", "val_f1_macro"], ["KS validation (↓)", "W1 validation (↓)", "F1 macro validation (↑)"]):
    ax.bar(range(len(abl)), abl[met], color=[SERIES[2], SERIES[3], SERIES[4], SERIES[5], SERIES[6]])
    ax.set_xticks(range(len(abl))); ax.set_xticklabels(abl.index, rotation=20, fontsize=7); ax.set_title(t)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 18. Robustesse numérique en régime N50
#
# En préparant la démonstration, nous avons observé qu'un MLP réentraîné sur « train N50 + C » ne redonnait pas le
# F1 enregistré, alors que LightGBM le redonne exactement. Cause : un changement de version de pandas en cours de
# projet a modifié certaines valeurs au **dernier bit**.
#
# **[Exécution]** Expérience : pour SMOTE et pour C (N50, r = 4, graine 0), on réentraîne les deux classifieurs avec
# les lignes ajoutées telles quelles, puis décalées d'**un ulp** vers le haut et vers le bas (le plus petit écart
# représentable en float32 ; les lignes réelles ne changent pas). Un résultat robuste ne doit pas bouger (≈ 12 min).

# %%
t0 = time.time()
train = TRAINS["reduced_N50"]
syn_c = load_synthetic("C_N50", 4, 0)
syn_add = {"SMOTE": smote_rows(train, 4, 0), "C": (TF.transform(syn_c).astype(np.float32), syn_c["y"].to_numpy(np.int64))}
grid_tag = {"SMOTE": "smote", "C": "C"}
rows = []
for aug, (Za, ya) in syn_add.items():
    for model in ["lgbm", "mlp"]:
        for lab, Zp in [("telles quelles", Za), ("+1 ulp", np.nextafter(Za, np.float32(np.inf))), ("−1 ulp", np.nextafter(Za, np.float32(-np.inf)))]:
            Z, y = concat_synthetic(train.Z, train.y, Zp, ya)
            pred = make_classifier(model, 0, UCFG["classifiers"][model]).fit(Z, y).predict(TEST.Z)
            r = summary_metrics(TEST.y, pred, K, RARE)
            rows.append({"augmentation": aug, "classifieur": model, "lignes ajoutées": lab, "F1 macro": r["f1_macro"],
                         "rappel DoS Slowhttptest": per_class(confusion(TEST.y, pred, K))["recall"][CLASSES.index("DoS Slowhttptest")],
                         "F1 de la grille": RUNS[run_tag("reduced_N50", grid_tag[aug], 4, model, 0)]["f1_macro"]})
ROB = pd.DataFrame(rows)
print(f"durée : {time.time() - t0:.0f} s")
display(ROB.round(4))

# %% [markdown]
# **[Exécution]** Amplitude de la variation (max − min du F1 sur les trois versions), comparée, pour le même
# classifieur, aux écarts entre méthodes de la grille en N50 (section 14).

# %%
amp = ROB.groupby(["augmentation", "classifieur"])["F1 macro"].agg(lambda v: v.max() - v.min()).rename("amplitude F1 (± 1 ulp)")
display(amp.to_frame().round(4))
d50 = PAIRED[PAIRED["regime"] == "reduced_N50"].copy()
d50["|écart|"] = d50["f1_macro_diff"].abs()
amp_model = amp.groupby(level="classifieur").max()
d50["amplitude (même classifieur)"] = d50["model"].map(amp_model)
below = "|écart| < amplitude"
d50[below] = d50["|écart|"] < d50["amplitude (même classifieur)"]
display(d50[["model", "ratio", "comparaison", "f1_macro_diff", "f1_macro_p_holm", "amplitude (même classifieur)", below]].round(4))
for mod, g in d50.groupby("model"):
    print(f"{mod} : {int(g[below].sum())} comparaisons N50 sur {len(g)} ont un écart inférieur à l'amplitude observée "
          f"pour ce classifieur ({amp_model[mod]:.4f}).")

# %% [markdown]
# ### 18.1 Étude complète : toutes les exécutions avec augmentation
#
# L'expérience ci-dessus ne couvre que deux méthodes et une graine. L'étude complète (`scripts/20_robustness.py`)
# refait **chaque** exécution N50 avec augmentation (SMOTE, A, B, C × r ∈ {1, 4} × LightGBM, MLP × 3 graines)
# avec les lignes ajoutées décalées de +1 et −1 ulp, plus un contraste N200 (r = 4, graine 0) : 112 réentraînements,
# ≈ 1 h 30. **[Relu]** Ses résultats sont relus par défaut (recalculés en mode `RECALCUL_COMPLET`) ; les 8
# exécutions refaites ci-dessus servent de contrôle. **[Exécution]** Les amplitudes et la stabilité des
# comparaisons sont recalculées ici à partir des exécutions.

# %%
ROB_PLAN = {"reduced_N50": {"ratios": [1, 4], "seeds": [0, 1, 2]}, "reduced_N200": {"ratios": [4], "seeds": [0]}}
ROB_SHIFTS = {"+1ulp": np.inf, "-1ulp": -np.inf}


def added_rows(regime, aug, ratio, seed):
    """Lignes ajoutées par la grille d'utilité pour cette exécution (espace normalisé)."""
    if aug == "smote":
        return smote_rows(TRAINS[regime], ratio, seed)
    dsyn = load_synthetic(generator_run(regime, aug), ratio, seed)
    return TF.transform(dsyn).astype(np.float32), dsyn["y"].to_numpy(np.int64)


if RECALCUL_COMPLET:
    t0, rows = time.time(), []
    for regime, plan in ROB_PLAN.items():
        for aug in ["smote", "A", "B", "C"]:
            for ratio in plan["ratios"]:
                for model in ["lgbm", "mlp"]:
                    for seed in plan["seeds"]:
                        Za, ya = added_rows(regime, aug, ratio, seed)
                        for shift, direction in ROB_SHIFTS.items():
                            Z, y = concat_synthetic(TRAINS[regime].Z, TRAINS[regime].y, np.nextafter(Za, np.float32(direction)), ya)
                            set_seed(seed)
                            pred = make_classifier(model, seed, UCFG["classifiers"][model]).fit(Z, y).predict(TEST.Z)
                            rec = per_class(confusion(TEST.y, pred, K))["recall"]
                            rows.append({"regime": regime, "augmenter": aug, "ratio": ratio, "model": model, "seed": seed,
                                         "shift": shift, **summary_metrics(TEST.y, pred, K, RARE),
                                         **{f"recall[{CLASSES[c]}]": float(rec[c]) for c in RARE}})
    ROB_RUNS = pd.DataFrame(rows)
    ROB_RUNS.to_csv(WORK / "robustness_runs.csv", index=False)
    print(f"durée : {time.time() - t0:.0f} s")
else:
    ROB_RUNS = pd.read_csv(ROOT / "results/robustness/runs.csv")
print(len(ROB_RUNS), "réentraînements décalés")

# contrôle : les 8 exécutions refaites plus haut (SMOTE et C, r = 4, graine 0) doivent être identiques
lab = {"+1 ulp": "+1ulp", "−1 ulp": "-1ulp"}
ctl = ROB[ROB["lignes ajoutées"].isin(list(lab))].assign(
    shift=lambda d: d["lignes ajoutées"].map(lab), augmenter=lambda d: d["augmentation"].map({"SMOTE": "smote", "C": "C"}))
ctl = ctl.merge(ROB_RUNS[(ROB_RUNS.regime == "reduced_N50") & (ROB_RUNS.ratio == 4) & (ROB_RUNS.seed == 0)],
                left_on=["augmenter", "classifieur", "shift"], right_on=["augmenter", "model", "shift"])
check("robustesse : 8 exécutions décalées refaites", len(ctl) == 8 and bool(np.allclose(ctl["F1 macro"], ctl["f1_macro"], rtol=0, atol=1e-12)),
      f"écart max {np.abs(ctl['F1 macro'] - ctl['f1_macro']).max():.1e}")

# %%
keys = ["regime", "augmenter", "ratio", "model", "seed"]
GRID_RUNS = pd.read_csv(ROOT / "results/utility/main/runs.csv")
g0 = GRID_RUNS.merge(ROB_RUNS[keys].drop_duplicates(), on=keys)
ROB_ALL = pd.concat([g0[[c for c in ROB_RUNS.columns if c in g0.columns]].assign(shift="0"), ROB_RUNS], ignore_index=True)

amp_rows = []
for (reg, aug, ratio, model), g in ROB_ALL.groupby(["regime", "augmenter", "ratio", "model"], sort=False):
    per_run = g.groupby("seed")["f1_macro"].agg(lambda v: v.max() - v.min())
    by_shift = g.groupby("shift")["f1_macro"].mean()
    slow = g.groupby("seed")["recall[DoS Slowhttptest]"].agg(lambda v: v.max() - v.min())
    amp_rows.append({"regime": reg, "augmenter": aug, "ratio": ratio, "model": model, "n_seeds": g["seed"].nunique(),
                     "f1_grid_mean": by_shift["0"], "f1_plus_mean": by_shift["+1ulp"], "f1_minus_mean": by_shift["-1ulp"],
                     "amp_seedmean": by_shift.max() - by_shift.min(), "amp_run_max": per_run.max(),
                     "amp_run_mean": per_run.mean(), "amp_recall_slowhttptest_max": slow.max()})
AMP = pd.DataFrame(amp_rows)
ref_amp = pd.read_csv(ROOT / "results/robustness/amplitude.csv")
num = [c for c in AMP.columns if c.startswith(("f1_", "amp_"))]
check("robustesse : amplitudes (± 1 ulp)", len(AMP) == len(ref_amp)
      and bool(np.allclose(AMP[num].to_numpy(float), ref_amp[num].to_numpy(float), rtol=0, atol=1e-12)))
display(AMP[["regime", "augmenter", "ratio", "model", "f1_grid_mean", "f1_plus_mean", "f1_minus_mean", "amp_seedmean",
             "amp_run_max", "amp_recall_slowhttptest_max"]].round(4))

# %% [markdown]
# **[Exécution]** Stabilité de chaque comparaison appariée N50 de la section 14 : différence de F1 moyen (3 graines)
# pour toutes les combinaisons de versions (telle quelle, +1 ulp, −1 ulp) des deux méthodes. Le signe est
# « stable » s'il ne change jamais.

# %%
n50 = ROB_ALL[ROB_ALL.regime == "reduced_N50"]


def versions(aug, ratio, model):
    if aug == "none":  # aucune ligne ajoutée : une seule version
        return [GRID_RUNS[(GRID_RUNS.regime == "reduced_N50") & (GRID_RUNS.augmenter == "none") & (GRID_RUNS.model == model)]["f1_macro"].mean()]
    return n50[(n50.augmenter == aug) & (n50.ratio == ratio) & (n50.model == model)].groupby("shift")["f1_macro"].mean().tolist()


st_rows = []
for r in PAIRED[PAIRED.regime == "reduced_N50"].itertuples():
    diffs = [x - y for x in versions(r.a, r.ratio, r.model) for y in versions(r.b, r.ratio, r.model)]
    st_rows.append({"model": r.model, "ratio": r.ratio, "comparaison": r.comparaison, "f1_macro_diff": r.f1_macro_diff,
                    "f1_macro_p_holm": r.f1_macro_p_holm, "diff_min": min(diffs), "diff_max": max(diffs),
                    "sign_stable": bool(min(diffs) > 0 or max(diffs) < 0)})
STAB = pd.DataFrame(st_rows)
ref_st = pd.read_csv(ROOT / "results/robustness/paired_stability.csv")
check("robustesse : stabilité des 24 comparaisons N50", len(STAB) == len(ref_st)
      and bool(np.allclose(STAB[["diff_min", "diff_max"]].to_numpy(), ref_st[["diff_min", "diff_max"]].to_numpy(), rtol=0, atol=1e-12))
      and bool((STAB["sign_stable"] == ref_st["sign_stable"]).all()))
display(STAB.round(4))
sig = STAB["f1_macro_p_holm"] < 0.05
print(f"signe stable : {int(STAB['sign_stable'].sum())} / {len(STAB)} ; significatifs après Holm : {int(sig.sum())}, "
      f"dont {int((sig & ~STAB['sign_stable']).sum())} de signe instable")

fig, ax = plt.subplots(figsize=(9, 5.5))
yy = np.arange(len(STAB))[::-1]
col = np.where(STAB["sign_stable"], SERIES[0], SERIES[1])
ax.hlines(yy, STAB["diff_min"], STAB["diff_max"], color=col, lw=3)
ax.scatter(STAB["f1_macro_diff"], yy, color="#222222", s=14, zorder=3, label="écart de la grille")
ax.axvline(0, color="#666666", lw=0.8)
ax.set_yticks(yy); ax.set_yticklabels([f"{m} r={r} : {c}" for m, r, c in zip(STAB.model, STAB.ratio, STAB.comparaison)], fontsize=7)
ax.set_xlabel("différence de F1 macro (bleu : signe stable ; orange : signe instable sous ± 1 ulp)")
ax.set_title("N50 : intervalle des écarts sur toutes les versions décalées"); ax.legend(fontsize=7, loc="lower left")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Lecture.** En régime N50, la classe **DoS Slowhttptest** (50 exemples réels) est à la limite de deux régimes de
# décision : un décalage d'un ulp des lignes ajoutées suffit à faire basculer son rappel, donc le F1 macro. Les
# intervalles de confiance et les tests appariés de la section 14 ne mesurent que l'aléa du test et des graines de
# classifieur : ils **ne capturent pas** cette instabilité. En N50, les écarts entre méthodes inférieurs à
# l'amplitude ci-dessus ne doivent pas être interprétés comme des différences réelles, même « significatifs » après
# correction de Holm. L'étude complète le confirme : seules 7 des 24 comparaisons N50 gardent leur signe
# (SMOTE − réel seul ; C − réel seul et C − B avec le MLP), et 14 des 21 écarts significatifs peuvent changer de
# signe, dont **toutes** les comparaisons C − SMOTE. En N200, l'amplitude est bien plus faible. Les conclusions
# robustes sont donc : SMOTE et C (avec le MLP) améliorent le réel seul en N50 ; C fait jeu égal avec SMOTE ; et
# tout ce qui ne dépend pas de l'utilité fine en N50 (fidélité, plausibilité, mémorisation, ablation).

# %% [markdown]
# ## 19. Temps de calcul
#
# Registre des calculs du projet (`results/compute.csv`) : GPU local (RTX A2000), Kaggle (Tesla T4, notebooks
# privés), CPU local. Les essais non utilisés sont comptés à part. Puis la durée d'exécution de ce notebook.

# %%
comp = pd.read_csv(ROOT / "results/compute.csv")
display(comp)
comp["retenu"] = ~comp["utilisé"].astype(str).str.startswith("non")
display(comp.groupby(["poste", "retenu"])["secondes"].sum().div(3600).round(2).rename("heures").to_frame())
print(f"durée d'exécution de ce notebook jusqu'ici : {(time.time() - T_START) / 60:.0f} min")

# %% [markdown]
# ## 20. Bilan des vérifications
#
# Chaque étape recalculée dans ce notebook, comparée au fichier livré correspondant du projet.

# %%
BILAN = pd.DataFrame(CHECKS)
display(BILAN)
print(f"{int(BILAN['identique au livré'].sum())} vérifications identiques sur {len(BILAN)}")
print("fichiers produits par ce notebook :", WORK.relative_to(ROOT))
for p in sorted(WORK.glob("*/*")):
    print("  ", p.relative_to(WORK))

# %% [markdown]
# ## 21. Analyse des échecs, limites et conclusion
#
# **Ce qui fonctionne** (sections 13 à 17) :
# - la variante **C** est nettement plus fidèle que A et B ; l'ablation attribue ce gain au **tirage équilibré**,
#   la tête auxiliaire n'apportant pas d'amélioration nette ;
# - en régime N50, C améliore le détecteur par rapport au réel seul dans la grille, mais **pas de façon nette par
#   rapport à SMOTE**, référence simple et difficile à battre ; le signe de l'écart C − SMOTE change sous un
#   décalage d'un ulp des lignes ajoutées, et seul le gain de C sur le réel seul avec le MLP y résiste (section 18) ;
# - aucune mémorisation par les GAN : aucun doublon exact ni quasi-doublon, et même leurs flux les plus proches
#   restent à des centaines de fois le seuil (section 16.1), alors que SMOTE produit quelques quasi-doublons par
#   interpolation.
#
# **Ce qui ne fonctionne pas** :
# - A et B n'apportent pas de gain constant ; le discriminateur sépare presque parfaitement réel et synthétique
#   pour les trois GAN (AUC proche de 1), alors que SMOTE reste plus proche du réel ;
# - la pénalité de plausibilité de B réduit peu les violations ; les contraintes d'**égalité** (totaux, débits)
#   restent violées sur la quasi-totalité des flux générés, et le post-traitement commun ne les répare pas ;
# - en régime N50, l'utilité est numériquement instable : un décalage d'un ulp des lignes ajoutées change le F1
#   macro d'une quantité comparable aux écarts entre méthodes (section 18), via la classe DoS Slowhttptest.
#
# **Limites** : un seul jeu de données ; instabilité numérique de l'utilité en N50 ; une seule graine
# d'entraînement par générateur (la variabilité due à l'entraînement du GAN n'est pas mesurée) ; classe *Bot* au
# rappel nul sur le test à cause d'un glissement temporel (les flux Bot du test ressemblent à du trafic BENIGN du
# train) ; ablation convolutive 8×8 non réalisée faute de temps.
#
# **Conclusion.** Sous un protocole strict (test temporel jamais utilisé pour les choix), un WGAN-GP conditionnel
# peut produire des flux non mémorisés et utiles lorsque l'entraînement est équilibré entre classes, mais il ne
# surpasse pas SMOTE et reste loin d'un réalisme indiscernable. L'article complet (`report/article.pdf`) détaille
# ces résultats.
