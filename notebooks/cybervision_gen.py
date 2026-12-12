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
# # CyberVision Gen — synthèse de flux d'intrusion par WGAN-GP sur CIC-IDS2017
#
# **Fiche 11 — groupe ZAHID · ZITOUNI · KELLAL**
#
# Ce notebook présente le projet de bout en bout, étape par étape, avec toutes les sorties visibles.
#
# **Question étudiée.** Quand une classe d'attaque n'a que très peu d'exemples d'entraînement (50 ou 200 flux),
# des flux *synthétiques* produits par un GAN aident-ils un détecteur d'intrusion à mieux la reconnaître sur
# un test réel, postérieur dans le temps ? Et ces flux sont-ils fidèles, plausibles et non mémorisés ?
#
# **Trois générateurs comparés** (même architecture, même budget d'entraînement) :
#
# | Variante | Description |
# |---|---|
# | **A** | WGAN-GP conditionnel standard (perceptrons multicouches) |
# | **B** | A + pénalité différentiable de plausibilité (contraintes physiques des flux), poids λ choisi sur la validation |
# | **C** | B + tirage équilibré des classes pendant l'entraînement + tête auxiliaire de classification (AC-GAN) |
#
# Références de comparaison : **réel seul** (aucune augmentation) et **SMOTE** (interpolation entre voisins).
#
# ### Comment lire ce notebook
#
# Les étapes les plus longues (entraînement complet des GAN : ≈ 20 à 60 min chacun ; grille d'utilité :
# ≈ 2 h 30) ont été exécutées par les scripts du dossier `scripts/` ; leurs résultats sont relus ici depuis
# `results/`. Chaque cellule de code porte l'une de ces deux étiquettes :
#
# - **[EN DIRECT]** : le calcul est refait dans le notebook (données, génération, contrôles, mini-entraînement,
#   vérification de reproduction, analyses) ;
# - **[RÉSULTAT ENREGISTRÉ]** : lecture d'un fichier produit par un script (le nom du script est indiqué).
#
# Le texte ne contient aucun chiffre saisi à la main : tous les nombres apparaissent dans les sorties des cellules.
#
# **Règle de protocole.** Le jeu de **test** n'est jamais utilisé pour entraîner un générateur ni pour choisir
# un hyperparamètre, un seuil ou un checkpoint : toutes les sélections se font sur la **validation**.
#
# *Déclaration : le code de ce projet a été développé avec l'assistance de Claude Code (Anthropic).*
#
# ### Sommaire
# 0. Environnement
# 1. Données brutes
# 2. Nettoyage et partition temporelle figée
# 3. Variables, normalisation et encodage 8×8
# 4. Contraintes de plausibilité
# 5. Références (Jour 1) : réel seul et SMOTE
# 6. Le modèle WGAN-GP (A, B, C)
# 7. Entraînement : mini-entraînement en direct et courbes complètes
# 8. Sélection du checkpoint et du poids λ (sur la validation)
# 9. Génération des données synthétiques
# 10. Contrôle visuel : réel vs synthétique
# 11. Utilité pour la détection (test réel)
# 12. Fidélité et plausibilité
# 13. Mémorisation
# 14. Ablation de la variante C
# 15. Robustesse numérique des résultats du MLP
# 16. Temps de calcul
# 17. Analyse des échecs, limites et conclusion
# 18. Reproduire le projet

# %% [markdown]
# ## 0. Environnement
#
# **[EN DIRECT]** On se place à la racine du projet, on importe les modules du projet (`src/`) et on affiche
# les versions des bibliothèques et le matériel disponible.

# %%
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import lightgbm
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from IPython.display import Image, Markdown, display

from src.data.encode8x8 import to_matrix
from src.eval.augment import concat_synthetic, smote_augment, target_counts
from src.eval.data import load_kept_catalog, load_meta, load_split, load_transformer, load_zero_snap
from src.eval.fidelity import class_mean_ks, class_mean_w1
from src.eval.memorization import dcr_by_class
from src.eval.postprocess import postprocess, to_raw, violation_summary
from src.eval.selection import synth_postprocessed
from src.eval.synthetic import load_synthetic, synthetic_meta, synthetic_path
from src.eval.utility import make_classifier, per_run_row, run_tag
from src.models.train import build_models, generate, train_gan
from src.utils import load_config, load_run_config

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("racine du projet :", ROOT)
print(f"python {sys.version.split()[0]} | numpy {np.__version__} | pandas {pd.__version__} | "
      f"scikit-learn {sklearn.__version__} | lightgbm {lightgbm.__version__} | torch {torch.__version__} | "
      f"matplotlib {matplotlib.__version__}")
print("GPU :", torch.cuda.get_device_name(0) if DEV == "cuda" else "aucun (CPU)")


def show_md(path: str, start: str | None = None, stop: str | None = None) -> None:
    """Affiche un rapport Markdown du projet (éventuellement une section seulement)."""
    text = (ROOT / path).read_text(encoding="utf-8")
    if start:
        text = text[text.index(start):]
    if stop and stop in text[1:]:
        text = text[: text.index(stop, 1)]
    display(Markdown(text))


# %% [markdown]
# Configuration commune des données (`configs/data.yaml`) : chemins, colonnes d'identification (jamais
# utilisées comme variables), regroupement des labels, sous-échantillonnage et règle de partition.

# %%
DCFG = load_config()
META = load_meta()
CLASSES = META["classes"]
RARE_NAMES = DCFG["reduced"]["rare_classes"]
RARE = [CLASSES.index(c) for c in RARE_NAMES]
TF = load_transformer()
FEATURES = TF.features
print("classes conservées (", len(CLASSES), ") :", CLASSES)
print("classes rares étudiées (", len(RARE_NAMES), ") :", RARE_NAMES)
print("variables retenues :", len(FEATURES))
print("règle de partition :", DCFG["split"])

# %% [markdown]
# ## 1. Données brutes
#
# CIC-IDS2017, version *TrafficLabelling* : un fichier CSV par demi-journée de capture (du lundi au vendredi),
# une ligne par flux réseau (85 colonnes produites par CICFlowMeter + un label).
#
# **[EN DIRECT]** Liste des fichiers et aperçu de quelques lignes. Les colonnes d'identification (adresses IP,
# ports, identifiant de flux, horodatage) sont **retirées de l'affichage** : elles ne doivent pas apparaître
# dans les livrables, et elles ne servent jamais de variables d'apprentissage.

# %%
raw_dir = ROOT / DCFG["paths"]["raw_dir"]
files = sorted(raw_dir.glob("*.csv"))
display(pd.DataFrame({"fichier": [f.name for f in files],
                      "taille (Mo)": [round(f.stat().st_size / 2**20, 1) for f in files]}))
sample = pd.read_csv(files[0], nrows=5, encoding=DCFG["ingest"]["encoding"])
sample.columns = sample.columns.str.strip()
print(f"{sample.shape[1]} colonnes dans {files[0].name}")
display(sample.drop(columns=DCFG["ingest"]["id_columns"]).iloc[:, :14])

# %% [markdown]
# **[RÉSULTAT ENREGISTRÉ]** (`scripts/02_audit.py` → `results/data_audit.md`) Audit complet : fichiers,
# colonnes, distribution des labels par fichier.

# %%
show_md("results/data_audit.md", stop="## 3.")

# %% [markdown]
# ## 2. Nettoyage et partition temporelle figée
#
# Étapes (`scripts/03_clean_split.py`) : regroupement des trois sous-types *Web Attack*, exclusion des classes
# quasi absentes (Infiltration, Heartbleed), suppression des lignes invalides, des conflits de labels et des
# doublons, sous-échantillonnage des classes très abondantes, puis **partition temporelle** : dans chaque
# fenêtre (fichier × label), les derniers 30 % du temps vont au test, et les derniers 15 % du reste à la
# validation. Le test est donc *postérieur* à l'entraînement, comme en déploiement réel.
#
# **[RÉSULTAT ENREGISTRÉ]** Rapport de nettoyage :

# %%
show_md("results/cleaning_report.md")

# %% [markdown]
# **[RÉSULTAT ENREGISTRÉ]** (`results/split_windows.csv`) Exemple : bornes temporelles des parties pour
# quelques fenêtres. Les coupures tombent sur des frontières de minute.

# %%
win = pd.read_csv("results/split_windows.csv")
display(win[win["Label"].isin(["DoS Slowhttptest", "Bot", "Web Attack"])].sort_values(["Label", "t_min"]))

# %% [markdown]
# **[EN DIRECT]** La partition est **figée** : les listes d'index sont versionnées avec leur empreinte SHA256.
# On recalcule les empreintes pour vérifier que les fichiers utilisés sont bien ceux du rapport.

# %%
manifest = json.loads((ROOT / "data/splits/manifest.json").read_text(encoding="utf-8"))
rows = []
for name, info in manifest["files"].items():
    h = hashlib.sha256((ROOT / "data/splits" / name).read_bytes()).hexdigest()
    rows.append({"fichier": name, "lignes": info["n"], "SHA256 identique au manifeste": h == info["sha256"]})
display(pd.DataFrame(rows))

# %% [markdown]
# **[EN DIRECT]** Effectifs par classe dans chaque partition, et dans les deux **régimes réduits** : on ne garde
# que 50 (N50) ou 200 (N200) exemples d'entraînement par classe rare (N50 ⊂ N200), les autres classes restant
# complètes. C'est la situation de pénurie que les générateurs doivent compenser. La validation est réduite
# au prorata ; le test, lui, reste complet.

# %%
SPLITS = {"train complet": load_split("train"), "train N200": load_split("train", "reduced_N200_train_ids"),
          "train N50": load_split("train", "reduced_N50_train_ids"), "val N50": load_split("val", "reduced_N50_val_ids"),
          "val complète": load_split("val"), "test": load_split("test")}
counts = pd.DataFrame({k: pd.Series(s.y).value_counts().sort_index() for k, s in SPLITS.items()})
counts.index = [CLASSES[i] + (" (rare)" if i in RARE else "") for i in counts.index]
counts.loc["Total"] = counts.sum()
display(counts)

# %%
TRAIN, VAL, TEST = SPLITS["train N50"], SPLITS["val N50"], SPLITS["test"]
TRAIN200, VAL200 = SPLITS["train N200"], load_split("val", "reduced_N200_val_ids")

# %% [markdown]
# ## 3. Variables, normalisation et encodage 8×8
#
# **[RÉSULTAT ENREGISTRÉ]** (`scripts/04_features.py` → `results/feature_selection.csv`) Sur les variables
# CICFlowMeter, on retire les identifiants, les colonnes constantes ou dupliquées ; 53 variables sont retenues.
# Les variables très asymétriques passent par `log1p`, puis tout est standardisé (moyenne 0, écart-type 1),
# avec des paramètres estimés **sur le train N50 uniquement**.

# %%
fs = pd.read_csv("results/feature_selection.csv")
print(fs["status"].value_counts().to_string())
display(fs[fs["status"] != "retenue"][["feature", "status", "raison"]])
display(fs[fs["status"] == "retenue"].head(10))

# %% [markdown]
# **[EN DIRECT]** Vérification de la transformation : aller (brut → normalisé) puis retour (normalisé → brut).
# L'erreur relative de reconstruction doit être de l'ordre de la précision machine.

# %%
raw = TRAIN.raw[FEATURES].to_numpy(np.float64)
back = TF.inverse_transform(TF.transform(TRAIN.raw))
rel = np.abs(back - raw) / np.maximum(np.abs(raw), 1.0)
print(f"erreur relative max de l'aller-retour : {rel.max():.2e}")
print(f"variables passées en log1p : {int(np.sum(TF.log))} / {len(FEATURES)}")

# %% [markdown]
# **[EN DIRECT]** Encodage 8×8 : les 53 variables normalisées sont rangées ligne par ligne dans une matrice
# 8×8 (les 11 dernières cases sont du remplissage à 0). Ce format « image » est celui de la fiche ; il ne crée
# aucune relation spatiale réelle entre variables voisines. Ci-dessous : le flux moyen de chaque classe rare.

# %%
fig, axes = plt.subplots(1, len(RARE), figsize=(2.1 * len(RARE), 2.6))
for ax, c in zip(axes, RARE):
    m = to_matrix(TRAIN.Z[TRAIN.y == c].mean(0, keepdims=True))[0]
    ax.imshow(m, cmap="RdBu_r", vmin=-3, vmax=3)
    ax.set_title(CLASSES[c], fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Flux moyen par classe rare (train N50), encodage 8×8 — bleu : sous la moyenne, rouge : au-dessus",
             fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4. Contraintes de plausibilité
#
# Un flux réseau obéit à des lois simples : comptes positifs et entiers, drapeaux binaires, *min ≤ moyenne ≤ max*,
# totaux = somme des parties, débits = quantité / durée, etc. `scripts/05_constraints.py` construit un
# catalogue de contraintes candidates et ne garde que celles que les **données réelles** respectent.
#
# **[RÉSULTAT ENREGISTRÉ]** (`results/constraints_catalog.csv`) Catalogue, par type :

# %%
catalog = pd.read_csv("results/constraints_catalog.csv")
display(catalog.groupby("kind").agg(candidates=("constraint", "size"), retenues=("kept", "sum"),
                                    differentiables=("differentiable", "sum")))
display(catalog.groupby("kind").head(1)[["constraint", "kind", "features", "rate", "kept"]])

# %% [markdown]
# **[EN DIRECT]** Taux de lignes réelles violant au moins une contrainte retenue, par type (attendu : 0, puisque
# les contraintes retenues sont celles que le réel respecte). Les mêmes mesures serviront pour les données
# synthétiques.

# %%
CAT = load_kept_catalog(FEATURES)
SPEC = load_config("configs/constraints.yaml")
print("contraintes retenues :", len(CAT))
display(pd.Series(violation_summary(CAT, TRAIN.raw[FEATURES]), name="train N50 réel").to_frame().T)

# %% [markdown]
# ## 5. Références (Jour 1) : réel seul et SMOTE
#
# Protocole d'utilité : on entraîne un classifieur sur le train réduit, éventuellement augmenté, et on le
# mesure sur le **test réel complet**. Métriques : F1 macro (toutes classes) et rappel moyen des classes rares.
# Trois graines de classifieur ; intervalles de confiance à 95 % par bootstrap sur le test.
# Classifieurs aux hyperparamètres fixés *a priori* (`configs/baselines.yaml`).
#
# **[RÉSULTAT ENREGISTRÉ]** (`scripts/06_utility.py --config configs/baselines.yaml`)

# %%
cols = ["regime", "augmenter", "ratio", "model", "f1_macro_mean", "f1_macro_ci_lo", "f1_macro_ci_hi",
        "recall_rare_mean"]
base = pd.read_csv("results/utility/baselines/summary.csv")[cols]
display(base.sort_values(["regime", "model", "augmenter", "ratio"]).round(4).reset_index(drop=True))

# %% [markdown]
# ## 6. Le modèle WGAN-GP (A, B, C)
#
# - **Générateur** G(z, classe) : bruit gaussien de dimension 64 + plongement de la classe → 53 variables normalisées.
# - **Critique** D(x, classe) : note de « réalisme » (pas une probabilité). Perte de Wasserstein avec
#   **pénalité de gradient** (GP) qui impose à D d'être 1-lipschitzienne ; 5 pas de D par pas de G.
# - **B** ajoute à la perte de G une **pénalité de plausibilité** : les variables générées sont ramenées dans
#   l'espace brut de façon différentiable et chaque contrainte violée coûte proportionnellement à l'écart.
# - **C** ajoute (i) un **tirage équilibré** des classes (chaque classe rare est vue aussi souvent que les
#   autres) et (ii) une **tête auxiliaire** sur la critique qui apprend à reconnaître la classe (AC-GAN) ;
#   G est récompensé quand ses flux sont reconnus comme appartenant à la classe demandée.
#
# **[EN DIRECT]** Configurations effectives (héritage `configs/gan/base.yaml` → variante) :

# %%
CFG = {v: load_run_config(f"configs/gan/{r}.yaml") for v, r in [("A", "A_N50"), ("B", "B_N50_l10"), ("C", "C_N50")]}
display(pd.DataFrame({v: {"λ plausibilité": c["plaus"]["lambda"], "tirage": c["train"]["sampler"],
                          "poids tête auxiliaire": c["aux"]["weight"], "itérations": c["train"]["iters"],
                          "batch": c["train"]["batch"], "n_critic": c["train"]["n_critic"],
                          "λ GP": c["train"]["gp_lambda"], "lr G / D": f"{c['train']['lr_g']} / {c['train']['lr_d']}"}
                      for v, c in CFG.items()}))
G, D = build_models(CFG["C"], len(FEATURES), len(CLASSES))
print(G)
print(D)
print(f"paramètres : G = {sum(p.numel() for p in G.parameters()):,} ; D = {sum(p.numel() for p in D.parameters()):,}")

# %% [markdown]
# **[EN DIRECT]** Le cœur de l'algorithme : la pénalité de gradient (code du projet, `src/models/wgan_gp_mlp.py`).

# %%
import inspect
from src.models import wgan_gp_mlp
print(inspect.getsource(wgan_gp_mlp.gradient_penalty))

# %% [markdown]
# ## 7. Entraînement
#
# ### 7.1 Mini-entraînement en direct
#
# **[EN DIRECT]** Pour montrer le fonctionnement, on entraîne ici la variante C sur le régime N50 pendant
# **300 itérations seulement** (le vrai run en compte 20 000), avec exactement le code et la configuration
# du projet. Les sorties vont dans `runs/notebook/` (dossier non versionné).
#
# Lecture des colonnes : `loss_D` perte de la critique ; `loss_G` perte adverse du générateur ; `w_est`
# estimation de la distance de Wasserstein entre réel et synthétique (doit diminuer) ; `plaus` pénalité de
# plausibilité ; `aux_G` erreur de classification des flux générés par la tête auxiliaire (doit diminuer).

# %%
import shutil
from src.constraints.penalty import PlausibilityPenalty

mini_cfg = load_run_config("configs/gan/C_N50.yaml")
mini_cfg["train"].update(iters=300, log_every=50, snapshot_every=300, ckpt_every=300)
fit = load_split("train", DCFG["fit_set"]).raw
penalty = PlausibilityPenalty(CAT, TF, {f: float(fit[f].std()) for f in FEATURES}, fit[FEATURES])
mini_dir = ROOT / "runs" / "notebook" / "mini_C_N50"
shutil.rmtree(mini_dir, ignore_errors=True)
info = train_gan(mini_cfg, TRAIN.Z, TRAIN.y, len(CLASSES), mini_dir, penalty)
print(f"{info['iters']} itérations en {info['seconds']:.0f} s sur {info['device']}")
display(pd.read_csv(mini_dir / "log.csv").round(4))

# %% [markdown]
# ### 7.2 Courbes des entraînements complets
#
# **[RÉSULTAT ENREGISTRÉ]** (`scripts/07_train_gan.py` → `results/gan/<run>/log.csv`) Les trois variantes
# finales du régime N50 (20 000 itérations ; GPU local).

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for v, run in [("A", "A_N50"), ("B (λ=10)", "B_N50_l10"), ("C", "C_N50")]:
    log = pd.read_csv(f"results/gan/{run}/log.csv")
    axes[0].plot(log["iter"], log["w_est"].rolling(5, min_periods=1).mean(), label=v)
    axes[1].plot(log["iter"], log["plaus"].rolling(5, min_periods=1).mean(), label=v)
    axes[2].plot(log["iter"], log["aux_G"].rolling(5, min_periods=1).mean(), label=v)
for ax, t in zip(axes, ["distance de Wasserstein estimée", "pénalité de plausibilité (mesurée pour tous)",
                        "erreur de la tête auxiliaire sur G (C)"]):
    ax.set_title(t, fontsize=9); ax.set_xlabel("itération"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 8. Sélection du checkpoint et du poids λ (sur la validation)
#
# Un instantané du générateur est sauvegardé toutes les 1 000 itérations. Pour chacun, on mesure **sur la
# validation** (i) le F1 macro d'une forêt aléatoire entraînée sur train réduit + synthétique et (ii) l'écart
# de distribution (moyenne de KS et W1) entre synthétique et réel ; l'instantané retenu est celui de meilleur
# rang moyen (Borda). Le λ de B est choisi de la même manière parmi {0,1 ; 1 ; 10}.
#
# **[RÉSULTAT ENREGISTRÉ]** (`scripts/09_gan_summary.py` → `results/gan/summary.csv`, `lambda_choice.json`)

# %%
gs = pd.read_csv("results/gan/summary.csv")
display(gs[["run", "variant", "regime", "lambda_plaus", "sampler", "aux_weight", "selected_iter", "val_f1_macro",
            "val_ks_rare", "val_w1_rare", "train_seconds", "device"]].round(4))
print(json.dumps(json.loads(Path("results/gan/lambda_choice.json").read_text(encoding="utf-8")), indent=1))

# %% [markdown]
# **[RÉSULTAT ENREGISTRÉ]** Courbe de sélection du run C_N50 : chaque point est un instantané évalué sur la
# validation ; l'étoile marque l'instantané retenu.

# %%
sel = pd.read_csv("results/gan/C_N50/selection.csv")
best = json.loads(Path("results/gan/C_N50/selected.json").read_text(encoding="utf-8"))["selected_iter"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].plot(sel["iter"], sel["val_f1_macro"], marker="o", ms=3)
ax[1].plot(sel["iter"], (sel["val_ks_rare"] + sel["val_w1_rare"]) / 2, marker="o", ms=3)
for a, col in zip(ax, [sel["val_f1_macro"], (sel["val_ks_rare"] + sel["val_w1_rare"]) / 2]):
    a.plot(best, col[sel["iter"] == best].iloc[0], "*", ms=14, color="black")
    a.set_xlabel("itération")
ax[0].set_title("F1 macro validation (↑)", fontsize=9); ax[1].set_title("(KS + W1)/2 validation (↓)", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 9. Génération des données synthétiques
#
# Règle commune à tous les augmenteurs : pour chaque classe rare c, on ajoute **r × n_train(c)** lignes
# (r ∈ {1, 4}), soit exactement la même quantité que SMOTE. Trois fichiers par ratio (graines 0, 1, 2 ; graine
# de génération 1000 + s). Toutes les variantes passent par le **même post-traitement** : arrondi des
# entiers, bornes, binaires, mise à zéro des quasi-zéros, catégorie de protocole la plus proche.
#
# ### 9.1 Pas à pas, pour un fichier
#
# **[EN DIRECT]** On génère le fichier C_N50, r = 4, graine 0, étape par étape, et on vérifie que son contenu
# est identique à celui du fichier livré (empreinte `content_sha256` des métadonnées).

# %%
import importlib.util
spec10 = importlib.util.spec_from_file_location("gen10", ROOT / "scripts/10_generate_synthetic.py")
gen10 = importlib.util.module_from_spec(spec10); spec10.loader.exec_module(gen10)

run = "C_N50"
cfg = load_run_config(f"configs/gan/{run}.yaml")
G, _ = build_models(cfg, len(FEATURES), len(CLASSES))
G.load_state_dict(torch.load(ROOT / "runs/gan" / run / "G_selected.pt", map_location="cpu"))

counts = target_counts(TRAIN.y, RARE, 4)                       # 1) quantités : 4 × 50 par classe rare
print("lignes à générer par classe :", {CLASSES[c]: n for c, n in counts.items()})
Zs, ys = generate(G, counts, cfg["model"]["z_dim"], 1000 + 0, "cpu")   # 2) espace normalisé
before = to_raw(Zs, TF)                                         # 3) retour en unités brutes
after = postprocess(before, TF, SPEC, load_zero_snap())         # 4) post-traitement commun
after["label"] = np.array(CLASSES)[ys]; after["y"] = ys
vb, va = violation_summary(CAT, before), violation_summary(CAT, after)
display(pd.DataFrame({"avant post-traitement": vb, "après post-traitement": va}).T.round(3))
ref = synthetic_meta(run)["files"]["C_N50_r4_s0.parquet"]["content_sha256"]
print("contenu identique au fichier livré :", gen10.content_sha256(after) == ref)

# %% [markdown]
# ### 9.2 Tous les fichiers livrés
#
# **[EN DIRECT]** On (re)génère l'ensemble des données synthétiques livrables avec le script de l'étape 10 :
# A, B (λ retenu) et C, pour N50 et N200, r ∈ {1, 4}, 3 graines → 36 fichiers dans `data/synthetic/`.

# %%
import subprocess
GEN_RUNS = ["A_N50", "B_N50_l10", "C_N50", "A_N200", "B_N200_l0.1", "C_N200"]
t0 = time.time()
for r in GEN_RUNS:
    out = subprocess.run([sys.executable, "scripts/10_generate_synthetic.py", "--run", r], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(out.stdout.strip().splitlines()[-1] if out.returncode == 0 else out.stderr[-500:])
print(f"durée : {time.time() - t0:.0f} s")

rows = []
for r in GEN_RUNS:
    m = synthetic_meta(r)
    for name, f in m["files"].items():
        rows.append({"run": r, "variante": m["variant"], "régime": m["regime"], "fichier": name, "lignes": f["n"],
                     "ratio": f["ratio"], "graine": f["seed"],
                     "viol. ordre après PP": f["violations"]["after"]["rows_any[order]"],
                     "content_sha256": f["content_sha256"][:12] + "…"})
CATALOGUE = pd.DataFrame(rows)
display(CATALOGUE)

# %% [markdown]
# ### 9.3 Aperçu des données générées
#
# **[EN DIRECT]** Premières lignes de chaque variante (N50, r = 4, graine 0), en unités brutes CICFlowMeter,
# avec le label demandé au générateur. Une ligne = un flux réseau synthétique.

# %%
SYN = {v: load_synthetic(r, 4, 0) for v, r in [("A", "A_N50"), ("B", "B_N50_l10"), ("C", "C_N50")]}
show_cols = ["label", "Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets",
             "Fwd Packet Length Max", "Flow Bytes/s", "Flow Packets/s", "Protocol", "Init_Win_bytes_forward"]
for v, df in SYN.items():
    print(f"Variante {v} — {len(df)} lignes, {df.shape[1] - 2} variables")
    display(df.groupby("label").head(1)[show_cols].reset_index(drop=True))

# %% [markdown]
# **[EN DIRECT]** Effectifs par classe dans les fichiers générés (r = 1 et r = 4, N50 et N200).

# %%
eff = {}
for r_ in GEN_RUNS:
    for ratio in (1, 4):
        eff[f"{r_} r={ratio}"] = load_synthetic(r_, ratio, 0)["label"].value_counts()
display(pd.DataFrame(eff).fillna(0).astype(int))

# %% [markdown]
# **[EN DIRECT]** Comparaison des statistiques descriptives (médianes) pour une classe rare : réel
# d'entraînement (50 flux), réel de validation, et les trois générateurs.

# %%
cls = "DoS Slowhttptest"
med = {"réel train N50": TRAIN.raw[TRAIN.raw["y"] == CLASSES.index(cls)][show_cols[1:]].median(),
       "réel validation": SPLITS["val complète"].raw[SPLITS["val complète"].raw["y"] == CLASSES.index(cls)][show_cols[1:]].median()}
for v, df in SYN.items():
    med[f"synthétique {v}"] = df[df["label"] == cls][show_cols[1:]].median()
display(pd.DataFrame(med).T.round(1))

# %% [markdown]
# ## 10. Contrôle visuel : réel vs synthétique
#
# **[EN DIRECT]** Distributions (espace normalisé) de quelques variables pour une classe rare : les 50 flux
# réels d'entraînement, les flux réels de validation (jamais vus par le générateur) et les flux de A, B, C.

# %%
feats = ["Flow Duration", "Total Fwd Packets", "Fwd Packet Length Max", "Flow IAT Mean", "Init_Win_bytes_forward"]
c = CLASSES.index(cls)
Zsyn = {v: TF.transform(df[df["y"] == c]) for v, df in SYN.items()}
Zval = TF.transform(SPLITS["val complète"].raw[SPLITS["val complète"].raw["y"] == c])
fig, axes = plt.subplots(1, len(feats), figsize=(3.2 * len(feats), 3))
for ax, f in zip(axes, feats):
    j = FEATURES.index(f)
    bins = np.linspace(-3, 3, 31)
    ax.hist(Zval[:, j], bins=bins, density=True, color="lightgray", label="réel validation")
    ax.hist(TRAIN.Z[TRAIN.y == c][:, j], bins=bins, density=True, histtype="step", lw=2, color="black", label="réel train (50)")
    for v, col in zip(SYN, ["tab:blue", "tab:orange", "tab:green"]):
        ax.hist(Zsyn[v][:, j], bins=bins, density=True, histtype="step", lw=1.3, color=col, label=v)
    ax.set_title(f, fontsize=9)
axes[0].legend(fontsize=7)
fig.suptitle(f"{cls} : distributions réelles et synthétiques (normalisées)", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **[EN DIRECT]** Les mêmes flux sous forme de matrices 8×8 : 4 flux réels et 4 flux synthétiques de chaque
# variante, pour la même classe.

# %%
groups = [("réel", TRAIN.Z[TRAIN.y == c])] + [(f"synth. {v}", Zsyn[v]) for v in SYN]
fig, axes = plt.subplots(len(groups), 4, figsize=(6.5, 1.75 * len(groups)))
for i, (name, Z) in enumerate(groups):
    for k in range(4):
        axes[i, k].imshow(to_matrix(Z[k:k + 1])[0], cmap="RdBu_r", vmin=-3, vmax=3)
        axes[i, k].set_xticks([]); axes[i, k].set_yticks([])
    axes[i, 0].set_ylabel(name, fontsize=8)
fig.suptitle(f"{cls} : flux individuels en 8×8", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 11. Utilité pour la détection (test réel)
#
# Grille complète : {réel seul, + SMOTE, + A, + B, + C} × r ∈ {1, 4} × {LightGBM, MLP} × 3 graines × {N50, N200}.
# Comparaisons **appariées** pré-spécifiées (mêmes rééchantillonnages bootstrap du test pour les deux méthodes
# comparées), p-valeurs corrigées par la méthode de Holm sur les 48 tests.
#
# ### 11.1 Vérification en direct
#
# **[EN DIRECT]** On refait trois exécutions de la grille (N50, LightGBM, graine 0, r = 4 : réel seul, + SMOTE,
# + C) avec le même code que `scripts/06_utility.py`, et on compare au fichier de résultats.

# %%
ucfg = load_run_config("configs/utility.yaml")
ref_runs = pd.read_csv("results/utility/main/runs.csv").set_index("tag")
syn_c = load_synthetic("C_N50", 4, 0)
augment = {"none": lambda Z, y: (Z, y),
           "smote": lambda Z, y: smote_augment(Z, y, RARE, 4, ucfg["smote"]["k_neighbors"], 0),
           "C": lambda Z, y: concat_synthetic(Z, y, TF.transform(syn_c).astype(np.float32), syn_c["y"].to_numpy(np.int64))}
rows = []
for aug, fn in augment.items():
    t0 = time.time()
    Z, y = fn(TRAIN.Z, TRAIN.y)
    clf = make_classifier("lgbm", 0, ucfg["classifiers"]["lgbm"]).fit(Z, y)
    res = per_run_row("", {}, TEST.y, clf.predict(TEST.Z), CLASSES, RARE, {})
    tag = run_tag("reduced_N50", aug, 0 if aug == "none" else 4, "lgbm", 0)
    rows.append({"augmentation": aug, "lignes d'entraînement": len(y), "F1 macro (direct)": res["f1_macro"],
                 "F1 macro (fichier)": ref_runs.loc[tag, "f1_macro"], "rappel rares (direct)": res["recall_rare"],
                 "identique": bool(np.isclose(res["f1_macro"], ref_runs.loc[tag, "f1_macro"], rtol=0, atol=1e-12)),
                 "durée (s)": round(time.time() - t0)})
display(pd.DataFrame(rows).round(4))

# %% [markdown]
# ### 11.2 Résultats de la grille complète
#
# **[RÉSULTAT ENREGISTRÉ]** (`scripts/06_utility.py --config configs/utility.yaml` → `results/utility/main/summary.csv`)
# F1 macro moyen sur 3 graines (et IC 95 % bootstrap), puis rappel moyen des classes rares.

# %%
us = pd.read_csv("results/utility/main/summary.csv")
us["F1 macro [IC 95 %]"] = us.apply(lambda r: f"{r.f1_macro_mean:.4f} [{r.f1_macro_ci_lo:.4f} ; {r.f1_macro_ci_hi:.4f}]", axis=1)
us["méthode"] = us.apply(lambda r: r.augmenter if r.augmenter == "none" else f"{r.augmenter} r={r.ratio}", axis=1)
order = ["none", "smote r=1", "smote r=4", "A r=1", "A r=4", "B r=1", "B r=4", "C r=1", "C r=4"]
for reg in ["reduced_N50", "reduced_N200"]:
    t = us[us["regime"] == reg].pivot(index="méthode", columns="model", values="F1 macro [IC 95 %]").reindex(order)
    print(f"--- {reg} : F1 macro"); display(t)
    t2 = us[us["regime"] == reg].pivot(index="méthode", columns="model", values="recall_rare_mean").reindex(order)
    print(f"--- {reg} : rappel moyen des classes rares"); display(t2.round(4))

# %% [markdown]
# **[RÉSULTAT ENREGISTRÉ]** (`scripts/13_compare.py` → `results/utility/main/paired.csv`) Comparaisons appariées :
# différence de F1 macro (a − b), IC 95 % apparié, p-valeur corrigée de Holm.

# %%
pr = pd.read_csv("results/utility/main/paired.csv")
pr["comparaison"] = pr["a"] + " − " + pr["b"]
display(pr[["regime", "model", "ratio", "comparaison", "f1_macro_diff", "f1_macro_ci_lo", "f1_macro_ci_hi",
            "f1_macro_p_holm", "recall_rare_diff", "recall_rare_p_holm"]].round(4))

# %% [markdown]
# **[RÉSULTAT ENREGISTRÉ]** Figures produites par `scripts/14_figures.py`.

# %%
for f in ["utility_f1", "paired_diff", "recall_rare_heatmap"]:
    display(Image(filename=f"results/figures/{f}.png", width=900))

# %% [markdown]
# ## 12. Fidélité et plausibilité
#
# Mesures par classe rare, synthétique (r = 1) vs **réel jamais vu** du même intervalle de temps (« heldout » :
# lignes du train temporel non retenues dans le régime réduit) : KS et W1 moyens par variable, écart des matrices
# de corrélation (norme de Frobenius), et **AUC d'un discriminateur** LightGBM entraîné à distinguer réel et
# synthétique (0,5 = indiscernable, 1 = parfaitement séparable). Plancher : le train réduit réel lui-même.
#
# **[RÉSULTAT ENREGISTRÉ]** (`scripts/11_fidelity.py` → `results/fidelity/summary.csv`)

# %%
fid = pd.read_csv("results/fidelity/summary.csv")
display(fid[fid["reference"] == "heldout"][["regime", "variant", "ks_rare", "w1_rare", "corr_frob_rare", "disc_auc",
                                             "viol_after:rows_any[order]", "viol_after:rows_any[equality]"]].round(3))
for f in ["fidelity", "violations"]:
    display(Image(filename=f"results/figures/{f}.png", width=900))

# %% [markdown]
# **[EN DIRECT]** Contrôle indépendant sur la validation N50 (référence utilisée pour la sélection) : KS et W1
# moyens sur les classes rares pour SMOTE et les trois générateurs (r = 4, graine 0).

# %%
Zsm, ysm = smote_augment(TRAIN.Z, TRAIN.y, RARE, 4, ucfg["smote"]["k_neighbors"], 0)
Zsm, ysm = Zsm[len(TRAIN.y):], ysm[len(TRAIN.y):]
VALF = SPLITS["val complète"]
rows = [{"source": "SMOTE", "KS": class_mean_ks(Zsm, ysm, VALF.Z, VALF.y, RARE), "W1": class_mean_w1(Zsm, ysm, VALF.Z, VALF.y, RARE)}]
for v, df in SYN.items():
    Zv = TF.transform(df).astype(np.float32); yv = df["y"].to_numpy()
    rows.append({"source": v, "KS": class_mean_ks(Zv, yv, VALF.Z, VALF.y, RARE), "W1": class_mean_w1(Zv, yv, VALF.Z, VALF.y, RARE)})
rows.append({"source": "réel train N50 (plancher)", "KS": class_mean_ks(TRAIN.Z, TRAIN.y, VALF.Z, VALF.y, RARE),
             "W1": class_mean_w1(TRAIN.Z, TRAIN.y, VALF.Z, VALF.y, RARE)})
display(pd.DataFrame(rows).round(3))

# %% [markdown]
# ## 13. Mémorisation
#
# Un générateur qui recopie ses 50 exemples d'entraînement serait inutile (et dangereux pour la confidentialité).
# Mesures : **DCR** (distance de chaque flux synthétique au flux réel d'entraînement le plus proche, de la même
# classe), comparée à la DCR de flux réels jamais vus ; **quasi-doublons** (DCR sous un seuil τ fixé sur la
# validation) ; **doublons exacts** (hachage des lignes arrondies à 6 décimales).
#
# **[RÉSULTAT ENREGISTRÉ]** (`scripts/12_memorization.py` → `results/memorization/`)

# %%
mem = pd.read_csv("results/memorization/summary.csv")
display(mem[["regime", "variant", "dcr_median_syn", "dcr_median_ref", "dcr_ratio_median", "near_dup_rate_syn",
             "near_dup_rate_ref", "exact_in_reduced_train", "exact_in_full_train", "exact_in_test"]].round(4))
print("seuils τ :", json.loads(Path("results/memorization/thresholds.json").read_text(encoding="utf-8")))
print("recouvrement des partitions :", json.loads(Path("results/memorization/split_overlap.json").read_text(encoding="utf-8")))
display(Image(filename="results/figures/dcr_ecdf.png", width=800))

# %% [markdown]
# **[EN DIRECT]** DCR médiane recalculée pour C_N50 (r = 4, graine 0) et pour SMOTE, comparée à celle des flux
# réels de validation (jamais vus) : un rapport ≫ 1 signifie que les flux synthétiques sont *plus loin* du
# train que ne l'est du réel nouveau, donc aucune recopie.

# %%
d_val = dcr_by_class(VALF.Z, VALF.y, TRAIN.Z, TRAIN.y, RARE)
Zc = TF.transform(SYN["C"]).astype(np.float32)
d_c = dcr_by_class(Zc, SYN["C"]["y"].to_numpy(), TRAIN.Z, TRAIN.y, RARE)
d_s = dcr_by_class(Zsm, ysm, TRAIN.Z, TRAIN.y, RARE)
ref_med = np.nanmedian(d_val)
display(pd.DataFrame([{"source": n, "DCR médiane": np.nanmedian(d), "rapport à la référence réelle": np.nanmedian(d) / ref_med}
                      for n, d in [("réel validation (référence)", d_val), ("C", d_c), ("SMOTE", d_s)]]).round(4))

# %% [markdown]
# ## 14. Ablation de la variante C
#
# C combine deux ingrédients. Deux runs supplémentaires retirent chacun l'un d'eux : **C sans tête auxiliaire**
# (`C_N50_noaux`) et **C sans tirage équilibré** (`C_N50_nobal`). Mesures sur la validation (aucun accès au test).
#
# **[RÉSULTAT ENREGISTRÉ]** (`results/gan/summary.csv`, figure `ablation_C.png`)

# %%
abl = gs[gs["run"].isin(["A_N50", "B_N50_l10", "C_N50", "C_N50_noaux", "C_N50_nobal"])]
display(abl[["run", "sampler", "aux_weight", "lambda_plaus", "val_f1_macro", "val_ks_rare", "val_w1_rare"]].round(4))
display(Image(filename="results/figures/ablation_C.png", width=800))

# %% [markdown]
# ## 15. Robustesse numérique des résultats en régime N50
#
# En préparant la démonstration, nous avons observé que le MLP réentraîné aujourd'hui sur « train N50 + C »
# ne redonnait pas le F1 enregistré, alors que LightGBM le redonne exactement. Cause : l'environnement a changé
# de version de pandas en cours de projet, ce qui modifie certaines valeurs au **dernier bit**.
#
# **[EN DIRECT]** Expérience : pour SMOTE et pour C (N50, r = 4, graine 0), on réentraîne les deux classifieurs
# avec les lignes ajoutées telles quelles, puis décalées d'**un ulp** vers le haut et vers le bas (le plus petit
# écart représentable en float32 ; les lignes réelles ne sont pas modifiées). Un résultat robuste ne doit pas
# bouger. Durée : ≈ 12 min.

# %%
syn_add = {"SMOTE": (Zsm, ysm), "C": (TF.transform(syn_c).astype(np.float32), syn_c["y"].to_numpy(np.int64))}
grid_tag = {"SMOTE": "smote", "C": "C"}
rows = []
for aug, (Za, ya) in syn_add.items():
    for model in ["lgbm", "mlp"]:
        for label, Zp in [("telles quelles", Za), ("+1 ulp", np.nextafter(Za, np.float32(np.inf))),
                          ("−1 ulp", np.nextafter(Za, np.float32(-np.inf)))]:
            Z, y = concat_synthetic(TRAIN.Z, TRAIN.y, Zp, ya)
            clf = make_classifier(model, 0, ucfg["classifiers"][model]).fit(Z, y)
            r = per_run_row("", {}, TEST.y, clf.predict(TEST.Z), CLASSES, RARE, {})
            rows.append({"augmentation": aug, "classifieur": model, "lignes ajoutées": label, "F1 macro": r["f1_macro"],
                         "rappel DoS Slowhttptest": r["recall[DoS Slowhttptest]"],
                         "F1 enregistré (grille)": ref_runs.loc[run_tag("reduced_N50", grid_tag[aug], 4, model, 0), "f1_macro"]})
ROB = pd.DataFrame(rows)
display(ROB.round(4))

# %% [markdown]
# **[EN DIRECT]** Amplitude de la variation (max − min du F1 macro sur les trois versions), à comparer, pour
# le même classifieur, aux écarts entre méthodes de la grille en N50 (valeur absolue des différences appariées
# de F1 macro, section 11).

# %%
amp = ROB.groupby(["augmentation", "classifieur"])["F1 macro"].agg(lambda v: v.max() - v.min()).rename("amplitude F1 (± 1 ulp)")
display(amp.to_frame().round(4))
d50 = pr[pr["regime"] == "reduced_N50"].copy()
d50["|écart|"] = d50["f1_macro_diff"].abs()
amp_model = amp.groupby(level="classifieur").max()      # amplitude max observée pour ce classifieur
d50["amplitude (même classifieur)"] = d50["model"].map(amp_model)
below = "|écart| < amplitude"
d50[below] = d50["|écart|"] < d50["amplitude (même classifieur)"]
display(d50[["model", "ratio", "comparaison", "f1_macro_diff", "f1_macro_p_holm", "amplitude (même classifieur)", below]].round(4))
for m, g in d50.groupby("model"):
    print(f"{m} : {int(g[below].sum())} comparaisons N50 sur {len(g)} ont un écart inférieur à l'amplitude "
          f"observée pour ce classifieur ({amp_model[m]:.4f}).")

# %% [markdown]
# **Lecture.** En régime N50, la classe **DoS Slowhttptest** (50 exemples réels) est à la limite de deux
# régimes de décision : un décalage d'un ulp des lignes ajoutées suffit à faire basculer son rappel, et donc le
# F1 macro, pour LightGBM avec SMOTE comme avec C, et pour le MLP avec C. Le MLP avec SMOTE est ici le seul cas
# stable. (Pour LightGBM, le décalage peut aussi rompre des égalités exactes entre valeurs synthétiques et
# réelles, ce qui déplace les seuils de découpage des arbres.)
#
# **Conséquence.** Les intervalles de confiance et les tests appariés de la section 11 ne mesurent que l'aléa
# du test et des graines de classifieur ; ils ne capturent pas cette instabilité. En N50, les écarts entre
# méthodes inférieurs à l'amplitude ci-dessus ne doivent pas être interprétés comme des différences réelles,
# même lorsqu'ils sont « significatifs » après correction de Holm. Les conclusions robustes sont celles qui
# ne dépendent pas de l'utilité fine en N50 : fidélité, plausibilité, mémorisation, ablation.

# %% [markdown]
# ## 16. Temps de calcul
#
# **[RÉSULTAT ENREGISTRÉ]** (`scripts/16_compute_log.py` → `results/compute.md`) GPU local (RTX A2000),
# Kaggle (Tesla T4, notebooks privés) et CPU local. Les essais non utilisés sont comptés à part.

# %%
show_md("results/compute.md")

# %% [markdown]
# ## 17. Analyse des échecs, limites et conclusion
#
# **Ce qui fonctionne** (voir sections 11 à 14) :
# - la variante **C** est nettement plus fidèle que A et B ; l'ablation attribue ce gain au **tirage équilibré**,
#   la tête auxiliaire n'apportant pas d'amélioration nette ;
# - en régime N50, C améliore le détecteur par rapport au réel seul dans la grille, mais **pas de façon nette
#   par rapport à SMOTE**, référence simple et difficile à battre ; ces écarts fins sont toutefois du même ordre
#   que l'instabilité numérique mesurée à la section 15 ;
# - aucune mémorisation : aucun doublon exact ni quasi-doublon, flux synthétiques plus éloignés du train que ne
#   l'est du réel nouveau.
#
# **Ce qui ne fonctionne pas** :
# - A et B n'apportent pas de gain constant ; le discriminateur sépare presque parfaitement réel et synthétique
#   pour les trois GAN (AUC proche de 1), alors que SMOTE reste plus proche du réel ;
# - la pénalité de plausibilité de B réduit peu les violations ; les contraintes d'**égalité** (totaux, débits)
#   restent violées sur la quasi-totalité des lignes générées, et le post-traitement commun ne les répare pas ;
# - en régime N50, l'utilité est numériquement instable : un décalage d'un ulp des lignes ajoutées change le
#   F1 macro d'une quantité comparable aux écarts entre méthodes (section 15), via la classe DoS Slowhttptest.
#
# **Limites** : un seul jeu de données ; instabilité numérique de l'utilité en N50 (section 15) ; une seule graine d'entraînement par générateur (la variabilité due à
# l'entraînement du GAN n'est pas mesurée) ; classe *Bot* au rappel quasi nul sur le test à cause d'un
# glissement temporel ; ablation convolutive 8×8 non réalisée faute de temps.
#
# **Conclusion.** Sous un protocole strict (test temporel jamais utilisé pour les choix), un WGAN-GP
# conditionnel peut produire des flux non mémorisés et utiles lorsque l'entraînement est équilibré entre
# classes, mais il ne surpasse pas SMOTE et reste loin d'un réalisme indiscernable. L'article complet
# (`report/article.pdf`) détaille ces résultats.

# %% [markdown]
# ## 18. Reproduire le projet
#
# Toutes les étapes, dans l'ordre, sont décrites dans le `README.md` (scripts 01 à 18). En résumé :
#
# ```
# python scripts/01_ingest.py            # lecture des CSV bruts
# python scripts/02_audit.py             # audit
# python scripts/03_clean_split.py       # nettoyage + partition figée
# python scripts/04_features.py          # variables + normalisation
# python scripts/05_constraints.py       # contraintes
# python scripts/06_utility.py --config configs/baselines.yaml
# python scripts/07_train_gan.py --config configs/gan/<run>.yaml   # pour chaque run
# python scripts/09_gan_summary.py       # choix de λ
# python scripts/10_generate_synthetic.py --run <run>
# python scripts/06_utility.py --config configs/utility.yaml --out results/utility/main
# python scripts/11_fidelity.py ; python scripts/12_memorization.py ; python scripts/13_compare.py
# python scripts/14_figures.py ; python scripts/15_report_tables.py ; python scripts/17_build_article.py
# python scripts/18_check_numbers.py     # contrôle : chaque nombre de l'article provient de results/
# python -m pytest                       # tests unitaires
# ```
#
# Démonstration courte (≈ 3 min) : `python scripts/demo.py --pause`.
