# CyberVision Gen — synthèse de matrices de caractéristiques d'intrusion par WGAN-GP

Fiche 11 (IA générative visuelle) — groupe ZAHID · ZITOUNI · KELLAL.

**Article** : [`report/article.md`](report/article.md) (méthodes, résultats, analyse des échecs, limites,
déclarations). **Rapport** : [`report/rapport.pdf`](report/rapport.pdf) (français) ; **article IEEE** :
[`report/article_ieee.pdf`](report/article_ieee.pdf) (anglais). Journal de bord : `PLAN.md` (plans) et `JOURNAL.md`
(bilans, temps GPU).

## En bref

WGAN-GP conditionnel (A), avec pénalité de plausibilité fondée sur un catalogue de contraintes (B), et avec
tirage équilibré + tête AC-GAN (C), comparés au réel seul et à SMOTE pour augmenter 8 classes rares de CIC-IDS2017
réduites à 50 ou 200 exemples, sur une partition temporelle gelée. Résultat principal : seul C aide de façon
régulière à N = 50, au niveau de SMOTE ; aucun générateur ne produit de flux indiscernables du réel ; pas de
mémorisation. Chiffres : `report/article.md` et `results/`.

## Installation

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows ; .venv/bin/python sous Linux
```

PyTorch est installé en version CUDA 12.8 (`--extra-index-url` dans `requirements.txt`) ; le code fonctionne aussi
sur CPU (plus lent). Les CSV CIC-IDS2017 (version *TrafficLabelling*, avec Timestamp) doivent être placés dans
`data/raw/cic_generated_labelled_flows/` (non versionnés : ils contiennent des adresses IP).

Remarque Windows : `pandas` est figé en 3.0.2 car Windows Smart App Control bloquait une DLL de pandas 3.1.2.

## Reproduire

Toutes les commandes se lancent depuis la racine (`python` = l'interpréteur du venv). Les sorties de chaque étape
sont les entrées des suivantes ; le test n'est lu qu'aux étapes 06, 11 (référence secondaire), 12, 13.

| Étape | Commande | Sorties |
|---|---|---|
| 1. Ingestion | `python scripts/01_ingest.py` | `data/interim/flows_raw.parquet` |
| 2. Audit | `python scripts/02_audit.py` | `results/data_audit.md` |
| 3. Nettoyage + partition | `python scripts/03_clean_split.py` | `data/splits/*.npy`, `manifest.json`, `results/cleaning_report.md` |
| 4. Variables + normalisation | `python scripts/04_features.py` | `data/processed/*`, `results/feature_selection.csv` |
| 5. Contraintes | `python scripts/05_constraints.py` | `results/constraints_catalog.csv`, `data/processed/constraints_kept.json` |
| 6a. Baselines | `python scripts/06_utility.py --config configs/baselines.yaml` | `results/utility/baselines/` |
| 7. Générateurs | `python scripts/07_train_gan.py --config configs/gan/<run>.yaml` pour chaque run ci-dessous | `runs/gan/<run>/`, `results/gan/<run>/` |
| 8. Figures de contrôle | `python scripts/08_sanity_figures.py --run <run>` | `results/figures/sanity/` |
| 9. Synthèse + choix de λ | `python scripts/09_gan_summary.py` | `results/gan/summary.*`, `lambda_choice.json` |
| 10. Données synthétiques | `python scripts/10_generate_synthetic.py --run <run>` (A, B retenu, C ; N50 et N200) | `data/synthetic/` |
| 6b. Grille d'utilité | `python scripts/06_utility.py --config configs/utility.yaml --out results/utility/main` | `results/utility/main/` |
| 11. Fidélité | `python scripts/11_fidelity.py` | `results/fidelity/` |
| 12. Mémorisation | `python scripts/12_memorization.py` | `results/memorization/` |
| 13. Comparaisons appariées | `python scripts/13_compare.py` | `results/utility/main/paired.*` |
| 14. Figures finales | `python scripts/14_figures.py` | `results/figures/*.png` |
| 15. Tableaux | `python scripts/15_report_tables.py` | `report/tables/` |
| 16. Temps de calcul | `python scripts/16_compute_log.py` (lit les journaux Kaggle `kaggle/out/`, non versionnés ; sans eux, le registre versionné est conservé) | `results/compute.*` |
| 20. Robustesse numérique (± 1 ulp) | `python scripts/20_robustness.py` (≈ 1 h 30, reprise automatique) | `results/robustness/` |
| 22. Plus proches voisins | `python scripts/22_nn_grid.py` | `results/memorization/nn_grid.csv`, `nn_pairs.csv`, `results/figures/nn_grid_*.png` |
| 23. Environnement | `python scripts/23_environment.py` (machine locale) | `results/environment.json` |
| 24. Schémas d'architecture | `python scripts/24_diagrams.py` | `results/figures/architecture_*.png` (FR) et `results/figures/en/` (EN) |
| 17. Article | `python scripts/17_build_article.py` | `report/article.md` |
| 18. Contrôle des nombres | `python scripts/18_check_numbers.py` | (code de sortie 0 attendu) |
| 19. PDF de l'article | `python scripts/19_article_pdf.py` | `report/article.pdf` |
| 25. Rapport et article IEEE | `python scripts/25_build_docs.py` (`--only rapport` ou `--only article`, `--no-pdf` sans Word) | `report/rapport.docx`, `rapport.pdf` (FR) ; `report/article_ieee.docx`, `article_ieee.pdf` (EN) |
| 26. Rapport LaTeX (Overleaf) | `python scripts/26_build_latex.py` | `report/latex/` (`main.tex`, `figures/`), `report/rapport_latex.zip` |
| 27. Présentation de soutenance | `python scripts/27_build_slides.py` (`--no-pdf` sans PowerPoint) | `report/soutenance.pptx`, `report/soutenance.pdf` |
| 28. Politiques de dédoublonnage (flux ambigus, PortScan) | `python scripts/28_dedup_policies.py` (effectifs seulement ; les expériences restent sur la politique 1) | `results/dedup_policies.csv`, `.json`, `.md` |
| 21. Poids publiés | `python scripts/21_release_models.py` | `models_release/` (13 générateurs + `manifest.json`) |
| Tests | `python -m pytest` | — |

Runs de l'étape 7 : N50 (local) `A_N50`, `B_N50_l0.1`, `B_N50_l1`, `B_N50_l10`, puis (après l'étape 9) `C_N50`,
`C_N50_noaux`, `C_N50_nobal` ; N200 (Kaggle) `A_N200`, `B_N200_l0.1`, `B_N200_l1`, `B_N200_l10`, puis `C_N200`.
`configs/gan/C_*.yaml` fixent le λ retenu à l'étape 9 (10 en N50, 0,1 en N200). Durées indicatives :
`results/compute.md` (≈ 20 à 60 min par run en local sur RTX A2000, ≈ 10 à 17 min sur T4).

**Ablation convolutive (Cconv, matrice 8×8).** `configs/gan/Cconv_N50.yaml` reprend `C_N50` avec un générateur et
un critique convolutifs (`src/models/wgan_gp_conv.py`). Après l'étape 7 pour ce run et l'étape 9 :

```bash
python scripts/10_generate_synthetic.py --run Cconv_N50
python scripts/06_utility.py --config configs/utility_conv.yaml --out results/utility/conv
python scripts/13_compare.py --config configs/utility_conv.yaml --runs results/utility/conv
python scripts/11_fidelity.py --config configs/utility_conv.yaml --out results/fidelity_conv
python scripts/12_memorization.py --config configs/utility_conv.yaml --out results/memorization_conv
```

Les exécutions déjà faites (réel seul, SMOTE, C) sont réutilisées depuis `results/utility/main/` ; les comparaisons
Cconv − C, Cconv − réel seul et Cconv − SMOTE forment une famille de Holm séparée, si bien que les 48 tests
principaux ne changent pas.

Diagnostic descriptif optionnel : `python scripts/diag_bot_shift.py` → `results/diagnostics/bot_shift.md`.

### Rapport et article IEEE (étape 25)

Sources : `report/rapport_src.md` (rapport, français) et `report/article_ieee_src.md` (article IEEE à deux colonnes,
anglais). Les nombres y sont des références aux fichiers de `results/` (`{{...}}`) et les tableaux sont produits par
`src/report/tables.py` ; l'étape 25 résout les références, refuse de générer le document si un nombre saisi à la main
n'est pas retrouvé dans les résultats (contrôle de l'étape 18), puis écrit le `.docx` avec la bibliothèque `docx`
(Node.js) et le PDF avec Microsoft Word (numéros de légendes, table des matières, export). Prérequis :

```bash
cd tools/docgen && npm ci && cd ../..        # Node.js ≥ 18 ; une seule fois
python scripts/25_build_docs.py              # Windows avec Word ; --no-pdf : .docx seul, sans Word
```

La version LaTeX du rapport (étape 26) part de la même source, avec les mêmes contrôles ; la numérotation et les
renvois sont faits par LaTeX. Elle compile avec pdfLaTeX (compilateur par défaut d'Overleaf), XeLaTeX ou LuaLaTeX.
Ouvrir dans Overleaf : [projet LaTeX du rapport](https://www.overleaf.com/docs?snip_uri=https://raw.githubusercontent.com/Oussama-zahid/cybervision/main/report/rapport_latex.zip)
(crée une copie du projet dans le compte Overleaf de la personne qui ouvre le lien), ou *New Project → Upload
Project* avec `report/rapport_latex.zip`.

### Notebook commenté

`notebooks/CyberVision_Gen.ipynb` : tout le projet, étape par étape, avec les sorties enregistrées (données,
partition, contraintes, modèle, mini-entraînement, génération des 36 fichiers synthétiques, utilité, fidélité,
mémorisation, ablation, robustesse numérique). Les étapes longues sont relues depuis `results/` ; les autres sont
recalculées. Source éditable : `notebooks/cybervision_gen.py` (format jupytext). Réexécution complète (≈ 20 min) :
ouvrir le notebook dans VS Code ou Jupyter et tout exécuter, depuis le venv du projet.

`notebooks/CyberVision_Gen_complet.ipynb` : **le projet complet de A à Z dans un seul fichier**. Tout le code y est
écrit et commenté (aucun import de `src/`), et tout est recalculé depuis les CSV bruts dans `runs/notebook_complet/`
(ingestion, nettoyage, partition, variables, contraintes, références, mini-entraînement, re-sélection d'un checkpoint,
36 fichiers synthétiques, grilles LightGBM et forêt aléatoire, bootstrap apparié, fidélité, mémorisation, robustesse) ;
chaque étape est comparée au fichier livré (bilan section 20 : 26 vérifications identiques). Les 12 entraînements GAN
complets, les exécutions MLP et les 112 réentraînements de l'étude de robustesse sont relus par défaut ;
`RECALCUL_COMPLET = True` les refait (≈ 11 h). Exécution standard ≈ 45 min. Source :
`notebooks/cybervision_gen_complet.py`.

### Démonstration courte (soutenance, ≈ 3 min)

`.venv/Scripts/python scripts/demo.py --pause` (Entrée entre les étapes ; `--skip-tests` pour gagner 10 s) : tests, effectifs du
régime N50, mini-entraînement WGAN-GP de la variante C (300 itérations, GPU), génération + post-traitement commun
(mini-générateur vs générateur livré : KS, W1, violations), utilité sur le test réel (réel seul / + SMOTE / + C,
LightGBM, graine 0, r = 4) comparée ligne à ligne à `results/utility/main/runs.csv`, puis reconstruction de
l'article et contrôle des nombres. Sorties dans `runs/demo/` uniquement. Prérequis : étapes 01 à 10 déjà faites.

Diapositives (étape 27) : `report/soutenance.pptx` (22 diapositives, notes de l'orateur avec la répartition de la
parole) et `report/soutenance.pdf`. Comme pour le rapport, les nombres viennent de `results/` et sont contrôlés ;
les graphiques sont des graphiques PowerPoint natifs. Prérequis : `cd tools/slides && npm ci` (une seule fois),
PowerPoint pour l'export PDF.

### Vérification sur copie propre

Un clone neuf du dépôt (`_repro/`, ignoré par git), avec les CSV bruts, a été rejoué : les étapes 01 à 05 redonnent
octet pour octet les fichiers versionnés (partitions, rapports, catalogue de contraintes) et les 49 tests passent ;
un sous-ensemble de la grille d'utilité (N50, LightGBM, sans augmentation / SMOTE, trois graines) redonne les mêmes
métriques ; les données synthétiques C_N50 régénérées ont un contenu identique (`content_sha256`), seul le SHA256 du
fichier parquet change car il inclut la version de pandas écrite dans les métadonnées ; les étapes 15, 17 et 18
redonnent `report/` à l'identique (0 nombre non retrouvé). La lecture des CSV utilise
`float_precision="round_trip"` : l'analyseur par défaut de pandas pouvait différer au dernier bit selon la version,
ce qui modifiait les dédoublonnages.

### Kaggle (GPU, tout en privé)

`bash scripts/kaggle_run.sh cycle configs/gan/A_N200.yaml [...]` : construit un dataset privé (code + données
traitées **sans le test**), lance le kernel privé GPU, attend, rapatrie `runs/gan` et `results/gan`. Le kernel
refuse de s'exécuter si l'empreinte du code embarqué (dernier commit touchant `src/`, `scripts/`, `configs/`) ne
correspond pas. Jeton : `.secrets/kaggle_token` (ignoré par git), exporté dans `KAGGLE_API_TOKEN`.

## Partitions figées (SHA256)

Identifiants = `raw_id` (ligne après concaténation des CSV triés par nom, lignes vides retirées).
Vérifiés par `tests/test_split.py`.

| Fichier | Lignes | SHA256 |
|---|---:|---|
| train_ids.npy | 175,577 | `16e57e2692a9d2684b9b02cc5aafb2be92cca0a5046281935c7c0669482b6e40` |
| val_ids.npy | 32,015 | `455040db8a53c9801e43136c8329c1fe9c37e67ce120c9899b85820189fd3bc7` |
| test_ids.npy | 87,850 | `64dddf76da8039401acc353a07ac519f7bc8e661c3fab9e4f01ecac1a6275960` |
| reduced_N200_train_ids.npy | 156,436 | `d4c444a528a3f792bee276827b630a9ca5befdc684336cd557c5bddd2af7f83c` |
| reduced_N200_val_ids.npy | 27,579 | `69f8b6ec2b6b88d39214216dd7904d2038cd7c105afb5f8159618361753d9c1e` |
| reduced_N50_train_ids.npy | 155,236 | `16f885c2e54953eedba0e4da42b6e31eea03feffeba0241add6552b12373f13c` |
| reduced_N50_val_ids.npy | 27,363 | `d8267c7e5f59ae9cfacac58eb9104cda4af4342ddd0dee1ee3af663d1f7c8fef` |

## Protocole (résumé)

- Doublons (features + label) retirés **avant** partition ; partition temporelle 70/30 par fenêtre
  (fichier, classe) coupée sur une frontière de minute ; validation = derniers 15 % du train.
- Régime réduit : 8 classes rares ramenées à N = 200 ou N = 50 exemples dans le train (sous-ensembles emboîtés).
- Prétraitement (sélection de 53 variables, log1p, standardisation, catalogue de contraintes) ajusté sur le
  train réduit N = 50, inclus dans tous les trains.
- Le test n'est utilisé que pour l'évaluation finale (une exception déclarée : voir l'article, « Déclarations »).

## Structure

- `src/data/` ingestion, nettoyage, partition, variables, encodage 8×8 ; `src/constraints/` catalogue et pénalité ;
  `src/models/` WGAN-GP, conditionnement, entraînement ; `src/eval/` post-traitement, sélection, utilité,
  métriques, fidélité, mémorisation, figures.
- `configs/` (YAML), `scripts/` (étapes numérotées), `tests/` (pytest), `results/` (tous les chiffres),
  `report/` (article, tableaux, rapport d'avancement), `kaggle/` (métadonnées du kernel et du dataset privés).
- `DATA_CARD.md` : données réelles traitées, données synthétiques, poids, usages.

## Déclaration

Le code de ce dépôt a été développé avec **Claude Code (Anthropic)**. Les choix expérimentaux ont été validés par le
groupe ; chaque nombre du rapport provient d'un fichier de résultats produit par le code. Aucun code tiers n'a été
repris (bibliothèques utilisées : voir `requirements.txt`).
