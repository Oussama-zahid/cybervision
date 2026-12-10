# CyberVision Gen — synthèse de matrices de caractéristiques d'intrusion par WGAN-GP

Fiche 11 (IA générative visuelle) — groupe ZAHID · ZITOUNI · KELLAL.

> État : Jour 1 terminé (données, partition figée, contraintes, baselines). Les sections générateurs,
> données synthétiques et poids seront complétées aux Jours 2–4.

## Installation

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows ; .venv/bin/python sous Linux
```

Les CSV CIC-IDS2017 (version *TrafficLabelling*, avec Timestamp) doivent être placés dans
`data/raw/cic_generated_labelled_flows/` (non versionnés : ils contiennent des adresses IP).

Kaggle (Jour 2) : le jeton d'API est lu depuis `.secrets/kaggle_token` (ignoré par git) et exporté dans
`KAGGLE_API_TOKEN` par les scripts.

## Reproduire (une commande par étape)

| Étape | Commande | Sorties |
|---|---|---|
| 1. Ingestion | `python scripts/01_ingest.py` | `data/interim/flows_raw.parquet` |
| 2. Audit | `python scripts/02_audit.py` | `results/data_audit.md` |
| 3. Nettoyage + partition | `python scripts/03_clean_split.py` | `data/splits/*.npy`, `manifest.json`, `results/cleaning_report.md` |
| 4. Variables + normalisation | `python scripts/04_features.py` | `data/processed/*`, `results/feature_selection.csv` |
| 5. Contraintes | `python scripts/05_constraints.py` | `results/constraints_catalog.csv` |
| 6. Baselines d'utilité | `python scripts/06_utility.py --config configs/baselines.yaml` | `results/utility/baselines/{runs,summary}.csv` |
| Tests | `python -m pytest` | — |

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
- Le test n'est utilisé que pour l'évaluation finale.

## Déclaration

Le code de ce dépôt a été développé avec l'assistance de **Claude Code (Anthropic)**.
Aucun code tiers n'a été repris à ce stade (bibliothèques utilisées : voir `requirements.txt`).
