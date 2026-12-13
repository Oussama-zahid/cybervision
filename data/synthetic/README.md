# Données synthétiques — CyberVision Gen

Flux réseau **synthétiques** des 8 classes d'attaque rares de CIC-IDS2017 (DoS GoldenEye, FTP-Patator, DoS slowloris,
DoS Slowhttptest, SSH-Patator, PortScan, Bot, Web Attack), produits par les générateurs WGAN-GP conditionnels du
projet. Ce ne sont **pas** des flux réels : voir `DATA_CARD.md` (ce qu'elles sont / ne sont pas).

## Organisation

```
data/synthetic/<variante>/<régime>/<run>_r<r>_s<s>.parquet
data/synthetic/<variante>/<régime>/<run>_meta.json
```

| Élément | Valeurs |
|---|---|
| variante | `A` (WGAN-GP conditionnel), `B` (+ pénalité de plausibilité, λ retenu sur la validation), `C` (+ tirage équilibré et tête auxiliaire) |
| régime | `reduced_N50`, `reduced_N200` : nombre d'exemples réels par classe rare vus par le générateur |
| run | `A_N50`, `B_N50_l10`, `C_N50`, `A_N200`, `B_N200_l0.1`, `C_N200` |
| r | ratio synthétique / réel par classe rare : 1 ou 4 |
| s | graine du fichier : 0, 1, 2 (une par graine du classifieur dans la grille d'utilité) |

36 fichiers au total (6 runs × 2 ratios × 3 graines).

## Contenu d'un fichier

Une ligne = un flux synthétique.
- **53 colonnes de variables** CICFlowMeter, en **unités brutes** (microsecondes, octets, paquets, drapeaux), dans
  l'ordre de `data/processed/features.json` ;
- `label` : nom de la classe demandée au générateur ; `y` : son identifiant entier (ordre de `configs/data.yaml`).

Aucune adresse IP, port, identifiant de flux ni horodatage.

## Paramètres de génération

- Générateur : poids de l'instantané retenu sur la validation (`models_release/<run>_G_selected.pt`, SHA256 dans
  `<run>_meta.json`).
- Quantité : **r × n_train(c)** flux par classe rare c (même quantité que SMOTE dans la grille d'utilité) ; effectif de
  chaque fichier : champ `n` de `<run>_meta.json`.
- Graine de génération : **1000 + s** ; bruit gaussien de dimension 64.
- Post-traitement commun à toutes les variantes (`src/eval/postprocess.py`) : arrondi des variables entières, bornes
  physiques, drapeaux binaires dans [0, 1], « zéro exact », protocole ramené à {0, 6, 17}. Aucune contrainte d'ordre ni
  d'égalité n'est réparée.
- `<run>_meta.json` : configuration complète du run, itération retenue, SHA256 du fichier (`sha256`) et du contenu
  (`content_sha256`, à comparer d'une version de pandas à l'autre), taux de violation des contraintes avant et après
  post-traitement.

## Lecture et régénération

```python
import pandas as pd
df = pd.read_parquet("data/synthetic/C/reduced_N50/C_N50_r4_s0.parquet")
```

Régénération à l'identique : `python scripts/10_generate_synthetic.py --run C_N50` (utilise `runs/gan/` ou, à défaut,
`models_release/`).

## Licence et usage

Dérivées de CIC-IDS2017 (Canadian Institute for Cybersecurity, UNB), à citer comme source. Usage prévu : recherche et
enseignement sur l'augmentation de données tabulaires ; ne pas présenter comme du trafic réel.
