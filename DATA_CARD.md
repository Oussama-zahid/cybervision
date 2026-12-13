# Data Card — CyberVision Gen

> Version finale (Jour 4) : données réelles traitées, données synthétiques et poids des générateurs.

## Source et licence
- **CIC-IDS2017**, Canadian Institute for Cybersecurity (University of New Brunswick), version
  *TrafficLabelling* (8 CSV produits par CICFlowMeter, 85 colonnes, 3–7 juillet 2017).
- Licence : usage académique/recherche selon les conditions du CIC ; citation requise :
  I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, « Toward Generating a New Intrusion Detection Dataset and
  Intrusion Traffic Characterization », ICISSP 2018.

## Nettoyage (détail chiffré : `results/data_audit.md`, `results/cleaning_report.md`)
1. Noms de colonnes nettoyés (70 espaces en tête), colonne dupliquée `Fwd Header Length.1` retirée,
   288 602 lignes vides retirées (CSV WebAttacks), labels latin-1 réparés.
2. Timestamp : format 12 h sans AM/PM corrigé (heure < 8 → +12 h) ; utilisé **uniquement** pour la partition.
3. Lignes supprimées : débits NaN/inf (toutes ont `Flow Duration = 0`) et valeurs négatives impossibles
   (`Init_Win_bytes_* = -1` est une sentinelle conservée).
4. Conflits de labels (vecteurs de features identiques, labels différents) : supprimés.
5. Doublons (features + label) : supprimés avant partition, première occurrence chronologique conservée.
   Conséquence majeure : PortScan passe de 158 930 à 1 850 flux distincts.

## Classes
| Décision | Classes | Justification |
|---|---|---|
| Regroupées | Web Attack = Brute Force + XSS + Sql Injection | SQLi = 21 flux ; BF et XSS quasi indiscernables dans les features CICFlowMeter |
| Exclues | Infiltration (36), Heartbleed (11) | trop peu d'exemples pour une partition temporelle 70/15/15 exploitable |
| Sous-échantillonnées (traitabilité) | BENIGN → 200 000 ; DoS Hulk, DDoS → 30 000 | tirage uniforme, graine 42, avant partition |

Classes finales (11) : BENIGN, DoS Hulk, DDoS, DoS GoldenEye, FTP-Patator, DoS slowloris, DoS Slowhttptest,
SSH-Patator, PortScan, Bot, Web Attack.

## Partitions
Temporelles par fenêtre (fichier, classe) : 70 % train / 30 % test, puis 15 % de fin du train en validation,
coupures sur frontières de minute. Effectifs et SHA256 : `README.md`, `data/splits/manifest.json`.
Cas particulier : la validation PortScan correspond à une seule minute très dense (14 h 54, 537 flux).

## Variables
53 variables numériques (liste, ordre 8×8, transformation : `results/feature_selection.csv`).
Retirées : identifiants (Flow ID, IP, ports, Timestamp), 8 variables constantes, 16 redondantes (|ρ Spearman| ≥ 0,99).

## Données personnelles
Les tables traitées (`data/processed/`) ne contiennent **ni adresse IP, ni port, ni Flow ID, ni Timestamp**.
Les données brutes (avec IP de la plateforme de test du CIC) ne sont pas versionnées.

## Biais et limites connus
- Trafic généré en laboratoire (profils B-Profile), une seule semaine : faible diversité du bénin.
- Erreurs d'étiquetage connues de CIC-IDS2017 (ex. flux « DoS slowloris » horodatés hors de la fenêtre d'attaque,
  artefacts CICFlowMeter : `Fwd/Bwd IAT Total > Flow Duration` sur une partie des flux).
- Forte redondance des flux d'attaque automatisés (PortScan, DoS Hulk) : les doublons sont retirés.
- Sous-échantillonnage du bénin : les taux de faux positifs ne reflètent pas la prévalence réelle.

## Données synthétiques (`data/synthetic/`)
- **Contenu** : flux synthétiques des **8 classes rares** uniquement, dans l'espace brut (unités CICFlowMeter, 53
  variables retenues) après le post-traitement commun (`src/eval/postprocess.py`), plus les colonnes `label` et `y`.
- **Organisation** : `data/synthetic/<variante>/<régime>/<run>_r<r>_s<s>.parquet` pour les variantes A, B (λ retenu
  sur la validation) et C, les régimes `reduced_N50` / `reduced_N200`, les ratios r ∈ {1, 4} et les graines
  s ∈ {0, 1, 2} (graine de génération 1000 + s). Quantité : r × n_train(c) lignes par classe rare c (même quantité que
  SMOTE). Chaque dossier contient `<run>_meta.json` (versionné) : configuration, itération retenue, SHA256 des poids
  et de chaque fichier, taux de violation des contraintes avant/après post-traitement.
- **Production** : `python scripts/10_generate_synthetic.py --run <run>` (à partir de `runs/gan/<run>/G_selected.pt`,
  ou des poids publiés `models_release/<run>_G_selected.pt` si `runs/` est absent). Les 36 fichiers parquet sont
  **versionnés** dans le dépôt, avec un `README.md` décrivant colonnes et paramètres de génération
  (`data/synthetic/README.md`) ; ils sont aussi régénérables à l'identique. Les métadonnées donnent deux empreintes :
  `sha256` (fichier, inclut la version de pandas écrite dans l'en-tête parquet) et `content_sha256` (valeurs et
  colonnes seules, stable d'une version de pandas à l'autre) ; c'est `content_sha256` qu'il faut comparer.
- **Ce qu'elles sont / ne sont pas** (`report/article.md`, `results/fidelity/`, `results/memorization/`) :
  - utiles pour l'augmentation dans certaines configurations (variante C à N = 50) ;
  - **non réalistes au sens strict** : un discriminateur les sépare du réel (AUC ≈ 1), les égalités comptables
    (débits, moyennes) sont violées sur ≈ 100 % des lignes, une partie des relations d'ordre aussi ;
  - **pas de mémorisation détectée** : aucun doublon exact du train réduit, du train complet ni du test ; aucune ligne
    sous le seuil de quasi-doublon fixé sur la validation (grille des plus proches voisins :
    `results/figures/nn_grid_N50.png`, `results/memorization/nn_grid.csv` ; la ligne GAN la plus proche reste à
    plusieurs centaines de fois ce seuil, alors que SMOTE, non publié ici, en produit quelques-unes sous le seuil).
- **Données personnelles** : aucune (pas d'IP, de port, de Flow ID ni d'horodatage ; générées depuis des variables
  agrégées de flux).

## Poids des générateurs (`models_release/<run>_G_selected.pt`)
- Un générateur MLP conditionnel par run (A, B λ ∈ {0,1 ; 1 ; 10}, C et ablations en N50 ; A, B, C en N200),
  checkpoint choisi sur la validation (`results/gan/<run>/selected.json`).
- Les 12 générateurs retenus sont **versionnés** dans `models_release/` (copies identiques de
  `runs/gan/<run>/G_selected.pt`, `scripts/21_release_models.py`) ; `models_release/manifest.json` donne pour chacun
  variante, régime, itération retenue, rôle (générateur livré, balayage de λ, ablation), configuration et SHA256 ;
  mode d'emploi : `models_release/README.md`. Les instantanés intermédiaires, la critique et l'état d'optimisation
  restent dans `runs/` (non versionné, ≈ 190 Mo).
- Réentraînables par `scripts/07_train_gan.py --config configs/gan/<run>.yaml` (graine fixée ; l'entraînement sur GPU
  n'est pas déterministe au bit près). Les runs N200 ont été entraînés sur Kaggle (kernel et dataset **privés**).
- Entraînement en float32, **sans précision mixte (AMP)** : le modèle est petit (MLP 3 × 256), le temps est dominé
  par la sélection des checkpoints sur CPU, et la pénalité de gradient et l'inverse `expm1` de la pénalité de
  plausibilité sont sensibles aux débordements numériques en float16.

## Usages prévus et non prévus
- **Prévu** : recherche et enseignement sur l'augmentation de données tabulaires pour la détection d'intrusion,
  reproduction des résultats du rapport.
- **Non prévu** : entraîner ou évaluer seul un IDS de production, servir de trafic réaliste pour des tests de
  sécurité, ou être présenté comme du trafic réel.

