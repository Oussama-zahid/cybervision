# JOURNAL — CyberVision Gen

## Jour 1 — 2026-12-10 : données, partition figée, baselines

### Fait
- Environnement : `.venv` Python 3.11, `requirements.txt` figé (torch 2.11 + CUDA 12.8 : GPU local RTX A2000 8 Go
  opérationnel), CLI Kaggle 2.2.5 authentifié (jeton dans `.secrets/`, ignoré par git). Dépôt git, 10 commits (dont ce bilan).
- Audit (`results/data_audit.md`) : 8 CSV, 2 830 743 flux ; 70 noms de colonnes avec espace ; `Fwd Header Length`
  dupliquée ; 288 602 lignes vides ; Timestamp en 12 h **sans AM/PM** (corrigé : heure < 8 → +12 h) ; débits NaN/inf
  uniquement quand `Flow Duration = 0` ; `Init_Win_bytes = -1` (sentinelle).
- Nettoyage + partition (`results/cleaning_report.md`) : doublons (features + label) retirés avant partition
  (PortScan 158 930 → 1 850 flux distincts) ; conflits de labels retirés ; 11 classes (Web Attack regroupée,
  Infiltration/Heartbleed exclues) ; partition temporelle 70/30 par fenêtre (fichier, classe) sur frontière de minute,
  validation = derniers 15 % du train. Fractions effectives : train 0,594 / val 0,108 / test 0,297.
  SHA256 dans `README.md`.
- Régimes réduits N = 200 et N = 50 par classe rare (8 classes), **emboîtés** (N50 ⊂ N200), val réduite au prorata
  (36 et 9 par classe rare).
- Prétraitement ajusté sur le train réduit N = 50 seulement : 53 variables (8 constantes et 16 redondantes retirées,
  variables des contraintes exemptées de l'élagage), log1p sur 43, standardisation, inverse testée ; encodage 8×8
  (53 cases + 11 de padding, masque).
- Contraintes (`results/constraints_catalog.csv`) : 125 candidates, 122 conservées (corrigé le 2026-12-10 :
  « 122 / 119 » écrit initialement était une erreur d'addition ; le CSV n'a pas changé). Rejetées car violées par le réel :
  `Flow IAT Max ≤ Flow Duration`, `Fwd/Bwd IAT Total ≤ Flow Duration` (artefacts CICFlowMeter).
- Tests pytest : 31 tests (aller-retour 8×8, inverse, ajustement train seul, vérificateur, non-chevauchement, SHA256,
  ordre temporel, métriques vs scikit-learn).
- Baselines : 54 exécutions (3 modèles × {réel, SMOTE r=1, r=4} × 3 graines × 2 régimes), 29 min CPU.

### Résultats (test réel ; `results/utility/baselines/summary.md`)
F1 macro moyenne sur 3 graines [IC 95 % bootstrap] :

| Régime | Modèle | Réel seul | + SMOTE r=1 | + SMOTE r=4 |
|---|---|---|---|---|
| N=200 | RF | 0,8375 [0,834 ; 0,841] | 0,8395 [0,836 ; 0,843] | 0,8416 [0,838 ; 0,845] |
| N=200 | LightGBM | 0,8396 [0,835 ; 0,843] | 0,8396 [0,835 ; 0,843] | 0,8431 [0,839 ; 0,847] |
| N=200 | MLP | 0,8442 [0,841 ; 0,848] | 0,8441 [0,841 ; 0,847] | 0,8351 [0,832 ; 0,838] |
| N=50 | RF | 0,7959 [0,791 ; 0,800] | 0,8076 [0,803 ; 0,812] | 0,8149 [0,811 ; 0,819] |
| N=50 | LightGBM | 0,7950 [0,791 ; 0,799] | 0,8140 [0,810 ; 0,818] | 0,8172 [0,812 ; 0,821] |
| N=50 | MLP | 0,7768 [0,772 ; 0,781] | 0,8223 [0,819 ; 0,826] | 0,8319 [0,829 ; 0,836] |

Lecture : à N = 200, SMOTE n'apporte pas de gain net (IC qui se recouvrent ; il dégrade même le MLP à r = 4).
À N = 50, SMOTE améliore nettement (IC disjoints), surtout pour le MLP (+0,055) : c'est le régime où
l'augmentation a de la marge, donc la cible principale pour A/B/C.

### Problèmes / décisions
- **Bot : rappel test = 0 pour tous les modèles** (`results/diagnostics/bot_shift.md`). Les 422 Bot du test
  (11 h 20–12 h 59) sont des flux quasi vides (charge utile avant médiane 0 octet, `Init_Win_bytes_backward = 0`)
  dont le plus proche voisin dans le train est BENIGN dans 100 % des cas ; en validation, 50 %. Glissement temporel
  plus artefact d'étiquetage connu de CIC-IDS2017. Partition non modifiée (figée) ; le F1 macro est plafonné
  d'environ 1/11. Sera discuté dans les limites (une métrique « hors Bot » ne pourra être que descriptive, a posteriori).
- LightGBM divergeait (exactitude **train** 0,825) : `min_sum_hessian_in_leaf = 1e-2`, `reg_lambda = 1`
  ajoutés sur ce critère de convergence, sans réglage sur le test. LightGBM sans sous-échantillonnage est
  déterministe (écart-type nul entre graines sans SMOTE).
- PortScan : la validation est une seule minute dense (14 h 54, 537 flux) à cause de la coupure sur minute.
- Dataset Kaggle préexistant `oussamazahid8/trafficlabelling` (données brutes avec IP) : vérifier qu'il est privé.

### Temps GPU consommé
0 h (Jour 1 entièrement sur CPU local).

## Jour 2 — 2026-12-10 : bilan (WGAN-GP A et B)

### Fait
- WGAN-GP conditionnel MLP (`src/models/`), pénalité de plausibilité différentiable (`src/constraints/penalty.py`),
  post-traitement commun (`src/eval/postprocess.py`), sélection du checkpoint sur la validation
  (Borda : F1 macro val d'un RF sur réel réduit + synthétique r = 4, et fidélité val (KS + W1)/2 des classes rares),
  règle de choix de λ fixée avant les résultats (`configs/gan/sweep_B.yaml`).
- Pipeline Kaggle privé (`scripts/kaggle_run.sh`, `kaggle/`) : dataset et kernel privés, sans le test, avec
  contrôle d'empreinte du code.
- Runs N = 50 en local (RTX A2000) : A, B λ ∈ {0,1 ; 1 ; 10}. Runs N = 200 sur Kaggle (T4).
- Figures de contrôle (`results/figures/sanity/`), courbes (`results/figures/training_curves.png`).

### v1 → v2 (validé par le groupe avant les runs v2)
Problèmes v1 (`results/gan/archive_v1/`) : B divergeait en NaN (itération ~15000), le vérificateur comptait
NaN comme « respecté », variables à masse en zéro jamais exactement nulles, sous-entraînement, sélection KS trop bruitée.
Correctifs (a)–(d) : valeurs sûres hors condition `when` + bornage z + écrêtage de gradient + garde NaN ;
vérificateur corrigé (non fini = violation) ; « zéro exact » dans le post-traitement ; lr 2e-4 ;
fidélité de sélection (KS + W1)/2. Ajout ultérieur (Jour 2, soir) : catégorie la plus proche pour `Protocol`,
puis **re-sélection des checkpoints N = 50 sans ré-entraînement** avec ce post-traitement final.

### Résultats N = 50 (validation uniquement ; `results/gan/summary.md`, `results/gan/*/violations.json`)
| Run | Itér. retenue | F1 val | (KS+W1)/2 val | Lignes violant ≥1 ordre avant → après PP | Taux de cellules violées (hors intégralité) avant → après |
|---|---|---|---|---|---|
| A | 20000 | 0,8613 | 0,591 | 0,949 → 0,910 | 0,252 → 0,093 |
| B λ=0,1 | 18000 | 0,8667 | 0,597 | 0,958 → 0,931 | 0,263 → 0,098 |
| B λ=1 | 20000 | 0,8667 | 0,576 | 0,904 → 0,850 | 0,253 → 0,088 |
| B λ=10 | 19000 | 0,8765 | 0,602 | 0,627 → 0,501 | 0,225 → 0,074 |

- Choix de λ (N = 50) : **λ = 10**. Les trois λ sont à égalité de rang Borda (2,0) ; le 3ᵉ critère pré-enregistré
  (lignes violant ≥ 1 contrainte non entière avant PP) est **saturé à 1,0** pour tous (égalités comptables
  violées sur ~100 % des lignes) et ne départage rien ; départage pré-enregistré par le F1 val → λ = 10.
- La pénalité réduit nettement les violations d'**ordre** (0,95 → 0,63 avant PP) mais pas les **égalités**
  (≈ 100 % des lignes). Le réel respecte toutes les contraintes conservées (0 %).
- Qualité des classes rares médiocre : marginales trop lissées (voir figures de contrôle).

### Problèmes
- Kaggle a d'abord monté l'ancienne version du dataset (code v1) pour les 4 runs N = 200 → archivés, non utilisés ;
  contrôle d'empreinte ajouté (`src/CODE_VERSION.txt`). Un 2ᵉ lot (code b5989ee) utilisait l'ancien post-traitement
  et n'exportait pas les instantanés → non utilisé ; relancé (kernel v5, code b99fc02).
- Mise en veille du portable : temps « mur » gonflé (jusqu'à 5 h) ; on rapporte le **temps actif**
  (intervalles de log < 120 s), colonne `active_train_seconds`.
- `--skip-train` écrasait `train_info` : corrigé, valeurs restaurées depuis l'historique git.
- **Déclaration (correction du Jour 1)** : lors du diagnostic de la divergence LightGBM, j'ai affiché la
  répartition des prédictions sur le **test**. Le correctif (`min_sum_hessian_in_leaf`, `reg_lambda`) a été choisi
  sur le critère de convergence (exactitude train), mais le test a été regardé ; c'est déclaré ici et le sera
  dans le rapport.

### Temps GPU consommé
- Local (RTX A2000, temps actif) : A 20,7 min, B λ=0,1 33,8 min, B λ=1 28,4 min, B λ=10 42,8 min (≈ 2 h 06).
- Kaggle (T4) : 4549 s (lot v1, non utilisé) + 5209 s (lot b5989ee, non utilisé) ; lot v5 en cours.

## Jour 3 — 2026-12-10 (soir) → 2026-12-11 : bilan (C, grille d'utilité, fidélité, mémorisation)

### Fait
- Re-sélection des checkpoints N50 avec le post-traitement final ; choix de λ : N50 = 10 (égalité Borda,
  départage F1 val), N200 = 0,1 (`results/gan/lambda_choice.json`).
- Variante C (tirage équilibré + tête AC-GAN, poids 1) en N50 + ablations (sans tête, sans tirage équilibré) en local ;
  C en N200 sur Kaggle. Données synthétiques livrables pour A, B (λ retenu), C × {N50, N200} × r {1, 4} × 3 graines
  (`data/synthetic/`, métadonnées avec SHA256 et violations avant/après).
- Grille d'utilité principale (`results/utility/main/`) : 72 nouvelles exécutions + 36 réutilisées du Jour 1 ;
  comparaisons appariées pré-spécifiées (bootstrap apparié, Holm sur 48 tests ; `paired.md`).
- Fidélité (`results/fidelity/`), mémorisation (`results/memorization/`), figures finales (`results/figures/`).

### Résultats principaux (fichiers cités)
- Ablation (`results/gan/summary.md`) : KS/W1 val N50 — A 0,536/0,647 ; B 0,553/0,651 ; C 0,333/0,293 ;
  C sans tête 0,331/0,303 ; C sans tirage équilibré 0,553/0,620 → le gain de fidélité vient du tirage équilibré.
- Utilité N50 (`paired.md`) : C − réel seul = +0,013 (LightGBM) et +0,055 / +0,060 (MLP r=1 / r=4) ;
  C − SMOTE = −0,006 / −0,009 (LightGBM), +0,009 / +0,005 (MLP). A et B : pas de gain robuste.
- Utilité N200 : avec LightGBM, A, B et C (r=4) gagnent ≈ +0,013 à +0,015 sur le réel seul (gains surtout sur
  Web Attack et les DoS lents, cf. `summary.csv`) ; avec le MLP, aucune augmentation n'aide (SMOTE r=4 : −0,009).
- Fidélité vs réel jamais vu (r=1, `results/fidelity/summary.md`) : C est 2 à 4 fois plus proche que A/B (KS, W1,
  corrélations) mais reste moins fidèle que SMOTE ; AUC du discriminateur ≈ 1,0 pour A, B et C (0,71–0,75 SMOTE ;
  0,51–0,55 plancher réel).
- Plausibilité : égalités violées sur ≈ 100 % des lignes GAN ; ordre après PP : B(N50) 0,52, C 0,76–0,79, A 0,90–0,91.
  Le post-traitement CRÉE des violations d'ordre pour SMOTE (0 → ≈ 0,21) : à discuter.
- Mémorisation (`results/memorization/summary.md`) : 0 doublon exact (train réduit, train complet, test),
  0 % de quasi-doublons pour A/B/C (seuil = quantile 5 % des DCR de validation) ; DCR médiane A/B ≈ 64–89 ×
  celle du réel jamais vu, C ≈ 4–9 ×, SMOTE ≈ 0,3 ×. Partition : 0 raw_id commun, 1 ligne test identique à une
  ligne train sur les 53 variables retenues (21 à 6 décimales).

### Problèmes / décisions
- Ablation convolutive 8×8 : non faite (temps) — déclarée.
- Session interrompue (veille du portable) pendant la grille N200 et la fidélité : relancées, reprise sur les
  exécutions terminées (runs.csv), fidélité recalculée entièrement.
- Windows Smart App Control (mode application) a bloqué `pandas 3.1.2` (`timezones.pyd`, journal CodeIntegrity
  3077) : configuration système NON modifiée ; pandas 3.0.2 installé dans le venv, `requirements.txt` mis à jour ;
  prédictions de 3 exécutions refaites identiques à l'octet près.
- Kaggle : 1er push C_N200 refusé par le contrôle d'empreinte (commit de résultats pendant l'upload) ; empreinte
  désormais = dernier commit touchant src/scripts/configs.
- Les p bootstrap ne capturent que l'aléa du test (et des 3 graines de classifieur), pas celui de l'entraînement
  du générateur (1 graine) : de petites différences « significatives » sont à lire avec prudence.

### Temps GPU consommé
- Local (RTX A2000, temps actif) : C_N50 57,2 min, C_N50 sans tête 49,2 min, C_N50 sans tirage équilibré 45,2 min
  (ralentis par des calculs CPU simultanés).
- Kaggle (T4) : A/B N200 4978 s (kernel v5) ; C_N200 1411 s (kernel v7) ; kernel v6 arrêté par le contrôle
  d'empreinte (≈ 1 min).

---
## Jour 4 — bilan (2026-12-11)

### Fait
- Grille d'utilité N200 terminée ; comparaisons appariées (`scripts/13_compare.py`, `results/utility/main/paired.*`).
- Figures finales (`scripts/14_figures.py`, `results/figures/*.png`) et tableaux t1–t8 (`report/tables/`).
- Registre de calcul (`scripts/16_compute_log.py`, `results/compute.*`).
- Article (`report/article_src.md` → `report/article.md`, `.html`, `.pdf`) : tout nombre de résultat est un
  espace réservé résolu depuis `results/` à la construction (`scripts/17_build_article.py`, 141 références) ;
  les nombres restants saisis à la main sont contrôlés contre un corpus restreint (`scripts/18_check_numbers.py` :
  53 nombres, 0 non retrouvé ; taux de fausse correspondance du corpus mesuré et affiché).
- DATA_CARD.md et README.md finaux (reproduction étapes 01 à 18, Kaggle, déclaration Claude Code).
- Vérification sur clone propre (`_repro/`, ignoré par git) — voir README « Vérification sur copie propre ».

### Résultats de la vérification de reproduction
- Premier rejeu : partitions différentes (comptes de dédoublonnage / conflits). Cause : l'analyseur de flottants
  par défaut de pandas 3.0.2 diffère au dernier bit de celui de 3.1.2 sur le CSV du lundi (erreur relative ≈ 1e-15).
  Correctif : `float_precision="round_trip"` dans `src/data/ingest.py` → étapes 01–05 identiques octet pour octet
  aux fichiers versionnés ; 49 tests passent.
- Sous-ensemble de la grille d'utilité (N50, LightGBM, sans augmentation / SMOTE, 3 graines) : métriques identiques.
- C_N50 régénéré : contenu identique, SHA256 du parquet différent uniquement à cause de la version de pandas écrite
  dans les métadonnées → ajout de `content_sha256` (valeurs seules) dans `data/synthetic/*/*_meta.json` ;
  contenu vérifié identique sur les 6 fichiers C_N50 du clone.
- L'étape 16 réécrivait `results/compute.*` sans les journaux Kaggle (non versionnés) → elle refuse désormais
  d'écraser le registre. Étapes 15, 17, 18 dans le clone : `report/` identique, 0 nombre non retrouvé.

### Problèmes / décisions
- Ablation convolutive 8×8 non faite (temps) — déclarée dans l'article, aucun chiffre.
- Export PDF : Edge headless n'écrivait rien avec `--headless` ; corrigé avec `--headless=new` (profil isolé dans
  `runs/edge_profile`).
- Erreur de manipulation : une redirection de journaux vers `/tmp_*.log` (racine de l'installation Git, hors projet)
  a été refusée par les permissions ; aucun fichier créé ; relancé avec les journaux dans `_repro/repro_logs/`.

### Temps GPU consommé
- Aucun entraînement le Jour 4 (régénération des données synthétiques et évaluations sur CPU). Total du projet :
  `results/compute.md`.
