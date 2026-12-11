# PLAN — CyberVision Gen (fiche 11)

Groupe ZAHID–ZITOUNI–KELLAL. Plan validé le 2026-12-09 (décisions ci-dessous).

## Décisions transverses (validées)
- **Dédoublonnage** sur (features + label) après retrait des identifiants (Flow ID, IP, ports, Timestamp),
  AVANT la partition, en gardant la première occurrence chronologique ; groupes à labels contradictoires supprimés.
- **Classes (11)** : BENIGN, DoS Hulk, DDoS, DoS GoldenEye, FTP-Patator, DoS slowloris, DoS Slowhttptest,
  SSH-Patator, PortScan, Bot, Web Attack (= Brute Force + XSS + Sql Injection). Exclues : Infiltration (36), Heartbleed (11).
- **Traitabilité** : BENIGN sous-échantillonné (≈ 200 k, proportionnellement par fichier), DoS Hulk et DDoS plafonnés (30 k) — graine fixe.
- **Partition temporelle** par fenêtre (fichier, classe) : tri par Timestamp corrigé (format 12 h sans AM/PM : heure 1–7 → +12 h),
  70 % train / 30 % test, coupure sur une frontière de minute ; validation = derniers 15 % du train (même règle). Index figés + SHA256.
- **Régime réduit** : 8 classes rares (GoldenEye, FTP, SSH, slowloris, Slowhttptest, PortScan, Bot, Web Attack) ramenées à
  N = 200 (principal) et N = 50 (stress) dans le train. Générateurs et classifieurs « réel seul » sur le MÊME sous-ensemble.
- **Calcul** : GPU local (RTX A2000 8 Go, torch CUDA dans .venv) ; Kaggle privé pour balayages/graines parallèles.
- **Rapport** : Markdown (convertible en PDF), structure d'article scientifique.

## Jour 1 — Données, partition figée, baselines (2026-12-10)
1. Environnement : .venv, requirements.txt figé, .gitignore, git, authentification Kaggle (token hors git).
2. Ingestion (CSV → parquet intermédiaire) + audit → results/data_audit.md.
3. Nettoyage : NaN/inf, valeurs négatives impossibles, colonnes constantes/dupliquées, doublons, conflits de labels.
4. Partition temporelle + validation, index dans data/splits/ + SHA256 ; tests pytest (non-chevauchement, ordre temporel).
5. Sélection ≤ 64 variables (critères documentés, ajustés sur le TRAIN), log1p sur queues lourdes, scaler train-only, inverse.
6. Encodage 8×8 (ordre fixe, padding + masque) + test aller-retour.
7. Catalogue de contraintes vérifié sur le train réel (on ne garde que ≥ 99,9 % de respect).
8. Régime réduit N ∈ {200, 50} (index versionnés).
9. Baselines CPU : RF, LightGBM, MLP × {réel seul, réel + SMOTE (r = 1, 4)} × 3 graines × N ∈ {200, 50} ;
   F1 macro, rappel/précision par classe, IC 95 % bootstrap sur le test.

## Jour 2 — WGAN-GP (A) et (B)
- Pipeline Kaggle (dataset privé data/processed, kernels privés GPU, scripts/kaggle_run.sh).
- (A) WGAN-GP conditionnel MLP (λ_GP = 10, n_critic = 5, Adam(0,5 ; 0,9), embedding de classe), checkpoints, reprise, logs.
- Sélection de checkpoint sur la VALIDATION (fidélité marginale + utilité val).
- (B) + pénalité de plausibilité (ReLU des violations), λ_plaus balayé sur la validation.
- Post-traitement identique (arrondi entiers, clip ≥ 0) ; violations avant/après.
- Sanity checks : histogrammes, corrélations, matrices 8×8.

## Jour 3 — (C), ablations, utilité
- (C) échantillonnage équilibré des labels + tête auxiliaire AC-GAN (déclarée, ablatée, distincte des évaluateurs).
- Ablation conv 8×8 vs MLP à budget égal.
- Grille d'utilité {réel, +SMOTE, +A, +B, +C} × r ∈ {1, 4} × 3 graines × {LightGBM, MLP}.
- Fidélité (W1, KS, Frobenius des corrélations, violations, discriminateur réel/synth.).
- Mémorisation (DCR, quasi-doublons seuil val, doublons exacts, contrôle test ∉ train).

## Jour 4 — Livrables
- Figures, tableaux, analyse des échecs, article (report/), DATA_CARD.md, README.md (+ déclaration Claude Code).
- Reproduction complète en environnement propre ; vérification automatique chiffres rapport ↔ results/.

---
## Jour 2 — plan détaillé (2026-12-10)
Points 1 et 2 du bilan J1 validés (prétraitement ajusté sur N50 ; validation réduite au prorata).
1. `src/models/` : conditioning.py (embedding de classe), wgan_gp_mlp.py (G, critique), `src/models/train.py`
   (boucle WGAN-GP, GP λ=10, n_critic=5, Adam(0,5 ; 0,9), checkpoints + reprise automatique, logs CSV, graine).
2. `src/constraints/penalty.py` : inverse différentiable (torch) + résidus normalisés du catalogue (variante B).
3. `src/eval/postprocess.py` (arrondi des entiers, clip ≥ borne, binaires dans [0, 1]) identique pour toutes les
   variantes ; violations AVANT / APRÈS.
4. Sélection de checkpoint sur la VALIDATION réduite : rang moyen (Borda) de [F1 macro val d'un RF entraîné sur
   train réduit + synthétique r=4] et [KS moyen classes rares, synthétique vs val]. Test jamais lu.
5. Runs : régimes N50 (principal) et N200 ; (A) ; (B) λ_plaus ∈ {0,1 ; 1 ; 10} (choix de λ sur la validation).
6. Pipeline Kaggle (dataset privé = données traitées + code ; kernel GPU privé ; scripts/kaggle_run.sh),
   validé par au moins un run réel ; décision local vs Kaggle justifiée par le temps mesuré.
7. Sanity checks : histogrammes réel vs synthétique par classe, corrélations, matrices 8×8 → results/figures/.

---
## Jour 3 — plan détaillé (2026-12-10, soir ; ≈ ½ journée de retard)
1. (C) en N50 : C = B(λ retenu) + tirage équilibré + tête auxiliaire AC-GAN (poids 1, fixé a priori),
   tête = réseau séparé entraîné sur les lignes réelles du train réduit, distinct des classifieurs d'évaluation.
   Ablation : C sans tête auxiliaire, C sans tirage équilibré. Puis C en N200 (Kaggle).
2. Données synthétiques livrables : data/synthetic/<variante>/<régime>/ (post-traitées, par classe, + métadonnées).
3. Grille d'utilité (protocole identique) : {réel, +SMOTE, +A, +B, +C} × r ∈ {1, 4} × 3 graines × {LightGBM, MLP},
   même quantité synthétique pour SMOTE/A/B/C ; générateur : 1 graine (déclaré) ; échantillons tirés par graine.
4. Fidélité (val + test réel pour le rapport final, aucune sélection) : W1, KS, Frobenius des corrélations,
   violations, discriminateur réel/synthétique.
5. Mémorisation : DCR vs réel-test→réel-train, quasi-doublons (seuil fixé sur la validation), doublons exacts,
   contrôle test ∉ train.
6. Ablation convolutive 8×8 vs MLP (même budget) si le temps le permet (priorité basse).

Écarts au plan du Jour 3 (déclarés) : la référence réelle principale de la DCR et de la fidélité est le train
temporel hors sous-ensembles réduits (« heldout », jamais vu par aucun générateur) plutôt que le test, pour ne pas
confondre fidélité et glissement temporel ; le test est rapporté en second. Fidélité à r = 1, mémorisation à r = 4.

---
## Jour 4 — plan détaillé (2026-12-11)
1. Terminer la grille d'utilité N200 (interrompue par la veille du portable, puis par Smart App Control :
   pandas 3.1.2 -> 3.0.2, prédictions vérifiées identiques) ; comparaisons appariées pré-spécifiées
   (scripts/13_compare.py : bootstrap apparié + Holm).
2. Figures finales (scripts/14_figures.py) et tableaux, tous issus de results/.
3. Bilan du Jour 3 dans JOURNAL.md.
4. Ablation convolutive 8×8 : abandonnée faute de temps (déclarée dans le rapport, pas de chiffre).
5. Article scientifique (report/article.md) : introduction, données et partition, contraintes, méthodes A/B/C,
   protocole d'évaluation, résultats (utilité, fidélité, plausibilité, mémorisation), analyse des échecs, limites,
   déclarations (utilisation du test lors du diagnostic LightGBM, Bot, Smart App Control, temps GPU).
6. DATA_CARD.md (données synthétiques, poids des générateurs), README.md (reproduction complète 01 -> 14,
   déclaration Claude Code), vérification « chaque nombre du rapport provient d'un fichier ».
7. Vérification finale de reproduction sur copie propre (git clone) : tests + régénération d'un sous-ensemble.
