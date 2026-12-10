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
