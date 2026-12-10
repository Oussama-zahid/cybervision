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
