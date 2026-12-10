# Data Card — CyberVision Gen

> Version Jour 1 (données réelles). La partie « données synthétiques » sera complétée au Jour 4.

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
