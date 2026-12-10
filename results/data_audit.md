# Audit des données brutes CIC-IDS2017 (TrafficLabelling)

Généré par `scripts/02_audit.py` à partir de `data/raw/`. Aucun chiffre saisi à la main.

## 1. Fichiers et colonnes

- 8 fichiers CSV, 85 colonnes chacun ; en-têtes identiques entre fichiers : True.
- Colonnes dont le nom commence par une espace : 70 (noms nettoyés par `strip`).
- Colonne dupliquée : `Fwd Header Length` apparaît deux fois (pandas la renomme `Fwd Header Length.1`) ; valeurs identiques sur toutes les lignes : True.
- Lignes entièrement vides supprimées à l'ingestion (lignes CSV hors en-tête vs lignes lues) :

|  | lignes_csv | lignes_lues |
|---|---|---|
| Friday-WorkingHours-Afternoon-DDos | 225745 | 225745 |
| Friday-WorkingHours-Afternoon-PortScan | 286467 | 286467 |
| Friday-WorkingHours-Morning | 191033 | 191033 |
| Monday-WorkingHours | 529918 | 529918 |
| Thursday-WorkingHours-Afternoon-Infilteration | 288602 | 288602 |
| Thursday-WorkingHours-Morning-WebAttacks | 458968 | 170366 |
| Tuesday-WorkingHours | 445909 | 445909 |
| Wednesday-workingHours | 692703 | 692703 |

- Total de lignes lues : 2,830,743.

## 2. Distribution des labels par fichier

| Label | Friday-WorkingHours-Afternoon-DDos | Friday-WorkingHours-Afternoon-PortScan | Friday-WorkingHours-Morning | Monday-WorkingHours | Thursday-WorkingHours-Afternoon-Infilteration | Thursday-WorkingHours-Morning-WebAttacks | Tuesday-WorkingHours | Wednesday-workingHours |
|---|---|---|---|---|---|---|---|---|
| BENIGN | 97718 | 127537 | 189067 | 529918 | 288566 | 168186 | 432074 | 440031 |
| Bot | 0 | 0 | 1966 | 0 | 0 | 0 | 0 | 0 |
| DDoS | 128027 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DoS GoldenEye | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10293 |
| DoS Hulk | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 231073 |
| DoS Slowhttptest | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5499 |
| DoS slowloris | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5796 |
| FTP-Patator | 0 | 0 | 0 | 0 | 0 | 0 | 7938 | 0 |
| Heartbleed | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 |
| Infiltration | 0 | 0 | 0 | 0 | 36 | 0 | 0 | 0 |
| PortScan | 0 | 158930 | 0 | 0 | 0 | 0 | 0 | 0 |
| SSH-Patator | 0 | 0 | 0 | 0 | 0 | 0 | 5897 | 0 |
| Web Attack - Brute Force | 0 | 0 | 0 | 0 | 0 | 1507 | 0 | 0 |
| Web Attack - Sql Injection | 0 | 0 | 0 | 0 | 0 | 21 | 0 | 0 |
| Web Attack - XSS | 0 | 0 | 0 | 0 | 0 | 652 | 0 | 0 |

Total par label :

| Label | n |
|---|---|
| BENIGN | 2273097 |
| DoS Hulk | 231073 |
| PortScan | 158930 |
| DDoS | 128027 |
| DoS GoldenEye | 10293 |
| FTP-Patator | 7938 |
| SSH-Patator | 5897 |
| DoS slowloris | 5796 |
| DoS Slowhttptest | 5499 |
| Bot | 1966 |
| Web Attack - Brute Force | 1507 |
| Web Attack - XSS | 652 |
| Infiltration | 36 |
| Web Attack - Sql Injection | 21 |
| Heartbleed | 11 |

## 3. Timestamp

Formats rencontrés (chiffres remplacés par 9) :

| file | 9/9/9999 99:99 | 9/9/9999 9:99 | 99/99/9999 99:99:99 |
|---|---|---|---|
| Friday-WorkingHours-Afternoon-DDos | 0 | 225745 | 0 |
| Friday-WorkingHours-Afternoon-PortScan | 0 | 286467 | 0 |
| Friday-WorkingHours-Morning | 141048 | 49985 | 0 |
| Monday-WorkingHours | 0 | 0 | 529918 |
| Thursday-WorkingHours-Afternoon-Infilteration | 0 | 288602 | 0 |
| Thursday-WorkingHours-Morning-WebAttacks | 108042 | 62324 | 0 |
| Tuesday-WorkingHours | 133766 | 312143 | 0 |
| Wednesday-workingHours | 396955 | 295748 | 0 |

- Résolution : minute (secondes uniquement pour le lundi).
- Horloge 12 h **sans AM/PM** : une heure < 8 est interprétée comme l'après-midi (+12 h). Plages obtenues après correction :

| file | min | max |
|---|---|---|
| Friday-WorkingHours-Afternoon-DDos | 2017-07-07 15:30:00 | 2017-07-07 17:02:00 |
| Friday-WorkingHours-Afternoon-PortScan | 2017-07-07 13:00:00 | 2017-07-07 15:29:00 |
| Friday-WorkingHours-Morning | 2017-07-07 08:59:00 | 2017-07-07 12:59:00 |
| Monday-WorkingHours | 2017-07-03 08:55:58 | 2017-07-03 17:01:34 |
| Thursday-WorkingHours-Afternoon-Infilteration | 2017-07-06 13:00:00 | 2017-07-06 17:04:00 |
| Thursday-WorkingHours-Morning-WebAttacks | 2017-07-06 08:59:00 | 2017-07-06 12:59:00 |
| Tuesday-WorkingHours | 2017-07-04 08:53:00 | 2017-07-04 17:00:00 |
| Wednesday-workingHours | 2017-07-05 08:42:00 | 2017-07-05 17:10:00 |

- Les lignes ne sont pas triées chronologiquement dans les fichiers (tri explicite avant partition).

Fenêtres d'attaque (après correction) :

|  | min | max | size |
|---|---|---|---|
| ('Friday-WorkingHours-Afternoon-DDos', 'DDoS') | 2017-07-07 15:56:00 | 2017-07-07 16:16:00 | 128027 |
| ('Friday-WorkingHours-Afternoon-PortScan', 'PortScan') | 2017-07-07 13:05:00 | 2017-07-07 15:23:00 | 158930 |
| ('Friday-WorkingHours-Morning', 'Bot') | 2017-07-07 09:34:00 | 2017-07-07 12:59:00 | 1966 |
| ('Thursday-WorkingHours-Afternoon-Infilteration', 'Infiltration') | 2017-07-06 14:19:00 | 2017-07-06 15:45:00 | 36 |
| ('Thursday-WorkingHours-Morning-WebAttacks', 'Web Attack - Brute Force') | 2017-07-06 09:15:00 | 2017-07-06 10:00:00 | 1507 |
| ('Thursday-WorkingHours-Morning-WebAttacks', 'Web Attack - Sql Injection') | 2017-07-06 10:40:00 | 2017-07-06 10:42:00 | 21 |
| ('Thursday-WorkingHours-Morning-WebAttacks', 'Web Attack - XSS') | 2017-07-06 10:15:00 | 2017-07-06 10:35:00 | 652 |
| ('Tuesday-WorkingHours', 'FTP-Patator') | 2017-07-04 09:17:00 | 2017-07-04 10:30:00 | 7938 |
| ('Tuesday-WorkingHours', 'SSH-Patator') | 2017-07-04 14:09:00 | 2017-07-04 15:11:00 | 5897 |
| ('Wednesday-workingHours', 'DoS GoldenEye') | 2017-07-05 11:10:00 | 2017-07-05 11:19:00 | 10293 |
| ('Wednesday-workingHours', 'DoS Hulk') | 2017-07-05 10:43:00 | 2017-07-05 11:07:00 | 231073 |
| ('Wednesday-workingHours', 'DoS Slowhttptest') | 2017-07-05 10:15:00 | 2017-07-05 10:37:00 | 5499 |
| ('Wednesday-workingHours', 'DoS slowloris') | 2017-07-05 09:01:00 | 2017-07-05 14:25:00 | 5796 |
| ('Wednesday-workingHours', 'Heartbleed') | 2017-07-05 15:12:00 | 2017-07-05 15:32:00 | 11 |

## 4. Valeurs manquantes, infinies, négatives

|  | NaN | inf | negatifs |
|---|---|---|---|
| Flow Duration | 0 | 0 | 115 |
| Flow Bytes/s | 1358 | 1509 | 85 |
| Flow Packets/s | 0 | 2867 | 115 |
| Flow IAT Mean | 0 | 0 | 115 |
| Flow IAT Max | 0 | 0 | 115 |
| Flow IAT Min | 0 | 0 | 2891 |
| Fwd IAT Min | 0 | 0 | 17 |
| Fwd Header Length | 0 | 0 | 35 |
| Bwd Header Length | 0 | 0 | 22 |
| Fwd Header Length.1 | 0 | 0 | 35 |
| Init_Win_bytes_forward | 0 | 0 | 1001189 |
| Init_Win_bytes_backward | 0 | 0 | 1441552 |
| min_seg_size_forward | 0 | 0 | 35 |

- Lignes avec NaN/inf : 2,867 ; parmi elles, `Flow Duration` = 0 : 2,867 (débits indéfinis).
- Lignes avec `Flow Duration` ≤ 0 : 2,982.
- `Init_Win_bytes_*` = -1 : valeur sentinelle (fenêtre inconnue), conservée.

Lignes non finies par label :

| Label | n | NaN/inf |
|---|---|---|
| BENIGN | 2273097 | 1777 |
| Bot | 1966 | 10 |
| DDoS | 128027 | 2 |
| DoS GoldenEye | 10293 | 0 |
| DoS Hulk | 231073 | 949 |
| DoS Slowhttptest | 5499 | 0 |
| DoS slowloris | 5796 | 0 |
| FTP-Patator | 7938 | 3 |
| Heartbleed | 11 | 0 |
| Infiltration | 36 | 0 |
| PortScan | 158930 | 126 |
| SSH-Patator | 5897 | 0 |
| Web Attack - Brute Force | 1507 | 0 |
| Web Attack - Sql Injection | 21 | 0 |
| Web Attack - XSS | 652 | 0 |

## 5. Colonnes constantes (sur l'ensemble brut)

`Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Avg Bytes/Bulk`, `Fwd Avg Packets/Bulk`, `Fwd Avg Bulk Rate`, `Bwd Avg Bytes/Bulk`, `Bwd Avg Packets/Bulk`, `Bwd Avg Bulk Rate`

(La suppression effective est décidée sur le TRAIN dans `src/data/features.py`.)

## 6. Doublons

- Doublons exacts sur toutes les colonnes brutes (y c. IP, ports, Timestamp) : 203.
- Doublons sur (features + label), identifiants retirés : 596,276.

| Label | n | doublons_features |
|---|---|---|
| BENIGN | 2273097 | 375135 |
| Bot | 1966 | 525 |
| DDoS | 128027 | 11 |
| DoS GoldenEye | 10293 | 7 |
| DoS Hulk | 231073 | 58224 |
| DoS Slowhttptest | 5499 | 271 |
| DoS slowloris | 5796 | 411 |
| FTP-Patator | 7938 | 2005 |
| Heartbleed | 11 | 0 |
| Infiltration | 36 | 0 |
| PortScan | 158930 | 156972 |
| SSH-Patator | 5897 | 2678 |
| Web Attack - Brute Force | 1507 | 37 |
| Web Attack - Sql Injection | 21 | 0 |
| Web Attack - XSS | 652 | 0 |

Le doublonnage sur les features seules est la définition pertinente : les identifiants ne sont pas des features, deux vecteurs identiques de part et d'autre de la coupure constitueraient une fuite.
