# Diagnostic : Bot (rappel test nul)

Généré par `scripts/diag_bot_shift.py` (analyse a posteriori).

## Fenêtres temporelles

| part   | min                 | max                 |   size |
|:-------|:--------------------|:--------------------|-------:|
| test   | 2017-07-07 11:20:00 | 2017-07-07 12:59:00 |    422 |
| train  | 2017-07-07 09:34:00 | 2017-07-07 10:50:00 |    849 |
| val    | 2017-07-07 10:51:00 | 2017-07-07 11:18:00 |    142 |

## Médianes de quelques variables (espace brut)

| part   |    Flow Duration |   Total Fwd Packets |   Total Length of Fwd Packets |   Init_Win_bytes_forward |   Init_Win_bytes_backward |
|:-------|-----------------:|--------------------:|------------------------------:|-------------------------:|--------------------------:|
| test   |      1.00993e+06 |                   3 |                             0 |                     8192 |                         0 |
| train  |  71722           |                   4 |                           207 |                     8192 |                       237 |
| val    | 132708           |                   3 |                             6 |                     8192 |                       237 |

## Plus proche voisin dans le train réduit N=200 (espace normalisé)

| partition   |   n_bot |   plus_proche_voisin_BENIGN |   plus_proche_voisin_Bot |   distance_mediane |
|:------------|--------:|----------------------------:|-------------------------:|-------------------:|
| val         |      36 |                          18 |                       18 |          0.0324398 |
| test        |     422 |                         422 |                        0 |          0.0299771 |
