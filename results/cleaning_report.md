# Rapport de nettoyage et de partition

Généré par `scripts/03_clean_split.py`.

Ordre : regroupement/exclusion de classes → lignes invalides → conflits de labels → doublons (features + label, première occurrence chronologique conservée) → sous-échantillonnage de traitabilité → partition temporelle.

| Label            |   avant |   classe exclue |   NaN/inf (Flow Duration = 0) |   valeur négative impossible |   conflit de labels |   doublon (features + label) |   après nettoyage |   après sous-échant. |   train |   val |   test |
|:-----------------|--------:|----------------:|------------------------------:|-----------------------------:|--------------------:|-----------------------------:|------------------:|---------------------:|--------:|------:|-------:|
| BENIGN           | 2273097 |               0 |                          1777 |                         2731 |                1178 |                       373146 |           1894265 |               200000 |  118962 | 21143 |  59895 |
| DoS Hulk         |  231073 |               0 |                           949 |                          159 |                4882 |                        52528 |            172555 |                30000 |   18131 |  3111 |   8758 |
| PortScan         |  158930 |               0 |                           126 |                            0 |               76265 |                        80689 |              1850 |                 1850 |     672 |   537 |    641 |
| DDoS             |  128027 |               0 |                             2 |                           19 |                   6 |                            8 |            127992 |                30000 |   17743 |  3037 |   9220 |
| DoS GoldenEye    |   10293 |               0 |                             0 |                            5 |                   0 |                            7 |             10281 |                10281 |    6161 |  1330 |   2790 |
| FTP-Patator      |    7938 |               0 |                             3 |                            4 |                   0 |                         2004 |              5927 |                 5927 |    3541 |   645 |   1741 |
| SSH-Patator      |    5897 |               0 |                             0 |                            2 |                   0 |                         2678 |              3217 |                 3217 |    1922 |   351 |    944 |
| DoS slowloris    |    5796 |               0 |                             0 |                            0 |                   2 |                          411 |              5383 |                 5383 |    3186 |   650 |   1547 |
| DoS Slowhttptest |    5499 |               0 |                             0 |                            0 |                   0 |                          271 |              5228 |                 5228 |    3133 |   843 |   1252 |
| Web Attack       |    2180 |               0 |                             0 |                            0 |                   0 |                           37 |              2143 |                 2143 |    1277 |   226 |    640 |
| Bot              |    1966 |               0 |                            10 |                            0 |                 120 |                          423 |              1413 |                 1413 |     849 |   142 |    422 |
| Infiltration     |      36 |              36 |                             0 |                            0 |                   0 |                            0 |                 0 |                    0 |       0 |     0 |      0 |
| Heartbleed       |      11 |              11 |                             0 |                            0 |                   0 |                            0 |                 0 |                    0 |       0 |     0 |      0 |

Fractions effectives : train 0.594, val 0.108, test 0.297.

Fichiers d'index et SHA256 : `data/splits/manifest.json`.