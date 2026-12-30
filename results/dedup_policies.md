# Flux ambigus : deux politiques de dédoublonnage

Généré par `scripts/28_dedup_policies.py`.

| Label            |   lignes valides |   politique 1 (ambigus supprimés) |   politique 2 (première occurrence) |
|:-----------------|-----------------:|----------------------------------:|------------------------------------:|
| BENIGN           |          2268589 |                           1894265 |                             1894432 |
| DoS Hulk         |           229965 |                            172555 |                              172650 |
| PortScan         |           158804 |                              1850 |                                1850 |
| DDoS             |           128006 |                            127992 |                              127992 |
| DoS GoldenEye    |            10288 |                             10281 |                               10281 |
| FTP-Patator      |             7931 |                              5927 |                                5927 |
| SSH-Patator      |             5895 |                              3217 |                                3217 |
| DoS slowloris    |             5796 |                              5383 |                                5385 |
| DoS Slowhttptest |             5499 |                              5228 |                                5228 |
| Web Attack       |             2180 |                              2143 |                                2143 |
| Bot              |             1956 |                              1413 |                                1417 |

Groupes ambigus : 268 (82453 lignes).
PortScan : 76265 lignes ambiguës sur 158804 ; premier flux des groupes : {'BENIGN': 106}.
