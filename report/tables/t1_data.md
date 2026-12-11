**Tableau 1 — Effectifs par classe (flux)**

| Label            |   avant |   après nettoyage |   après sous-échant. |   train |   val |   test | train réduit (N = 50 / 200)   |
|:-----------------|--------:|------------------:|---------------------:|--------:|------:|-------:|:------------------------------|
| BENIGN           | 2273097 |           1894265 |               200000 |  118962 | 21143 |  59895 | tout                          |
| DoS Hulk         |  231073 |            172555 |                30000 |   18131 |  3111 |   8758 | tout                          |
| PortScan         |  158930 |              1850 |                 1850 |     672 |   537 |    641 | 50 / 200                      |
| DDoS             |  128027 |            127992 |                30000 |   17743 |  3037 |   9220 | tout                          |
| DoS GoldenEye    |   10293 |             10281 |                10281 |    6161 |  1330 |   2790 | 50 / 200                      |
| FTP-Patator      |    7938 |              5927 |                 5927 |    3541 |   645 |   1741 | 50 / 200                      |
| SSH-Patator      |    5897 |              3217 |                 3217 |    1922 |   351 |    944 | 50 / 200                      |
| DoS slowloris    |    5796 |              5383 |                 5383 |    3186 |   650 |   1547 | 50 / 200                      |
| DoS Slowhttptest |    5499 |              5228 |                 5228 |    3133 |   843 |   1252 | 50 / 200                      |
| Web Attack       |    2180 |              2143 |                 2143 |    1277 |   226 |    640 | 50 / 200                      |
| Bot              |    1966 |              1413 |                 1413 |     849 |   142 |    422 | 50 / 200                      |
| Infiltration     |      36 |                 0 |                    0 |       0 |     0 |      0 | tout                          |
| Heartbleed       |      11 |                 0 |                    0 |       0 |     0 |      0 | tout                          |
| **Total**        | 2830743 |           2230254 |               295442 |  175577 | 32015 |  87850 |                               |

Source : `results/cleaning_report.md` (scripts/03_clean_split.py). Infiltration et Heartbleed exclues.
