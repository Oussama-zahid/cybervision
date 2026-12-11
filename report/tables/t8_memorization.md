**Tableau 8 — Mémorisation (DCR intra-classe vers le train réduit)**

| Régime   | Données   | DCR médiane synth.   | DCR médiane réel jamais vu   | Rapport   |   Quasi-doublons synth. |   Quasi-doublons réel | Doublons exacts (train / test)   |
|:---------|:----------|:---------------------|:-----------------------------|:----------|------------------------:|----------------------:|:---------------------------------|
| N = 50   | SMOTE     | 0,0259               | 0,0849                       | 0,31      |                   0,092 |                 0,100 | 0,000 / 0,000                    |
| N = 50   | A         | 5,4240               | 0,0849                       | 63,87     |                   0,000 |                 0,100 | 0,000 / 0,000                    |
| N = 50   | B         | 5,6219               | 0,0849                       | 66,20     |                   0,000 |                 0,100 | 0,000 / 0,000                    |
| N = 50   | C         | 0,3169               | 0,0849                       | 3,73      |                   0,000 |                 0,100 | 0,000 / 0,000                    |
| N = 200  | SMOTE     | 0,0117               | 0,0442                       | 0,27      |                   0,095 |                 0,100 | 0,000 / 0,000                    |
| N = 200  | A         | 3,7273               | 0,0442                       | 84,41     |                   0,000 |                 0,100 | 0,000 / 0,000                    |
| N = 200  | B         | 3,9125               | 0,0442                       | 88,60     |                   0,000 |                 0,100 | 0,000 / 0,000                    |
| N = 200  | C         | 0,4082               | 0,0442                       | 9,24      |                   0,000 |                 0,100 | 0,000 / 0,000                    |

Source : `results/memorization/summary.csv`, `thresholds.json`. r = 4, 3 graines. Seuils de quasi-doublon (quantile 5 % des DCR de validation) : N = 50 : 1,76e-04 ; N = 200 : 6,55e-05.
