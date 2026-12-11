**Tableau 3 — Générateurs : checkpoint retenu sur la validation et métriques de validation**

| Run                    |   Itér. retenue |   F1 macro val |   Rappel rares val |   KS val |   W1 val | Temps actif (min)   | Machine            |
|:-----------------------|----------------:|---------------:|-------------------:|---------:|---------:|:--------------------|:-------------------|
| A_N50                  |           20000 |          0,861 |              0,750 |    0,536 |    0,647 | 20,7                | locale (RTX A2000) |
| B_N50_l0.1             |           18000 |          0,867 |              0,764 |    0,533 |    0,661 | 33,8                | locale (RTX A2000) |
| B_N50_l1               |           20000 |          0,867 |              0,764 |    0,535 |    0,617 | 28,4                | locale (RTX A2000) |
| B_N50_l10 (λ retenu)   |           19000 |          0,877 |              0,778 |    0,553 |    0,650 | 42,8                | locale (RTX A2000) |
| C_N50                  |           12000 |          0,875 |              0,792 |    0,333 |    0,293 | 57,2                | locale (RTX A2000) |
| C_N50_noaux            |           10000 |          0,873 |              0,792 |    0,331 |    0,303 | 49,2                | locale (RTX A2000) |
| C_N50_nobal            |           20000 |          0,858 |              0,750 |    0,553 |    0,620 | 45,2                | locale (RTX A2000) |
| A_N200                 |           13000 |          0,933 |              0,875 |    0,409 |    0,404 | 10,4                | Kaggle (Tesla T4)  |
| B_N200_l0.1 (λ retenu) |           11000 |          0,934 |              0,875 |    0,431 |    0,440 | 13,6                | Kaggle (Tesla T4)  |
| B_N200_l1              |            8000 |          0,933 |              0,872 |    0,484 |    0,494 | 13,7                | Kaggle (Tesla T4)  |
| B_N200_l10             |           18000 |          0,933 |              0,875 |    0,401 |    0,375 | 14,2                | Kaggle (Tesla T4)  |
| C_N200                 |           20000 |          0,934 |              0,875 |    0,305 |    0,257 | 16,5                | Kaggle (Tesla T4)  |

Source : `results/gan/summary.csv`, `results/gan/lambda_choice.json`. KS / W1 : moyennes par variable puis par classe rare, synthétique vs validation réelle.
