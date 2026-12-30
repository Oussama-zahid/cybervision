# Temps de calcul

| poste               | lot                          | code                | jobs                                    |   secondes | utilisé                                                     |
|:--------------------|:-----------------------------|:--------------------|:----------------------------------------|-----------:|:------------------------------------------------------------|
| GPU local RTX A2000 | A_N50                        |                     | A_N50                                   |       1242 | oui                                                         |
| GPU local RTX A2000 | B_N50_l0.1                   |                     | B_N50_l0.1                              |       2029 | oui                                                         |
| GPU local RTX A2000 | B_N50_l1                     |                     | B_N50_l1                                |       1701 | oui                                                         |
| GPU local RTX A2000 | B_N50_l10                    |                     | B_N50_l10                               |       2567 | oui                                                         |
| GPU local RTX A2000 | C_N50                        |                     | C_N50                                   |       3434 | oui                                                         |
| GPU local RTX A2000 | C_N50_noaux                  |                     | C_N50_noaux                             |       2950 | oui                                                         |
| GPU local RTX A2000 | C_N50_nobal                  |                     | C_N50_nobal                             |       2713 | oui                                                         |
| GPU local RTX A2000 | Cconv_N50                    |                     | Cconv_N50                               |       6210 | oui                                                         |
| Kaggle Tesla T4     | 20261210_185638              | v1 (sans empreinte) | A_N200 B_N200_l0.1 B_N200_l1 B_N200_l10 |       4549 | non (bundle obsolète ou arrêté par le contrôle d'empreinte) |
| Kaggle Tesla T4     | 20261211_004941              | b99fc02             | A_N200 B_N200_l0.1 B_N200_l1 B_N200_l10 |       4978 | A/B N200 retenus                                            |
| Kaggle Tesla T4     | 20261211_012325              | 0e91f31             | C_N200                                  |       1411 | C N200 retenu                                               |
| Kaggle Tesla T4     | check_232202                 | b5989ee             | A_N200 B_N200_l0.1 B_N200_l1 B_N200_l10 |       5209 | non (bundle obsolète ou arrêté par le contrôle d'empreinte) |
| Kaggle Tesla T4     | err_v6                       | 8aab05f             |                                         |          0 | non (bundle obsolète ou arrêté par le contrôle d'empreinte) |
| CPU local           | grille d'utilité (baselines) |                     | 54 exécutions                           |       1735 | oui                                                         |
| CPU local           | grille d'utilité (main)      |                     | 72 exécutions                           |       6726 | oui                                                         |
| CPU local           | grille d'utilité (conv)      |                     | 12 exécutions                           |        584 | oui                                                         |

## Totaux (secondes)

| poste               |   utilisé |   non utilisé |
|:--------------------|----------:|--------------:|
| CPU local           |      9045 |             0 |
| GPU local RTX A2000 |     22846 |             0 |
| Kaggle Tesla T4     |      6389 |          9758 |
