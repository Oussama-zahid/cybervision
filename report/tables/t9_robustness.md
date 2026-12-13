**Tableau 9 — N = 50 : différences de F1 macro (moyenne de 3 graines) sous un décalage d'un ulp des lignes ajoutées**

| Modèle   |   r | Comparaison       | Δ F1 grille   |   p Holm | Δ min ; max (± 1 ulp)   | Signe stable   |
|:---------|----:|:------------------|:--------------|---------:|:------------------------|:---------------|
| LightGBM |   1 | C − réel seul     | +0,013        |    0,000 | −0,006 ; +0,013         | non            |
| LightGBM |   1 | C − SMOTE         | −0,006        |    0,000 | −0,025 ; +0,015         | non            |
| LightGBM |   1 | C − B             | +0,017        |    0,000 | −0,018 ; +0,017         | non            |
| LightGBM |   1 | B − A             | −0,001        |    1,000 | −0,017 ; +0,014         | non            |
| LightGBM |   1 | A − réel seul     | −0,003        |    0,572 | −0,003 ; +0,014         | non            |
| LightGBM |   1 | SMOTE − réel seul | +0,019        |    0,000 | −0,002 ; +0,019         | non            |
| LightGBM |   4 | C − réel seul     | +0,013        |    0,000 | −0,005 ; +0,013         | non            |
| LightGBM |   4 | C − SMOTE         | −0,009        |    0,000 | −0,027 ; +0,005         | non            |
| LightGBM |   4 | C − B             | +0,020        |    0,000 | −0,016 ; +0,020         | non            |
| LightGBM |   4 | B − A             | +0,001        |    1,000 | −0,014 ; +0,020         | non            |
| LightGBM |   4 | A − réel seul     | −0,009        |    0,000 | −0,009 ; +0,007         | non            |
| LightGBM |   4 | SMOTE − réel seul | +0,022        |    0,000 | +0,008 ; +0,022         | oui            |
| MLP      |   1 | C − réel seul     | +0,055        |    0,000 | +0,029 ; +0,055         | oui            |
| MLP      |   1 | C − SMOTE         | +0,009        |    0,000 | −0,016 ; +0,030         | non            |
| MLP      |   1 | C − B             | +0,047        |    0,000 | +0,010 ; +0,054         | oui            |
| MLP      |   1 | B − A             | +0,011        |    0,000 | −0,022 ; +0,038         | non            |
| MLP      |   1 | A − réel seul     | −0,004        |    0,000 | −0,018 ; +0,022         | non            |
| MLP      |   1 | SMOTE − réel seul | +0,046        |    0,000 | +0,025 ; +0,046         | oui            |
| MLP      |   4 | C − réel seul     | +0,060        |    0,000 | +0,044 ; +0,060         | oui            |
| MLP      |   4 | C − SMOTE         | +0,005        |    0,000 | −0,015 ; +0,005         | non            |
| MLP      |   4 | C − B             | +0,050        |    0,000 | +0,017 ; +0,050         | oui            |
| MLP      |   4 | B − A             | −0,009        |    0,000 | −0,009 ; +0,033         | non            |
| MLP      |   4 | A − réel seul     | +0,018        |    0,000 | −0,006 ; +0,018         | non            |
| MLP      |   4 | SMOTE − réel seul | +0,055        |    0,000 | +0,055 ; +0,059         | oui            |

Δ min ; max : sur toutes les combinaisons de versions (telle quelle, +1 ulp, −1 ulp) des deux méthodes. Source : `results/robustness/paired_stability.csv` (scripts/20_robustness.py).
