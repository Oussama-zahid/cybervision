**Tableau 7 — Fidélité et plausibilité des classes rares (r = 1, moyenne de 3 graines)**

| Référence      | Régime   | Données                |    KS |    W1 | ‖Δcorr‖_F   |   AUC discr. | Ordre avant → après PP   | Égalité après PP   |
|:---------------|:---------|:-----------------------|------:|------:|:------------|-------------:|:-------------------------|:-------------------|
| réel jamais vu | N = 50   | réel réduit (plancher) | 0,076 | 0,096 | 4,32        |        0,549 | 0,00                     | 0,00               |
| réel jamais vu | N = 50   | SMOTE                  | 0,117 | 0,138 | 7,09        |        0,714 | 0,01 → 0,21              | 0,24               |
| réel jamais vu | N = 50   | A                      | 0,484 | 0,558 | 24,28       |        1,000 | 0,95 → 0,91              | 1,00               |
| réel jamais vu | N = 50   | B                      | 0,502 | 0,582 | 24,66       |        0,999 | 0,63 → 0,52              | 1,00               |
| réel jamais vu | N = 50   | C                      | 0,239 | 0,159 | 9,13        |        0,999 | 0,91 → 0,76              | 1,00               |
| réel jamais vu | N = 200  | réel réduit (plancher) | 0,041 | 0,045 | 3,64        |        0,513 | 0,00                     | 0,00               |
| réel jamais vu | N = 200  | SMOTE                  | 0,059 | 0,063 | 4,09        |        0,753 | 0,01 → 0,22              | 0,11               |
| réel jamais vu | N = 200  | A                      | 0,360 | 0,342 | 22,16       |        1,000 | 0,96 → 0,90              | 1,00               |
| réel jamais vu | N = 200  | B                      | 0,382 | 0,371 | 22,70       |        1,000 | 0,95 → 0,90              | 1,00               |
| réel jamais vu | N = 200  | C                      | 0,217 | 0,094 | 7,81        |        0,999 | 0,86 → 0,79              | 1,00               |
| test           | N = 50   | réel réduit (plancher) | 0,211 | 0,298 | 12,49       |        0,753 | 0,00                     | 0,00               |
| test           | N = 50   | SMOTE                  | 0,238 | 0,318 | 14,62       |        0,859 | 0,01 → 0,21              | 0,24               |
| test           | N = 50   | A                      | 0,530 | 0,626 | 22,76       |        1,000 | 0,95 → 0,91              | 1,00               |
| test           | N = 50   | B                      | 0,547 | 0,636 | 23,68       |        1,000 | 0,63 → 0,52              | 1,00               |
| test           | N = 50   | C                      | 0,337 | 0,334 | 15,10       |        0,999 | 0,91 → 0,76              | 1,00               |
| test           | N = 200  | réel réduit (plancher) | 0,186 | 0,255 | 11,53       |        0,831 | 0,00                     | 0,00               |
| test           | N = 200  | SMOTE                  | 0,197 | 0,263 | 12,41       |        0,904 | 0,01 → 0,22              | 0,11               |
| test           | N = 200  | A                      | 0,417 | 0,420 | 20,79       |        1,000 | 0,96 → 0,90              | 1,00               |
| test           | N = 200  | B                      | 0,438 | 0,448 | 21,15       |        1,000 | 0,95 → 0,90              | 1,00               |
| test           | N = 200  | C                      | 0,322 | 0,273 | 14,30       |        0,999 | 0,86 → 0,79              | 1,00               |

Source : `results/fidelity/summary.csv`, `fidelity_runs.csv`. Violations : part des lignes violant ≥ 1 contrainte du type ; le réel en viole 0 (catalogue retenu sur le réel). Plancher : train réduit lui-même (non post-traité).
