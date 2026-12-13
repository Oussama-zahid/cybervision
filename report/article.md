# CyberVision Gen : synthèse de flux d'intrusion rares par WGAN-GP conditionnel sur CIC-IDS2017 — utilité, fidélité, plausibilité et mémorisation

**Groupe ZAHID – ZITOUNI – KELLAL** — Fiche 11, décembre 2026

> Document généré : `report/article.md` est produit par `scripts/17_build_article.py` à partir de
> `report/article_src.md`. Les tableaux (`report/tables/`, `scripts/15_report_tables.py`) et **tous les nombres
> décimaux du texte** sont lus dans les fichiers de `results/` au moment de l'assemblage (références entre doubles accolades dans
> la source) ; les nombres restants (entiers, paramètres) sont contrôlés par `scripts/18_check_numbers.py`.

## Résumé

Nous étudions si des flux réseau synthétiques produits par un WGAN-GP conditionnel améliorent la détection des
classes d'attaque rares de CIC-IDS2017 lorsqu'on ne dispose que de N = 50 ou N = 200 exemples par classe rare.
Trois générateurs sont comparés à l'absence d'augmentation et à SMOTE, à quantité synthétique égale :
(A) un WGAN-GP conditionnel standard, (B) le même avec une pénalité de plausibilité différentiable issue d'un
catalogue de 122 contraintes vérifiées sur le réel, et (C) B avec un
tirage équilibré des classes et une tête auxiliaire de type AC-GAN. La partition est temporelle et gelée ; toutes les
sélections (checkpoint, λ) sont faites sur la validation. Sur le test réel, A et B n'apportent aucun gain robuste à
N = 50, alors que C améliore le F1 macro de +0,013 (LightGBM) à
+0,060 (MLP) par rapport au réel seul et fait jeu égal avec SMOTE
(−0,009 à +0,009 selon le classifieur et
le ratio). L'ablation montre que le gain de C vient du tirage équilibré, pas de la tête auxiliaire. Une perturbation
d'un ulp (float32) des seules lignes ajoutées révèle toutefois qu'à N = 50 l'utilité est numériquement instable :
seuls 7 des 24 écarts appariés gardent leur signe ; le gain de C sur
le réel seul n'est robuste qu'avec le MLP, et le signe de l'écart C − SMOTE n'est pas établi. Aucun générateur
ne produit pour autant des flux réalistes au sens strict : un discriminateur les sépare du réel avec une AUC de
0,999 à 1,000, et les égalités comptables (débits, moyennes) sont
violées sur ≈ 100 % des lignes ; la pénalité de B ne réduit que les
violations d'ordre. Aucun GAN ne mémorise ses exemples (0 doublon exact, 0 quasi-doublon). À N = 200, seuls des gains
obtenus avec LightGBM subsistent (A − réel : +0,013 à
+0,014 ; C − réel : +0,004 à
+0,014 ; le plus petit est inférieur à l'amplitude numérique mesurée en N200),
sans lien avec la fidélité. Le résultat principal est donc négatif pour
l'hypothèse « un GAN plus plausible est plus utile » et nuancé pour l'hypothèse « un GAN fait mieux que SMOTE ».

**Mots-clés** — détection d'intrusion ; CIC-IDS2017 ; données tabulaires synthétiques ; WGAN-GP conditionnel ;
classes rares ; augmentation de données ; contraintes de plausibilité ; mémorisation (DCR) ; partition temporelle.

## 1. Introduction

Les jeux de données de détection d'intrusion sont très déséquilibrés : quelques classes d'attaque ne comptent que
quelques centaines de flux, contre des millions de flux bénins. L'augmentation de données est une réponse classique,
soit par interpolation (SMOTE [3]), soit par modèles génératifs (GAN [4–6], CTGAN [7]). Une donnée tabulaire de flux
réseau a cependant une structure forte : entiers, bornes, relations d'ordre (min ≤ moyenne ≤ max) et égalités
comptables (débit = octets / durée). Un générateur peut produire des lignes utiles à un classifieur sans être
physiquement plausibles, ou plausibles sans être utiles.

La fiche 11 demande de construire et d'évaluer honnêtement un tel générateur (« CyberVision Gen ») sur
CIC-IDS2017 [1], avec représentation des flux en matrices 8×8. Nos questions sont :

- **Q1 (utilité)** — l'ajout de flux synthétiques améliore-t-il la détection des classes rares sur un test réel
  temporellement disjoint, par rapport au réel seul et à SMOTE ?
- **Q2 (plausibilité)** — une pénalité différentiable fondée sur un catalogue de contraintes (B) réduit-elle les
  violations, et cela se traduit-il en utilité ?
- **Q3 (conditionnement)** — un conditionnement renforcé (C) améliore-t-il la fidélité par classe, et quel
  ingrédient en est responsable ?
- **Q4 (risques)** — les générateurs mémorisent-ils les quelques exemples d'entraînement ?

### Travaux connexes

**Jeu de données.** CIC-IDS2017 [1] fournit des flux étiquetés extraits par CICFlowMeter à partir de captures d'une
semaine de trafic réel et d'attaques jouées sur un banc d'essai. Engelen et al. [2] y ont relevé des erreurs de
construction des flux et d'étiquetage ; nous utilisons les fichiers d'origine et en tenons compte dans le nettoyage
(§2.5) et l'analyse des échecs (§6.5).

**Sur-échantillonnage par interpolation.** SMOTE [3] crée des exemples minoritaires par interpolation linéaire entre
un exemple et l'un de ses k plus proches voisins de la même classe. Simple et sans entraînement, c'est la référence
naturelle d'une augmentation à quantité égale ; par construction, ses lignes restent dans l'enveloppe des exemples
d'entraînement.

**GAN et GAN conditionnels.** Le WGAN [4] remplace la divergence de Jensen-Shannon par la distance de Wasserstein,
estimée par un critique contraint à être 1-lipschitzien ; le WGAN-GP [5] impose cette contrainte par une pénalité de
gradient plutôt que par écrêtage des poids, ce qui stabilise l'apprentissage. L'AC-GAN [6] ajoute au discriminateur
une tête qui prédit la classe, afin de renforcer le conditionnement : c'est l'ingrédient (ii) de notre variante C.

**GAN pour données tabulaires.** CTGAN [7] adapte les GAN aux tables mixtes (normalisation par mode des variables
continues, vecteur conditionnel) et équilibre les catégories rares par un échantillonnage conditionnel à
l'entraînement ; notre tirage équilibré des classes (ingrédient (i) de C) applique la même idée à l'étiquette
d'attaque. Évaluer la confidentialité de données synthétiques par la distance au plus proche enregistrement réel
(DCR) est une pratique courante, que nous reprenons en calant le seuil sur la validation.

**Positionnement.** Par rapport à ces travaux, nous (i) ajoutons une pénalité de plausibilité différentiable dérivée
d'un catalogue de contraintes vérifiées sur le réel, (ii) évaluons utilité, fidélité, plausibilité et mémorisation
sur une partition temporelle gelée avec très peu d'exemples (N = 50 et N = 200 par classe rare), toutes les
sélections étant faites sur la validation, et (iii) isolons par ablation l'ingrédient responsable du gain de C.

## 2. Données et protocole

### 2.1 Données, nettoyage, classes

Nous utilisons les 8 fichiers CSV « TrafficLabelling » de CIC-IDS2017 (85 colonnes, 2 830 743 lignes lues ;
`results/data_audit.md`). Le nettoyage (`scripts/03_clean_split.py`) : (i) regroupement des trois attaques web en
« Web Attack » et exclusion d'Infiltration (36 flux) et Heartbleed (11 flux), trop rares pour un protocole à
50 exemples de train plus validation et test ; (ii) suppression des lignes non finies (`Flow Duration = 0`) et des
valeurs négatives impossibles (le `-1` sentinelle d'`Init_Win_bytes_*` est conservé) ; (iii) suppression des conflits
de labels (mêmes variables, labels différents) ; (iv) déduplication sur variables + label (première occurrence
chronologique conservée) — PortScan passe ainsi de 158 930 à 1 850 flux ; (v) sous-échantillonnage de traitabilité
de BENIGN (200 000), DoS Hulk et DDoS (30 000 chacun). Il reste 11 classes (tableau 1).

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
| Infiltration     |      36 |                 0 |                    0 |       0 |     0 |      0 | exclue                        |
| Heartbleed       |      11 |                 0 |                    0 |       0 |     0 |      0 | exclue                        |
| **Total**        | 2830743 |           2230254 |               295442 |  175577 | 32015 |  87850 |                               |

Source : `results/cleaning_report.md` (scripts/03_clean_split.py). Infiltration et Heartbleed exclues.

### 2.2 Partition temporelle gelée

Pour éviter la fuite qu'induirait un découpage aléatoire de flux corrélés dans le temps, chaque fenêtre
(fichier, label) est coupée sur une frontière de minute : les 30 % finaux forment le test, le reste le train ; la
validation est la dernière tranche de 15 % du train. Fractions effectives : 0,594 / 0,108 / 0,297
(`results/cleaning_report.md`). Les index (identifiant de ligne brute) et leurs SHA256 sont figés dans
`data/splits/manifest.json`. **Le test n'est utilisé que pour l'évaluation finale** ; il n'est jamais lu par
l'entraînement des générateurs, la sélection des checkpoints, le choix de λ ni les seuils (il n'est même pas
envoyé sur Kaggle).

### 2.3 Régime « peu de données »

Pour simuler la rareté, chaque classe rare (DoS GoldenEye, FTP-Patator, DoS slowloris, DoS Slowhttptest,
SSH-Patator, PortScan, Bot, Web Attack) est réduite à N = 200 (régime N200) ou N = 50 (régime N50) exemples de
train, tirés par permutation fixe (N50 ⊂ N200) ; les classes majoritaires sont conservées. La validation est réduite
au pro rata (36 et 9 exemples par classe rare). Tout le prétraitement est ajusté sur le train réduit N50 seulement.

### 2.4 Variables et encodage 8×8

Sur 77 variables candidates, 53
sont retenues (`results/feature_selection.csv`) : 8 sont
constantes et 16 sont redondantes (|ρ de Spearman| ≥ 0,99),
les variables utilisées par les contraintes étant protégées de l'élagage. Transformation : `log1p` (avec décalage
pour la sentinelle −1) sur les 43 variables à queue lourde, puis
standardisation ; l'inverse est exact et testé. Les variables sont rangées ligne par ligne dans une matrice 8×8 avec
11 cases de remplissage masquées ; les générateurs présentés ici opèrent sur le vecteur (MLP), la matrice servant à
la visualisation (`results/figures/sanity/*_matrices8x8.png`) — l'ablation convolutive prévue n'a pas été réalisée
(§7).

### 2.5 Catalogue de contraintes

Nous avons écrit 125 contraintes candidates (`configs/constraints.yaml`) :
non-négativité (53), intégralité
(34), ordre (21,
p. ex. `Fwd Packet Length Min ≤ Mean ≤ Max`), égalités comptables (8,
p. ex. `Flow Bytes/s = (Total Fwd + Bwd bytes) × 10⁶ / Flow Duration`, avec condition d'application), binaires
(7), ensemble (`Protocol ∈ {0, 6, 17}`) et borne. Une contrainte est
conservée si le réel la respecte à ≥ 0,999 globalement et ≥ 0,99 dans chaque classe :
122 sont conservées. Trois contraintes d'ordre sont rejetées car violées
par le réel (`Flow IAT Max`, `Fwd IAT Total`, `Bwd IAT Total ≤ Flow Duration` ; taux de respect minimal par classe
0,76,
0,50 et
0,56 ;
`results/constraints_catalog.csv`), un artefact connu de CICFlowMeter [2].

## 3. Méthodes

### 3.1 (A) WGAN-GP conditionnel

Générateur et critique sont des MLP (3 couches cachées de 256, LeakyReLU), conditionnés par un plongement de
classe de dimension 16 ; bruit z de dimension 64. Perte de Wasserstein avec pénalité de gradient [5] (λ_GP = 10),
5 pas de critique par pas de générateur, Adam (lr 2·10⁻⁴, β = (0,5 ; 0,9)), lots de 512, écrêtage de la norme du
gradient à 10, 20 000 itérations, instantané tous les 1 000 pas (`configs/gan/base.yaml`). Le générateur est
entraîné sur tout le train réduit (11 classes) ; seules les classes rares sont générées pour l'augmentation.

### 3.2 (B) Pénalité de plausibilité

Les sorties du générateur sont ramenées dans l'espace brut par une inverse différentiable de la transformation
(PyTorch), puis chaque contrainte non entière du catalogue retenu donne un résidu ReLU normalisé (par l'écart-type
de la variable, ou par |gauche| + |droite| + 1 pour les ordres et égalités). La perte du générateur devient
L_G + λ·mean(résidus). λ ∈ {0,1 ; 1 ; 10} est choisi **sur la validation**, par une règle fixée avant les résultats
(`configs/gan/sweep_B.yaml`) : rang moyen (Borda) du F1 macro de validation, de la fidélité de validation et du taux
de violation avant post-traitement, départage par le F1 de validation.

### 3.3 (C) Conditionnement renforcé

C = B (λ retenu) + (i) **tirage équilibré** : chaque lot tire d'abord une classe uniformément, puis une ligne de
cette classe (le critique voit autant de chaque classe rare que de BENIGN) ; (ii) **tête auxiliaire AC-GAN** [6] :
un classifieur distinct, logé dans le critique et entraîné sur les seules lignes réelles du train réduit, dont la
perte de classification des faux est ajoutée à celle du générateur (poids 1, fixé a priori). Cette tête est
distincte des classifieurs d'évaluation. Deux ablations sont entraînées en N50 : C sans tête, C sans tirage
équilibré.

### 3.4 Post-traitement commun

Identique pour toutes les variantes (`src/eval/postprocess.py`) et volontairement minimal pour que l'effet de B
reste mesurable : arrondi des entiers, clip à la borne inférieure physique, binaires dans [0, 1], « zéro exact »
pour 17 variables décimales à masse en zéro (`results/zero_snap_thresholds.csv`), modalité la plus proche pour
`Protocol`. Aucune contrainte d'ordre ou d'égalité n'est réparée. Les violations sont mesurées avant et après.

### 3.5 Sélection du checkpoint (validation)

Pour chacun des 20 instantanés, nous générons r = 4 × n_train lignes par classe rare et calculons (i) le F1 macro de
validation d'une forêt aléatoire entraînée sur train réduit + synthétique, et (ii) une fidélité de validation
(KS + W1)/2 moyenne sur les classes rares. L'instantané de meilleur rang moyen est retenu (`src/eval/selection.py`).

### 3.6 Référence SMOTE

SMOTE (k = 5) est appliqué dans l'espace normalisé, classe rare par classe rare, avec la même quantité ajoutée que
les générateurs : r × n_train(c) lignes pour r ∈ {1, 4}.

## 4. Protocole d'évaluation

- **Utilité** : LightGBM et MLP (configurations du Jour 1, `configs/baselines.yaml`) entraînés sur train réduit ±
  augmentation, 3 graines ; F1 macro (11 classes) et rappel macro des classes rares sur le test réel. Chaque graine
  de classifieur utilise un échantillon synthétique différent ; chaque générateur n'est entraîné qu'une fois
  (1 graine). IC 95 % : bootstrap percentile (1 000 rééchantillons du test, métrique moyennée sur les graines).
  Comparaisons pré-spécifiées (`configs/utility.yaml`) : C − réel, C − SMOTE, C − B, B − A, A − réel, SMOTE − réel ;
  bootstrap **apparié** (mêmes rééchantillons) et correction de Holm [8] sur les
  48 tests de F1 macro (`scripts/13_compare.py`).
- **Fidélité** (r = 1, 3 graines) : KS et Wasserstein-1 moyens par variable puis par classe rare (espace normalisé),
  écart de corrélations ‖corr_synth − corr_réel‖_F moyen par classe, AUC d'un discriminateur LightGBM réel vs
  synthétique (validation croisée 5 plis, réel apparié en effectif par classe). Référence principale : les lignes
  rares du train temporel hors sous-ensembles réduits (« réel jamais vu », même période, jamais vues par un
  générateur) ; le test est rapporté en second (il mêle fidélité et glissement temporel). Plancher : le train réduit
  lui-même comparé à la même référence.
- **Plausibilité** : part des lignes violant au moins une contrainte d'ordre / d'égalité, avant et après
  post-traitement.
- **Mémorisation** (r = 4, 3 graines) : DCR = distance euclidienne (espace normalisé, intra-classe) de chaque ligne
  synthétique à la plus proche ligne du train réduit, comparée à la DCR de lignes réelles jamais vues ; seuil de
  quasi-doublon = quantile 5 % des DCR des lignes rares de **validation** ; doublons exacts vs train réduit, train
  complet et test ; contrôle de non-recouvrement des partitions.

## 5. Résultats

### 5.1 Baselines

**Tableau 2 — Baselines : F1 macro test, moyenne de 3 graines [IC 95 % bootstrap]**

| Régime   | Modèle   | réel seul             | + SMOTE r = 1         | + SMOTE r = 4         |
|:---------|:---------|:----------------------|:----------------------|:----------------------|
| N = 50   | RF       | 0,796 [0,791 ; 0,800] | 0,808 [0,803 ; 0,812] | 0,815 [0,811 ; 0,819] |
| N = 50   | LightGBM | 0,795 [0,790 ; 0,799] | 0,814 [0,810 ; 0,818] | 0,817 [0,812 ; 0,821] |
| N = 50   | MLP      | 0,777 [0,772 ; 0,781] | 0,822 [0,819 ; 0,826] | 0,832 [0,828 ; 0,836] |
| N = 200  | RF       | 0,837 [0,834 ; 0,841] | 0,839 [0,836 ; 0,843] | 0,842 [0,838 ; 0,845] |
| N = 200  | LightGBM | 0,840 [0,835 ; 0,843] | 0,840 [0,835 ; 0,843] | 0,843 [0,839 ; 0,847] |
| N = 200  | MLP      | 0,844 [0,841 ; 0,848] | 0,844 [0,841 ; 0,847] | 0,835 [0,831 ; 0,838] |

Source : `results/utility/baselines/summary.csv`.

À N = 50, SMOTE améliore nettement tous les classifieurs (MLP : de 0,777 à 0,832
avec r = 4, IC disjoints). À N = 200, son apport est nul ou négatif (MLP r = 4 : 0,835 contre
0,844). La classe Bot a un rappel test nul pour tous les modèles (§6.5), ce qui plafonne le F1 macro.

### 5.2 Générateurs et choix sur la validation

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

Choix de λ (`results/gan/lambda_choice.json`) : λ = 10 en
N50 et λ = 0,1 en N200. En N50, les trois λ sont à égalité
de rang Borda (2,0) car le troisième critère
(lignes violant au moins une contrainte non entière avant post-traitement) vaut
1,0 pour tous ; la règle pré-enregistrée départage alors par le F1 de validation.
Le F1 de validation varie peu entre variantes (0,858 à 0,877 en N50,
0,933 à 0,934 en N200) : avec 9 exemples de validation par classe rare,
il discrimine mal les générateurs.

**Ablation de C** : en N50, C réduit le KS de validation de 0,553 (B) à
0,333 et le W1 de 0,650 à 0,293. Sans tête auxiliaire, les
valeurs restent au même niveau (0,331 ; 0,303) ; sans tirage
équilibré, elles reviennent au niveau de B (0,553 ; 0,620).
**L'amélioration de fidélité est due au tirage équilibré.** En N200, C est aussi le plus fidèle (KS
0,305, W1 0,257 contre 0,409 et 0,404
pour A).

![Ablation de C](../results/figures/ablation_C.png)

### 5.3 Utilité (Q1)

**Tableau 4 — Utilité : F1 macro test, moyenne de 3 graines [IC 95 % bootstrap]**

| Régime   | Augmentation   | LightGBM r = 1        | LightGBM r = 4        | MLP r = 1             | MLP r = 4             |
|:---------|:---------------|:----------------------|:----------------------|:----------------------|:----------------------|
| N = 50   | réel seul      | 0,795 [0,790 ; 0,799] |                       | 0,777 [0,772 ; 0,781] |                       |
| N = 50   | SMOTE          | 0,814 [0,810 ; 0,818] | 0,817 [0,812 ; 0,821] | 0,822 [0,819 ; 0,826] | 0,832 [0,828 ; 0,836] |
| N = 50   | A              | 0,792 [0,788 ; 0,796] | 0,786 [0,782 ; 0,791] | 0,773 [0,769 ; 0,777] | 0,795 [0,791 ; 0,799] |
| N = 50   | B              | 0,791 [0,787 ; 0,795] | 0,788 [0,783 ; 0,792] | 0,784 [0,780 ; 0,789] | 0,786 [0,783 ; 0,790] |
| N = 50   | C              | 0,808 [0,804 ; 0,812] | 0,808 [0,804 ; 0,812] | 0,832 [0,828 ; 0,835] | 0,837 [0,833 ; 0,840] |
| N = 200  | réel seul      | 0,840 [0,835 ; 0,843] |                       | 0,844 [0,841 ; 0,848] |                       |
| N = 200  | SMOTE          | 0,840 [0,835 ; 0,843] | 0,843 [0,839 ; 0,847] | 0,844 [0,841 ; 0,847] | 0,835 [0,831 ; 0,838] |
| N = 200  | A              | 0,854 [0,850 ; 0,857] | 0,852 [0,849 ; 0,855] | 0,845 [0,841 ; 0,849] | 0,841 [0,837 ; 0,844] |
| N = 200  | B              | 0,855 [0,851 ; 0,858] | 0,852 [0,848 ; 0,855] | 0,841 [0,837 ; 0,845] | 0,836 [0,832 ; 0,839] |
| N = 200  | C              | 0,844 [0,840 ; 0,848] | 0,854 [0,850 ; 0,857] | 0,845 [0,842 ; 0,848] | 0,843 [0,840 ; 0,847] |

Source : `results/utility/main/summary.csv`. Réel seul : sans ajout (colonne r = 1).

![Utilité](../results/figures/utility_f1.png)

Comparaisons appariées principales (tableau 5 complet en annexe) :

- **N = 50** — C − réel seul : +0,0129 (LightGBM r = 1), +0,0129 (r = 4),
  +0,0549 (MLP r = 1), +0,0599 (MLP r = 4), tous significatifs après Holm
  (stabilité numérique de ces écarts : §5.7).
  C − SMOTE : −0,0061 et −0,0093 avec LightGBM (SMOTE meilleur),
  +0,0093 et +0,0047 avec le MLP (C meilleur). A et B n'apportent pas de gain
  cohérent : A − réel va de −0,0087 à +0,0182, et C − B vaut
  +0,0168 à +0,0505.
- **N = 200** — avec LightGBM, A et C gagnent sur le réel seul (A − réel : +0,0139 et
  +0,0126 ; C − réel : +0,0045 et +0,0140), B fait comme A
  (B − A : +0,0010 et −0,0004, non significatifs) et C bat SMOTE
  (+0,0045 et +0,0104). Avec le MLP, aucune augmentation ne gagne nettement sur
  le réel seul (C − réel : +0,0007 et −0,0009, non significatifs ; SMOTE − réel à
  r = 4 : −0,0092).

![Différences appariées](../results/figures/paired_diff.png)

Le tableau 6 localise le gain à N = 50 : il vient surtout de **DoS Slowhttptest** (rappel MLP :
0,19 avec le réel seul, 0,93 avec SMOTE,
0,91 avec C, mais 0,56 avec A et
0,39 avec B) et de PortScan (0,67 →
0,79 avec SMOTE, 0,79 avec C). À N = 200 avec LightGBM, les gains
portent sur Web Attack et les DoS lents (F1 par classe dans `results/utility/main/summary.csv`).

**Tableau 6 — Rappel test par classe rare (r = 4 ; moyenne de 3 graines)**

| Régime   | Modèle   | Augm.     | DoS GoldenEye   | FTP-Patator   | DoS slowloris   | DoS Slowhttptest   | SSH-Patator   | PortScan   | Bot   | Web Attack   |
|:---------|:---------|:----------|:----------------|:--------------|:----------------|:-------------------|:--------------|:-----------|:------|:-------------|
| N = 50   | MLP      | réel seul | 0,80            | 0,99          | 0,68            | 0,19               | 0,91          | 0,67       | 0,00  | 0,91         |
| N = 50   | MLP      | SMOTE     | 0,82            | 0,99          | 0,69            | 0,93               | 0,94          | 0,79       | 0,00  | 0,92         |
| N = 50   | MLP      | A         | 0,79            | 0,99          | 0,64            | 0,56               | 0,92          | 0,69       | 0,00  | 0,93         |
| N = 50   | MLP      | B         | 0,82            | 0,89          | 0,74            | 0,39               | 0,93          | 0,69       | 0,00  | 0,91         |
| N = 50   | MLP      | C         | 0,81            | 0,99          | 0,67            | 0,91               | 0,93          | 0,79       | 0,00  | 0,93         |
| N = 50   | LightGBM | réel seul | 0,75            | 0,99          | 0,76            | 0,26               | 0,93          | 0,67       | 0,00  | 0,88         |
| N = 50   | LightGBM | SMOTE     | 0,78            | 0,99          | 0,68            | 0,75               | 0,93          | 0,71       | 0,00  | 0,88         |
| N = 50   | LightGBM | A         | 0,83            | 0,99          | 0,66            | 0,23               | 0,94          | 0,64       | 0,00  | 0,91         |
| N = 50   | LightGBM | B         | 0,77            | 0,99          | 0,67            | 0,29               | 0,94          | 0,59       | 0,00  | 0,90         |
| N = 50   | LightGBM | C         | 0,79            | 0,99          | 0,72            | 0,46               | 0,94          | 0,64       | 0,00  | 0,88         |
| N = 200  | LightGBM | réel seul | 0,96            | 0,99          | 0,74            | 0,83               | 0,93          | 0,77       | 0,00  | 0,91         |
| N = 200  | LightGBM | SMOTE     | 0,96            | 1,00          | 0,75            | 0,82               | 0,94          | 0,79       | 0,00  | 0,91         |
| N = 200  | LightGBM | A         | 0,95            | 1,00          | 0,76            | 0,86               | 0,95          | 0,79       | 0,00  | 0,90         |
| N = 200  | LightGBM | B         | 0,96            | 1,00          | 0,78            | 0,87               | 0,95          | 0,79       | 0,00  | 0,91         |
| N = 200  | LightGBM | C         | 0,93            | 0,99          | 0,80            | 0,90               | 0,95          | 0,82       | 0,00  | 0,91         |
| N = 200  | MLP      | réel seul | 0,94            | 1,00          | 0,74            | 0,90               | 0,93          | 0,79       | 0,00  | 0,93         |
| N = 200  | MLP      | SMOTE     | 0,94            | 1,00          | 0,70            | 0,92               | 0,94          | 0,82       | 0,00  | 0,92         |
| N = 200  | MLP      | A         | 0,91            | 0,99          | 0,73            | 0,94               | 0,94          | 0,76       | 0,00  | 0,93         |
| N = 200  | MLP      | B         | 0,86            | 0,99          | 0,72            | 0,91               | 0,94          | 0,76       | 0,00  | 0,93         |
| N = 200  | MLP      | C         | 0,91            | 1,00          | 0,70            | 0,92               | 0,93          | 0,81       | 0,00  | 0,92         |

Source : `results/utility/main/summary.csv`.

### 5.4 Fidélité (Q3)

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

![Fidélité](../results/figures/fidelity.png)

Par rapport au réel jamais vu, C est nettement plus proche que A et B (N50 : KS 0,239 contre
0,484 et 0,502 ; W1 0,159 contre
0,558 et 0,582 ; écart de corrélations
9,13 contre 24,28 et
24,66), mais reste moins fidèle que SMOTE (KS 0,117, W1
0,138) et loin du plancher réel (0,076 ;
0,096). Surtout, **le discriminateur sépare parfaitement A, B et C du réel (AUC
0,999 à 1,000)**, contre 0,714 à
0,753 pour SMOTE et 0,513 à
0,549 pour le plancher réel. La référence test donne le même classement, avec des
KS et W1 plus élevés pour toutes les données (glissement temporel : même le train réduit réel atteint une AUC de
0,753 à 0,831 contre le test).

### 5.5 Plausibilité (Q2)

![Violations](../results/figures/violations.png)

Les égalités comptables sont violées sur ≈ 100 % des lignes
synthétiques de A, B et C, avant comme après post-traitement. Pour les contraintes d'ordre, B (N50) est le seul à
réduire nettement les violations (0,63 avant,
0,52 après post-traitement, contre
0,95 → 0,91 pour A) ; en
N200, le λ retenu est plus faible et B ne fait pas mieux que A (0,95 →
0,90). C, bien que pénalisé avec le même λ, viole davantage les ordres
que B (0,91 → 0,76 en
N50). **Une meilleure plausibilité d'ordre (B) ne s'accompagne d'aucun gain d'utilité ; la variante la plus utile (C)
est moins plausible que B.** Fait notable, le post-traitement *crée* des violations d'ordre pour SMOTE
(0,01 → 0,21 en
N50) : arrondir indépendamment des entiers interpolés casse des relations comme moyenne ≤ max.

### 5.6 Mémorisation (Q4)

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

![DCR](../results/figures/dcr_ecdf.png)

Aucun générateur ne copie ses exemples : 0 doublon exact (train réduit, train complet, test) et 0 quasi-doublon
sous le seuil fixé sur la validation, contre 0,100 pour du réel jamais vu. La DCR médiane
de A et B est 64 à 89 fois celle du réel jamais vu, celle
de C 3,7 à 9,2 fois : les GAN produisent des lignes *hors*
de la variété réelle plutôt que des copies. SMOTE, à l'inverse, est plus proche du train que du réel frais (rapport
0,27 à 0,31), ce qui est attendu d'une interpolation.

**Grille des plus proches voisins** (`scripts/22_nn_grid.py`, r = 4, graine 0). Pour chaque classe rare et chaque
méthode, nous retenons la ligne synthétique la plus proche du train réduit (DCR minimale, figure ci-dessous) et une
ligne de DCR médiane (`results/memorization/nn_grid.csv`), chacune avec son plus proche voisin réel de même classe
(valeurs brutes dans `results/memorization/nn_pairs.csv`). Sur
128 paires, 16 sont sous le seuil τ, et ce sont toutes des
minima SMOTE (16 sur 16) :
l'interpolation entre deux voisins très proches donne une ligne quasi identique au train. Ce n'est pas une copie
systématique : sur l'ensemble des lignes, le taux de quasi-doublons de SMOTE (0,092
en N50, 0,095 en N200) reste du niveau de celui du réel jamais vu
(0,100). Aucune paire GAN n'approche le seuil : la paire la plus proche est à
464 fois τ pour C (N50) et à au moins
10 267 (B) et
12 931 (A) fois τ ; visuellement, les
lignes A et B diffèrent nettement de leur voisin, celles de C en restent proches sans le reproduire. La grille N200
(`results/figures/nn_grid_N200.png`) est qualitativement identique.

![Plus proches voisins, N50](../results/figures/nn_grid_N50.png)
Contrôle des partitions (`results/memorization/split_overlap.json`) : aucun identifiant commun ; une seule ligne du
test (BENIGN) est identique à une ligne du train sur les variables retenues (les deux diffèrent sur des variables
écartées), 21 à 6 décimales près.

### 5.7 Robustesse numérique de l'utilité (N50)

En préparant la soutenance, un MLP réentraîné sur « train N50 + C » ne redonnait pas exactement le F1 de la grille :
un changement de version de pandas avait modifié certaines valeurs au dernier bit. Nous avons donc mesuré la
sensibilité de l'utilité à une perturbation numériquement négligeable (`scripts/20_robustness.py`) : chaque
exécution avec augmentation est refaite (même classifieur, même graine) après décalage des **seules lignes
ajoutées** d'un ulp float32 vers le haut, puis vers le bas ; les lignes réelles ne changent pas. Cela représente
112 réentraînements : en N50, les 4 méthodes × 2 ratios × 2 classifieurs × 3 graines ; en N200, r = 4
et une graine, à titre de contraste. L'analyse est faite a posteriori sur le test, sans aucune sélection.

**Amplitude.** En N50, le F1 macro d'une exécution varie jusqu'à 0,042 (LightGBM) et
0,066 (MLP), et la moyenne sur trois graines jusqu'à 0,021 et
0,041 : c'est l'ordre de grandeur des écarts entre méthodes. La variation passe surtout par
DoS Slowhttptest, dont le rappel varie jusqu'à 0,82 (MLP) et
0,42 (LightGBM) d'une version à l'autre : cette classe est à la frontière de
deux régimes de décision. En N200, l'amplitude par exécution reste de 0,008 (LightGBM) et
0,012 (MLP).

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

**Stabilité des conclusions.** Pour chacune des 24 comparaisons N50, nous recalculons la différence de
F1 moyen pour toutes les combinaisons de versions des deux méthodes (tableau 9). Seules 7
gardent leur signe : SMOTE − réel seul (MLP r = 1 et 4, LightGBM r = 4), C − réel seul et C − B avec le MLP
(r = 1 et 4). Sur les 21 écarts significatifs après Holm,
14 peuvent changer de signe. C'est le cas de toutes les comparaisons C − SMOTE
(par exemple de −0,015 à +0,005 avec
le MLP à r = 4), de C − réel seul avec LightGBM (−0,005 à
+0,013 à r = 4) et de tous les écarts impliquant A sans C.
Les intervalles bootstrap et la correction de Holm ne couvrent que l'aléa du test et des graines de classifieur, pas
cette instabilité. En N200, les gains LightGBM à r = 4 (A − réel seul +0,013,
C − réel seul +0,014) dépassent l'amplitude mesurée ; ce résultat reste indicatif,
car il repose sur une seule graine.

## 6. Analyse des échecs

### 6.1 Les égalités ne sont jamais apprises

Les égalités relient des variables par des produits et quotients (débit = octets / durée) sur des échelles
log-transformées ; un MLP qui génère chaque variable « presque juste » viole l'égalité dès que l'écart dépasse la
tolérance (1 unité + 1 % de la valeur). Une pénalité moyenne, en concurrence avec la perte adversariale, ne suffit
pas ; il faudrait **générer les variables dérivées par calcul** (n'en générer que les composantes) ou projeter sur
les contraintes, ce que nous n'avons pas fait pour garder le post-traitement minimal et identique.

### 6.2 Plausibilité et utilité sont découplées

B améliore les ordres sans améliorer l'utilité ; C est plus utile et moins plausible que B. Le critère de sélection
de λ incluait un taux de violation saturé (1,0 pour tous les runs, à cause des
égalités) : la règle s'est réduite au F1 de validation. Une mesure graduée (taux de cellules violées) aurait été
plus informative ; nous la rapportons mais ne l'avons pas substituée a posteriori.

### 6.3 Des flux « utiles » mais détectables

Avec une AUC du discriminateur de 0,999, les lignes de C sont trivialement reconnaissables, et
pourtant elles aident autant que SMOTE à N = 50. L'utilité mesure ici surtout un effet de **rééquilibrage et de
régularisation** des frontières de décision dans les classes sous-représentées, pas une imitation fine des flux.
DoS Slowhttptest l'illustre : son rappel (MLP, N = 50) passe de 0,19 à
0,93 avec SMOTE et 0,91 avec C, alors qu'A et B, aussi
nombreux mais beaucoup moins fidèles, s'arrêtent à 0,56 et
0,39.

### 6.4 À N = 200, un gain LightGBM sans lien avec la fidélité

Avec LightGBM, A et B (peu fidèles) gagnent autant que C à N = 200, alors que SMOTE n'aide pas et qu'aucune
augmentation n'aide le MLP. Nous n'avons pas d'explication établie ; l'hypothèse la plus simple est un effet de
régularisation sur les classes Web Attack et DoS lents (lignes synthétiques éloignées qui élargissent les régions de
décision). L'effet dépend du classifieur et ne doit pas être lu comme une preuve de qualité des données.

### 6.5 Bot : un échec indépendant de l'augmentation

Le rappel test de Bot est nul pour toutes les configurations. Les 422 flux Bot du test (11 h 20 – 12 h 59) sont
quasi vides (longueur totale avant médiane 0 octet, contre 207 dans le train) et leur plus proche voisin dans le
train réduit est BENIGN dans les 422 cas (`results/diagnostics/bot_shift.md`). C'est un glissement temporel doublé
d'un problème d'étiquetage connu de CIC-IDS2017 [2] ; aucune augmentation fondée sur le train ne peut le corriger.
La partition n'a pas été modifiée.

### 6.6 Validation trop petite pour sélectionner

Avec 9 exemples par classe rare (N50), le F1 de validation ne varie que de 0,858 à
0,877 entre générateurs très différents ; la sélection repose donc surtout sur la fidélité de
validation. La validation PortScan est par ailleurs une seule minute dense (537 flux avant réduction).

## 7. Limites et menaces à la validité

- **Instabilité numérique en N50** (§5.7) : décaler d'un ulp les lignes ajoutées change le F1 macro d'une exécution
  jusqu'à 0,066. 14 des 21 écarts N50
  significatifs après Holm n'ont pas un signe stable ; seules les conclusions de signe stable sont retenues. Le
  contraste N200 ne porte que sur une graine.
- **Une seule graine par générateur** : les IC bootstrap ne couvrent que l'aléa du test (et des 3 graines de
  classifieur), pas celui de l'entraînement du GAN ; des écarts de l'ordre de 0,005
  (C − SMOTE, MLP r = 4) sont donc fragiles malgré leur significativité nominale.
- **Ablation convolutive 8×8 non réalisée** (temps) : la représentation 8×8 n'a pas été évaluée comme architecture.
- **Fidélité marginale et par paires seulement** ; pas de métrique de structure multivariée au-delà des corrélations
  et du discriminateur.
- **Généralisation** : un seul jeu de données, deux classifieurs d'évaluation, deux tailles de régime réduit.
- **Environnement** : `pandas` est passé de `3.1.2` à `3.0.2` en cours de projet (blocage par Windows Smart App
  Control) ; trois exécutions refaites ont donné des prédictions identiques. Un rejeu sur clone propre a révélé que
  l'analyseur de flottants par défaut de pandas pouvait différer au dernier bit d'une version à l'autre et changer
  les dédoublonnages ; la lecture exacte (`round_trip`) rétablit des partitions identiques octet pour octet. Les
  données synthétiques régénérées ont un contenu identique ; seule l'empreinte du fichier parquet varie (version de
  pandas inscrite dans ses métadonnées).

## 8. Conclusion

Dans un régime de 50 exemples par classe rare, un WGAN-GP conditionnel n'est utile que si le conditionnement est
renforcé par un tirage équilibré des classes (C) : il fait alors jeu égal avec SMOTE, sans mémorisation. Le signe de
l'écart C − SMOTE change sous une perturbation d'un ulp des lignes ajoutées ; seul le gain de C sur le réel seul avec
le MLP résiste à cette perturbation. La pénalité de plausibilité réduit les violations d'ordre mais n'apprend pas les
égalités et n'apporte pas d'utilité ; la tête AC-GAN n'apporte rien. Aucun générateur ne produit des flux
indiscernables du réel. Pour un praticien, SMOTE reste la référence la plus simple ; un GAN ne se justifie que s'il
apporte une propriété que SMOTE n'a pas (plausibilité garantie, confidentialité), ce qui demanderait de générer les
variables dérivées par construction.

## Contributions des membres

**ZAHID Oussama** a conçu, implémenté et entraîné les générateurs WGAN-GP (A, B, C) sur le GPU local et sur Kaggle,
choisi λ et les checkpoints sur la validation, mené les ablations de C, généré les données synthétiques, réalisé
l'étude de robustesse numérique et intégré le dépôt et le notebook complet. **ZITOUNI Ayoub** a audité et nettoyé
CIC-IDS2017, construit la partition temporelle figée et les régimes réduits N50 / N200, sélectionné et transformé les
variables (dont l'encodage 8×8), et écrit le catalogue de contraintes et le post-traitement commun. **KELLAL Saad** a
conçu le protocole d'évaluation (baselines, grille d'utilité, bootstrap apparié et correction de Holm), implémenté
les métriques de fidélité et de mémorisation (DCR, plus proches voisins), mené le diagnostic Bot et produit les
figures et tableaux. La rédaction et la préparation de la soutenance ont été menées ensemble.

## Déclarations

- **Usage du test.** Lors du diagnostic d'une divergence de LightGBM (Jour 1), la répartition des prédictions sur le
  test a été affichée. Le correctif (`min_sum_hessian_in_leaf = 1e-2`, `reg_lambda = 1`) a été choisi sur un critère
  de convergence (exactitude d'entraînement), mais le test a été regardé ; nous le déclarons. Aucune autre lecture du
  test n'a précédé l'évaluation finale.
- **Analyses a posteriori.** Le diagnostic Bot et l'explication par classe (§5.3, §6) sont descriptifs.
- **Calcul** (`results/compute.md`) : GPU local RTX A2000 (N50), 16 636 s d'entraînement actif retenu ; Kaggle Tesla
  T4 (N200, privé), 6 389 s utilisées et 9 758 s non utilisées (un bundle obsolète, un post-traitement périmé, un
  lancement arrêté par le contrôle d'empreinte du code) ; CPU local pour les grilles d'utilité, 8 461 s. Les runs
  locaux v1 archivés (`results/gan/archive_v1/`) ne sont pas comptés.
- **Outils.** Le code de ce projet a été développé avec l'assistance de **Claude Code (Anthropic)** ; les choix
  expérimentaux ont été validés par le groupe et tous les chiffres proviennent des fichiers de résultats produits par
  le code.
- **Données.** CIC-IDS2017 contient des adresses IP ; elles ne sont ni utilisées comme variables ni publiées. Les
  données synthétiques et les poids sont décrits dans `DATA_CARD.md`.

## Références

[1] I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. *Toward Generating a New Intrusion Detection Dataset and
Intrusion Traffic Characterization.* ICISSP 2018.
[2] G. Engelen, V. Rimmer, W. Joosen. *Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study.*
IEEE SPW 2021.
[3] N. V. Chawla, K. W. Bowyer, L. O. Hall, W. P. Kegelmeyer. *SMOTE: Synthetic Minority Over-sampling Technique.*
JAIR 16, 2002.
[4] M. Arjovsky, S. Chintala, L. Bottou. *Wasserstein GAN.* ICML 2017.
[5] I. Gulrajani, F. Ahmed, M. Arjovsky, V. Dumoulin, A. Courville. *Improved Training of Wasserstein GANs.*
NeurIPS 2017.
[6] A. Odena, C. Olah, J. Shlens. *Conditional Image Synthesis with Auxiliary Classifier GANs.* ICML 2017.
[7] L. Xu, M. Skoularidou, A. Cuesta-Infante, K. Veeramachaneni. *Modeling Tabular Data using Conditional GAN.*
NeurIPS 2019.
[8] S. Holm. *A Simple Sequentially Rejective Multiple Test Procedure.* Scandinavian Journal of Statistics 6, 1979.

## Annexe — Comparaisons appariées complètes

**Tableau 5 — Comparaisons appariées (test réel, bootstrap apparié n = 1000, Holm sur 48 tests)**

| Régime   | Modèle   |   r | Comparaison       | Δ F1 macro [IC 95 %]        |   p Holm | Δ rappel rares   |
|:---------|:---------|----:|:------------------|:----------------------------|---------:|:-----------------|
| N = 50   | LightGBM |   1 | C − réel seul     | +0,0129 [+0,0088 ; +0,0170] |    0,000 | +0,0258          |
| N = 50   | LightGBM |   1 | C − SMOTE         | −0,0061 [−0,0085 ; −0,0035] |    0,000 | −0,0117          |
| N = 50   | LightGBM |   1 | C − B             | +0,0168 [+0,0139 ; +0,0197] |    0,000 | +0,0322          |
| N = 50   | LightGBM |   1 | B − A             | −0,0012 [−0,0034 ; +0,0009] |    1,000 | −0,0073          |
| N = 50   | LightGBM |   1 | A − réel seul     | −0,0027 [−0,0056 ; +0,0000] |    0,572 | +0,0010          |
| N = 50   | LightGBM |   1 | SMOTE − réel seul | +0,0190 [+0,0155 ; +0,0223] |    0,000 | +0,0375          |
| N = 50   | LightGBM |   4 | C − réel seul     | +0,0129 [+0,0091 ; +0,0164] |    0,000 | +0,0235          |
| N = 50   | LightGBM |   4 | C − SMOTE         | −0,0093 [−0,0127 ; −0,0059] |    0,000 | −0,0369          |
| N = 50   | LightGBM |   4 | C − B             | +0,0203 [+0,0174 ; +0,0231] |    0,000 | +0,0330          |
| N = 50   | LightGBM |   4 | B − A             | +0,0013 [−0,0005 ; +0,0031] |    1,000 | −0,0055          |
| N = 50   | LightGBM |   4 | A − réel seul     | −0,0087 [−0,0120 ; −0,0054] |    0,000 | −0,0040          |
| N = 50   | LightGBM |   4 | SMOTE − réel seul | +0,0222 [+0,0177 ; +0,0262] |    0,000 | +0,0604          |
| N = 50   | MLP      |   1 | C − réel seul     | +0,0549 [+0,0521 ; +0,0579] |    0,000 | +0,0993          |
| N = 50   | MLP      |   1 | C − SMOTE         | +0,0093 [+0,0078 ; +0,0107] |    0,000 | +0,0199          |
| N = 50   | MLP      |   1 | C − B             | +0,0472 [+0,0443 ; +0,0503] |    0,000 | +0,0858          |
| N = 50   | MLP      |   1 | B − A             | +0,0112 [+0,0096 ; +0,0131] |    0,000 | +0,0162          |
| N = 50   | MLP      |   1 | A − réel seul     | −0,0035 [−0,0055 ; −0,0017] |    0,000 | −0,0027          |
| N = 50   | MLP      |   1 | SMOTE − réel seul | +0,0456 [+0,0435 ; +0,0476] |    0,000 | +0,0794          |
| N = 50   | MLP      |   4 | C − réel seul     | +0,0599 [+0,0571 ; +0,0627] |    0,000 | +0,1074          |
| N = 50   | MLP      |   4 | C − SMOTE         | +0,0047 [+0,0034 ; +0,0061] |    0,000 | −0,0063          |
| N = 50   | MLP      |   4 | C − B             | +0,0505 [+0,0482 ; +0,0529] |    0,000 | +0,0821          |
| N = 50   | MLP      |   4 | B − A             | −0,0088 [−0,0109 ; −0,0065] |    0,000 | −0,0196          |
| N = 50   | MLP      |   4 | A − réel seul     | +0,0182 [+0,0149 ; +0,0215] |    0,000 | +0,0449          |
| N = 50   | MLP      |   4 | SMOTE − réel seul | +0,0552 [+0,0524 ; +0,0582] |    0,000 | +0,1137          |
| N = 200  | LightGBM |   1 | C − réel seul     | +0,0045 [+0,0021 ; +0,0068] |    0,000 | +0,0132          |
| N = 200  | LightGBM |   1 | C − SMOTE         | +0,0045 [+0,0019 ; +0,0068] |    0,000 | +0,0085          |
| N = 200  | LightGBM |   1 | C − B             | −0,0105 [−0,0127 ; −0,0081] |    0,000 | −0,0020          |
| N = 200  | LightGBM |   1 | B − A             | +0,0010 [−0,0005 ; +0,0024] |    1,000 | +0,0028          |
| N = 200  | LightGBM |   1 | A − réel seul     | +0,0139 [+0,0116 ; +0,0163] |    0,000 | +0,0124          |
| N = 200  | LightGBM |   1 | SMOTE − réel seul | −0,0000 [−0,0019 ; +0,0019] |    1,000 | +0,0047          |
| N = 200  | LightGBM |   4 | C − réel seul     | +0,0140 [+0,0112 ; +0,0166] |    0,000 | +0,0200          |
| N = 200  | LightGBM |   4 | C − SMOTE         | +0,0104 [+0,0081 ; +0,0128] |    0,000 | +0,0175          |
| N = 200  | LightGBM |   4 | C − B             | +0,0017 [+0,0002 ; +0,0031] |    0,312 | +0,0072          |
| N = 200  | LightGBM |   4 | B − A             | −0,0004 [−0,0016 ; +0,0009] |    1,000 | +0,0023          |
| N = 200  | LightGBM |   4 | A − réel seul     | +0,0126 [+0,0106 ; +0,0148] |    0,000 | +0,0105          |
| N = 200  | LightGBM |   4 | SMOTE − réel seul | +0,0035 [+0,0016 ; +0,0055] |    0,000 | +0,0025          |
| N = 200  | MLP      |   1 | C − réel seul     | +0,0007 [−0,0003 ; +0,0017] |    1,000 | −0,0056          |
| N = 200  | MLP      |   1 | C − SMOTE         | +0,0009 [−0,0001 ; +0,0018] |    0,680 | −0,0002          |
| N = 200  | MLP      |   1 | C − B             | +0,0036 [+0,0022 ; +0,0049] |    0,000 | +0,0095          |
| N = 200  | MLP      |   1 | B − A             | −0,0037 [−0,0046 ; −0,0029] |    0,000 | −0,0120          |
| N = 200  | MLP      |   1 | A − réel seul     | +0,0008 [−0,0006 ; +0,0024] |    1,000 | −0,0032          |
| N = 200  | MLP      |   1 | SMOTE − réel seul | −0,0001 [−0,0011 ; +0,0009] |    1,000 | −0,0054          |
| N = 200  | MLP      |   4 | C − réel seul     | −0,0009 [−0,0023 ; +0,0007] |    1,000 | −0,0046          |
| N = 200  | MLP      |   4 | C − SMOTE         | +0,0083 [+0,0067 ; +0,0100] |    0,000 | −0,0063          |
| N = 200  | MLP      |   4 | C − B             | +0,0078 [+0,0058 ; +0,0097] |    0,000 | +0,0099          |
| N = 200  | MLP      |   4 | B − A             | −0,0052 [−0,0061 ; −0,0042] |    0,000 | −0,0099          |
| N = 200  | MLP      |   4 | A − réel seul     | −0,0034 [−0,0046 ; −0,0022] |    0,000 | −0,0046          |
| N = 200  | MLP      |   4 | SMOTE − réel seul | −0,0092 [−0,0105 ; −0,0079] |    0,000 | +0,0017          |

Source : `results/utility/main/paired.csv` (scripts/13_compare.py).
