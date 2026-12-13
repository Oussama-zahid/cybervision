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
catalogue de {{count:results/constraints_catalog.csv|kept=True}} contraintes vérifiées sur le réel, et (C) B avec un
tirage équilibré des classes et une tête auxiliaire de type AC-GAN. La partition est temporelle et gelée ; toutes les
sélections (checkpoint, λ) sont faites sur la validation. Sur le test réel, A et B n'apportent aucun gain robuste à
N = 50, alors que C améliore le F1 macro de {{p:N50|lgbm|4|C|none|f1_macro_diff|+.3f}} (LightGBM) à
{{p:N50|mlp|4|C|none|f1_macro_diff|+.3f}} (MLP) par rapport au réel seul et fait jeu égal avec SMOTE
({{p:N50|lgbm|4|C|smote|f1_macro_diff|+.3f}} à {{p:N50|mlp|1|C|smote|f1_macro_diff|+.3f}} selon le classifieur et
le ratio). L'ablation montre que le gain de C vient du tirage équilibré, pas de la tête auxiliaire. Une perturbation
d'un ulp (float32) des seules lignes ajoutées révèle toutefois qu'à N = 50 l'utilité est numériquement instable :
seuls {{json:results/robustness/summary.json|paired_n50.sign_stable|int}} des {{json:results/robustness/summary.json|paired_n50.n|int}} écarts appariés gardent leur signe ; le gain de C sur
le réel seul n'est robuste qu'avec le MLP, et le signe de l'écart C − SMOTE n'est pas établi. Aucun générateur
ne produit pour autant des flux réalistes au sens strict : un discriminateur les sépare du réel avec une AUC de
{{f:heldout|N50|C|disc_auc}} à {{f:heldout|N200|A|disc_auc}}, et les égalités comptables (débits, moyennes) sont
violées sur ≈ {{f:heldout|N50|C|viol_after:rows_any[equality]|pct0}} % des lignes ; la pénalité de B ne réduit que les
violations d'ordre. Aucun GAN ne mémorise ses exemples (0 doublon exact, 0 quasi-doublon). À N = 200, seuls des gains
obtenus avec LightGBM subsistent (A − réel : {{p:N200|lgbm|4|A|none|f1_macro_diff|+.3f}} à
{{p:N200|lgbm|1|A|none|f1_macro_diff|+.3f}} ; C − réel : {{p:N200|lgbm|1|C|none|f1_macro_diff|+.3f}} à
{{p:N200|lgbm|4|C|none|f1_macro_diff|+.3f}} ; le plus petit est inférieur à l'amplitude numérique mesurée en N200),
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

{{table:t1_data}}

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

Sur {{count:results/feature_selection.csv|}} variables candidates, {{count:results/feature_selection.csv|status=retenue}}
sont retenues (`results/feature_selection.csv`) : {{count:results/feature_selection.csv|raison^=constante}} sont
constantes et {{count:results/feature_selection.csv|raison^=redondante}} sont redondantes (|ρ de Spearman| ≥ 0,99),
les variables utilisées par les contraintes étant protégées de l'élagage. Transformation : `log1p` (avec décalage
pour la sentinelle −1) sur les {{count:results/feature_selection.csv|log1p=True}} variables à queue lourde, puis
standardisation ; l'inverse est exact et testé. Les variables sont rangées ligne par ligne dans une matrice 8×8 avec
11 cases de remplissage masquées ; les générateurs présentés ici opèrent sur le vecteur (MLP), la matrice servant à
la visualisation (`results/figures/sanity/*_matrices8x8.png`) — l'ablation convolutive prévue n'a pas été réalisée
(§7).

### 2.5 Catalogue de contraintes

Nous avons écrit {{count:results/constraints_catalog.csv|}} contraintes candidates (`configs/constraints.yaml`) :
non-négativité ({{count:results/constraints_catalog.csv|kind=nonneg}}), intégralité
({{count:results/constraints_catalog.csv|kind=integer}}), ordre ({{count:results/constraints_catalog.csv|kind=order}},
p. ex. `Fwd Packet Length Min ≤ Mean ≤ Max`), égalités comptables ({{count:results/constraints_catalog.csv|kind=equality}},
p. ex. `Flow Bytes/s = (Total Fwd + Bwd bytes) × 10⁶ / Flow Duration`, avec condition d'application), binaires
({{count:results/constraints_catalog.csv|kind=binary}}), ensemble (`Protocol ∈ {0, 6, 17}`) et borne. Une contrainte est
conservée si le réel la respecte à ≥ 0,999 globalement et ≥ 0,99 dans chaque classe :
{{count:results/constraints_catalog.csv|kept=True}} sont conservées. Trois contraintes d'ordre sont rejetées car violées
par le réel (`Flow IAT Max`, `Fwd IAT Total`, `Bwd IAT Total ≤ Flow Duration` ; taux de respect minimal par classe
{{csv:results/constraints_catalog.csv|constraint=Flow IAT Max <= Flow Duration|min_class_rate|.2f}},
{{csv:results/constraints_catalog.csv|constraint=Fwd IAT Total <= Flow Duration|min_class_rate|.2f}} et
{{csv:results/constraints_catalog.csv|constraint=Bwd IAT Total <= Flow Duration|min_class_rate|.2f}} ;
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
  {{count:results/utility/main/paired.csv|}} tests de F1 macro (`scripts/13_compare.py`).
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

{{table:t2_baselines}}

À N = 50, SMOTE améliore nettement tous les classifieurs (MLP : de {{u:N50|mlp|none|0}} à {{u:N50|mlp|smote|4}}
avec r = 4, IC disjoints). À N = 200, son apport est nul ou négatif (MLP r = 4 : {{u:N200|mlp|smote|4}} contre
{{u:N200|mlp|none|0}}). La classe Bot a un rappel test nul pour tous les modèles (§6.5), ce qui plafonne le F1 macro.

### 5.2 Générateurs et choix sur la validation

{{table:t3_gan}}

Choix de λ (`results/gan/lambda_choice.json`) : λ = {{json:results/gan/lambda_choice.json|reduced_N50.lambda|g}} en
N50 et λ = {{json:results/gan/lambda_choice.json|reduced_N200.lambda|g}} en N200. En N50, les trois λ sont à égalité
de rang Borda ({{json:results/gan/lambda_choice.json|reduced_N50.ranks.B_N50_l10|.1f}}) car le troisième critère
(lignes violant au moins une contrainte non entière avant post-traitement) vaut
{{g:B_N50_l10|viol_rows_before|.1f}} pour tous ; la règle pré-enregistrée départage alors par le F1 de validation.
Le F1 de validation varie peu entre variantes ({{g:C_N50_nobal|val_f1_macro}} à {{g:B_N50_l10|val_f1_macro}} en N50,
{{g:A_N200|val_f1_macro}} à {{g:B_N200_l0.1|val_f1_macro}} en N200) : avec 9 exemples de validation par classe rare,
il discrimine mal les générateurs.

**Ablation de C** : en N50, C réduit le KS de validation de {{g:B_N50_l10|val_ks_rare}} (B) à
{{g:C_N50|val_ks_rare}} et le W1 de {{g:B_N50_l10|val_w1_rare}} à {{g:C_N50|val_w1_rare}}. Sans tête auxiliaire, les
valeurs restent au même niveau ({{g:C_N50_noaux|val_ks_rare}} ; {{g:C_N50_noaux|val_w1_rare}}) ; sans tirage
équilibré, elles reviennent au niveau de B ({{g:C_N50_nobal|val_ks_rare}} ; {{g:C_N50_nobal|val_w1_rare}}).
**L'amélioration de fidélité est due au tirage équilibré.** En N200, C est aussi le plus fidèle (KS
{{g:C_N200|val_ks_rare}}, W1 {{g:C_N200|val_w1_rare}} contre {{g:A_N200|val_ks_rare}} et {{g:A_N200|val_w1_rare}}
pour A).

![Ablation de C](../results/figures/ablation_C.png)

### 5.3 Utilité (Q1)

{{table:t4_utility}}

![Utilité](../results/figures/utility_f1.png)

Comparaisons appariées principales (tableau 5 complet en annexe) :

- **N = 50** — C − réel seul : {{p:N50|lgbm|1|C|none}} (LightGBM r = 1), {{p:N50|lgbm|4|C|none}} (r = 4),
  {{p:N50|mlp|1|C|none}} (MLP r = 1), {{p:N50|mlp|4|C|none}} (MLP r = 4), tous significatifs après Holm
  (stabilité numérique de ces écarts : §5.7).
  C − SMOTE : {{p:N50|lgbm|1|C|smote}} et {{p:N50|lgbm|4|C|smote}} avec LightGBM (SMOTE meilleur),
  {{p:N50|mlp|1|C|smote}} et {{p:N50|mlp|4|C|smote}} avec le MLP (C meilleur). A et B n'apportent pas de gain
  cohérent : A − réel va de {{p:N50|lgbm|4|A|none}} à {{p:N50|mlp|4|A|none}}, et C − B vaut
  {{p:N50|lgbm|1|C|B}} à {{p:N50|mlp|4|C|B}}.
- **N = 200** — avec LightGBM, A et C gagnent sur le réel seul (A − réel : {{p:N200|lgbm|1|A|none}} et
  {{p:N200|lgbm|4|A|none}} ; C − réel : {{p:N200|lgbm|1|C|none}} et {{p:N200|lgbm|4|C|none}}), B fait comme A
  (B − A : {{p:N200|lgbm|1|B|A}} et {{p:N200|lgbm|4|B|A}}, non significatifs) et C bat SMOTE
  ({{p:N200|lgbm|1|C|smote}} et {{p:N200|lgbm|4|C|smote}}). Avec le MLP, aucune augmentation ne gagne nettement sur
  le réel seul (C − réel : {{p:N200|mlp|1|C|none}} et {{p:N200|mlp|4|C|none}}, non significatifs ; SMOTE − réel à
  r = 4 : {{p:N200|mlp|4|smote|none}}).

![Différences appariées](../results/figures/paired_diff.png)

Le tableau 6 localise le gain à N = 50 : il vient surtout de **DoS Slowhttptest** (rappel MLP :
{{r:N50|mlp|none|DoS Slowhttptest}} avec le réel seul, {{r:N50|mlp|smote|DoS Slowhttptest}} avec SMOTE,
{{r:N50|mlp|C|DoS Slowhttptest}} avec C, mais {{r:N50|mlp|A|DoS Slowhttptest}} avec A et
{{r:N50|mlp|B|DoS Slowhttptest}} avec B) et de PortScan ({{r:N50|mlp|none|PortScan}} →
{{r:N50|mlp|smote|PortScan}} avec SMOTE, {{r:N50|mlp|C|PortScan}} avec C). À N = 200 avec LightGBM, les gains
portent sur Web Attack et les DoS lents (F1 par classe dans `results/utility/main/summary.csv`).

{{table:t6_recall}}

### 5.4 Fidélité (Q3)

{{table:t7_fidelity}}

![Fidélité](../results/figures/fidelity.png)

Par rapport au réel jamais vu, C est nettement plus proche que A et B (N50 : KS {{f:heldout|N50|C|ks_rare}} contre
{{f:heldout|N50|A|ks_rare}} et {{f:heldout|N50|B|ks_rare}} ; W1 {{f:heldout|N50|C|w1_rare}} contre
{{f:heldout|N50|A|w1_rare}} et {{f:heldout|N50|B|w1_rare}} ; écart de corrélations
{{f:heldout|N50|C|corr_frob_rare|.2f}} contre {{f:heldout|N50|A|corr_frob_rare|.2f}} et
{{f:heldout|N50|B|corr_frob_rare|.2f}}), mais reste moins fidèle que SMOTE (KS {{f:heldout|N50|smote|ks_rare}}, W1
{{f:heldout|N50|smote|w1_rare}}) et loin du plancher réel ({{f:heldout|N50|real_reduced|ks_rare}} ;
{{f:heldout|N50|real_reduced|w1_rare}}). Surtout, **le discriminateur sépare parfaitement A, B et C du réel (AUC
{{f:heldout|N50|C|disc_auc}} à {{f:heldout|N200|A|disc_auc}})**, contre {{f:heldout|N50|smote|disc_auc}} à
{{f:heldout|N200|smote|disc_auc}} pour SMOTE et {{f:heldout|N200|real_reduced|disc_auc}} à
{{f:heldout|N50|real_reduced|disc_auc}} pour le plancher réel. La référence test donne le même classement, avec des
KS et W1 plus élevés pour toutes les données (glissement temporel : même le train réduit réel atteint une AUC de
{{f:test|N50|real_reduced|disc_auc}} à {{f:test|N200|real_reduced|disc_auc}} contre le test).

### 5.5 Plausibilité (Q2)

![Violations](../results/figures/violations.png)

Les égalités comptables sont violées sur ≈ {{f:heldout|N50|C|viol_after:rows_any[equality]|pct0}} % des lignes
synthétiques de A, B et C, avant comme après post-traitement. Pour les contraintes d'ordre, B (N50) est le seul à
réduire nettement les violations ({{f:heldout|N50|B|viol_before:rows_any[order]|.2f}} avant,
{{f:heldout|N50|B|viol_after:rows_any[order]|.2f}} après post-traitement, contre
{{f:heldout|N50|A|viol_before:rows_any[order]|.2f}} → {{f:heldout|N50|A|viol_after:rows_any[order]|.2f}} pour A) ; en
N200, le λ retenu est plus faible et B ne fait pas mieux que A ({{f:heldout|N200|B|viol_before:rows_any[order]|.2f}} →
{{f:heldout|N200|B|viol_after:rows_any[order]|.2f}}). C, bien que pénalisé avec le même λ, viole davantage les ordres
que B ({{f:heldout|N50|C|viol_before:rows_any[order]|.2f}} → {{f:heldout|N50|C|viol_after:rows_any[order]|.2f}} en
N50). **Une meilleure plausibilité d'ordre (B) ne s'accompagne d'aucun gain d'utilité ; la variante la plus utile (C)
est moins plausible que B.** Fait notable, le post-traitement *crée* des violations d'ordre pour SMOTE
({{f:heldout|N50|smote|viol_before:rows_any[order]|.2f}} → {{f:heldout|N50|smote|viol_after:rows_any[order]|.2f}} en
N50) : arrondir indépendamment des entiers interpolés casse des relations comme moyenne ≤ max.

### 5.6 Mémorisation (Q4)

{{table:t8_memorization}}

![DCR](../results/figures/dcr_ecdf.png)

Aucun générateur ne copie ses exemples : 0 doublon exact (train réduit, train complet, test) et 0 quasi-doublon
sous le seuil fixé sur la validation, contre {{m:N50|A|near_dup_rate_ref|.3f}} pour du réel jamais vu. La DCR médiane
de A et B est {{m:N50|A|dcr_ratio_median|.0f}} à {{m:N200|B|dcr_ratio_median|.0f}} fois celle du réel jamais vu, celle
de C {{m:N50|C|dcr_ratio_median|.1f}} à {{m:N200|C|dcr_ratio_median|.1f}} fois : les GAN produisent des lignes *hors*
de la variété réelle plutôt que des copies. SMOTE, à l'inverse, est plus proche du train que du réel frais (rapport
{{m:N200|smote|dcr_ratio_median}} à {{m:N50|smote|dcr_ratio_median}}), ce qui est attendu d'une interpolation.

**Grille des plus proches voisins** (`scripts/22_nn_grid.py`, r = 4, graine 0). Pour chaque classe rare et chaque
méthode, nous retenons la ligne synthétique la plus proche du train réduit (DCR minimale, figure ci-dessous) et une
ligne de DCR médiane (`results/memorization/nn_grid.csv`), chacune avec son plus proche voisin réel de même classe
(valeurs brutes dans `results/memorization/nn_pairs.csv`). Sur
{{count:results/memorization/nn_grid.csv|}} paires, {{count:results/memorization/nn_grid.csv|below_tau=True}} sont sous le seuil τ, et ce sont toutes des
minima SMOTE ({{count:results/memorization/nn_grid.csv|variant=smote;kind=min;below_tau=True}} sur {{count:results/memorization/nn_grid.csv|variant=smote;kind=min}}) :
l'interpolation entre deux voisins très proches donne une ligne quasi identique au train. Ce n'est pas une copie
systématique : sur l'ensemble des lignes, le taux de quasi-doublons de SMOTE ({{m:N50|smote|near_dup_rate_syn|.3f}}
en N50, {{m:N200|smote|near_dup_rate_syn|.3f}} en N200) reste du niveau de celui du réel jamais vu
({{m:N50|smote|near_dup_rate_ref|.3f}}). Aucune paire GAN n'approche le seuil : la paire la plus proche est à
{{agg:results/memorization/nn_grid.csv|regime=reduced_N50;variant=C;kind=min|dcr_over_tau|min|int}} fois τ pour C (N50) et à au moins
{{agg:results/memorization/nn_grid.csv|regime=reduced_N50;variant=B;kind=min|dcr_over_tau|min|int}} (B) et
{{agg:results/memorization/nn_grid.csv|regime=reduced_N50;variant=A;kind=min|dcr_over_tau|min|int}} (A) fois τ ; visuellement, les
lignes A et B diffèrent nettement de leur voisin, celles de C en restent proches sans le reproduire. La grille N200
(`results/figures/nn_grid_N200.png`) est qualitativement identique.

![Plus proches voisins, N50](../results/figures/nn_grid_N50.png)
Contrôle des partitions (`results/memorization/split_overlap.json`) : aucun identifiant commun ; une seule ligne du
test (BENIGN) est identique à une ligne du train sur les variables retenues (les deux diffèrent sur des variables
écartées), {{json:results/memorization/split_overlap.json|train∩test:features_only:round6|int}} à 6 décimales près.

### 5.7 Robustesse numérique de l'utilité (N50)

En préparant la soutenance, un MLP réentraîné sur « train N50 + C » ne redonnait pas exactement le F1 de la grille :
un changement de version de pandas avait modifié certaines valeurs au dernier bit. Nous avons donc mesuré la
sensibilité de l'utilité à une perturbation numériquement négligeable (`scripts/20_robustness.py`) : chaque
exécution avec augmentation est refaite (même classifieur, même graine) après décalage des **seules lignes
ajoutées** d'un ulp float32 vers le haut, puis vers le bas ; les lignes réelles ne changent pas. Cela représente
{{json:results/robustness/summary.json|n_runs_shifted|int}} réentraînements : en N50, les 4 méthodes × 2 ratios × 2 classifieurs × 3 graines ; en N200, r = 4
et une graine, à titre de contraste. L'analyse est faite a posteriori sur le test, sans aucune sélection.

**Amplitude.** En N50, le F1 macro d'une exécution varie jusqu'à {{json:results/robustness/summary.json|n50.lgbm.amp_run_max|.3f}} (LightGBM) et
{{json:results/robustness/summary.json|n50.mlp.amp_run_max|.3f}} (MLP), et la moyenne sur trois graines jusqu'à {{json:results/robustness/summary.json|n50.lgbm.amp_seedmean_max|.3f}} et
{{json:results/robustness/summary.json|n50.mlp.amp_seedmean_max|.3f}} : c'est l'ordre de grandeur des écarts entre méthodes. La variation passe surtout par
DoS Slowhttptest, dont le rappel varie jusqu'à {{json:results/robustness/summary.json|n50.mlp.amp_recall_slowhttptest_max|.2f}} (MLP) et
{{json:results/robustness/summary.json|n50.lgbm.amp_recall_slowhttptest_max|.2f}} (LightGBM) d'une version à l'autre : cette classe est à la frontière de
deux régimes de décision. En N200, l'amplitude par exécution reste de {{json:results/robustness/summary.json|n200.lgbm.amp_run_max|.3f}} (LightGBM) et
{{json:results/robustness/summary.json|n200.mlp.amp_run_max|.3f}} (MLP).

{{table:t9_robustness}}

**Stabilité des conclusions.** Pour chacune des {{json:results/robustness/summary.json|paired_n50.n|int}} comparaisons N50, nous recalculons la différence de
F1 moyen pour toutes les combinaisons de versions des deux méthodes (tableau 9). Seules {{json:results/robustness/summary.json|paired_n50.sign_stable|int}}
gardent leur signe : SMOTE − réel seul (MLP r = 1 et 4, LightGBM r = 4), C − réel seul et C − B avec le MLP
(r = 1 et 4). Sur les {{json:results/robustness/summary.json|paired_n50.significant_holm|int}} écarts significatifs après Holm,
{{json:results/robustness/summary.json|paired_n50.significant_but_unstable|int}} peuvent changer de signe. C'est le cas de toutes les comparaisons C − SMOTE
(par exemple de {{csv:results/robustness/paired_stability.csv|model=mlp;ratio=4;a=C;b=smote|diff_min|+.3f}} à {{csv:results/robustness/paired_stability.csv|model=mlp;ratio=4;a=C;b=smote|diff_max|+.3f}} avec
le MLP à r = 4), de C − réel seul avec LightGBM ({{csv:results/robustness/paired_stability.csv|model=lgbm;ratio=4;a=C;b=none|diff_min|+.3f}} à
{{csv:results/robustness/paired_stability.csv|model=lgbm;ratio=4;a=C;b=none|diff_max|+.3f}} à r = 4) et de tous les écarts impliquant A sans C.
Les intervalles bootstrap et la correction de Holm ne couvrent que l'aléa du test et des graines de classifieur, pas
cette instabilité. En N200, les gains LightGBM à r = 4 (A − réel seul {{p:N200|lgbm|4|A|none|f1_macro_diff|+.3f}},
C − réel seul {{p:N200|lgbm|4|C|none|f1_macro_diff|+.3f}}) dépassent l'amplitude mesurée ; ce résultat reste indicatif,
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
de λ incluait un taux de violation saturé ({{g:B_N50_l10|viol_rows_before|.1f}} pour tous les runs, à cause des
égalités) : la règle s'est réduite au F1 de validation. Une mesure graduée (taux de cellules violées) aurait été
plus informative ; nous la rapportons mais ne l'avons pas substituée a posteriori.

### 6.3 Des flux « utiles » mais détectables

Avec une AUC du discriminateur de {{f:heldout|N50|C|disc_auc}}, les lignes de C sont trivialement reconnaissables, et
pourtant elles aident autant que SMOTE à N = 50. L'utilité mesure ici surtout un effet de **rééquilibrage et de
régularisation** des frontières de décision dans les classes sous-représentées, pas une imitation fine des flux.
DoS Slowhttptest l'illustre : son rappel (MLP, N = 50) passe de {{r:N50|mlp|none|DoS Slowhttptest}} à
{{r:N50|mlp|smote|DoS Slowhttptest}} avec SMOTE et {{r:N50|mlp|C|DoS Slowhttptest}} avec C, alors qu'A et B, aussi
nombreux mais beaucoup moins fidèles, s'arrêtent à {{r:N50|mlp|A|DoS Slowhttptest}} et
{{r:N50|mlp|B|DoS Slowhttptest}}.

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

Avec 9 exemples par classe rare (N50), le F1 de validation ne varie que de {{g:C_N50_nobal|val_f1_macro}} à
{{g:B_N50_l10|val_f1_macro}} entre générateurs très différents ; la sélection repose donc surtout sur la fidélité de
validation. La validation PortScan est par ailleurs une seule minute dense (537 flux avant réduction).

## 7. Limites et menaces à la validité

- **Instabilité numérique en N50** (§5.7) : décaler d'un ulp les lignes ajoutées change le F1 macro d'une exécution
  jusqu'à {{json:results/robustness/summary.json|n50.mlp.amp_run_max|.3f}}. {{json:results/robustness/summary.json|paired_n50.significant_but_unstable|int}} des {{json:results/robustness/summary.json|paired_n50.significant_holm|int}} écarts N50
  significatifs après Holm n'ont pas un signe stable ; seules les conclusions de signe stable sont retenues. Le
  contraste N200 ne porte que sur une graine.
- **Une seule graine par générateur** : les IC bootstrap ne couvrent que l'aléa du test (et des 3 graines de
  classifieur), pas celui de l'entraînement du GAN ; des écarts de l'ordre de {{p:N50|mlp|4|C|smote|f1_macro_diff|.3f}}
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

{{table:t5_paired}}
