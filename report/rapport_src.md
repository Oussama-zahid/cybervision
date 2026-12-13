---
title: CyberVision Gen
subtitle: "Génération de flux d'intrusion rares par WGAN-GP conditionnel sur CIC-IDS2017 : utilité, fidélité, plausibilité et mémorisation"
kind: Rapport de projet
fiche: Fiche 11
authors: [ZAHID Oussama, ZITOUNI Ayoub, KELLAL Saad]
by_label: "Réalisé par :"
sup_label: "Encadré par :"
supervisor: "Mme Oumayma OUEDRHIRI"
year: Année universitaire 2026-2027
running: CyberVision Gen — Rapport de projet
logo: report/assets/emsi_logo.jpg
creator: ZAHID Oussama, ZITOUNI Ayoub, KELLAL Saad
---
::: cover
::: section front

# Remerciements {-}

Nous remercions notre encadrante, Mme Oumayma Ouedrhiri, pour le sujet proposé, pour sa disponibilité et pour les remarques qui nous ont
poussés à être plus exigeants sur le protocole, en particulier sur la séparation stricte entre validation et test.

Nous remercions également l'EMSI pour le cadre de travail et les ressources mises à notre disposition, ainsi que
l'Institut canadien pour la cybersécurité (Université du Nouveau-Brunswick), qui met librement à disposition le jeu
de données CIC-IDS2017 sur lequel repose tout ce travail.

Enfin, merci à nos familles et à nos camarades de promotion pour leur soutien et pour les nombreuses discussions
qui ont accompagné ce projet.

# Résumé {-}

Les systèmes de détection d'intrusion apprennent mal les attaques rares : dans CIC-IDS2017, certaines classes ne
comptent que quelques centaines de flux face à des millions de flux bénins. Ce projet étudie si des flux synthétiques
produits par un WGAN-GP conditionnel peuvent compenser ce manque lorsqu'on ne dispose que de N = 50 ou N = 200
exemples par classe rare. Nous comparons, à quantité ajoutée égale, l'absence d'augmentation, SMOTE et trois
générateurs : (A) un WGAN-GP conditionnel standard, (B) le même avec une pénalité de plausibilité différentiable
construite sur un catalogue de {{count:results/constraints_catalog.csv|kept=True}} contraintes vérifiées sur le réel,
et (C) B avec un tirage équilibré des classes et une tête auxiliaire de type AC-GAN. La partition est temporelle et
figée, et toutes les sélections (checkpoint, λ) sont faites sur la validation.

Sur le test réel, A et B n'apportent pas de gain robuste à N = 50. C améliore le F1 macro de
{{p:N50|lgbm|4|C|none|f1_macro_diff|+.3f}} (LightGBM) à {{p:N50|mlp|4|C|none|f1_macro_diff|+.3f}} (MLP) par rapport
au réel seul, et l'ablation montre que ce gain vient du tirage équilibré, pas de la tête auxiliaire. Une perturbation
d'un ulp des seules lignes ajoutées montre cependant que seuls
{{json:results/robustness/summary.json|paired_n50.sign_stable|int}} des
{{json:results/robustness/summary.json|paired_n50.n|int}} écarts appariés à N = 50 gardent leur signe : le gain de C
n'est robuste qu'avec le MLP, et le signe de l'écart entre C et SMOTE n'est pas établi. Aucun générateur ne produit
des flux indiscernables du réel (AUC d'un discriminateur de {{f:heldout|N50|C|disc_auc}} à
{{f:heldout|N200|A|disc_auc}}), les égalités comptables restent violées, et aucun GAN ne mémorise ses exemples.

{.keywords} **Mots-clés :** détection d'intrusion, CIC-IDS2017, données tabulaires synthétiques, WGAN-GP
conditionnel, classes rares, augmentation de données, contraintes de plausibilité, mémorisation (DCR), partition
temporelle.

# Abstract {-}

::: lang en
Intrusion detection systems struggle with rare attacks: in CIC-IDS2017, some classes contain only a few hundred
flows against millions of benign ones. This project asks whether synthetic flows produced by a conditional WGAN-GP
can make up for this shortage when only N = 50 or N = 200 examples per rare class are available. At equal added
quantity, we compare no augmentation, SMOTE and three generators: (A) a standard conditional WGAN-GP, (B) the same
model with a differentiable plausibility penalty built from a catalogue of
{{count:results/constraints_catalog.csv|kept=True}} constraints checked on real data, and (C) B with class-balanced
sampling and an AC-GAN auxiliary head. The split is temporal and frozen, and every selection (checkpoint, λ) is made
on the validation set.

On the real test set, A and B bring no robust gain at N = 50. C improves macro F1 by
{{p:N50|lgbm|4|C|none|f1_macro_diff|+.3f}} (LightGBM) to {{p:N50|mlp|4|C|none|f1_macro_diff|+.3f}} (MLP) over real
data alone, and the ablation shows that this gain comes from balanced sampling, not from the auxiliary head. A
one-ulp perturbation of the added rows, however, shows that only
{{json:results/robustness/summary.json|paired_n50.sign_stable|int}} of the
{{json:results/robustness/summary.json|paired_n50.n|int}} paired differences at N = 50 keep their sign: the gain of C
is robust only with the MLP, and the sign of the difference between C and SMOTE is not established. No generator
produces flows that are indistinguishable from real ones (discriminator AUC from {{f:heldout|N50|C|disc_auc}} to
{{f:heldout|N200|A|disc_auc}}), accounting equalities remain violated, and no GAN memorizes its training examples.

{.keywords} **Keywords:** intrusion detection, CIC-IDS2017, synthetic tabular data, conditional WGAN-GP, rare
classes, data augmentation, plausibility constraints, memorization (DCR), temporal split.
::: lang fr

# Glossaire {-}

| Sigle ou terme | Signification |
|---|---|
| AC-GAN | *Auxiliary Classifier GAN* : GAN dont le discriminateur prédit aussi la classe |
| AUC | Aire sous la courbe ROC ; ici, capacité d'un discriminateur à séparer réel et synthétique (0,5 = indiscernable) |
| CIC-IDS2017 | Jeu de données de détection d'intrusion de l'Institut canadien pour la cybersécurité |
| CICFlowMeter | Outil qui agrège les paquets en flux bidirectionnels et calcule leurs caractéristiques |
| DCR | *Distance to Closest Record* : distance d'une ligne synthétique à la ligne réelle la plus proche |
| F1 macro | Moyenne non pondérée des F1 par classe (les classes rares pèsent autant que BENIGN) |
| GAN | *Generative Adversarial Network* : réseau génératif antagoniste |
| GP | *Gradient Penalty* : pénalité sur la norme du gradient du critique |
| IC | Intervalle de confiance (ici à 95 %, par bootstrap) |
| KS | Statistique de Kolmogorov-Smirnov entre deux distributions marginales |
| LightGBM | Bibliothèque de *gradient boosting* d'arbres de décision |
| MLP | Perceptron multicouche |
| PP | Post-traitement commun appliqué à toutes les données synthétiques |
| SMOTE | *Synthetic Minority Over-sampling Technique* : sur-échantillonnage par interpolation |
| ulp | *Unit in the last place* : écart entre un flottant et son voisin immédiat |
| W1 | Distance de Wasserstein d'ordre 1 entre deux distributions marginales |
| WGAN-GP | GAN de Wasserstein avec pénalité de gradient |

::: toc
::: lof
::: lot
::: section main

# Introduction générale {-}

La détection d'intrusion par apprentissage automatique se heurte à un problème très concret : les attaques qui
nous intéressent le plus sont souvent les plus rares. Dans CIC-IDS2017 [1], le jeu de données que nous utilisons,
les flux bénins se comptent en millions alors que des attaques comme Bot ou les attaques web n'en représentent que
quelques milliers, voire quelques centaines après nettoyage. Un classifieur entraîné sur de telles données apprend
très bien le trafic normal et beaucoup moins bien ce qui compte.

L'augmentation de données est la réponse classique à ce déséquilibre. On peut interpoler entre exemples existants,
comme le fait SMOTE [3], ou apprendre un modèle génératif capable de produire de nouveaux exemples, par exemple un
réseau antagoniste génératif (GAN) [4]. La deuxième voie est séduisante, mais un flux réseau n'est pas une image :
c'est une ligne de tableau dont les colonnes obéissent à des règles strictes. Les compteurs de paquets sont entiers,
une moyenne ne peut pas dépasser un maximum, et un débit doit être égal au nombre d'octets divisé par la durée. Un
générateur peut donc produire des lignes qui aident un classifieur sans être physiquement plausibles, ou l'inverse.

**Problématique.** La fiche 11 nous demande de construire un générateur de flux d'intrusion, « CyberVision Gen »,
et de l'évaluer honnêtement. Nous formulons la question ainsi : *dans un régime où l'on ne dispose que de 50 ou 200
exemples par classe rare, des flux synthétiques produits par un GAN conditionnel améliorent-ils la détection de ces
classes sur un test réel, mieux que SMOTE, et à quel prix en plausibilité et en confidentialité ?* Nous la
découpons en quatre sous-questions :

- **Q1 (utilité)** : l'ajout de flux synthétiques améliore-t-il la détection des classes rares sur un test réel
  temporellement disjoint, par rapport au réel seul et à SMOTE ?
- **Q2 (plausibilité)** : une pénalité différentiable fondée sur un catalogue de contraintes réduit-elle les
  violations, et cela se traduit-il en utilité ?
- **Q3 (conditionnement)** : un conditionnement renforcé améliore-t-il la fidélité par classe, et quel ingrédient en
  est responsable ?
- **Q4 (risques)** : les générateurs mémorisent-ils les quelques exemples d'entraînement ?

**Données.** Nous partons des 8 fichiers CSV de CIC-IDS2017, soit 2 830 743 flux décrits par 85 colonnes.
Après nettoyage, il reste 11 classes, dont 8 classes d'attaque que nous rendons artificiellement rares (50 ou 200
exemples d'entraînement) pour simuler le cas difficile. La partition entre entraînement, validation et test est
temporelle et figée dès le premier jour.

**Modèle retenu.** Notre générateur est un WGAN-GP conditionnel [6, 7] à base de perceptrons multicouches, décliné
en trois variantes : A (standard), B (avec pénalité de plausibilité) et C (B avec un conditionnement renforcé
inspiré de CTGAN [9] et de l'AC-GAN [8]). Les trois variantes partagent la même architecture et le même budget
d'entraînement.

**Contributions.** (i) Une pénalité de plausibilité différentiable, calculée dans l'espace brut des variables à
partir d'un catalogue de contraintes vérifiées sur le réel ; (ii) un benchmark de cinq méthodes dans des conditions
identiques (réel seul, SMOTE, A, B, C) qui mesure à la fois l'utilité, la fidélité, la plausibilité et la
mémorisation ; (iii) une ablation qui isole l'ingrédient responsable du gain de C ; (iv) une étude de robustesse
numérique qui montre quelles conclusions survivent à une perturbation d'un ulp.

**Organisation du rapport.** Le chapitre [[sec:sota]] présente l'état de l'art. Le chapitre [[sec:method]] décrit
l'approche proposée et l'architecture du générateur. Le chapitre [[sec:exp]] détaille les données, les
prétraitements, l'environnement et les hyperparamètres. Le chapitre [[sec:bench]] présente le benchmark, et le
chapitre [[sec:disc]] discute les résultats et leurs limites.

# État de l'art {#sec:sota}

Ce chapitre présente les cinq travaux sur lesquels notre approche s'appuie le plus directement : le jeu de données
lui-même et sa critique, SMOTE comme référence d'augmentation, le passage des GAN aux WGAN-GP, les GAN conditionnels
de type AC-GAN, et CTGAN pour les données tabulaires. Pour chacun, nous résumons l'idée, ce que nous en reprenons et
ses limites dans notre contexte.

## CIC-IDS2017 et ses défauts connus

**Le travail.** Sharafaldin, Lashkari et Ghorbani [1] ont construit CIC-IDS2017 pour remplacer des jeux de données
plus anciens jugés peu réalistes. Ils ont joué, sur un banc d'essai, une semaine de trafic avec des profils
d'utilisateurs bénins et une série d'attaques réparties sur les jours ouvrés : force brute FTP et SSH, plusieurs
dénis de service, Heartbleed, attaques web, infiltration, botnet, DDoS et balayage de ports. Les captures sont
transformées en flux bidirectionnels par CICFlowMeter, qui calcule pour chaque flux des dizaines de statistiques
(durées, nombres de paquets et d'octets dans chaque sens, longueurs, temps inter-arrivées, drapeaux TCP).

**La critique.** Engelen, Rimmer et Joosen [2] ont réexaminé ce jeu de données en détail. Ils ont montré que
CICFlowMeter construit mal certains flux, en particulier autour de la fin des connexions TCP, et que des flux sont
mal étiquetés, par exemple des tentatives d'attaque qui n'ont rien produit mais qui portent quand même l'étiquette
de l'attaque. Ils proposent une version corrigée de l'outil et des données.

**Ce que nous en retenons.** Nous utilisons les fichiers d'origine, parce que ce sont ceux de la fiche, mais en
tenant compte de cette critique : nous écartons les contraintes que le réel lui-même viole (artefacts de
CICFlowMeter, section [[sec:pretraitement]]), et nous interprétons l'échec complet sur la classe Bot à la lumière de
ces problèmes d'étiquetage (section [[sec:echecs]]).

## SMOTE : sur-échantillonnage par interpolation

**Le travail.** Chawla et al. [3] proposent de créer des exemples minoritaires artificiels plutôt que de dupliquer
les exemples existants. Pour un exemple minoritaire, on choisit l'un de ses k plus proches voisins de la même classe
et l'on crée un point au hasard sur le segment qui les relie. Les auteurs combinent cette idée avec un
sous-échantillonnage de la classe majoritaire et montrent qu'elle améliore le compromis entre détection de la
minorité et fausses alarmes sur plusieurs jeux de données.

**Ce que nous en retenons.** SMOTE ne demande aucun entraînement et n'a qu'un paramètre (k). C'est la référence
naturelle : un générateur appris n'a d'intérêt que s'il fait mieux que lui, ou s'il apporte une propriété qu'il n'a
pas. Nous l'appliquons classe rare par classe rare, avec k = 5 et exactement la même quantité ajoutée que les GAN.

**Limites.** Par construction, SMOTE reste dans l'enveloppe des exemples d'entraînement : il ne crée pas de mode
nouveau et peut produire des points presque identiques au train quand deux voisins sont très proches. Il ignore
aussi les règles entre colonnes : interpoler deux flux puis arrondir leurs compteurs peut casser une relation comme
« moyenne ≤ maximum ».

## Des GAN aux WGAN-GP

**Les GAN.** Goodfellow et al. [4] opposent deux réseaux : un générateur G qui transforme un bruit aléatoire en
exemple, et un discriminateur D qui apprend à distinguer les vrais exemples des faux. Mirza et Osindero [5] ont
ensuite proposé de fournir une information auxiliaire, typiquement l'étiquette de classe, aux deux réseaux : c'est
le GAN conditionnel, qui permet de demander au générateur un exemple d'une classe donnée. C'est exactement ce dont
nous avons besoin pour produire des flux d'une attaque précise.

**Le WGAN.** L'entraînement d'un GAN classique est instable, notamment parce que la divergence de Jensen-Shannon
qu'il minimise implicitement fournit de mauvais gradients quand les distributions réelle et générée se recouvrent
peu. Arjovsky, Chintala et Bottou [6] proposent de minimiser à la place la distance de Wasserstein, estimée par un
« critique » qui doit être 1-lipschitzien ; dans leur version, cette contrainte est imposée en écrêtant les poids du
critique.

**Le WGAN-GP.** Gulrajani et al. [7] montrent que l'écrêtage des poids sous-exploite la capacité du critique et peut
faire exploser ou disparaître les gradients. Ils le remplacent par une pénalité qui pousse la norme du gradient du
critique vers 1 sur des points interpolés entre réel et faux. Ils recommandent aussi de ne pas utiliser de
normalisation par lot dans le critique, puisque la pénalité porte sur chaque exemple séparément.

**Ce que nous en retenons.** Notre variante A est un WGAN-GP conditionnel qui suit ces recommandations : poids de
pénalité 10, 5 pas de critique par pas de générateur, pas de normalisation par lot dans le critique.

## AC-GAN : renforcer le conditionnement

**Le travail.** Odena, Olah et Shlens [8] ajoutent au discriminateur une seconde sortie qui prédit la classe de
l'exemple. Le discriminateur apprend à classer correctement les vrais exemples, et le générateur est récompensé
quand ses exemples sont reconnus comme appartenant à la classe demandée. Sur des images, cette tête auxiliaire
améliore nettement la qualité et la cohérence de classe des échantillons générés.

**Ce que nous en retenons.** Avec 50 exemples par classe rare, nous craignions que le générateur produise des flux
« moyens » qui ne ressemblent à aucune classe en particulier. La tête auxiliaire est l'un des deux ingrédients de
notre variante C. Dans notre implémentation, c'est un petit réseau distinct, entraîné sur les seules lignes réelles.

**Limites.** Un générateur récompensé par un classifieur peut privilégier les exemples faciles à classer, au
détriment de la diversité. Notre ablation (section [[sec:ablation]]) montre d'ailleurs que cette tête n'apporte rien
dans notre cas.

## CTGAN : les GAN pour les données tabulaires

**Le travail.** Xu et al. [9] adaptent les GAN aux tables mêlant variables continues et catégorielles. Deux idées
nous concernent : une normalisation propre à chaque mode des variables continues multimodales, et un
**échantillonnage conditionnel à l'entraînement** (*training-by-sampling*) qui tire d'abord une modalité, puis une
ligne qui la porte, afin que les modalités rares soient vues aussi souvent que les autres. Les auteurs comparent
leur modèle à des réseaux bayésiens et à d'autres GAN tabulaires sur des données simulées et réelles.

**Ce que nous en retenons.** Le tirage équilibré des classes de notre variante C applique l'idée du
*training-by-sampling* à l'étiquette d'attaque : chaque lot tire d'abord une classe uniformément, puis une ligne de
cette classe. Pour l'évaluation de la confidentialité, nous reprenons la distance au plus proche enregistrement
réel (DCR), utilisée notamment par table-GAN [10].

**Limites.** CTGAN ne connaît pas les relations entre colonnes : rien n'empêche une moyenne de dépasser un maximum.
C'est précisément ce manque que notre variante B tente de combler.

## Synthèse et positionnement

Table: Synthèse des travaux connexes et de ce que nous en reprenons {#tab:sota}
| Travail | Idée principale | Ce que nous reprenons | Limite pour notre cas |
|---|---|---|---|
| CIC-IDS2017 [1], Engelen et al. [2] | Jeu de données réaliste ; critique de la construction des flux et de l'étiquetage | Données d'origine ; contraintes vérifiées sur le réel | Artefacts de CICFlowMeter, étiquettes douteuses (Bot) |
| SMOTE [3] | Interpolation entre voisins de même classe | Référence d'augmentation à quantité égale | Aucun mode nouveau ; ignore les règles entre colonnes |
| GAN conditionnel [4, 5], WGAN-GP [6, 7] | Génération conditionnée par la classe ; distance de Wasserstein et pénalité de gradient | Architecture et perte de la variante A | Aucune garantie de plausibilité |
| AC-GAN [8] | Tête auxiliaire qui prédit la classe | Ingrédient (ii) de la variante C | Risque de perte de diversité |
| CTGAN [9], table-GAN [10] | GAN tabulaire, échantillonnage conditionnel ; DCR | Tirage équilibré (ingrédient (i) de C) ; DCR | Ignore les contraintes entre colonnes |

Par rapport à ces travaux, notre projet (i) ajoute une pénalité de plausibilité différentiable dérivée d'un
catalogue de contraintes vérifiées sur le réel, (ii) évalue utilité, fidélité, plausibilité et mémorisation sur une
partition temporelle figée, avec très peu d'exemples par classe rare et toutes les sélections faites sur la
validation, et (iii) isole par ablation l'ingrédient responsable du gain de la variante C.

# Approche proposée {#sec:method}

## Vue d'ensemble

La figure [[fig:pipeline]] résume la chaîne complète. Les flux de CIC-IDS2017 sont nettoyés puis partitionnés dans le
temps ; les classes rares du train sont réduites à N = 50 ou N = 200 exemples ; les variables sont transformées et
standardisées. Le générateur (A, B ou C) est entraîné sur ce train réduit, son meilleur instantané est choisi sur la
validation, puis ses sorties passent par un post-traitement commun avant d'être ajoutées au train réduit. SMOTE suit
le même chemin sans entraînement ni sélection. Toutes les données ajoutées sont enfin évaluées de la même façon :
utilité sur le test réel, fidélité, plausibilité et mémorisation.

![Chaîne complète de CyberVision Gen : entrées, blocs et sorties](results/figures/architecture_pipeline.png){width=6.3 key=fig:pipeline}

## Représentation des flux

Sur {{count:results/feature_selection.csv|}} variables candidates, nous en retenons
{{count:results/feature_selection.csv|status=retenue}} (`results/feature_selection.csv`) :
{{count:results/feature_selection.csv|raison^=constante}} sont constantes et
{{count:results/feature_selection.csv|raison^=redondante}} sont redondantes (corrélation de Spearman ≥ 0,99 en valeur
absolue), les variables utilisées par les contraintes étant protégées de cet élagage. Les
{{count:results/feature_selection.csv|log1p=True}} variables à queue lourde passent par `log1p` (avec un décalage pour
la valeur sentinelle −1 de `Init_Win_bytes_*`), puis toutes les variables sont standardisées. Les paramètres de ces
transformations sont ajustés sur le train réduit N = 50 seulement, et l'inverse est exact et testé.

Comme le demande la fiche, chaque flux peut aussi être vu comme une matrice 8×8 : les variables sont rangées ligne par
ligne et les 11 cases restantes sont des cases de remplissage masquées. Les générateurs présentés ici travaillent
sur le vecteur (perceptrons multicouches) ; la matrice sert à la visualisation des flux réels et synthétiques. La
variante convolutive prévue sur la matrice n'a pas été réalisée faute de temps (section [[sec:limites]]).

## WGAN-GP conditionnel (variante A)

La figure [[fig:gan]] détaille l'architecture. Le générateur G reçoit un bruit z de dimension 64 et l'embedding (de
dimension 16) de la classe demandée ; trois couches cachées de 256 neurones avec activation LeakyReLU produisent un
vecteur de variables normalisées. Le critique D reçoit un flux, réel ou synthétique, concaténé à son propre embedding
de classe, et produit un score réel, sans normalisation par lot.

![Architecture du WGAN-GP conditionnel et ajouts des variantes B et C (en pointillés)](results/figures/architecture_gan.png){width=6.3 key=fig:gan}

Le critique minimise la perte de Wasserstein pénalisée [7] :

$$ L~D~ = 𝔼[D(x̃, y)] − 𝔼[D(x, y)] + λ~GP~ 𝔼[(‖∇~x̂~ D(x̂, y)‖~2~ − 1)^2^] $$ {#eq:critic}

où x est un flux réel de classe y, x̃ = G(z, y) un flux généré de la même classe, et x̂ = εx + (1 − ε)x̃ un point
interpolé avec ε tiré uniformément dans [0, 1]. Le générateur minimise :

$$ L~G~ = −𝔼[D(G(z, y), y)] $$ {#eq:gen}

Nous faisons 5 pas de critique par pas de générateur, avec λ~GP~ = 10, l'optimiseur Adam et un écrêtage de la
norme des gradients (tableau [[tab:hgan]]). Le générateur est entraîné sur tout le train réduit, c'est-à-dire sur les
11 classes, mais seules les classes rares sont générées pour l'augmentation.

## Pénalité de plausibilité (variante B)

Le catalogue de contraintes (section [[sec:pretraitement]]) décrit ce qu'un flux réel respecte toujours. Pour s'en
servir pendant l'entraînement, nous ramenons les sorties du générateur dans l'espace brut des variables grâce à une
inverse différentiable de la transformation (déstandardisation puis exponentielle), écrite en PyTorch. Chaque
contrainte non entière k donne alors un résidu r~k~ = ReLU(g~k~(x)) qui vaut zéro quand elle est respectée,
normalisé par l'écart-type de la variable ou, pour les ordres et les égalités, par |gauche| + |droite| + 1. La perte
du générateur devient :

$$ L~G~^B^ = −𝔼[D(G(z, y), y)] + λ · 𝔼[ moyenne~k~ r~k~(G(z, y)) ] $$ {#eq:plaus}

Le poids λ est choisi dans la grille {0,1 ; 1 ; 10} sur la validation, par une règle écrite avant de voir les
résultats (`configs/gan/sweep_B.yaml`) : meilleur rang moyen (Borda) sur le F1 macro de validation, la fidélité de
validation et le taux de violation avant post-traitement, avec départage par le F1 de validation.

## Conditionnement renforcé (variante C)

C reprend B avec le λ retenu et ajoute deux ingrédients :

1. un **tirage équilibré des classes** : chaque lot tire d'abord une classe uniformément, puis une ligne de cette
   classe, si bien que le critique voit autant d'exemples de chaque classe rare que de BENIGN ;
2. une **tête auxiliaire de type AC-GAN** : un classifieur distinct (perceptron multicouche), entraîné sur les seules
   lignes réelles du train réduit ; sa perte d'entropie croisée sur les flux générés est ajoutée à celle du
   générateur avec un poids de 1, fixé a priori.

Cette tête n'a rien à voir avec les classifieurs d'évaluation du chapitre [[sec:bench]]. Pour savoir lequel des deux
ingrédients compte, nous entraînons aussi deux ablations à N = 50 : C sans tête auxiliaire, et C sans tirage
équilibré.

## Post-traitement commun

Toutes les données synthétiques, y compris celles de SMOTE, passent par le même post-traitement
(`src/eval/postprocess.py`). Il est volontairement minimal pour que l'effet de B reste mesurable : arrondi des
variables entières, écrêtage à la borne inférieure physique, variables binaires dans {0, 1}, « zéro exact » pour
17 variables décimales qui ont une masse en zéro (`results/zero_snap_thresholds.csv`), et modalité la plus proche
pour `Protocol`. Aucune contrainte d'ordre ou d'égalité n'est réparée ; les violations sont mesurées avant et après.

## Sélection du checkpoint sur la validation

Chaque entraînement enregistre 20 instantanés, un tous les 1 000 pas. Pour chacun, nous générons 4 fois plus de
lignes que le nombre d'exemples réels de chaque classe rare, puis nous calculons (i) le F1 macro de validation d'une
forêt aléatoire entraînée sur train réduit + synthétique et (ii) une fidélité de validation, moyenne de KS et de W1
sur les classes rares. L'instantané de meilleur rang moyen est retenu (`src/eval/selection.py`). **Le test n'intervient
à aucun moment** : ni dans l'entraînement, ni dans le choix de l'instantané, ni dans celui de λ. Il n'a même pas été
envoyé sur Kaggle.

# Expérimentation {#sec:exp}

## Jeu de données

Nous utilisons les 8 fichiers CSV « TrafficLabelling » de CIC-IDS2017, soit 2 830 743 flux et 85 colonnes
(`results/data_audit.md`). Le tableau [[tab:data]] donne les effectifs par classe à chaque étape. La distribution est
extrêmement déséquilibrée : même après sous-échantillonnage, BENIGN compte 200 000 flux, DoS Hulk et DDoS 30 000
chacun, alors que les huit classes que nous traitons comme rares vont de 1 413 flux (Bot) à 10 281 flux
(DoS GoldenEye) après nettoyage. Infiltration (36 flux) et Heartbleed (11 flux) sont écartées : elles sont trop
rares pour fournir à la fois 50 exemples d'entraînement, une validation et un test.

::: table data key=tab:data size=8

Dans le régime « peu de données », chaque classe rare (DoS GoldenEye, FTP-Patator, DoS slowloris, DoS Slowhttptest,
SSH-Patator, PortScan, Bot, Web Attack) est réduite à N = 200 (régime N200) ou N = 50 (régime N50) exemples
d'entraînement, tirés par une permutation fixe, de sorte que le train N50 est inclus dans le train N200. Les classes
majoritaires sont conservées entières. La validation est réduite au prorata (36 et 9 exemples par classe rare).

## Prétraitement {#sec:pretraitement}

**Nettoyage** (`scripts/03_clean_split.py`). Nous regroupons les trois attaques web en une classe « Web Attack »,
écartons Infiltration et Heartbleed, puis supprimons dans l'ordre : les lignes non finies (`Flow Duration = 0`), les
valeurs négatives impossibles (la valeur −1 de `Init_Win_bytes_*`, qui signifie « non observé », est conservée), les
conflits d'étiquettes (mêmes variables, étiquettes différentes) et les doublons sur variables + étiquette, en gardant
la première occurrence chronologique. Ce dédoublonnage est très fort pour PortScan, qui passe de 158 930 à 1 850 flux.
Enfin, BENIGN est sous-échantillonné à 200 000 flux, DoS Hulk et DDoS à 30 000, pour que les expériences restent
faisables sur nos machines.

**Partition temporelle figée.** Découper au hasard des flux corrélés dans le temps ferait fuiter de l'information
entre entraînement et test. Nous coupons donc chaque fenêtre (fichier, classe) sur une frontière de minute : les
30 % finaux forment le test, le reste le train, et la validation est la dernière tranche de 15 % du train. Les
fractions obtenues sont 0,594 / 0,108 / 0,297 (`results/cleaning_report.md`). Les index des lignes et leurs
empreintes SHA256 sont figés dans `data/splits/manifest.json`.

**Catalogue de contraintes.** Nous avons écrit {{count:results/constraints_catalog.csv|}} contraintes candidates
(`configs/constraints.yaml`), résumées dans le tableau [[tab:constraints]]. Une contrainte est conservée si le réel la
respecte à au moins 0,999 globalement et à au moins 0,99 dans chaque classe :
{{count:results/constraints_catalog.csv|kept=True}} sont conservées. Trois contraintes d'ordre sont rejetées parce que
le réel les viole (`Flow IAT Max`, `Fwd IAT Total` et `Bwd IAT Total ≤ Flow Duration`, avec des taux de respect
minimaux par classe de
{{csv:results/constraints_catalog.csv|constraint=Flow IAT Max <= Flow Duration|min_class_rate|.2f}},
{{csv:results/constraints_catalog.csv|constraint=Fwd IAT Total <= Flow Duration|min_class_rate|.2f}} et
{{csv:results/constraints_catalog.csv|constraint=Bwd IAT Total <= Flow Duration|min_class_rate|.2f}}) : c'est un
artefact connu de CICFlowMeter [2].

::: table constraints key=tab:constraints

## Environnement matériel et logiciel

Le tableau [[tab:env]] décrit l'environnement. Le régime N = 50 a été entraîné sur le GPU local et le régime N = 200
sur un GPU Tesla T4 de Kaggle, dans un notebook privé auquel seules les données d'entraînement et de validation
étaient envoyées. Les grilles d'utilité (classifieurs) ont tourné sur le CPU local. Le tableau [[tab:compute]] donne
les temps de calcul ; nous rapportons le temps d'entraînement *actif*, car la mise en veille du portable gonflait le
temps mesuré à l'horloge.

::: table env key=tab:env

::: table compute key=tab:compute

## Hyperparamètres

Les hyperparamètres des générateurs (tableau [[tab:hgan]]) sont identiques pour A, B et C ; seuls changent la
pénalité (B, C), le tirage des lignes et la tête auxiliaire (C). Les classifieurs d'évaluation (tableau [[tab:hclf]])
reprennent les réglages fixés au premier jour pour les baselines, avant tout entraînement de générateur. La seule
modification de LightGBM (`min_sum_hessian_in_leaf` et `reg_lambda`) a été faite pour corriger une divergence
constatée sur le train ; nous revenons sur ce point dans les déclarations.

::: table hparams_gan key=tab:hgan

::: table hparams_clf key=tab:hclf

## Protocole d'évaluation

- **Utilité.** LightGBM et MLP sont entraînés sur le train réduit, avec ou sans ajout, pour 3 graines. Nous mesurons
  le F1 macro sur les 11 classes et le rappel macro des classes rares sur le test réel. Chaque graine de classifieur
  utilise un échantillon synthétique différent, mais chaque générateur n'est entraîné qu'une fois. Les intervalles à
  95 % sont obtenus par bootstrap percentile [12] (1 000 rééchantillons du test). Les comparaisons
  pré-spécifiées (`configs/utility.yaml`) sont C − réel seul, C − SMOTE, C − B, B − A, A − réel seul et SMOTE − réel
  seul ; elles utilisent un bootstrap apparié et une correction de Holm [11] sur les
  {{count:results/utility/main/paired.csv|}} tests de F1 macro.
- **Fidélité** (r = 1, 3 graines). KS et W1 moyens, par variable puis par classe rare, dans l'espace normalisé ;
  écart entre matrices de corrélation (norme de Frobenius) ; AUC d'un discriminateur LightGBM entraîné à séparer réel
  et synthétique en validation croisée. La référence principale est formée des lignes rares du train temporel qui
  ne font pas partie des sous-ensembles réduits : du « réel jamais vu », de la même période, qu'aucun générateur n'a
  vu. Le plancher est le train réduit lui-même comparé à cette référence.
- **Plausibilité.** Part des lignes violant au moins une contrainte d'ordre ou d'égalité, avant et après
  post-traitement.
- **Mémorisation** (r = 4, 3 graines). DCR de chaque ligne synthétique (distance euclidienne, dans l'espace
  normalisé, à la plus proche ligne du train réduit de la même classe), comparée à la DCR de lignes réelles jamais
  vues ; seuil de quasi-doublon τ égal au quantile 5 % des DCR des lignes rares de validation ; doublons exacts par
  rapport au train réduit, au train complet et au test.

# Benchmark {#sec:bench}

## Méthodes comparées et conditions

Nous comparons cinq méthodes d'augmentation : le **réel seul** (aucun ajout), **SMOTE**, et les trois variantes du
WGAN-GP conditionnel **A**, **B** et **C**. Les conditions sont strictement les mêmes pour toutes : même partition
figée, même train réduit, même quantité ajoutée (r fois le nombre d'exemples réels de chaque classe rare, r ∈ {1, 4}),
même post-traitement, mêmes classifieurs avec les mêmes hyperparamètres et les mêmes graines. Les trois GAN ont le
même budget d'entraînement : même architecture, 20 000 itérations, lots de 512. Les temps diffèrent parce que la
pénalité de B et la tête de C coûtent du calcul à chaque pas, et parce que les deux régimes n'ont pas tourné sur la
même machine.

Avant les GAN, le tableau [[tab:baselines]] situe les trois classifieurs dans les deux régimes. À N = 50, SMOTE
améliore nettement tous les classifieurs (MLP : de {{u:N50|mlp|none|0}} à {{u:N50|mlp|smote|4}} avec r = 4, IC
disjoints). À N = 200, son apport est nul ou négatif (MLP r = 4 : {{u:N200|mlp|smote|4}} contre
{{u:N200|mlp|none|0}}). La classe Bot a un rappel nul pour tous les modèles (section [[sec:echecs]]), ce qui plafonne
le F1 macro. Nous gardons LightGBM et le MLP pour la suite, deux familles de modèles très différentes.

::: table baselines key=tab:baselines

Le tableau [[tab:bench]] rassemble les principaux indicateurs des cinq méthodes. Les sections suivantes les détaillent
un par un.

::: table bench key=tab:bench size=7.5

## Générateurs retenus et ablation de C {#sec:ablation}

Le tableau [[tab:gan]] donne, pour chaque entraînement, l'instantané retenu et ses métriques de validation. Le choix
de λ donne λ = {{json:results/gan/lambda_choice.json|reduced_N50.lambda|g}} en N50 et
λ = {{json:results/gan/lambda_choice.json|reduced_N200.lambda|g}} en N200. En N50, les trois valeurs de λ sont à
égalité de rang Borda ({{json:results/gan/lambda_choice.json|reduced_N50.ranks.B_N50_l10|.1f}}), parce que le
troisième critère (lignes violant au moins une contrainte non entière avant post-traitement) vaut
{{g:B_N50_l10|viol_rows_before|.1f}} pour toutes ; la règle fixée à l'avance départage alors par le F1 de validation.
Ce F1 varie d'ailleurs peu d'un générateur à l'autre ({{g:C_N50_nobal|val_f1_macro}} à {{g:B_N50_l10|val_f1_macro}}
en N50) : avec 9 exemples de validation par classe rare, il discrimine mal les générateurs.

::: table gan key=tab:gan size=8

En N50, C réduit le KS de validation de {{g:B_N50_l10|val_ks_rare}} (B) à {{g:C_N50|val_ks_rare}} et le W1 de
{{g:B_N50_l10|val_w1_rare}} à {{g:C_N50|val_w1_rare}}. Sans tête auxiliaire, les valeurs restent au même niveau
({{g:C_N50_noaux|val_ks_rare}} ; {{g:C_N50_noaux|val_w1_rare}}) ; sans tirage équilibré, elles reviennent au niveau de
B ({{g:C_N50_nobal|val_ks_rare}} ; {{g:C_N50_nobal|val_w1_rare}}). **L'amélioration de fidélité vient donc du tirage
équilibré** (figure [[fig:ablation]]). En N200, C est aussi le plus fidèle (KS {{g:C_N200|val_ks_rare}} et W1
{{g:C_N200|val_w1_rare}}, contre {{g:A_N200|val_ks_rare}} et {{g:A_N200|val_w1_rare}} pour A). La figure
[[fig:curves]] montre les courbes d'entraînement.

![Ablation de C à N = 50 : fidélité de validation sans tête auxiliaire et sans tirage équilibré](results/figures/ablation_C.png){width=5.2 key=fig:ablation}

![Courbes d'entraînement des générateurs retenus](results/figures/training_curves.png){width=6.3 key=fig:curves}

## Utilité (Q1)

Le tableau [[tab:utility]] et la figure [[fig:utility]] donnent le F1 macro de toutes les configurations.

::: table utility key=tab:utility size=8.5

![Utilité : F1 macro sur le test réel, moyenne de 3 graines et IC 95 %](results/figures/utility_f1.png){width=6.3 key=fig:utility}

Les comparaisons appariées principales sont les suivantes (tableau complet en annexe A, et stabilité numérique de ces
écarts en section [[sec:robustesse]]) :

- **N = 50.** C − réel seul vaut {{p:N50|lgbm|1|C|none}} (LightGBM r = 1), {{p:N50|lgbm|4|C|none}} (r = 4),
  {{p:N50|mlp|1|C|none}} (MLP r = 1) et {{p:N50|mlp|4|C|none}} (MLP r = 4), tous significatifs après Holm. C − SMOTE
  vaut {{p:N50|lgbm|1|C|smote}} et {{p:N50|lgbm|4|C|smote}} avec LightGBM (SMOTE meilleur), mais
  {{p:N50|mlp|1|C|smote}} et {{p:N50|mlp|4|C|smote}} avec le MLP (C meilleur). A et B n'apportent pas de gain
  cohérent : A − réel seul va de {{p:N50|lgbm|4|A|none}} à {{p:N50|mlp|4|A|none}}.
- **N = 200.** Avec LightGBM, A et C gagnent sur le réel seul (A − réel seul : {{p:N200|lgbm|1|A|none}} et
  {{p:N200|lgbm|4|A|none}} ; C − réel seul : {{p:N200|lgbm|1|C|none}} et {{p:N200|lgbm|4|C|none}}), B fait comme A
  (B − A : {{p:N200|lgbm|1|B|A}} et {{p:N200|lgbm|4|B|A}}, non significatifs) et C bat SMOTE
  ({{p:N200|lgbm|1|C|smote}} et {{p:N200|lgbm|4|C|smote}}). Avec le MLP, aucune augmentation ne gagne nettement
  (C − réel seul : {{p:N200|mlp|1|C|none}} et {{p:N200|mlp|4|C|none}}, non significatifs).

![Différences appariées de F1 macro avec IC 95 % (bootstrap apparié)](results/figures/paired_diff.png){width=6.3 key=fig:paired}

Le tableau [[tab:recall]] localise le gain à N = 50. Il vient surtout de **DoS Slowhttptest**, dont le rappel avec le
MLP passe de {{r:N50|mlp|none|DoS Slowhttptest}} (réel seul) à {{r:N50|mlp|smote|DoS Slowhttptest}} avec SMOTE et
{{r:N50|mlp|C|DoS Slowhttptest}} avec C, mais ne dépasse pas {{r:N50|mlp|A|DoS Slowhttptest}} avec A et
{{r:N50|mlp|B|DoS Slowhttptest}} avec B, et de PortScan ({{r:N50|mlp|none|PortScan}} →
{{r:N50|mlp|smote|PortScan}} avec SMOTE, {{r:N50|mlp|C|PortScan}} avec C).

::: table recall key=tab:recall size=8

## Fidélité et plausibilité (Q2, Q3)

::: table fidelity key=tab:fidelity size=8.5

Par rapport au réel jamais vu (tableau [[tab:fidelity]], figure [[fig:fidelity]]), C est nettement plus proche que A
et B (N50 : KS {{f:heldout|N50|C|ks_rare}} contre {{f:heldout|N50|A|ks_rare}} et {{f:heldout|N50|B|ks_rare}} ; W1
{{f:heldout|N50|C|w1_rare}} contre {{f:heldout|N50|A|w1_rare}} et {{f:heldout|N50|B|w1_rare}}), mais reste moins fidèle
que SMOTE (KS {{f:heldout|N50|smote|ks_rare}}, W1 {{f:heldout|N50|smote|w1_rare}}) et loin du plancher réel. Surtout,
**le discriminateur sépare parfaitement A, B et C du réel** (AUC de {{f:heldout|N50|C|disc_auc}} à
{{f:heldout|N200|A|disc_auc}}), contre {{f:heldout|N50|smote|disc_auc}} à {{f:heldout|N200|smote|disc_auc}} pour SMOTE.
La référence test donne le même classement, avec des écarts plus grands pour toutes les données, y compris le train
réduit réel (AUC de {{f:test|N50|real_reduced|disc_auc}} à {{f:test|N200|real_reduced|disc_auc}} contre le test) : le
test mêle fidélité et glissement temporel.

![Fidélité des classes rares : KS, W1 et AUC du discriminateur (référence : réel jamais vu)](results/figures/fidelity.png){width=6.3 key=fig:fidelity}

Côté plausibilité (figure [[fig:violations]]), les égalités comptables sont violées sur environ
{{f:heldout|N50|C|viol_after:rows_any[equality]|pct0}} % des lignes de A, B et C, avant comme après post-traitement.
Pour les contraintes d'ordre, B (N50) est le seul à réduire nettement les violations
({{f:heldout|N50|B|viol_before:rows_any[order]|.2f}} avant, {{f:heldout|N50|B|viol_after:rows_any[order]|.2f}} après
post-traitement, contre {{f:heldout|N50|A|viol_before:rows_any[order]|.2f}} →
{{f:heldout|N50|A|viol_after:rows_any[order]|.2f}} pour A). En N200, le λ retenu est plus faible et B ne fait pas
mieux que A. C, pénalisé avec le même λ que B, viole davantage les ordres
({{f:heldout|N50|C|viol_before:rows_any[order]|.2f}} → {{f:heldout|N50|C|viol_after:rows_any[order]|.2f}}).
**Une meilleure plausibilité d'ordre (B) ne s'accompagne d'aucun gain d'utilité, et la variante la plus utile (C)
est moins plausible que B.** Le post-traitement crée même des violations d'ordre pour SMOTE
({{f:heldout|N50|smote|viol_before:rows_any[order]|.2f}} → {{f:heldout|N50|smote|viol_after:rows_any[order]|.2f}} en
N50) : arrondir séparément des compteurs interpolés casse des relations comme « moyenne ≤ maximum ».

![Part des lignes violant au moins une contrainte d'ordre ou d'égalité, avant et après post-traitement](results/figures/violations.png){width=6.3 key=fig:violations}

## Mémorisation (Q4)

::: table memo key=tab:memo size=8.5

Aucun générateur ne copie ses exemples (tableau [[tab:memo]], figure [[fig:dcr]]) : 0 doublon exact (train réduit,
train complet, test) et 0 quasi-doublon sous le seuil fixé sur la validation, contre
{{m:N50|A|near_dup_rate_ref|.3f}} pour du réel jamais vu. La DCR médiane de A et B vaut
{{m:N50|A|dcr_ratio_median|.0f}} à {{m:N200|B|dcr_ratio_median|.0f}} fois celle du réel jamais vu, celle de C
{{m:N50|C|dcr_ratio_median|.1f}} à {{m:N200|C|dcr_ratio_median|.1f}} fois : les GAN produisent des lignes *hors* de la
variété réelle plutôt que des copies. SMOTE, à l'inverse, est plus proche du train que du réel frais (rapport
{{m:N200|smote|dcr_ratio_median}} à {{m:N50|smote|dcr_ratio_median}}), ce qui est attendu d'une interpolation.

![Distribution des DCR : lignes synthétiques et réel jamais vu](results/figures/dcr_ecdf.png){width=6.3 key=fig:dcr}

Pour voir concrètement ce que ces distances signifient, nous avons retenu, pour chaque classe rare et chaque méthode,
la ligne synthétique la plus proche du train réduit, avec son plus proche voisin réel (figure [[fig:nn]]). Sur
{{count:results/memorization/nn_grid.csv|}} paires, {{count:results/memorization/nn_grid.csv|below_tau=True}} sont sous
le seuil τ, et ce sont toutes des minima de SMOTE : interpoler entre deux voisins très proches donne une ligne presque
identique au train. Aucune paire GAN n'approche le seuil ; la plus proche est à
{{agg:results/memorization/nn_grid.csv|regime=reduced_N50;variant=C;kind=min|dcr_over_tau|min|int}} fois τ pour C (N50).

![Plus proches voisins à N = 50 : ligne synthétique la plus proche du train et son voisin réel](results/figures/nn_grid_N50.png){width=6.3 key=fig:nn}

## Robustesse numérique de l'utilité {#sec:robustesse}

En préparant la soutenance, un MLP réentraîné sur « train N50 + C » ne redonnait pas exactement le F1 de la grille :
un changement de version de pandas avait modifié certaines valeurs au dernier bit. Nous avons donc mesuré la
sensibilité de l'utilité à une perturbation négligeable (`scripts/20_robustness.py`) : chaque exécution avec
augmentation est refaite, avec le même classifieur et la même graine, après décalage des **seules lignes ajoutées**
d'un ulp float32 vers le haut, puis vers le bas. Cela représente
{{json:results/robustness/summary.json|n_runs_shifted|int}} réentraînements.

En N50, le F1 macro d'une exécution varie jusqu'à {{json:results/robustness/summary.json|n50.lgbm.amp_run_max|.3f}}
(LightGBM) et {{json:results/robustness/summary.json|n50.mlp.amp_run_max|.3f}} (MLP) : c'est l'ordre de grandeur des
écarts entre méthodes. La variation passe surtout par DoS Slowhttptest, dont le rappel varie jusqu'à
{{json:results/robustness/summary.json|n50.mlp.amp_recall_slowhttptest_max|.2f}} avec le MLP : cette classe est à la
frontière entre deux régimes de décision. En N200, l'amplitude reste de
{{json:results/robustness/summary.json|n200.lgbm.amp_run_max|.3f}} (LightGBM) et
{{json:results/robustness/summary.json|n200.mlp.amp_run_max|.3f}} (MLP).

::: table robust key=tab:robust size=8.5

Pour chacune des {{json:results/robustness/summary.json|paired_n50.n|int}} comparaisons N50, nous recalculons l'écart
pour toutes les combinaisons de versions des deux méthodes (tableau [[tab:robust]], figure [[fig:robust]]). Seules
{{json:results/robustness/summary.json|paired_n50.sign_stable|int}} gardent leur signe : SMOTE − réel seul (MLP r = 1
et 4, LightGBM r = 4), C − réel seul et C − B avec le MLP (r = 1 et 4). Parmi les
{{json:results/robustness/summary.json|paired_n50.significant_holm|int}} écarts significatifs après Holm,
{{json:results/robustness/summary.json|paired_n50.significant_but_unstable|int}} peuvent changer de signe, dont toutes
les comparaisons C − SMOTE. Les intervalles bootstrap et la correction de Holm ne couvrent pas cette instabilité :
**nous ne retenons que les conclusions de signe stable.**

![Écarts N50 sous un décalage de ± 1 ulp : en bleu, signe stable ; en orange, signe instable](results/figures/robustness_stability.png){width=6.3 key=fig:robust}

# Discussion {#sec:disc}

## Interprétation des résultats

**Un GAN n'est utile qu'avec un conditionnement renforcé.** À N = 50, A et B n'apportent rien de robuste ; seule la
variante C améliore le F1 macro, et l'ablation attribue ce gain au tirage équilibré des classes. Avec un tirage
empirique, le critique voit très peu d'exemples rares par lot ; le tirage équilibré lui en montre autant que de
BENIGN, ce qui donne au générateur un signal bien plus riche sur ces classes. C'est la même intuition que le
*training-by-sampling* de CTGAN [9].

**Plausibilité et utilité sont découplées.** B améliore les contraintes d'ordre sans améliorer l'utilité, et C est
plus utile mais moins plausible que B. Les égalités comptables ne sont jamais apprises : elles relient des variables
par des produits et des quotients sur des échelles log-transformées, et un réseau qui génère chaque variable
« presque juste » viole l'égalité dès que l'écart dépasse la tolérance. Une pénalité moyenne, en concurrence avec la
perte adversariale, ne suffit pas. Il faudrait générer les variables dérivées par calcul, à partir de leurs
composantes, ou projeter les sorties sur les contraintes.

**Des flux utiles mais détectables.** Avec une AUC de {{f:heldout|N50|C|disc_auc}}, les lignes de C sont
trivialement reconnaissables, et pourtant elles aident à N = 50. L'utilité mesure donc surtout un effet de
**rééquilibrage et de régularisation** des frontières de décision dans les classes sous-représentées, pas une
imitation fine des flux. DoS Slowhttptest l'illustre bien : son rappel bondit avec SMOTE et avec C, alors qu'A et B,
aussi nombreux mais beaucoup moins fidèles, restent loin derrière.

**À N = 200, un gain LightGBM sans lien avec la fidélité.** Avec LightGBM, A et B, peu fidèles, gagnent autant que C,
alors que SMOTE n'aide pas et qu'aucune augmentation n'aide le MLP. Nous n'avons pas d'explication établie ;
l'hypothèse la plus simple est un effet de régularisation sur Web Attack et les DoS lents. Cet effet dépend du
classifieur et ne doit pas être lu comme une preuve de qualité des données.

**Validation trop petite pour sélectionner.** Avec 9 exemples par classe rare à N = 50, le F1 de validation varie
peu entre des générateurs très différents. La sélection repose donc surtout sur la fidélité de validation. Le
critère de choix de λ incluait en outre un taux de violation saturé (toutes les lignes violent au moins une égalité) :
une mesure graduée aurait été plus informative, mais nous ne l'avons pas substituée après coup.

## Analyse des échecs {#sec:echecs}

**Bot.** Le rappel test de Bot est nul pour toutes les configurations. Les 422 flux Bot du test sont presque vides
(longueur totale avant médiane de 0 octet, contre 207 dans le train) et leur plus proche voisin dans le train réduit
est BENIGN dans les 422 cas (`results/diagnostics/bot_shift.md`). C'est un glissement temporel doublé d'un problème
d'étiquetage connu de CIC-IDS2017 [2] ; aucune augmentation fondée sur le train ne peut le corriger. Nous n'avons pas
modifié la partition pour autant.

**Instabilité numérique.** À N = 50,
{{json:results/robustness/summary.json|paired_n50.significant_but_unstable|int}} des
{{json:results/robustness/summary.json|paired_n50.significant_holm|int}} écarts significatifs après Holm dépendent du
dernier bit des lignes ajoutées. Nous n'y voyons pas une erreur de code mais la conséquence d'un problème mal
conditionné : une classe (DoS Slowhttptest) est à la limite entre deux régimes de décision, et chaque classe rare ne
compte que 50 exemples.

## Limites {#sec:limites}

- **Une seule graine par générateur** : les intervalles bootstrap couvrent l'aléa du test et des 3 graines de
  classifieur, pas celui de l'entraînement du GAN.
- **Instabilité numérique en N50** : seules les conclusions de signe stable sont retenues ; le contraste N200 ne
  porte que sur une graine.
- **Variante convolutive 8×8 non réalisée** : la représentation matricielle n'a pas été évaluée comme architecture.
- **Fidélité marginale et par paires seulement**, au-delà du discriminateur.
- **Généralisation** : un seul jeu de données, deux classifieurs d'évaluation et deux tailles de régime réduit.

## Difficultés rencontrées

Plusieurs difficultés pratiques ont marqué le projet. Elles ont toutes été consignées dans `JOURNAL.md` au moment où
elles sont apparues.

- **Divergence de LightGBM.** Avec des classes à 50 exemples, LightGBM ne convergeait pas : son exactitude sur le
  train restait loin de 1. Nous avons ajouté une régularisation minimale (`min_sum_hessian_in_leaf`, `reg_lambda`),
  choisie sur ce critère de convergence.
- **Divergence de la variante B.** La première version de B produisait des valeurs non finies vers la fin de
  l'entraînement, et le vérificateur de contraintes comptait ces valeurs comme « respectées ». Nous avons corrigé les
  deux (valeurs sûres, bornage, écrêtage des gradients, valeurs non finies comptées comme violations), archivé les
  runs concernés et tout relancé.
- **Kaggle.** Kaggle a d'abord monté une ancienne version de notre code pour les runs N200. Nous avons ajouté un
  contrôle d'empreinte : le notebook refuse de tourner si le code embarqué ne correspond pas au dernier commit.
- **Environnement Windows.** Smart App Control a bloqué une version de pandas ; sans toucher à la configuration du
  système, nous avons installé une version antérieure dans l'environnement du projet et vérifié que les prédictions
  restaient identiques.
- **Reproductibilité au bit près.** Un rejeu sur une copie propre a révélé que l'analyseur de flottants de pandas
  pouvait différer au dernier bit d'une version à l'autre, ce qui changeait certains dédoublonnages. La lecture
  exacte (`round_trip`) rétablit des partitions identiques octet pour octet. C'est aussi ce qui nous a conduits à
  l'étude de robustesse.

# Conclusion générale et perspectives {-}

Ce projet avait pour but de construire un générateur de flux d'intrusion et de mesurer honnêtement ce qu'il apporte.
Dans un régime de 50 exemples par classe rare, un WGAN-GP conditionnel n'est utile que si l'on renforce son
conditionnement par un tirage équilibré des classes (variante C). Il améliore alors la détection par rapport au réel
seul, de façon robuste avec le MLP, sans mémoriser ses exemples. En revanche, son avantage sur SMOTE n'est pas établi :
le signe de l'écart change sous une perturbation d'un ulp. La pénalité de plausibilité réduit les violations d'ordre
mais n'apprend pas les égalités et n'apporte pas d'utilité, et la tête AC-GAN n'apporte rien. Aucun générateur ne
produit des flux indiscernables du réel.

Pour un praticien, SMOTE reste la référence la plus simple. Un GAN ne se justifie que s'il apporte une propriété que
SMOTE n'a pas, comme une plausibilité garantie ou une meilleure confidentialité. Trois pistes nous paraissent les plus
prometteuses : (i) générer les variables dérivées par construction pour respecter les égalités par définition ;
(ii) entraîner plusieurs graines par générateur et agréger les classifieurs pour réduire l'instabilité ;
(iii) évaluer enfin la variante convolutive sur la matrice 8×8 prévue par la fiche.

Au-delà des chiffres, ce projet nous a appris à séparer strictement validation et test, à figer les décisions avant
de voir les résultats, et à vérifier qu'une conclusion survit à une perturbation insignifiante avant de la défendre.

# Contributions des membres {-}

Le travail a été réparti de la façon suivante ; la rédaction du rapport et de l'article ainsi que la préparation de
la soutenance ont été menées ensemble.

Table: Répartition des tâches entre les membres du groupe {#tab:contrib}
| Membre | Contributions principales |
|---|---|
| ZAHID Oussama | Conception, implémentation et entraînement des générateurs WGAN-GP (A, B, C) sur GPU local et sur Kaggle ; choix de λ et sélection des checkpoints sur la validation ; ablations de C ; génération des données synthétiques ; étude de robustesse numérique ; intégration du dépôt et du notebook complet |
| ZITOUNI Ayoub | Audit et nettoyage de CIC-IDS2017 ; partition temporelle figée et régimes réduits N50 / N200 ; sélection et transformation des variables, encodage 8×8 ; catalogue de contraintes et post-traitement commun |
| KELLAL Saad | Protocole d'évaluation : baselines (RF, LightGBM, MLP, SMOTE), grille d'utilité, bootstrap apparié et correction de Holm ; métriques de fidélité et de mémorisation (DCR, plus proches voisins) ; diagnostic Bot ; figures et tableaux |

# Déclarations {-}

- **Usage du test.** Lors du diagnostic de la divergence de LightGBM, au premier jour, la répartition des prédictions
  sur le test a été affichée. Le correctif a été choisi sur un critère de convergence (exactitude d'entraînement),
  mais le test a été regardé ; nous le déclarons. Aucune autre lecture du test n'a précédé l'évaluation finale.
- **Analyses a posteriori.** Le diagnostic Bot, l'explication par classe et l'étude de robustesse sont descriptifs
  et faits après coup, sans aucune sélection sur le test.
- **Outils.** Le code de ce projet a été développé avec l'assistance de Claude Code (Anthropic). Les choix
  expérimentaux ont été validés par le groupe, et tous les chiffres de ce rapport sont lus dans les fichiers de
  résultats produits par le code au moment de sa génération (`scripts/25_build_docs.py`).
- **Données.** CIC-IDS2017 contient des adresses IP ; elles ne sont ni utilisées comme variables ni publiées. Les
  données synthétiques et les poids des générateurs sont décrits dans `DATA_CARD.md`.

# Références {-}

[1] I. Sharafaldin, A. H. Lashkari et A. A. Ghorbani, « Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization », *Proc. 4th International Conference on Information Systems Security and Privacy (ICISSP)*, 2018.
[2] G. Engelen, V. Rimmer et W. Joosen, « Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study », *Proc. IEEE Security and Privacy Workshops (SPW)*, 2021.
[3] N. V. Chawla, K. W. Bowyer, L. O. Hall et W. P. Kegelmeyer, « SMOTE: Synthetic Minority Over-sampling Technique », *Journal of Artificial Intelligence Research*, vol. 16, p. 321-357, 2002.
[4] I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville et Y. Bengio, « Generative Adversarial Nets », *Advances in Neural Information Processing Systems (NIPS)*, 2014.
[5] M. Mirza et S. Osindero, « Conditional Generative Adversarial Nets », arXiv:1411.1784, 2014.
[6] M. Arjovsky, S. Chintala et L. Bottou, « Wasserstein Generative Adversarial Networks », *Proc. 34th International Conference on Machine Learning (ICML)*, 2017.
[7] I. Gulrajani, F. Ahmed, M. Arjovsky, V. Dumoulin et A. Courville, « Improved Training of Wasserstein GANs », *Advances in Neural Information Processing Systems (NIPS)*, 2017.
[8] A. Odena, C. Olah et J. Shlens, « Conditional Image Synthesis with Auxiliary Classifier GANs », *Proc. 34th International Conference on Machine Learning (ICML)*, 2017.
[9] L. Xu, M. Skoularidou, A. Cuesta-Infante et K. Veeramachaneni, « Modeling Tabular Data using Conditional GAN », *Advances in Neural Information Processing Systems (NeurIPS)*, 2019.
[10] N. Park, M. Mohammadi, K. Gorde, S. Jajodia, H. Park et Y. Kim, « Data Synthesis based on Generative Adversarial Networks », *Proceedings of the VLDB Endowment*, vol. 11, n° 10, 2018.
[11] S. Holm, « A Simple Sequentially Rejective Multiple Test Procedure », *Scandinavian Journal of Statistics*, vol. 6, n° 2, p. 65-70, 1979.
[12] B. Efron et R. J. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993.

# Annexe A — Comparaisons appariées complètes {-}

::: table paired key=tab:paired size=8

# Annexe B — Reproduire les résultats {-}

Tout le projet se reproduit depuis le dépôt, avec l'environnement Python du projet (`.venv`). Les étapes principales
sont les suivantes ; le détail figure dans `README.md`.

1. Données : `scripts/01_ingest.py`, `02_audit.py`, `03_clean_split.py`, `04_features.py`, `05_constraints.py`.
2. Baselines : `scripts/06_utility.py --config configs/baselines.yaml`.
3. Générateurs : `scripts/07_train_gan.py --config configs/gan/<run>.yaml` pour chaque run, puis
   `scripts/09_gan_summary.py` (sélection et choix de λ) et `scripts/10_generate_synthetic.py`.
4. Évaluation : `scripts/06_utility.py --config configs/utility.yaml`, `11_fidelity.py`, `12_memorization.py`,
   `13_compare.py`, `20_robustness.py`, `22_nn_grid.py`.
5. Figures et documents : `scripts/14_figures.py` (et `--lang en`), `23_environment.py`, `24_diagrams.py`, puis
   `25_build_docs.py`, qui produit ce rapport et l'article IEEE en lisant tous les chiffres dans `results/`.

Le notebook `notebooks/CyberVision_Gen_complet.ipynb` refait l'ensemble de A à Z dans un seul fichier.
