---
title: "CyberVision Gen: Conditional WGAN-GP Augmentation of Rare Intrusion Classes in CIC‑IDS2017"
authors: [Oussama Zahid, Ayoub Zitouni, Saad Kellal]
affiliation: ["École Marocaine des Sciences de l'Ingénieur (EMSI), Honoris United Universities", "Morocco"]
creator: Oussama Zahid, Ayoub Zitouni, Saad Kellal
---
::: titleblock
::: section cols2

{.abstract} *Abstract*—Machine-learning intrusion detectors learn rare attacks poorly. We ask whether synthetic flows
from a conditional WGAN-GP help detect the rare attack classes of CIC-IDS2017 when only N = 50 or N = 200 training
examples per rare class are available. Three generators are compared with no augmentation and with SMOTE at equal
added quantity: (A) a standard conditional WGAN-GP, (B) the same model with a differentiable plausibility penalty
derived from {{count:results/constraints_catalog.csv|kept=True}} constraints verified on real data, and (C) B with
class-balanced sampling and an AC-GAN auxiliary head. The split is temporal and frozen, and all selections are made on
validation data. On the real test set, A and B bring no robust gain at N = 50, whereas C improves macro F1 by
{{p:N50|lgbm|4|C|none|f1_macro_diff|+.3f}} (LightGBM) to {{p:N50|mlp|4|C|none|f1_macro_diff|+.3f}} (MLP) over real
data alone; an ablation attributes the gain to balanced sampling. A one-ulp perturbation of the added rows shows that
only {{json:results/robustness/summary.json|paired_n50.sign_stable|int}} of
{{json:results/robustness/summary.json|paired_n50.n|int}} paired differences at N = 50 keep their sign: the gain of C
is robust only with the MLP, and C is not reliably better than SMOTE. No generator produces realistic flows (a
discriminator separates them from real data with AUC {{f:heldout|N50|C|disc_auc}}–{{f:heldout|N200|A|disc_auc}}),
accounting equalities remain violated, and no GAN memorizes its training rows.

{.keywords} *Index Terms*—intrusion detection, CIC-IDS2017, synthetic tabular data, conditional WGAN-GP, class
imbalance, data augmentation, plausibility constraints, memorization.

# Introduction

Intrusion-detection datasets are heavily imbalanced: in CIC-IDS2017 [1], benign flows number in the millions while
some attack classes keep only a few hundred flows after cleaning. A classifier trained on such data learns normal
traffic well and the attacks that matter much less well. Data augmentation is the usual remedy, either by
interpolation (SMOTE [3]) or with generative models such as generative adversarial networks (GANs) [4]. Network flows,
however, are rows of a table with strong structure: packet counts are integers, a mean cannot exceed a maximum, and a
rate must equal bytes divided by duration. A generator may therefore produce rows that help a classifier without being
physically plausible, or the reverse.

This paper builds and evaluates such a generator, CyberVision Gen, in a deliberately hard regime where only 50 or 200
training examples are kept for each of 8 rare attack classes. We ask four questions. **Q1 (utility):** do synthetic
flows improve rare-class detection on a temporally disjoint real test set, compared with real data alone and with
SMOTE? **Q2 (plausibility):** does a differentiable constraint penalty reduce violations, and does that translate into
utility? **Q3 (conditioning):** does reinforced conditioning improve per-class fidelity, and which ingredient matters?
**Q4 (risk):** do the generators memorize their few training rows?

Our contributions are: (i) a differentiable plausibility penalty computed in the raw feature space from a catalogue of
constraints verified on real data; (ii) a benchmark of five methods under identical conditions (real only, SMOTE, and
three WGAN-GP variants) that measures utility, fidelity, plausibility and memorization together; (iii) an ablation
that isolates the ingredient responsible for the gain of the best variant; and (iv) a numerical-robustness study that
shows which conclusions survive a one-ulp perturbation of the added rows.

# Related Work {#sec:related}

## CIC-IDS2017 and its known defects

Sharafaldin *et al.* [1] built CIC-IDS2017 on a testbed: one week of benign traffic generated from user profiles and a
series of attacks (FTP and SSH brute force, several denial-of-service attacks, Heartbleed, web attacks, infiltration,
botnet, DDoS and port scanning). Packet captures are turned into bidirectional flows by CICFlowMeter, which computes
dozens of statistics per flow. Engelen *et al.* [2] later showed that CICFlowMeter mishandles parts of TCP connection
termination and that some flows are mislabeled, for instance attack attempts that had no effect. We keep the original
files, as required by the project brief, but drop the constraints that real data itself violates (Section
[[sec:prep]]) and read our complete failure on the Bot class in the light of these labeling issues.

## Interpolation-based oversampling

SMOTE [3] creates a minority example on the segment between a minority row and one of its k nearest neighbours of the
same class. It needs no training and has a single parameter, which makes it the natural baseline: a learned generator
is only worth its cost if it beats SMOTE or brings a property SMOTE lacks. By construction, SMOTE stays inside the
envelope of the training rows and ignores relations between columns.

## From GANs to WGAN-GP

GANs [4] train a generator against a discriminator; conditional GANs [5] feed a class label to both networks so that a
given class can be requested. The Wasserstein GAN [6] replaces the Jensen–Shannon divergence by the Wasserstein
distance, estimated by a 1-Lipschitz critic enforced through weight clipping. WGAN-GP [7] replaces clipping by a
penalty that drives the critic's gradient norm toward 1 on interpolates between real and generated samples, and
advises against batch normalization in the critic. Variant A follows these recommendations.

## Auxiliary-classifier conditioning

AC-GAN [8] adds to the discriminator a head that predicts the class; the generator is rewarded when its samples are
recognized as the requested class, which improves class consistency on images. It may, however, favour easily
classified samples at the expense of diversity. An auxiliary head is one of the two ingredients of variant C.

## Tabular GANs and privacy

CTGAN [9] adapts GANs to mixed tables with mode-specific normalization and *training-by-sampling*, which draws a
category first and then a row that carries it, so that rare categories are seen as often as frequent ones. Our
class-balanced sampling applies the same idea to the attack label. For privacy, we use the distance to the closest
record (DCR), used among others by table-GAN [10]. Neither model knows about constraints between columns, which
variant B tries to address.

## Positioning

Compared with these works, we (i) add a differentiable plausibility penalty derived from verified constraints,
(ii) evaluate utility, fidelity, plausibility and memorization on a frozen temporal split with very few examples per
rare class and all selections on validation data, and (iii) isolate by ablation what makes variant C useful.

# Proposed Approach {#sec:method}

## Overview

Fig. [[fig:pipeline]] summarizes the pipeline. Flows are cleaned and split in time, the rare classes of the training
set are reduced to N = 50 or N = 200 rows, and features are transformed and standardized. A generator (A, B or C) is
trained on the reduced training set, its best snapshot is selected on validation data, and its output goes through a
common post-processing step before being added to the reduced training set. SMOTE follows the same path without
training or selection. All added data are evaluated in the same way.

![CyberVision Gen pipeline: inputs, blocks and outputs.](results/figures/en/architecture_pipeline.png){width=5.6 key=fig:pipeline full}

## Flow representation

Out of {{count:results/feature_selection.csv|}} candidate features we keep
{{count:results/feature_selection.csv|status=retenue}}, after removing
{{count:results/feature_selection.csv|raison^=constante}} constant and
{{count:results/feature_selection.csv|raison^=redondante}} redundant ones (absolute Spearman correlation ≥ 0.99),
features used by constraints being protected. The {{count:results/feature_selection.csv|log1p=True}} heavy-tailed
features go through `log1p` (with a shift for the −1 sentinel of `Init_Win_bytes_*`) and all features are
standardized; transformation parameters are fitted on the N = 50 reduced training set only, and the inverse is exact.
As required by the brief, each flow can also be laid out as an 8×8 matrix (11 masked padding cells); the generators
reported here are multilayer perceptrons operating on the vector, and the matrix is used for visualization.

## Conditional WGAN-GP (variant A)

Fig. [[fig:gan]] details the architecture. The generator G receives noise z of dimension 64 and a class embedding of
dimension 16, and three hidden layers of 256 units with LeakyReLU produce a vector of normalized features. The critic D
receives a flow concatenated with its own class embedding and outputs a scalar score, without batch normalization. The
critic minimizes

$$ L~D~ = 𝔼[D(x̃, y)] − 𝔼[D(x, y)] + λ~GP~ R~GP~ $$ {#eq:critic}

$$ R~GP~ = 𝔼[(‖∇~x̂~ D(x̂, y)‖~2~ − 1)^2^] $$ {#eq:gp}

{.noindent} where x is a real flow of class y, x̃ = G(z, y), and x̂ = εx + (1 − ε)x̃ with ε uniform in [0, 1]. The
generator minimizes

$$ L~G~ = −𝔼[D(G(z, y), y)] $$ {#eq:gen}

{.noindent} with 5 critic steps per generator step and λ~GP~ = 10 (Table [[tab:hgan]]). G is trained on all 11 classes of the
reduced training set, but only rare classes are generated for augmentation.

![Conditional WGAN-GP architecture; dashed boxes are the additions of variants B and C.](results/figures/en/architecture_gan.png){width=5.6 key=fig:gan full}

## Plausibility penalty (variant B)

Generator outputs are mapped back to the raw feature space by a differentiable inverse of the transformation
(destandardization, then exponential). Each non-integer constraint k then yields a residual r~k~ = ReLU(g~k~(x)),
which is zero when the constraint holds, normalized by the feature standard deviation or, for orders and equalities,
by |left| + |right| + 1. The generator loss becomes

$$ L~G~^B^ = −𝔼[D(G(z, y), y)] + λ · 𝔼[ mean~k~ r~k~(G(z, y)) ] $$ {#eq:plaus}

The weight λ is chosen in {0.1, 1, 10} on validation data with a rule fixed before seeing results: best mean (Borda)
rank over validation macro F1, validation fidelity and the violation rate before post-processing, ties broken by
validation F1.

## Reinforced conditioning (variant C)

Variant C keeps B with the selected λ and adds (i) **class-balanced sampling**, where each batch first draws a class
uniformly and then a row of that class, so that the critic sees as many examples of each rare class as of BENIGN; and
(ii) an **AC-GAN auxiliary head**, a separate perceptron trained on real rows only whose cross-entropy on generated
rows is added to the generator loss with weight 1, fixed a priori. Two ablations are trained at N = 50: C without the
head and C without balanced sampling.

## Post-processing and checkpoint selection

All synthetic data, SMOTE included, go through the same minimal post-processing: rounding of integer features,
clipping to the physical lower bound, binary features in {0, 1}, exact zeros for 17 zero-inflated features, and the
nearest category for `Protocol`. No order or equality constraint is repaired. Each training run saves 20 snapshots
(one every 1,000 steps); for each one we generate 4 times as many rows as real examples per rare class and compute the
validation macro F1 of a random forest trained on reduced + synthetic data and a validation fidelity, the mean of KS
and W1 over rare classes. The snapshot with the best mean rank is kept. **The test set is never used** for training,
snapshot selection or the choice of λ; it was not even uploaded to the remote GPU platform.

# Experimental Setup {#sec:exp}

## Dataset and preprocessing {#sec:prep}

::: table data key=tab:data compact=1

We use the 8 "TrafficLabelling" CSV files of CIC-IDS2017, i.e. 2,830,743 flows and 85 columns. Cleaning merges the
three web attacks into "Web Attack", drops Infiltration and Heartbleed (36 and 11 flows), and removes non-finite rows,
impossible negative values, label conflicts and duplicates on features and label (keeping the first occurrence in
time); PortScan drops from 158,930 to 1,850 flows. BENIGN is subsampled to 200,000 flows and DoS Hulk and DDoS to
30,000 each, which leaves 11 classes (Table [[tab:data]]). To avoid leakage between correlated flows, each (file,
class) window is cut on a minute boundary: the last 30% forms the test set, the rest the training set, and the last
15% of the training set the validation set (effective fractions 0.594 / 0.108 / 0.297). In the low-data regimes, each
of the 8 rare classes keeps N = 200 or N = 50 training rows drawn by a fixed permutation (N50 ⊂ N200); validation is
reduced proportionally (36 and 9 rows per rare class).

We wrote {{count:results/constraints_catalog.csv|}} candidate constraints (non-negativity, integrality, orders such as
`Fwd Packet Length Min ≤ Mean ≤ Max`, accounting equalities such as `Flow Bytes/s = bytes × 10⁶ / Flow Duration`,
binary, set and bound constraints). A constraint is kept if real data satisfy it at ≥ 0.999 overall and ≥ 0.99 in every
class, which keeps {{count:results/constraints_catalog.csv|kept=True}}; three order constraints involving
`Flow Duration` are rejected because real data violate them, a known CICFlowMeter artefact [2].

## Environment and hyperparameters

::: table hparams_gan key=tab:hgan size=7

The N = 50 regime was trained on a local NVIDIA RTX A2000 laptop GPU (8 GB, CUDA 12.8, PyTorch 2.11) and the N = 200
regime on a Tesla T4 in a private Kaggle notebook; utility grids ran on the local CPU (Intel i7-12800H, 14 cores,
20 threads). Retained active training time was 16,636 s on the local GPU and 6,389 s on Kaggle, and the utility grids
took 8,461 s of CPU time. Table [[tab:hgan]] lists the generator hyperparameters, identical for A, B and C. The
evaluation classifiers, fixed on the first day before any generator was trained, are LightGBM (300 trees, 63 leaves)
and a scikit-learn MLP with layers (256, 128) and early stopping; SMOTE uses k = 5.

## Evaluation protocol

*Utility:* LightGBM and MLP are trained on the reduced training set with or without added rows, for 3 seeds; we report
macro F1 over the 11 classes and rare-class macro recall on the real test set, with 95% percentile bootstrap
intervals [12] (1,000 resamples). Six pre-specified comparisons (C − real only, C − SMOTE, C − B, B − A, A − real only,
SMOTE − real only) use a paired bootstrap with Holm correction [11] over the
{{count:results/utility/main/paired.csv|}} macro-F1 tests. *Fidelity* (r = 1): mean KS and W1 per feature then per rare
class, the Frobenius gap between correlation matrices, and the AUC of a LightGBM discriminator between real and
synthetic rows; the reference is "unseen real" data, rare rows of the temporal training period that belong to no
reduced subset. *Plausibility:* share of rows violating at least one order or equality constraint. *Memorization*
(r = 4): within-class DCR of each synthetic row to the reduced training set, compared with the DCR of unseen real rows;
near-duplicate threshold τ = 5% quantile of validation DCRs; exact duplicates against the reduced training, full
training and test sets.

# Benchmark {#sec:bench}

## Compared methods and conditions

We compare five augmentation methods: **real only** (no added rows), **SMOTE**, and the WGAN-GP variants **A**, **B**
and **C**. All share the same frozen split, the same reduced training set, the same added quantity (r times the number
of real rows of each rare class, r ∈ {1, 4}), the same post-processing, and the same classifiers with the same
hyperparameters and seeds. The three GANs share the same training budget: identical architecture, 20,000 iterations,
batch size 512; wall-clock times differ because the penalty and the head cost computation and because the two regimes
ran on different GPUs. Table [[tab:bench]] gathers the main indicators.

::: table bench key=tab:bench full size=7

## Utility (Q1)

Fig. [[fig:utility]] shows macro F1 for all configurations. At N = 50, C − real only is
{{p:N50|lgbm|1|C|none}} and {{p:N50|lgbm|4|C|none}} with LightGBM (r = 1, 4) and {{p:N50|mlp|1|C|none}} and
{{p:N50|mlp|4|C|none}} with the MLP, all significant after Holm correction. C − SMOTE is
{{p:N50|lgbm|1|C|smote}} and {{p:N50|lgbm|4|C|smote}} with LightGBM but {{p:N50|mlp|1|C|smote}} and
{{p:N50|mlp|4|C|smote}} with the MLP. A and B bring no consistent gain (A − real only ranges from
{{p:N50|lgbm|4|A|none}} to {{p:N50|mlp|4|A|none}}). The N = 50 gain comes mostly from DoS Slowhttptest, whose MLP
recall rises from {{r:N50|mlp|none|DoS Slowhttptest}} (real only) to {{r:N50|mlp|smote|DoS Slowhttptest}} with SMOTE
and {{r:N50|mlp|C|DoS Slowhttptest}} with C, but only {{r:N50|mlp|A|DoS Slowhttptest}} with A. At N = 200, A and C
beat real only with LightGBM (C − real only: {{p:N200|lgbm|1|C|none}} and {{p:N200|lgbm|4|C|none}}), whereas no
augmentation clearly helps the MLP.

![Utility: macro F1 on the real test set (mean of 3 seeds, 95% bootstrap CI).](results/figures/en/utility_f1.png){key=fig:utility}

The ablation on validation data explains why C helps: at N = 50, C lowers validation KS from
{{g:B_N50_l10|val_ks_rare}} (B) to {{g:C_N50|val_ks_rare}}; without the auxiliary head it stays at
{{g:C_N50_noaux|val_ks_rare}}, but without balanced sampling it returns to {{g:C_N50_nobal|val_ks_rare}}. **The
fidelity gain comes from balanced sampling, not from the AC-GAN head.**

## Fidelity and plausibility (Q2, Q3)

Against unseen real data, C is much closer than A and B (N = 50 KS {{f:heldout|N50|C|ks_rare}} vs.
{{f:heldout|N50|A|ks_rare}} and {{f:heldout|N50|B|ks_rare}}) but less faithful than SMOTE
({{f:heldout|N50|smote|ks_rare}}). Above all, a discriminator separates A, B and C from real data almost perfectly
(AUC {{f:heldout|N50|C|disc_auc}}–{{f:heldout|N200|A|disc_auc}},
vs. {{f:heldout|N50|smote|disc_auc}}–{{f:heldout|N200|smote|disc_auc}} for SMOTE). Nearly every A, B and C row violates at least one accounting equality (Table [[tab:bench]]). Only B at N = 50 clearly reduces order
violations ({{f:heldout|N50|B|viol_before:rows_any[order]|.2f}} before and
{{f:heldout|N50|B|viol_after:rows_any[order]|.2f}} after post-processing, vs.
{{f:heldout|N50|A|viol_before:rows_any[order]|.2f}} and {{f:heldout|N50|A|viol_after:rows_any[order]|.2f}} for A),
without any utility gain, while the most useful variant, C, is less plausible than B. Post-processing even creates
order violations for SMOTE ({{f:heldout|N50|smote|viol_before:rows_any[order]|.2f}} to
{{f:heldout|N50|smote|viol_after:rows_any[order]|.2f}}), because rounding interpolated counts independently breaks
relations such as mean ≤ max.

## Memorization (Q4)

No generator copies its training rows: there are no exact duplicates (reduced training, full training or test set)
and no near-duplicates below τ, against a rate of {{m:N50|A|near_dup_rate_ref|.3f}} for unseen real rows. The median
DCR of A and B is {{m:N50|A|dcr_ratio_median|.0f}}–{{m:N200|B|dcr_ratio_median|.0f}} times that of unseen real rows,
and that of C {{m:N50|C|dcr_ratio_median|.1f}}–{{m:N200|C|dcr_ratio_median|.1f}} times: GANs produce rows *off* the
real manifold rather than copies. SMOTE rows are closer to the training set than fresh real rows (ratio
{{m:N200|smote|dcr_ratio_median}}–{{m:N50|smote|dcr_ratio_median}}), as expected from interpolation.

## Numerical robustness {#sec:robust}

While preparing the defence, a retrained MLP did not exactly reproduce a grid F1 after a pandas update had changed some
values in the last bit. We therefore redid every augmented run with the same classifier and seed after shifting **only
the added rows** by one float32 ulp up, then down
({{json:results/robustness/summary.json|n_runs_shifted|int}} retrainings). At N = 50 the macro F1 of a single run moves
by up to {{json:results/robustness/summary.json|n50.lgbm.amp_run_max|.3f}} (LightGBM) and
{{json:results/robustness/summary.json|n50.mlp.amp_run_max|.3f}} (MLP), the same order as the differences between
methods, mostly through DoS Slowhttptest; at N = 200 the amplitude stays at
{{json:results/robustness/summary.json|n200.lgbm.amp_run_max|.3f}} and
{{json:results/robustness/summary.json|n200.mlp.amp_run_max|.3f}}. Recomputing each N = 50 comparison over all
combinations of versions (Fig. [[fig:robust]]), only {{json:results/robustness/summary.json|paired_n50.sign_stable|int}}
of {{json:results/robustness/summary.json|paired_n50.n|int}} keep their sign: SMOTE − real only (MLP r = 1, 4 and
LightGBM r = 4), and C − real only and C − B with the MLP (r = 1, 4).
{{json:results/robustness/summary.json|paired_n50.significant_but_unstable|int}} of the
{{json:results/robustness/summary.json|paired_n50.significant_holm|int}} Holm-significant differences can flip sign,
including every C − SMOTE comparison. We only retain sign-stable conclusions.

![N = 50 differences under a ± 1 ulp shift of the added rows (blue: stable sign; orange: sign flips).](results/figures/en/robustness_stability.png){key=fig:robust}

# Discussion {#sec:disc}

**A GAN helps only with reinforced conditioning.** With empirical sampling, the critic sees about one rare row per
batch; balanced sampling shows it as many rare rows as benign ones, which gives the generator a much richer signal on
these classes, in line with CTGAN's training-by-sampling [9].

**Plausibility and utility are decoupled.** Equalities link features through products and ratios on log scales, so a
network that generates each feature "almost right" breaks them as soon as the error exceeds the tolerance; an averaged
penalty competing with the adversarial loss is not enough. Derived features should rather be computed from their
components, or outputs projected onto the constraints.

**Useful but detectable flows.** With a discriminator AUC of {{f:heldout|N50|C|disc_auc}}, C rows are trivially
recognizable and still help at N = 50: utility here mostly reflects rebalancing and regularization of decision
boundaries in under-represented classes, not faithful imitation. At N = 200, the LightGBM gain of A and B, which are
poorly faithful, has no established explanation and depends on the classifier.

**Failure on Bot.** Test recall on Bot is zero for every configuration. The 422 test Bot flows are nearly empty (median
total forward length 0 bytes vs. 207 in training) and their nearest reduced-training neighbour is BENIGN in all 422
cases: a temporal shift combined with the labeling issues reported in [2], which no training-based augmentation can
fix.

**Limitations.** Each generator was trained with a single seed, so bootstrap intervals cover test and classifier
randomness but not GAN training; the N = 50 utility is numerically unstable; the planned 8×8 convolutional variant was
not run; fidelity is assessed through marginals, correlations and a discriminator only; and the study covers one
dataset, two classifiers and two regime sizes.

# Conclusion

With 50 examples per rare class, a conditional WGAN-GP is useful only when its conditioning is reinforced by
class-balanced sampling (variant C): it then improves detection over real data alone, robustly with the MLP, without
memorization, but its advantage over SMOTE is not established. The plausibility penalty reduces order violations but
does not learn equalities and brings no utility, and the AC-GAN head brings nothing. No generator produces flows that
are indistinguishable from real ones. For practitioners, SMOTE remains the simplest baseline; a GAN is justified only
if it brings a property SMOTE lacks, such as guaranteed plausibility, which would require generating derived features
by construction.

# Author Contributions {-}

O. Zahid designed, implemented and trained the WGAN-GP generators (local GPU and Kaggle), selected λ and the
checkpoints on validation data, ran the ablations, generated the synthetic data, carried out the numerical-robustness
study and integrated the repository and the end-to-end notebook. A. Zitouni audited and cleaned CIC-IDS2017, built the
frozen temporal split and the reduced regimes, selected and transformed the features (including the 8×8 encoding),
and wrote the constraint catalogue and the common post-processing. S. Kellal designed the evaluation protocol
(baselines, utility grid, paired bootstrap and Holm correction), implemented the fidelity and memorization metrics,
ran the Bot diagnosis and produced the figures and tables. All authors wrote the paper together.

# Acknowledgment {-}

The authors thank their supervisor, Ms. Oumayma Ouedrhiri, for the subject and for her feedback on
the evaluation protocol. The code of this project was developed with the assistance of Claude Code (Anthropic); experimental choices were
validated by the authors, and every number in this paper is read from result files produced by the code when the
document is generated. While diagnosing a LightGBM convergence problem on the first day, the distribution of test-set
predictions was displayed; the fix was chosen on a training-set criterion, but we report that the test set was looked
at. CIC-IDS2017 contains IP addresses, which are neither used as features nor published.

# References {-}

[1] I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward generating a new intrusion detection dataset and intrusion traffic characterization," in *Proc. 4th Int. Conf. Information Systems Security and Privacy (ICISSP)*, 2018.
[2] G. Engelen, V. Rimmer, and W. Joosen, "Troubleshooting an intrusion detection dataset: the CICIDS2017 case study," in *Proc. IEEE Security and Privacy Workshops (SPW)*, 2021.
[3] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: synthetic minority over-sampling technique," *J. Artificial Intelligence Research*, vol. 16, pp. 321–357, 2002.
[4] I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, and Y. Bengio, "Generative adversarial nets," in *Advances in Neural Information Processing Systems (NIPS)*, 2014.
[5] M. Mirza and S. Osindero, "Conditional generative adversarial nets," arXiv:1411.1784, 2014.
[6] M. Arjovsky, S. Chintala, and L. Bottou, "Wasserstein generative adversarial networks," in *Proc. 34th Int. Conf. Machine Learning (ICML)*, 2017.
[7] I. Gulrajani, F. Ahmed, M. Arjovsky, V. Dumoulin, and A. Courville, "Improved training of Wasserstein GANs," in *Advances in Neural Information Processing Systems (NIPS)*, 2017.
[8] A. Odena, C. Olah, and J. Shlens, "Conditional image synthesis with auxiliary classifier GANs," in *Proc. 34th Int. Conf. Machine Learning (ICML)*, 2017.
[9] L. Xu, M. Skoularidou, A. Cuesta-Infante, and K. Veeramachaneni, "Modeling tabular data using conditional GAN," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2019.
[10] N. Park, M. Mohammadi, K. Gorde, S. Jajodia, H. Park, and Y. Kim, "Data synthesis based on generative adversarial networks," *Proc. VLDB Endowment*, vol. 11, no. 10, 2018.
[11] S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian J. Statistics*, vol. 6, no. 2, pp. 65–70, 1979.
[12] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. Chapman & Hall, 1993.
