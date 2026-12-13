"""Étape 14 — Figures finales du rapport, produites uniquement à partir des fichiers de results/.

Sorties (results/figures/) :
- utility_f1.png        F1 macro test (moyenne 3 graines, IC 95 % bootstrap) par augmentation, régime, modèle, ratio ;
- paired_diff.png       différences appariées (C - SMOTE, C - réel seul, ...) avec IC 95 % (si paired.csv existe) ;
- recall_rare_heatmap.png rappel test par classe rare et augmentation (ratio 4) ;
- fidelity.png          KS, W1, écart de corrélations, AUC discriminateur (référence heldout, plancher réel) ;
- violations.png        lignes violant >= 1 contrainte d'ordre / d'égalité, avant et après post-traitement ;
- dcr_ecdf.png          distribution des DCR (synthétique et réel jamais vu -> train réduit) ;
- ablation_C.png        fidélité de validation (KS, W1) de A, B, C et des ablations de C (N50) ;
- robustness_stability.png  N50 : intervalle des différences appariées sous ± 1 ulp (results/robustness/).
Usage : python scripts/14_figures.py [--lang en]   (en : mêmes figures, libellés anglais, dans results/figures/en/)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.figures import INK2, SERIES, setup  # noqa: E402
from src.utils import ROOT, load_config  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

AUGS = ["none", "smote", "A", "B", "C"]
LANG = "fr"
EN = {  # libellés anglais (--lang en) ; clé = libellé français
    "réel seul": "real only", "réel réduit": "real (reduced)", "réel jamais vu": "unseen real",
    "ratio r = 1 (réel seul : sans ajout)": "ratio r = 1 (real only: no addition)", "ratio r = 4": "ratio r = 4",
    "Utilité : F1 macro sur le test réel (moyenne de 3 graines, IC 95 % bootstrap)":
        "Utility: macro-F1 on the real test set (mean of 3 seeds, 95% bootstrap CI)",
    "Différences appariées de F1 macro sur le test (IC 95 % bootstrap apparié)":
        "Paired macro-F1 differences on the test set (95% paired bootstrap CI)",
    "Rappel test par classe rare (moyenne de 3 graines)": "Test recall per rare class (mean of 3 seeds)",
    "KS moyen": "mean KS", "W1 moyen": "mean W1", "‖Δ corrélations‖_F": "‖Δ correlations‖_F",
    "AUC discriminateur": "discriminator AUC",
    "Fidélité des classes rares vs réel jamais vu (r = 1 ; plus bas = mieux, AUC 0,5 = indiscernable)":
        "Rare-class fidelity vs unseen real data (r = 1; lower is better, AUC 0.5 = indistinguishable)",
    "ordre": "order", "égalité": "equality",
    "Lignes violant ≥ 1 contrainte d'ordre": "Rows violating ≥ 1 order constraint",
    "Lignes violant ≥ 1 contrainte d'égalité": "Rows violating ≥ 1 equality constraint",
    "avant post-traitement": "before post-processing", "après post-traitement": "after post-processing",
    "carré : N = 200 (rond : N = 50)": "square: N = 200 (circle: N = 50)",
    "Plausibilité (r = 1, 3 graines ; réel : 0 % par construction du catalogue)":
        "Plausibility (r = 1, 3 seeds; real data: 0% by construction of the catalogue)",
    "(pointillé : seuil de quasi-doublon fixé sur la validation)": "(dotted: near-duplicate threshold set on validation)",
    "distance au plus proche voisin du train réduit (même classe)": "distance to nearest reduced-train neighbour (same class)",
    "proportion cumulée": "cumulative proportion",
    "Mémorisation : DCR des synthétiques (r = 4, graine 0) vs réel jamais vu":
        "Memorization: DCR of synthetic rows (r = 4, seed 0) vs unseen real data",
    "C − tête aux.": "C − aux. head", "C − tirage équilibré": "C − balanced sampling",
    "KS (validation, classes rares)": "KS (validation, rare classes)",
    "W1 (validation, classes rares)": "W1 (validation, rare classes)",
    "Ablation de C (N = 50) : l'effet vient du tirage équilibré": "Ablation of C (N = 50): the effect comes from balanced sampling",
    "différence de F1 macro (bleu : signe stable ; orange : signe instable sous ± 1 ulp)":
        "macro-F1 difference (blue: stable sign; orange: sign flips under ± 1 ulp)",
    "écart de la grille": "grid difference",
    "N = 50 : intervalle des écarts sur toutes les versions décalées d'un ulp":
        "N = 50: range of differences over all 1-ulp-shifted versions",
}


def t(text: str) -> str:
    """Libellé dans la langue courante."""
    return EN.get(text, text) if LANG == "en" else text


AUG_LABEL = {"none": "réel seul", "smote": "SMOTE", "A": "A", "B": "B", "C": "C", "real_reduced": "réel réduit",
             "real_heldout": "réel jamais vu"}
AUG_COLOR = {a: SERIES[i] for i, a in enumerate(AUGS)}  # ordre fixe, identique dans toutes les figures
AUG_COLOR["real_reduced"] = AUG_COLOR["real_heldout"] = SERIES[0]
REG_LABEL = {"reduced_N50": "N = 50", "reduced_N200": "N = 200"}
MOD_LABEL = {"lgbm": "LightGBM", "mlp": "MLP"}
OUT = ROOT / "results" / "figures"


def utility_f1(summ: pd.DataFrame) -> None:
    """F1 macro par augmentation (x), ratio (marqueur), facettes régime × modèle."""
    regs, mods = list(REG_LABEL), list(MOD_LABEL)
    fig, axes = plt.subplots(len(regs), len(mods), figsize=(8.5, 5.6), sharey="row")
    for i, reg in enumerate(regs):
        for j, mod in enumerate(mods):
            ax = axes[i, j]
            d = summ[(summ.regime == reg) & (summ.model == mod)]
            base = d[d.augmenter == "none"]
            if len(base):
                ax.axhline(base.f1_macro_mean.iloc[0], color=INK2, lw=1, ls="--", zorder=1)
            for x, aug in enumerate(AUGS):
                for ratio, marker, dx in ((0, "o", 0.0), (1, "o", -0.14), (4, "s", 0.14)):
                    r = d[(d.augmenter == aug) & (d.ratio == ratio)]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    ax.errorbar(x + dx, r.f1_macro_mean, yerr=[[r.f1_macro_mean - r.f1_macro_ci_lo],
                                                               [r.f1_macro_ci_hi - r.f1_macro_mean]],
                                fmt=marker, ms=6, color=AUG_COLOR[aug], ecolor=AUG_COLOR[aug], elinewidth=1.5,
                                capsize=0, mec="white", mew=1, zorder=3)
            ax.set_xticks(range(len(AUGS)), [t(AUG_LABEL[a]) for a in AUGS])
            ax.set_title(f"{REG_LABEL[reg]} — {MOD_LABEL[mod]}")
            if j == 0:
                ax.set_ylabel("F1 macro (test)")
    h = [plt.Line2D([], [], marker="o", ls="", color=INK2, label=t("ratio r = 1 (réel seul : sans ajout)")),
         plt.Line2D([], [], marker="s", ls="", color=INK2, label=t("ratio r = 4")),
         plt.Line2D([], [], ls="--", color=INK2, lw=1, label=t("réel seul"))]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle(t("Utilité : F1 macro sur le test réel (moyenne de 3 graines, IC 95 % bootstrap)"), y=1.07)
    fig.tight_layout()
    fig.savefig(OUT / "utility_f1.png")
    plt.close(fig)


def paired_diff(p: pd.DataFrame) -> None:
    """Forest plot des différences appariées de F1 macro, par paire de comparaison."""
    pairs = [("C", "smote"), ("C", "none"), ("smote", "none"), ("C", "B"), ("B", "A"), ("A", "none")]
    fig, axes = plt.subplots(1, len(pairs), figsize=(12, 3.6), sharey=True)
    labels = [f"{REG_LABEL[r]} · {MOD_LABEL[m]} · r={k}" for r in REG_LABEL for m in MOD_LABEL for k in (1, 4)]
    for ax, (a, b) in zip(axes, pairs):
        d = p[(p.a == a) & (p.b == b)]
        ax.axvline(0, color=INK2, lw=1)
        for y, lab in enumerate(labels):
            reg, mod, k = [s.strip() for s in lab.split("·")]
            r = d[(d.regime.map(REG_LABEL) == reg) & (d.model.map(MOD_LABEL) == mod) & (d.ratio == int(k[2:]))]
            if not len(r):
                continue
            r = r.iloc[0]
            ax.errorbar(r.f1_macro_diff, y, xerr=[[r.f1_macro_diff - r.f1_macro_ci_lo],
                                                  [r.f1_macro_ci_hi - r.f1_macro_diff]],
                        fmt="o", ms=5, color=AUG_COLOR[a], elinewidth=1.5, mec="white", mew=1)
        ax.set_title(f"{t(AUG_LABEL[a])} − {t(AUG_LABEL[b])}")
        ax.set_xlabel("Δ F1 macro")
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].invert_yaxis()
    fig.suptitle(t("Différences appariées de F1 macro sur le test (IC 95 % bootstrap apparié)"), y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "paired_diff.png")
    plt.close(fig)


def recall_heatmap(summ: pd.DataFrame, rare: list[str]) -> None:
    """Rappel test par classe rare (colonnes) et augmentation (lignes), ratio 4 (réel seul : sans ajout)."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.4))
    for i, reg in enumerate(REG_LABEL):
        for j, mod in enumerate(MOD_LABEL):
            ax = axes[i, j]
            d = summ[(summ.regime == reg) & (summ.model == mod) & summ.ratio.isin([0, 4])]
            d = d.set_index("augmenter").reindex(AUGS)
            M = d[[f"recall[{c}]" for c in rare]].to_numpy(dtype=float)
            ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            for (y, x), v in np.ndenumerate(M):
                if np.isfinite(v):
                    ax.text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if v > 0.6 else "#191919")
            ax.set_xticks(range(len(rare)), rare, rotation=35, ha="right")
            ax.set_yticks(range(len(AUGS)), [t(AUG_LABEL[a]) for a in AUGS])
            ax.grid(False)
            ax.set_title(f"{REG_LABEL[reg]} — {MOD_LABEL[mod]} (r = 4)")
    fig.suptitle(t("Rappel test par classe rare (moyenne de 3 graines)"), y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "recall_rare_heatmap.png")
    plt.close(fig)


def fidelity(f: pd.DataFrame) -> None:
    """Métriques de fidélité vs référence heldout (moyenne ± écart-type sur 3 graines)."""
    variants = ["real_reduced", "smote", "A", "B", "C"]
    metrics = [("ks_rare", "KS moyen"), ("w1_rare", "W1 moyen"), ("corr_frob_rare", "‖Δ corrélations‖_F"),
               ("disc_auc", "AUC discriminateur")]
    d = f[f.reference == "heldout"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(12, 3.2))
    for ax, (m, lab) in zip(axes, metrics):
        for x, v in enumerate(variants):
            for reg, marker, dx in (("reduced_N50", "o", -0.14), ("reduced_N200", "s", 0.14)):
                r = d[(d.variant == v) & (d.regime == reg)]
                if not len(r):
                    continue
                r = r.iloc[0]
                sd = r.get(f"{m}_sd", 0.0)
                ax.errorbar(x + dx, r[m], yerr=0 if pd.isna(sd) else sd, fmt=marker, ms=6,
                            color=AUG_COLOR[v], mec="white", mew=1, elinewidth=1.5)
        if m == "disc_auc":
            ax.axhline(0.5, color=INK2, lw=1, ls="--")
        ax.set_xticks(range(len(variants)), [t(AUG_LABEL[v]) for v in variants], rotation=20)
        ax.set_title(t(lab))
    h = [plt.Line2D([], [], marker="o", ls="", color=INK2, label="N = 50"),
         plt.Line2D([], [], marker="s", ls="", color=INK2, label="N = 200")]
    fig.legend(handles=h, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle(t("Fidélité des classes rares vs réel jamais vu (r = 1 ; plus bas = mieux, AUC 0,5 = indiscernable)"),
                 y=1.13)
    fig.tight_layout()
    fig.savefig(OUT / "fidelity.png")
    plt.close(fig)


def violations(f: pd.DataFrame) -> None:
    """Taux de lignes violant >= 1 contrainte d'ordre / d'égalité, avant et après post-traitement."""
    variants = ["smote", "A", "B", "C"]
    d = f[f.reference == "heldout"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, kind, lab in ((axes[0], "order", "ordre"), (axes[1], "equality", "égalité")):
        for x, v in enumerate(variants):
            for reg, marker, dx in (("reduced_N50", "o", -0.14), ("reduced_N200", "s", 0.14)):
                r = d[(d.variant == v) & (d.regime == reg)]
                if not len(r):
                    continue
                r = r.iloc[0]
                bcol, acol = f"viol_before:rows_any[{kind}]", f"viol_after:rows_any[{kind}]"
                before, after = r.get(bcol, np.nan), r[acol]
                if pd.notna(before):
                    ax.plot([x + dx, x + dx], [before, after], color=AUG_COLOR[v], lw=1.5)
                    ax.plot(x + dx, before, marker, ms=6, mfc="white", mec=AUG_COLOR[v], mew=1.5)
                ax.plot(x + dx, after, marker, ms=6, color=AUG_COLOR[v], mec="white", mew=1)
        ax.set_xticks(range(len(variants)), [t(AUG_LABEL[v]) for v in variants])
        ax.set_title(t(f"Lignes violant ≥ 1 contrainte d'{lab}"))
        ax.set_ylim(-0.03, 1.05)
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, label=t("avant post-traitement")),
         plt.Line2D([], [], marker="o", ls="", color=INK2, label=t("après post-traitement")),
         plt.Line2D([], [], marker="s", ls="", color=INK2, label=t("carré : N = 200 (rond : N = 50)"))]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle(t("Plausibilité (r = 1, 3 graines ; réel : 0 % par construction du catalogue)"), y=1.15)
    fig.tight_layout()
    fig.savefig(OUT / "violations.png")
    plt.close(fig)


def dcr_ecdf(s: pd.DataFrame, taus: dict) -> None:
    """Fonctions de répartition empiriques des DCR (échelle log)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, reg in zip(axes, REG_LABEL):
        for v in ["real_heldout", "smote", "A", "B", "C"]:
            x = np.sort(s[(s.regime == reg) & (s.variant == v)]["dcr"].dropna().to_numpy())
            x = np.maximum(x, 1e-6)
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=AUG_COLOR[v],
                    ls="--" if v == "real_heldout" else "-", label=t(AUG_LABEL[v]))
        ax.axvline(max(taus[reg]["tau"], 1e-6), color=INK2, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_title(f"{REG_LABEL[reg]} " + t("(pointillé : seuil de quasi-doublon fixé sur la validation)"))
        ax.set_xlabel(t("distance au plus proche voisin du train réduit (même classe)"))
    axes[0].set_ylabel(t("proportion cumulée"))
    axes[1].legend(loc="lower right")
    fig.suptitle(t("Mémorisation : DCR des synthétiques (r = 4, graine 0) vs réel jamais vu"), y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "dcr_ecdf.png")
    plt.close(fig)


def ablation_c(g: pd.DataFrame) -> None:
    """KS et W1 de validation : A, B (lambda retenu), C, C sans tête aux., C sans tirage équilibré (N50)."""
    runs = [("A_N50", "A"), ("B_N50_l10", "B (λ=10)"), ("C_N50", "C"), ("C_N50_noaux", "C − tête aux."),
            ("C_N50_nobal", "C − tirage équilibré")]
    colors = [AUG_COLOR["A"], AUG_COLOR["B"], AUG_COLOR["C"], AUG_COLOR["C"], AUG_COLOR["C"]]
    d = g.set_index("run")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0), sharey=True)
    for ax, m, lab in ((axes[0], "val_ks_rare", "KS (validation, classes rares)"),
                       (axes[1], "val_w1_rare", "W1 (validation, classes rares)")):
        for y, ((run, name), c) in enumerate(zip(runs, colors)):
            if run in d.index:
                v = d.loc[run, m]
                ax.barh(y, v, color=c, height=0.6, alpha=1.0 if run in ("A_N50", "B_N50_l10", "C_N50") else 0.55)
                ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=8, color="#191919")
        ax.set_yticks(range(len(runs)), [t(n) for _, n in runs])
        ax.invert_yaxis()
        ax.set_title(t(lab))
        ax.set_xlim(0, 0.75)
    fig.suptitle(t("Ablation de C (N = 50) : l'effet vient du tirage équilibré"), y=1.03)
    fig.tight_layout()
    fig.savefig(OUT / "ablation_C.png")
    plt.close(fig)


def robustness_stability(st: pd.DataFrame) -> None:
    """N50 : intervalle [min ; max] des différences de F1 moyen sur toutes les versions ± 1 ulp, par comparaison."""
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    yy = np.arange(len(st))[::-1]
    col = np.where(st["sign_stable"], SERIES[0], SERIES[1])
    ax.hlines(yy, st["diff_min"], st["diff_max"], color=col, lw=3)
    ax.scatter(st["f1_macro_diff"], yy, color="#191919", s=14, zorder=3, label=t("écart de la grille"))
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(yy, [f"{MOD_LABEL[m]} r={r} : {t(AUG_LABEL[a])} − {t(AUG_LABEL[b])}"
                       for m, r, a, b in zip(st.model, st.ratio, st.a, st.b)], fontsize=7)
    ax.set_xlabel(t("différence de F1 macro (bleu : signe stable ; orange : signe instable sous ± 1 ulp)"))
    ax.set_title(t("N = 50 : intervalle des écarts sur toutes les versions décalées d'un ulp"))
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "robustness_stability.png")
    plt.close(fig)


def main() -> None:
    global LANG, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["fr", "en"], default="fr")
    LANG = ap.parse_args().lang
    if LANG == "en":
        OUT = OUT / "en"
    setup()
    OUT.mkdir(parents=True, exist_ok=True)
    rare = load_config()["reduced"]["rare_classes"]
    res = ROOT / "results"
    summ = pd.read_csv(res / "utility" / "main" / "summary.csv")
    utility_f1(summ)
    recall_heatmap(summ, rare)
    if (res / "utility" / "main" / "paired.csv").exists():
        paired_diff(pd.read_csv(res / "utility" / "main" / "paired.csv"))
    f = pd.read_csv(res / "fidelity" / "summary.csv")
    fidelity(f)
    fr = pd.read_csv(res / "fidelity" / "fidelity_runs.csv")
    violations(fr.groupby(["regime", "reference", "variant"], sort=False).mean(numeric_only=True).reset_index())
    taus = json.loads((res / "memorization" / "thresholds.json").read_text(encoding="utf-8"))
    dcr_ecdf(pd.read_parquet(res / "memorization" / "dcr_samples.parquet"), taus)
    ablation_c(pd.read_csv(res / "gan" / "summary.csv"))
    if (res / "robustness" / "paired_stability.csv").exists():
        robustness_stability(pd.read_csv(res / "robustness" / "paired_stability.csv"))
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
