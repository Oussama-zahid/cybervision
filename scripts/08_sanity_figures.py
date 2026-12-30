"""Étape 8 — Contrôles visuels d'un générateur retenu : histogrammes, corrélations, matrices 8×8.

Référence réelle = le train réduit (données vues par le générateur), classes rares uniquement.
Usage : python scripts/08_sanity_figures.py --run A_N50   -> results/figures/sanity/<run>_*.png
        python scripts/08_sanity_figures.py --compare C_N50 Cconv_N50
            -> results/figures/matrices8x8_C_N50_vs_Cconv_N50.png (matrices moyennes par classe rare, même régime)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.encode8x8 import padding_mask, to_matrix  # noqa: E402
from src.eval.augment import target_counts  # noqa: E402
from src.eval.data import load_meta, load_split, load_transformer  # noqa: E402
from src.eval.figures import DIVERGING, INK2, SERIES, plt, setup  # noqa: E402
from src.eval.selection import synth_postprocessed  # noqa: E402
from src.models.train import build_models, generate  # noqa: E402
from src.utils import ROOT, load_config, load_run_config  # noqa: E402

HIST_FEATURES = ["Flow Duration", "Total Fwd Packets", "Fwd Packet Length Mean", "Flow Bytes/s",
                 "Init_Win_bytes_forward"]


def load_synthetic(run: str, ratio: float = 4, seed: int = 1234):
    """Synthétique post-traité (espace z) du générateur retenu + train réduit correspondant."""
    cfg = load_run_config(ROOT / "configs" / "gan" / f"{run}.yaml")
    meta, dcfg = load_meta(), load_config()
    classes = meta["classes"]
    rare = [classes.index(c) for c in dcfg["reduced"]["rare_classes"]]
    train = load_split("train", f"{cfg['regime']}_train_ids")
    G, _ = build_models(cfg, train.Z.shape[1], len(classes))
    G.load_state_dict(torch.load(ROOT / "runs" / "gan" / run / "G_selected.pt", map_location="cpu"))
    Zs, ys = generate(G, target_counts(train.y, rare, ratio), cfg["model"]["z_dim"], seed, "cpu")
    Zpp, _, _ = synth_postprocessed(Zs, load_transformer(), load_config("configs/constraints.yaml"))
    return train, Zpp, ys, classes, rare, meta["features"]


def fig_histograms(train, Zs, ys, classes, rare, feats, out: Path, run: str) -> None:
    """Petits multiples : classes rares (lignes) × variables (colonnes), histogrammes en espace normalisé."""
    cols = [feats.index(f) for f in HIST_FEATURES]
    fig, axes = plt.subplots(len(rare), len(cols), figsize=(2.3 * len(cols), 1.5 * len(rare)), sharex="col")
    for i, c in enumerate(rare):
        for j, fj in enumerate(cols):
            ax = axes[i, j]
            r, s = train.Z[train.y == c, fj], Zs[ys == c, fj]
            bins = np.linspace(min(r.min(), s.min()), max(r.max(), s.max()) + 1e-6, 30)
            ax.hist(r, bins=bins, density=True, histtype="step", color=SERIES[0], lw=1.6, label="réel (train réduit)")
            ax.hist(s, bins=bins, density=True, histtype="step", color=SERIES[1], lw=1.6, label="synthétique")
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(classes[c], rotation=0, ha="right", va="center", color=INK2)
            if i == 0:
                ax.set_title(HIST_FEATURES[j])
    axes[0, 0].legend(loc="upper left", fontsize=7, bbox_to_anchor=(0, 1.9))
    fig.suptitle(f"{run} — marginales par classe rare (espace normalisé : log1p + standardisation)", y=1.01)
    fig.savefig(out / f"{run}_histograms.png")
    plt.close(fig)


def fig_correlations(train, Zs, ys, rare, out: Path, run: str) -> None:
    """Corrélations (classes rares regroupées) : réel, synthétique, différence."""
    m_r = np.isin(train.y, rare)
    with np.errstate(invalid="ignore", divide="ignore"):
        cr = np.nan_to_num(np.corrcoef(train.Z[m_r], rowvar=False))
        cs = np.nan_to_num(np.corrcoef(Zs, rowvar=False))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, mat, title in zip(axes, [cr, cs, cs - cr], ["réel (train réduit)", "synthétique", "synthétique − réel"]):
        im = ax.imshow(mat, cmap=DIVERGING, vmin=-1, vmax=1)
        ax.set_title(f"{title}  (||Δ||_F = {np.linalg.norm(cs - cr):.2f})" if "−" in title else title)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="corrélation de Pearson (espace normalisé)")
    fig.suptitle(f"{run} — matrices de corrélation, 8 classes rares regroupées")
    fig.savefig(out / f"{run}_correlations.png")
    plt.close(fig)


def fig_matrices(train, Zs, ys, classes, rare, n_feat: int, out: Path, run: str) -> None:
    """Matrices 8×8 : moyenne réelle, exemple réel, moyenne synthétique, exemple synthétique (par classe rare)."""
    mask = padding_mask(n_feat)
    rng = np.random.default_rng(0)
    titles = ["moyenne\nréelle", "exemple\nréel", "moyenne\nsynthétique", "exemple\nsynthétique"]
    fig, axes = plt.subplots(len(rare), 4, figsize=(7.2, 1.75 * len(rare)))
    for i, c in enumerate(rare):
        r, s = train.Z[train.y == c], Zs[ys == c]
        mats = [r.mean(0), r[rng.integers(len(r))], s.mean(0), s[rng.integers(len(s))]]
        for j, v in enumerate(mats):
            M = np.ma.masked_where(mask == 0, to_matrix(v[None, :])[0])
            ax = axes[i, j]
            im = ax.imshow(M, cmap=DIVERGING, vmin=-3, vmax=3)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.set_facecolor("#d9d9d9")
            if i == 0:
                ax.set_title(titles[j])
            if j == 0:
                ax.set_ylabel(classes[c], rotation=0, ha="right", va="center", color=INK2)
    fig.colorbar(im, ax=axes, shrink=0.5, label="valeur normalisée (z) ; gris = padding")
    fig.suptitle(f"{run} — encodage 8×8 (53 variables, ordre fixe, ligne par ligne)")
    fig.savefig(out / f"{run}_matrices8x8.png")
    plt.close(fig)


SHORT = {"DoS GoldenEye": "GoldenEye", "FTP-Patator": "FTP-Pat.", "DoS slowloris": "slowloris",
         "DoS Slowhttptest": "Slowhttp.", "SSH-Patator": "SSH-Pat.", "PortScan": "PortScan", "Bot": "Bot",
         "Web Attack": "Web Att."}


def fig_compare(runs: list[str], out: Path) -> None:
    """Matrices 8×8 moyennes par classe rare : réel (train réduit) puis chaque générateur (même régime) ;
    sous chaque matrice synthétique, écart absolu moyen à la matrice réelle sur les cases de variables."""
    data = [load_synthetic(r) for r in runs]
    regimes = {load_run_config(ROOT / "configs" / "gan" / f"{r}.yaml")["regime"] for r in runs}
    assert len(regimes) == 1, f"régimes différents : {regimes}"
    train, _, _, classes, rare, feats = data[0]
    mask = padding_mask(len(feats))
    labels = ["réel\n(train réduit)"]
    for r in runs:
        cfg = load_run_config(ROOT / "configs" / "gan" / f"{r}.yaml")
        arch = "convolutif" if cfg["model"].get("arch", "mlp") == "conv" else "MLP"
        labels.append(f"{cfg['variant']}\n({arch})")
    fig, axes = plt.subplots(len(labels), len(rare), figsize=(7.2, 0.9 * len(labels) + 0.35))
    for j, c in enumerate(rare):
        ref = train.Z[train.y == c].mean(0)
        for i in range(len(labels)):
            v = ref if i == 0 else data[i - 1][1][data[i - 1][2] == c].mean(0)
            ax = axes[i, j]
            im = ax.imshow(np.ma.masked_where(mask == 0, to_matrix(v[None, :])[0]), cmap=DIVERGING, vmin=-3, vmax=3)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.set_facecolor("#d9d9d9")
            if i > 0:
                ax.set_xlabel(f"|Δ| = {np.abs(v - ref).mean():.2f}".replace(".", ","), fontsize=6.5, color=INK2,
                              labelpad=2)
            if i == 0:
                ax.set_title(SHORT.get(classes[c], classes[c]), fontsize=7)
            if j == 0:
                ax.set_ylabel(labels[i], rotation=0, ha="right", va="center", color=INK2, fontsize=7.5)
    fig.colorbar(im, ax=axes, shrink=0.8, label="valeur normalisée (z)")
    fig.savefig(out / f"matrices8x8_{'_vs_'.join(runs)}.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--run")
    grp.add_argument("--compare", nargs="+", metavar="RUN")
    args = ap.parse_args()
    setup()
    if args.compare:
        fig_compare(args.compare, ROOT / "results" / "figures")
        print(f"-> results/figures/matrices8x8_{'_vs_'.join(args.compare)}.png")
        return
    out = ROOT / "results" / "figures" / "sanity"
    out.mkdir(parents=True, exist_ok=True)
    train, Zs, ys, classes, rare, feats = load_synthetic(args.run)
    fig_histograms(train, Zs, ys, classes, rare, feats, out, args.run)
    fig_correlations(train, Zs, ys, rare, out, args.run)
    fig_matrices(train, Zs, ys, classes, rare, len(feats), out, args.run)
    print(f"-> {out}/{args.run}_*.png")


if __name__ == "__main__":
    main()
