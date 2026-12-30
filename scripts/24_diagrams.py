"""Étape 24 — Schémas d'architecture (rapport et article) : chaîne complète, architecture du WGAN-GP conditionnel
et variante convolutive Cconv sur la matrice 8×8.

Les dimensions affichées (bruit, embedding, couches cachées, canaux, variables, classes, contraintes, budget) sont
lues dans configs/ et data/processed/ : aucune n'est saisie à la main.
Usage : python scripts/24_diagrams.py
Sorties : results/figures/architecture_pipeline.png, architecture_gan.png, architecture_conv.png (français)
          results/figures/en/architecture_pipeline.png, architecture_gan.png, architecture_conv.png (anglais)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.data import load_meta  # noqa: E402
from src.eval.figures import INK, INK2, SERIES, plt, setup  # noqa: E402
from src.utils import ROOT, load_config  # noqa: E402

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FILL = {"data": "#e9f2fc", "proc": "#f2f2f2", "gen": "#fdeee6", "eval": "#e6f7f3", "sel": "#fdf6e3"}
EDGE = {"data": SERIES[0], "proc": INK2, "gen": SERIES[1], "eval": SERIES[2], "sel": SERIES[3]}


def box(ax, x: float, y: float, w: float, h: float, text: str, kind: str, size: float = 7.5,
        dashed: bool = False) -> None:
    """Boîte arrondie centrée en (x, y), unités en pouces ; première ligne en gras, bloc de texte centré."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.2, linestyle="--" if dashed else "-"))
    lines = text.split("\n")
    th, bh = size * 1.25 / 72, (size - 1) * 1.3 / 72
    top = y + (th + 0.03 + bh * (len(lines) - 1)) / 2
    ax.text(x, top, lines[0], ha="center", va="top", fontsize=size, weight="bold", color=INK)
    if len(lines) > 1:
        ax.text(x, top - th - 0.03, "\n".join(lines[1:]), ha="center", va="top", fontsize=size - 1, color=INK,
                linespacing=1.3)


def arrow(ax, x0: float, y0: float, x1: float, y1: float, dashed: bool = False) -> None:
    """Flèche droite."""
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=1.1, color=INK2,
                                 shrinkA=0, shrinkB=0, linestyle="--" if dashed else "-"))


def path(ax, pts: list[tuple[float, float]], dashed: bool = False, head: bool = True) -> None:
    """Ligne brisée orthogonale ; flèche sur le dernier segment."""
    xs, ys = zip(*pts[:-1]) if head else zip(*pts)
    ax.plot(xs, ys, color=INK2, lw=1.1, linestyle="--" if dashed else "-", solid_capstyle="butt")
    if head:
        arrow(ax, *pts[-2], *pts[-1], dashed=dashed)


def canvas(w: float, h: float):
    """Figure dont les axes couvrent tout le dessin : 1 unité = 1 pouce (titre porté par la légende du document)."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def facts() -> dict:
    """Dimensions et budgets lus dans les fichiers du projet."""
    base = load_config("configs/gan/base.yaml")
    dcfg, meta = load_config(), load_meta()
    kept = json.loads((ROOT / "data" / "processed" / "constraints_kept.json").read_text(encoding="utf-8"))
    audit = (ROOT / "results" / "data_audit.md").read_text(encoding="utf-8")
    ncsv = int(re.search(r"- (\d+) fichiers CSV", audit).group(1))
    conv = load_config("configs/gan/Cconv_N50.yaml")["model"]
    return {"z": base["model"]["z_dim"], "emb": base["model"]["emb_dim"], "gh": base["model"]["g_hidden"],
            "dh": base["model"]["d_hidden"], "nf": meta["n_features"], "nc": len(meta["classes"]),
            "nrare": len(dcfg["reduced"]["rare_classes"]), "iters": base["train"]["iters"],
            "batch": base["train"]["batch"], "ncrit": base["train"]["n_critic"], "gp": base["train"]["gp_lambda"],
            "nkept": len(kept["kept"]), "ncsv": ncsv, "side": meta["matrix"]["side"],
            "gch": conv["g_channels"], "dch": conv["d_channels"]}


T = {
    "fr": {
        "src": "CIC-IDS2017\n8 fichiers CSV\n(flux CICFlowMeter)",
        "clean": "Nettoyage + partition\ntemporelle figée\ntrain / validation / test",
        "reduce": "Régime « peu de données »\nN = 50 ou 200 flux\npar classe rare ({nrare} classes)",
        "feat": "Représentation\n{nf} variables, log1p\n+ standardisation\n(matrice {side}×{side})",
        "gen": "WGAN-GP conditionnel\nA : standard\nB : A + pénalité de plausibilité\nC : B + tirage équilibré + AC-GAN\nmême budget : {iters} itérations, lot {batch}",
        "smote": "Référence SMOTE\n(interpolation entre voisins réels)",
        "sel": "Sélection du checkpoint\nsur la VALIDATION\n(Borda : F1 + fidélité)",
        "pp": "Post-traitement commun\n(bornes, entiers,\ncatégories, zéros)",
        "syn": "Flux synthétiques\nr × N par classe rare\n(r = 1 ou 4)",
        "eval": "Évaluation\nutilité (test réel), fidélité,\nplausibilité, mémorisation",
        "noise": "Bruit z\n~ N(0, I), dim {z}", "label": "Classe y\n(une des {nc})",
        "emb": "Embeddings de classe\nun pour G, un pour D\n(dimension {emb})",
        "G": "Générateur G (MLP)\n{gin} → {gh} → {nf}\nLeakyReLU(0,2)",
        "fake": "Flux synthétique x̃\n({nf} variables normalisées)",
        "real": "Flux réel x\n(train réduit)",
        "D": "Critique D (MLP)\n{din} → {dh} → 1, sans normalisation\nscore D(x, y) : perte de Wasserstein\n+ pénalité de gradient (λ = {gp:g})\n{ncrit} pas de D par pas de G",
        "score": "Score D(x, y)\nperte de Wasserstein\n+ pénalité de gradient (λ = {gp})",
        "pen": "(B) Pénalité de plausibilité\ninverse différentiable\nvers l'espace brut,\n{nkept} contraintes (résidus ReLU)",
        "aux": "(C) Tête auxiliaire AC-GAN\nMLP séparé {nf} → {dh} → {nc}\nentropie croisée :\napprise sur x réel,\nappliquée à x̃ pour guider G",
        "samp": "(C) Tirage\néquilibré des classes",
        "cg_title": "Générateur G", "cd_title": "Critique D",
        "cg_in": "Entrée\nz ({z}) + embedding\nde classe ({emb})",
        "cg_fc": "Dense\n→ {g0} × {s4} × {s4}",
        "cg_t1": "ConvT 4×4\npas 2\n→ {g1} × {s2} × {s2}",
        "cg_t2": "ConvT 4×4\npas 2\n→ {g2} × {side} × {side}",
        "cg_out": "Conv 3×3\n→ 1 × {side} × {side}",
        "cg_x": "Flux x̃\n{nf} premières cases ;\nremplissage ignoré",
        "cd_in": "Entrée 2 canaux\nflux x ou x̃\n+ carte de classe",
        "cd_c0": "Conv 3×3\n→ {d0} × {side} × {side}",
        "cd_c1": "Conv 4×4\npas 2\n→ {d1} × {s2} × {s2}",
        "cd_c2": "Conv 4×4\npas 2\n→ {d2} × {s4} × {s4}",
        "cd_lin": "Linéaire\n→ score D(x, y)",
        "cd_aux": "(C) Tête AC-GAN\ncorps convolutif\nidentique, flux seul\n→ {nc} classes",
        "c_note": "LeakyReLU(0,2) après chaque couche cachée, aucune normalisation par lot ; "
                  "pertes, pénalité, tirage et budget identiques à C",
    },
    "en": {
        "src": "CIC-IDS2017\n8 CSV files\n(CICFlowMeter flows)",
        "clean": "Cleaning + frozen\ntemporal split\ntrain / validation / test",
        "reduce": "Low-data regime\nN = 50 or 200 flows\nper rare class ({nrare} classes)",
        "feat": "Representation\n{nf} features, log1p\n+ standardization\n({side}×{side} matrix)",
        "gen": "Conditional WGAN-GP\nA: standard\nB: A + plausibility penalty\nC: B + balanced sampling + AC-GAN\nsame budget: {iters} iterations, batch {batch}",
        "smote": "SMOTE baseline\n(interpolation between real neighbours)",
        "sel": "Checkpoint selection\non VALIDATION\n(Borda: F1 + fidelity)",
        "pp": "Common post-processing\n(bounds, integers,\ncategories, zeros)",
        "syn": "Synthetic flows\nr × N per rare class\n(r = 1 or 4)",
        "eval": "Evaluation\nutility (real test), fidelity,\nplausibility, memorization",
        "noise": "Noise z\n~ N(0, I), dim {z}", "label": "Class y\n(one of {nc})",
        "emb": "Class embeddings\none for G, one for D\n(dimension {emb})",
        "G": "Generator G (MLP)\n{gin} → {gh} → {nf}\nLeakyReLU(0.2)",
        "fake": "Synthetic flow x̃\n({nf} normalized features)",
        "real": "Real flow x\n(reduced train)",
        "D": "Critic D (MLP)\n{din} → {dh} → 1, no normalization\nscore D(x, y): Wasserstein loss\n+ gradient penalty (λ = {gp:g})\n{ncrit} critic steps per generator step",
        "score": "Score D(x, y)\nWasserstein loss\n+ gradient penalty (λ = {gp})",
        "pen": "(B) Plausibility penalty\ndifferentiable inverse\nto the raw feature space,\n{nkept} constraints (ReLU residuals)",
        "aux": "(C) AC-GAN auxiliary head\nseparate MLP {nf} → {dh} → {nc}\ncross-entropy:\ntrained on real x,\napplied to x̃ to guide G",
        "samp": "(C) Balanced\nclass sampling",
        "cg_title": "Generator G", "cd_title": "Critic D",
        "cg_in": "Input\nz ({z}) + class\nembedding ({emb})",
        "cg_fc": "Dense\n→ {g0} × {s4} × {s4}",
        "cg_t1": "ConvT 4×4\nstride 2\n→ {g1} × {s2} × {s2}",
        "cg_t2": "ConvT 4×4\nstride 2\n→ {g2} × {side} × {side}",
        "cg_out": "Conv 3×3\n→ 1 × {side} × {side}",
        "cg_x": "Flow x̃\nfirst {nf} cells;\npadding ignored",
        "cd_in": "2-channel input\nflow x or x̃\n+ class map",
        "cd_c0": "Conv 3×3\n→ {d0} × {side} × {side}",
        "cd_c1": "Conv 4×4\nstride 2\n→ {d1} × {s2} × {s2}",
        "cd_c2": "Conv 4×4\nstride 2\n→ {d2} × {s4} × {s4}",
        "cd_lin": "Linear\n→ score D(x, y)",
        "cd_aux": "(C) AC-GAN head\nsame conv body,\nflow only\n→ {nc} classes",
        "c_note": "LeakyReLU(0.2) after each hidden layer, no batch normalization; "
                  "losses, penalty, sampling and budget identical to C",
    },
}


def labels(lang: str, f: dict) -> dict[str, str]:
    """Libellés de la langue, dimensions substituées."""
    g = dict(f)
    g["gin"], g["din"] = f["z"] + f["emb"], f["nf"] + f["emb"]
    g["gh"] = f"{f['gh'][0]} ×{len(f['gh'])}"
    g["dh"] = f"{f['dh'][0]} ×{len(f['dh'])}"
    (g["g0"], g["g1"], g["g2"]), (g["d0"], g["d1"], g["d2"]) = f["gch"], f["dch"]
    g["s2"], g["s4"] = f["side"] // 2, f["side"] // 4
    return {k: v.format(**g) for k, v in T[lang].items()}


def pipeline(lang: str, f: dict, out: Path) -> None:
    """Chaîne complète en trois rangées (préparation, génération, sorties) ; SMOTE en parallèle des GAN."""
    L = labels(lang, f)
    W, H = 7.0, 4.75
    fig, ax = canvas(W, H)
    xs, w = (1.13, 3.5, 5.87), 2.15
    y1, y2, ys, y3 = 4.2, 2.62, 1.68, 0.45
    for x, k, kind in zip(xs, ["src", "clean", "reduce"], ["data", "proc", "proc"]):
        box(ax, x, y1, w, 0.95, L[k], kind)
    box(ax, xs[0], y2, w, 0.95, L["feat"], "proc")
    box(ax, xs[1], y2, w, 1.05, L["gen"], "gen", size=7.5)
    box(ax, xs[1], ys, w, 0.5, L["smote"], "gen", size=7, dashed=True)
    box(ax, xs[2], y2, w, 0.95, L["sel"], "sel")
    for x, k, kind in zip(xs, ["pp", "syn", "eval"], ["proc", "gen", "eval"]):
        box(ax, x, y3, w, 0.8, L[k], kind)
    for row in (y1, y3):
        for a, b in zip(xs[:-1], xs[1:]):
            arrow(ax, a + w / 2, row, b - w / 2, row)
    arrow(ax, xs[0] + w / 2, y2 + 0.1, xs[1] - w / 2, y2 + 0.1)
    path(ax, [(xs[0] + w / 2 - 0.25, y2 - 0.475), (xs[0] + w / 2 - 0.25, ys), (xs[1] - w / 2, ys)], dashed=True)
    arrow(ax, xs[1] + w / 2, y2 + 0.1, xs[2] - w / 2, y2 + 0.1)
    path(ax, [(xs[2], y1 - 0.475), (xs[2], 3.45), (xs[0], 3.45), (xs[0], y2 + 0.475)])
    path(ax, [(xs[2], y2 - 0.475), (xs[2], 1.13), (xs[0], 1.13), (xs[0], y3 + 0.4)])
    path(ax, [(xs[1], ys - 0.25), (xs[1], 1.13)], dashed=True, head=False)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def gan(lang: str, f: dict, out: Path) -> None:
    """Architecture du WGAN-GP conditionnel ; ajouts de B (pénalité) et C (tirage, tête AC-GAN) en pointillés."""
    L = labels(lang, f)
    W, H = 7.2, 4.15
    fig, ax = canvas(W, H)
    c1, c2, c3, c4, bus = 0.75, 2.4, 4.3, 6.33, 5.36
    w1, w2, w3, w4 = 1.4, 1.5, 1.95, 1.7
    top, mid, bot = 3.62, 2.25, 0.62
    box(ax, c1, top, w1, 0.7, L["noise"], "data")
    box(ax, c1, mid, w1, 0.7, L["label"], "data")
    box(ax, c1, bot + 0.2, w1, 0.7, L["samp"], "sel", dashed=True)
    box(ax, c2, mid, w2, 0.8, L["emb"], "proc")
    box(ax, c2, top, w2, 0.8, L["G"], "gen")
    box(ax, c3, top, w3, 0.65, L["fake"], "gen")
    box(ax, c3, mid, w3, 1.15, L["D"], "proc")
    box(ax, c3, bot, w3, 0.6, L["real"], "data")
    box(ax, c4, top - 0.05, w4, 0.95, L["pen"], "sel", size=7, dashed=True)
    box(ax, c4, 1.25, w4, 1.35, L["aux"], "sel", size=7, dashed=True)
    arrow(ax, c1 + w1 / 2, top, c2 - w2 / 2, top)
    arrow(ax, c1 + w1 / 2, mid, c2 - w2 / 2, mid)
    arrow(ax, c1, bot + 0.55, c1, mid - 0.35, dashed=True)
    arrow(ax, c2, mid + 0.4, c2, top - 0.4)
    arrow(ax, c2 + w2 / 2, top, c3 - w3 / 2, top)
    arrow(ax, c2 + w2 / 2, mid, c3 - w3 / 2, mid)
    arrow(ax, c3, top - 0.325, c3, mid + 0.575)
    arrow(ax, c3, bot + 0.3, c3, mid - 0.575)
    arrow(ax, c3 + w3 / 2, top, c4 - w4 / 2, top, dashed=True)
    path(ax, [(c3 + w3 / 2, top - 0.2), (bus, top - 0.2), (bus, 1.6), (c4 - w4 / 2, 1.6)], dashed=True)
    arrow(ax, c3 + w3 / 2, bot, c4 - w4 / 2, bot, dashed=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def conv(lang: str, f: dict, out: Path) -> None:
    """Variante Cconv : générateur et critique convolutifs sur la matrice side×side (une rangée chacun)."""
    L = labels(lang, f)
    W, H = 7.2, 3.15
    fig, ax = canvas(W, H)
    w, h, step = 1.06, 0.8, 1.19
    xs = [0.6 + i * step for i in range(6)]
    yg, yd = 2.42, 0.98
    for y, key in ((yg, "cg_title"), (yd, "cd_title")):
        ax.text(xs[0] - w / 2, y + h / 2 + 0.06, L[key], ha="left", va="bottom", fontsize=8, weight="bold",
                color=INK)
    gkeys = ["cg_in", "cg_fc", "cg_t1", "cg_t2", "cg_out", "cg_x"]
    dkeys = ["cd_in", "cd_c0", "cd_c1", "cd_c2", "cd_lin"]
    for x, k in zip(xs, gkeys):
        box(ax, x, yg, w, h, L[k], "data" if k in ("cg_in", "cg_x") else "gen", size=7)
    for x, k in zip(xs, dkeys):
        box(ax, x, yd, w, h, L[k], "data" if k == "cd_in" else "proc", size=7)
    box(ax, xs[5], yd, w, h, L["cd_aux"], "sel", size=7, dashed=True)
    for a, b in zip(xs[:5], xs[1:]):
        arrow(ax, a + w / 2, yg, b - w / 2, yg)
    for a, b in zip(xs[:4], xs[1:5]):
        arrow(ax, a + w / 2, yd, b - w / 2, yd)
    ymid = (yg - h / 2 + yd + h / 2) / 2 + 0.12
    path(ax, [(xs[5], yg - h / 2), (xs[5], ymid), (xs[0] + 0.38, ymid), (xs[0] + 0.38, yd + h / 2)])
    path(ax, [(xs[0], yd - h / 2), (xs[0], 0.38), (xs[5], 0.38), (xs[5], yd - h / 2)], dashed=True)
    ax.text(W / 2, 0.1, L["c_note"], ha="center", va="bottom", fontsize=6.5, color=INK2)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    setup()
    plt.rcParams["axes.grid"] = False
    f = facts()
    for lang, d in (("fr", ROOT / "results" / "figures"), ("en", ROOT / "results" / "figures" / "en")):
        d.mkdir(parents=True, exist_ok=True)
        pipeline(lang, f, d / "architecture_pipeline.png")
        gan(lang, f, d / "architecture_gan.png")
        conv(lang, f, d / "architecture_conv.png")
    print({k: v for k, v in f.items()})


if __name__ == "__main__":
    main()
