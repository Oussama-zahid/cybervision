"""Étape 22 — Grille des plus proches voisins (mémorisation, contrôle visuel et tabulaire).

Pour chaque régime, chaque méthode (SMOTE, A, B, C ; ratio 4, graine 0 : les lignes de la grille d'utilité) et chaque
classe rare : le flux synthétique le PLUS PROCHE du train réduit (pire cas pour la mémorisation) et un flux de DCR
médiane, chacun à côté de son plus proche voisin réel d'entraînement de la même classe (distance euclidienne dans
l'espace normalisé, comme results/memorization/). Seuil de quasi-doublon τ : results/memorization/thresholds.json
(fixé sur la validation).
Usage : python scripts/22_nn_grid.py
Sorties : results/memorization/nn_grid.csv (une ligne par paire : DCR, τ, rapport),
          results/memorization/nn_pairs.csv (les deux flux de chaque paire, 53 variables en unités brutes),
          results/figures/nn_grid_N50.png, results/figures/nn_grid_N200.png (matrices 8×8 synthétique | voisin réel)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.encode8x8 import to_matrix  # noqa: E402
from src.eval.data import load_meta, load_split, load_transformer, load_zero_snap  # noqa: E402
from src.eval.figures import DIVERGING, INK2, plt, setup  # noqa: E402
from src.eval.postprocess import postprocess, to_raw  # noqa: E402
from src.eval.synthetic import generator_run, load_synthetic, smote_rows  # noqa: E402
from src.utils import ROOT, load_config, load_run_config  # noqa: E402

VARIANTS = ["smote", "A", "B", "C"]
LABEL = {"smote": "SMOTE", "A": "A", "B": "B", "C": "C"}
RATIO, SEED = 4, 0


def candidates(cfg: dict, regime: str, train, rare: list[int], tf, spec: dict, snap: dict):
    """(Z normalisé, y, tableau brut post-traité) des lignes ajoutées par chaque méthode."""
    out = {}
    Zs, ys = smote_rows(train, rare, RATIO, cfg["smote"]["k_neighbors"], SEED)
    out["smote"] = (Zs, ys, postprocess(to_raw(Zs, tf), tf, spec, snap))
    for v in ("A", "B", "C"):
        df = load_synthetic(generator_run(cfg["generators"], regime, v), RATIO, SEED)
        out[v] = (tf.transform(df).astype(np.float32), df["y"].to_numpy(np.int64), df[tf.features])
    return out


def pairs_for(Zs, ys, raw_s, train, c: int) -> list[dict]:
    """Paires (synthétique, voisin réel) de DCR minimale et médiane pour la classe c."""
    q, r = np.flatnonzero(ys == c), np.flatnonzero(train.y == c)
    dist, idx = NearestNeighbors(n_neighbors=1).fit(train.Z[r]).kneighbors(Zs[q])
    dist, idx = dist[:, 0], r[idx[:, 0]]
    order = np.argsort(dist, kind="stable")
    picks = {"min": order[0], "median": order[len(order) // 2]}
    return [{"kind": k, "dcr": float(dist[i]), "syn_pos": int(q[i]), "real_pos": int(idx[i])} for k, i in picks.items()]


def figure(grid: pd.DataFrame, mats: dict, regime: str, classes: list[str], rare: list[int], out: Path) -> None:
    """Lignes = classes rares ; pour chaque méthode : synthétique le plus proche | son voisin réel."""
    setup()
    fig, axes = plt.subplots(len(rare), 2 * len(VARIANTS), figsize=(2 * len(VARIANTS) * 1.05, len(rare) * 1.2))
    for i, c in enumerate(rare):
        for j, v in enumerate(VARIANTS):
            row = grid[(grid.regime == regime) & (grid.variant == v) & (grid["class"] == classes[c]) & (grid.kind == "min")].iloc[0]
            for k, (m, title) in enumerate([(mats[(regime, v, c)][0], f"{LABEL[v]} synth."), (mats[(regime, v, c)][1], "voisin réel")]):
                ax = axes[i, 2 * j + k]
                ax.imshow(to_matrix(m[None, :])[0], cmap=DIVERGING, vmin=-3, vmax=3)
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                if i == 0:
                    ax.set_title(title, fontsize=7)
                if k == 1:
                    ax.set_xlabel(f"DCR {row.dcr:.3g}", fontsize=6, color=INK2)
            if j == 0:
                axes[i, 0].set_ylabel(classes[c], fontsize=6, rotation=0, ha="right", va="center")
    fig.suptitle(f"{regime.replace('reduced_', 'N = ')} : flux synthétique le plus proche du train réduit et son plus "
                 f"proche voisin réel (même classe) ; τ = {grid[grid.regime == regime]['tau'].iloc[0]:.3g}", fontsize=8)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    cfg, dcfg = load_run_config("configs/utility.yaml"), load_config()
    classes = load_meta()["classes"]
    rare = [classes.index(c) for c in dcfg["reduced"]["rare_classes"]]
    tf, spec, snap = load_transformer(), load_config("configs/constraints.yaml"), load_zero_snap()
    taus = json.loads((ROOT / "results" / "memorization" / "thresholds.json").read_text(encoding="utf-8"))
    rows, pair_rows, mats = [], [], {}
    for regime in cfg["regimes"]:
        train = load_split("train", f"{regime}_train_ids")
        tau = taus[regime]["tau"]
        for v, (Zs, ys, raw_s) in candidates(cfg, regime, train, rare, tf, spec, snap).items():
            for c in rare:
                for p in pairs_for(Zs, ys, raw_s, train, c):
                    rows.append({"regime": regime, "variant": v, "class": classes[c], "kind": p["kind"], "dcr": p["dcr"],
                                 "tau": tau, "dcr_over_tau": p["dcr"] / tau, "below_tau": p["dcr"] <= tau})
                    base = {"regime": regime, "variant": v, "class": classes[c], "kind": p["kind"]}
                    pair_rows.append({**base, "role": "synthetique", **raw_s.iloc[p["syn_pos"]][tf.features].to_dict()})
                    pair_rows.append({**base, "role": "voisin_reel_train",
                                      **train.raw.iloc[p["real_pos"]][tf.features].to_dict()})
                    if p["kind"] == "min":
                        mats[(regime, v, c)] = (Zs[p["syn_pos"]], train.Z[p["real_pos"]])
    grid = pd.DataFrame(rows)
    out = ROOT / "results" / "memorization"
    grid.to_csv(out / "nn_grid.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(out / "nn_pairs.csv", index=False)
    for regime in cfg["regimes"]:
        figure(grid, mats, regime, classes, rare, ROOT / "results" / "figures" / f"nn_grid_{regime.replace('reduced_', '')}.png")
    print(grid.groupby(["regime", "variant", "kind"])["dcr_over_tau"].min().round(2).to_string())
    print("paires sous τ :", int(grid["below_tau"].sum()), "/", len(grid))


if __name__ == "__main__":
    main()
