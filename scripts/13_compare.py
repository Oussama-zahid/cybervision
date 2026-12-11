"""Étape 13 — Comparaisons appariées des augmentations (test réel, bootstrap apparié, correction de Holm).

Pour chaque régime, modèle et ratio, et chaque paire [a, b] pré-spécifiée dans configs/utility.yaml :
différence a - b du F1 macro et du rappel macro des classes rares (métriques moyennées sur les 3 graines),
IC 95 % percentile et p bootstrap bilatéral sur les MÊMES rééchantillons du test ; p ajustés par Holm
(famille = toutes les comparaisons de F1 macro). Aucune sélection : évaluation finale uniquement.
Usage : python scripts/13_compare.py [--config configs/utility.yaml] [--runs results/utility/main]
Sorties : <runs>/paired.csv, <runs>/paired.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.data import load_meta, load_split  # noqa: E402
from src.eval.metrics import holm, paired_bootstrap_diff  # noqa: E402
from src.utils import ROOT, load_config, load_run_config  # noqa: E402


def preds_for(runs: pd.DataFrame, regime: str, aug: str, ratio: float, model: str) -> list[np.ndarray]:
    """Prédictions test des graines d'une configuration (ratio ignoré pour « none »)."""
    sel = runs[(runs.regime == regime) & (runs.augmenter == aug) & (runs.model == model)]
    if aug != "none":
        sel = sel[sel.ratio == ratio]
    sel = sel.sort_values("seed")
    return [np.load(ROOT / "runs" / "utility_preds" / f"{t}.npz")["test"] for t in sel["tag"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/utility.yaml")
    ap.add_argument("--runs", default="results/utility/main")
    ap.add_argument("--n-boot", type=int, default=None)
    args = ap.parse_args()
    cfg, dcfg = load_run_config(args.config), load_config()
    classes = load_meta()["classes"]
    rare = [classes.index(c) for c in dcfg["reduced"]["rare_classes"]]
    y = load_split("test").y
    runs = pd.read_csv(ROOT / args.runs / "runs.csv")
    b = cfg["bootstrap"]
    n_boot = args.n_boot or b["n"]
    rows = []
    for regime in cfg["regimes"]:
        for model in cfg["models"]:
            for ratio in cfg["ratios"]:
                for a, c in cfg["comparisons"]:
                    pa, pc = preds_for(runs, regime, a, ratio, model), preds_for(runs, regime, c, ratio, model)
                    if not pa or not pc or len(pa) != len(pc):
                        print(f"[{regime} {model} r{ratio}] {a} vs {c} : graines manquantes, ignoré")
                        continue
                    res = paired_bootstrap_diff(y, pa, pc, len(classes), rare, n_boot, b["alpha"], b["seed"])
                    row = {"regime": regime, "model": model, "ratio": ratio, "a": a, "b": c, "n_seeds": len(pa)}
                    for key, r in res.items():
                        row.update({f"{key}_{k}": v for k, v in r.items()})
                    rows.append(row)
                    print(f"[{regime} {model} r{ratio}] {a}-{c}: dF1={row['f1_macro_diff']:+.4f} "
                          f"[{row['f1_macro_ci_lo']:+.4f}; {row['f1_macro_ci_hi']:+.4f}]", flush=True)
    df = pd.DataFrame(rows)
    df["f1_macro_p_holm"] = holm(df["f1_macro_p_boot"].to_numpy())
    df["recall_rare_p_holm"] = holm(df["recall_rare_p_boot"].to_numpy())
    out = ROOT / args.runs
    df.to_csv(out / "paired.csv", index=False)
    cols = ["regime", "model", "ratio", "a", "b", "f1_macro_diff", "f1_macro_ci_lo", "f1_macro_ci_hi",
            "f1_macro_p_holm", "recall_rare_diff", "recall_rare_ci_lo", "recall_rare_ci_hi", "recall_rare_p_holm"]
    (out / "paired.md").write_text(
        f"# Comparaisons appariées (a - b), test réel, bootstrap apparié n = {n_boot}, Holm sur {len(df)} tests\n\n"
        + df[cols].to_markdown(index=False, floatfmt=".4f") + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
