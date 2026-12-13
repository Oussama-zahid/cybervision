"""Étape 20 — Robustesse numérique de l'utilité : décalage de ±1 ulp (float32) des lignes ajoutées.

Constat (préparation de la soutenance) : un changement de version de pandas a modifié certaines valeurs au dernier
bit ; le MLP réentraîné sur « train N50 + C » ne redonnait plus le F1 de la grille, alors que LightGBM le redonnait.
Protocole : pour chaque exécution de la grille avec augmentation, on réentraîne le même classifieur (même graine)
après avoir décalé les lignes AJOUTÉES (SMOTE ou synthétiques) d'un ulp vers le haut, puis vers le bas
(np.nextafter en float32) ; les lignes réelles ne changent pas. La version « telle quelle » est celle de la grille
(results/utility/main/runs.csv). Un résultat robuste ne doit pas bouger.
Plan : N50 — augmentations {SMOTE, A, B, C} × r ∈ {1, 4} × {LightGBM, MLP} × graines {0, 1, 2} ;
       N200 — mêmes augmentations et modèles, r = 4, graine 0 (contraste, indicatif).
Analyse (sur le test, a posteriori, aucune sélection) : amplitude max − min du F1 macro sur les trois versions ;
pour chaque comparaison appariée N50 de la grille, intervalle des différences de F1 moyen (3 graines) sur toutes les
combinaisons de versions des deux méthodes : le signe est « stable » s'il ne change pas.
Usage : python scripts/20_robustness.py [--config configs/utility.yaml]
Sorties : results/robustness/{runs.csv (reprise automatique), amplitude.csv, paired_stability.csv, summary.json}
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.augment import concat_synthetic  # noqa: E402
from src.eval.classifiers import make_classifier  # noqa: E402
from src.eval.data import Split, load_meta, load_split, load_transformer  # noqa: E402
from src.eval.metrics import confusion, per_class, summary  # noqa: E402
from src.eval.synthetic import generator_run, load_synthetic, smote_rows  # noqa: E402
from src.utils import ROOT, load_config, load_run_config, set_seed, write_json  # noqa: E402

AUGS = ["smote", "A", "B", "C"]
SHIFTS = {"+1ulp": np.inf, "-1ulp": -np.inf}
PLAN = {"reduced_N50": {"ratios": [1, 4], "seeds": [0, 1, 2]}, "reduced_N200": {"ratios": [4], "seeds": [0]}}


def added_rows(cfg: dict, regime: str, aug: str, train: Split, rare: list[int], ratio: float, seed: int,
               tf) -> tuple[np.ndarray, np.ndarray]:
    """Lignes ajoutées par la grille d'utilité pour cette exécution (espace normalisé, float32)."""
    if aug == "smote":
        return smote_rows(train, rare, ratio, cfg["smote"]["k_neighbors"], seed)
    syn = load_synthetic(generator_run(cfg["generators"], regime, aug), ratio, seed)
    return tf.transform(syn).astype(np.float32), syn["y"].to_numpy(np.int64)


def metrics_row(y: np.ndarray, pred: np.ndarray, classes: list[str], rare: list[int]) -> dict[str, float]:
    """F1 macro, rappel moyen des rares et rappel par classe rare."""
    row = summary(y, pred, len(classes), rare)
    rec = per_class(confusion(y, pred, len(classes)))["recall"]
    row.update({f"recall[{classes[c]}]": float(rec[c]) for c in rare})
    return row


def run_all(cfg: dict, classes: list[str], rare: list[int], out_csv: Path) -> None:
    """Exécute toutes les combinaisons manquantes (une ligne écrite par exécution terminée)."""
    tf, test = load_transformer(), load_split("test")
    done = set(pd.read_csv(out_csv)["key"]) if out_csv.exists() else set()
    for regime, plan in PLAN.items():
        train = load_split("train", f"{regime}_train_ids")
        for aug, ratio, model, seed in itertools.product(AUGS, plan["ratios"], cfg["models"], plan["seeds"]):
            todo = [s for s in SHIFTS if f"{regime}|{aug}|{ratio}|{model}|{seed}|{s}" not in done]
            if not todo:
                continue
            Za, ya = added_rows(cfg, regime, aug, train, rare, ratio, seed, tf)
            for shift in todo:
                t0 = time.time()
                Zp = np.nextafter(Za, np.float32(SHIFTS[shift]))
                Z, y = concat_synthetic(train.Z, train.y, Zp, ya)
                set_seed(seed)
                pred = make_classifier(model, seed, cfg["classifiers"][model]).fit(Z, y).predict(test.Z)
                row = {"key": f"{regime}|{aug}|{ratio}|{model}|{seed}|{shift}", "regime": regime, "augmenter": aug,
                       "ratio": ratio, "model": model, "seed": seed, "shift": shift,
                       **metrics_row(test.y, pred.astype(np.int64), classes, rare), "seconds": round(time.time() - t0, 1)}
                pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
                print(f"{row['key']}: F1m={row['f1_macro']:.4f} ({row['seconds']:.0f}s)", flush=True)


def with_grid(rob: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Ajoute la version « telle quelle » (grille) à chaque configuration étudiée."""
    keys = ["regime", "augmenter", "ratio", "model", "seed"]
    g = grid.merge(rob[keys].drop_duplicates(), on=keys)
    g = g[[c for c in rob.columns if c in g.columns]].assign(shift="0")
    return pd.concat([g, rob], ignore_index=True)


def amplitude_table(allv: pd.DataFrame) -> pd.DataFrame:
    """Amplitudes par configuration : par exécution (max, moyenne) et sur le F1 moyen des graines."""
    rows = []
    for (reg, aug, ratio, model), g in allv.groupby(["regime", "augmenter", "ratio", "model"], sort=False):
        per_run = g.groupby("seed")["f1_macro"].agg(lambda v: v.max() - v.min())
        mean_by_shift = g.groupby("shift")["f1_macro"].mean()
        slow = g.groupby("seed")["recall[DoS Slowhttptest]"].agg(lambda v: v.max() - v.min())
        rows.append({"regime": reg, "augmenter": aug, "ratio": ratio, "model": model, "n_seeds": g["seed"].nunique(),
                     "f1_grid_mean": mean_by_shift["0"], "f1_plus_mean": mean_by_shift["+1ulp"],
                     "f1_minus_mean": mean_by_shift["-1ulp"],
                     "amp_seedmean": mean_by_shift.max() - mean_by_shift.min(),
                     "amp_run_max": per_run.max(), "amp_run_mean": per_run.mean(),
                     "amp_recall_slowhttptest_max": slow.max()})
    return pd.DataFrame(rows)


def paired_stability(allv: pd.DataFrame, paired: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Pour chaque comparaison N50 : différences de F1 moyen sur toutes les combinaisons de versions."""
    n50 = allv[allv["regime"] == "reduced_N50"]

    def versions(aug: str, ratio: int, model: str) -> list[float]:
        if aug == "none":  # aucune ligne ajoutée : une seule version
            return [grid[(grid.regime == "reduced_N50") & (grid.augmenter == "none") & (grid.model == model)]["f1_macro"].mean()]
        g = n50[(n50.augmenter == aug) & (n50.ratio == ratio) & (n50.model == model)]
        return g.groupby("shift")["f1_macro"].mean().tolist()

    rows = []
    for r in paired[paired["regime"] == "reduced_N50"].itertuples():
        diffs = [a - b for a, b in itertools.product(versions(r.a, r.ratio, r.model), versions(r.b, r.ratio, r.model))]
        rows.append({"model": r.model, "ratio": r.ratio, "a": r.a, "b": r.b, "f1_macro_diff": r.f1_macro_diff,
                     "f1_macro_p_holm": r.f1_macro_p_holm, "diff_min": min(diffs), "diff_max": max(diffs),
                     "sign_stable": bool(min(diffs) > 0 or max(diffs) < 0)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/utility.yaml")
    ap.add_argument("--out", default="results/robustness")
    args = ap.parse_args()
    cfg, dcfg = load_run_config(args.config), load_config()
    classes = load_meta()["classes"]
    rare = [classes.index(c) for c in dcfg["reduced"]["rare_classes"]]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    run_all(cfg, classes, rare, out / "runs.csv")

    grid = pd.read_csv(ROOT / "results" / "utility" / "main" / "runs.csv")
    allv = with_grid(pd.read_csv(out / "runs.csv"), grid)
    amp = amplitude_table(allv)
    amp.to_csv(out / "amplitude.csv", index=False)
    stab = paired_stability(allv, pd.read_csv(ROOT / "results" / "utility" / "main" / "paired.csv"), grid)
    stab.to_csv(out / "paired_stability.csv", index=False)
    sig = stab["f1_macro_p_holm"] < 0.05
    n50 = amp[amp.regime == "reduced_N50"]
    n200 = amp[amp.regime == "reduced_N200"]
    summ = {"n_runs_shifted": int(len(pd.read_csv(out / "runs.csv"))),
            "n50": {m: {"amp_run_max": float(n50[n50.model == m]["amp_run_max"].max()),
                        "amp_seedmean_max": float(n50[n50.model == m]["amp_seedmean"].max()),
                        "amp_recall_slowhttptest_max": float(n50[n50.model == m]["amp_recall_slowhttptest_max"].max())}
                    for m in cfg["models"]},
            "n200": {m: {"amp_run_max": float(n200[n200.model == m]["amp_run_max"].max())} for m in cfg["models"]},
            "paired_n50": {"n": int(len(stab)), "sign_stable": int(stab["sign_stable"].sum()),
                           "significant_holm": int(sig.sum()), "significant_and_stable": int((sig & stab["sign_stable"]).sum()),
                           "significant_but_unstable": int((sig & ~stab["sign_stable"]).sum())}}
    write_json(summ, out / "summary.json")
    print(amp.round(4).to_string(index=False))
    print(stab.round(4).to_string(index=False))
    print(summ)


if __name__ == "__main__":
    main()
