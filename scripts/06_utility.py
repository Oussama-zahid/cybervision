"""Étape 6 — Grille d'utilité (baselines du Jour 1 ; réutilisée pour A/B/C au Jour 3).

Usage : python scripts/06_utility.py --config configs/baselines.yaml [--out results/utility/baselines]
        python scripts/06_utility.py --config configs/utility.yaml --out results/utility/main
Variantes génératives : fichiers data/synthetic/ produits par scripts/10_generate_synthetic.py (même quantité
que SMOTE : ratio × n_train par classe rare ; un fichier par graine de classifieur).
Test réel uniquement pour l'évaluation finale ; prédictions val sauvegardées pour les sélections futures.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.data import load_meta, load_split, load_transformer  # noqa: E402
from src.eval.augment import concat_synthetic  # noqa: E402
from src.eval.utility import aggregate, make_augmenter, per_run_row, run_one, run_tag  # noqa: E402
from src.utils import ROOT, load_config, load_run_config, set_seed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baselines.yaml")
    ap.add_argument("--out", default="results/utility/baselines")
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()

    cfg, dcfg = load_run_config(args.config), load_config()
    meta = load_meta()
    classes = meta["classes"]
    rare = [classes.index(c) for c in dcfg["reduced"]["rare_classes"]]
    out = ROOT / args.out
    pred_dir = ROOT / "runs" / "utility_preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    runs_csv = out / "runs.csv"
    if cfg.get("reuse") and not runs_csv.exists():  # exécutions identiques déjà faites (même protocole)
        prev = pd.read_csv(ROOT / cfg["reuse"])
        prev = prev[prev["model"].isin(cfg["models"]) & prev["regime"].isin(cfg["regimes"])]
        prev.to_csv(runs_csv, index=False)
        print(f"{len(prev)} exécutions réutilisées depuis {cfg['reuse']}")
    done = set(pd.read_csv(runs_csv)["tag"]) if runs_csv.exists() else set()
    tf = load_transformer()
    choice_path = ROOT / "results" / "gan" / "lambda_choice.json"
    lam_choice = json.loads(choice_path.read_text(encoding="utf-8")) if choice_path.exists() else {}

    def generator_run(regime: str, aug: str) -> str:
        """Nom du run générateur d'une variante ; B « auto » = λ retenu sur la validation."""
        name = cfg["generators"][regime][aug]
        return lam_choice[regime]["chosen_run"] if name == "auto" else name

    def make_loader(regime: str):
        def loader(aug: str, Z: np.ndarray, y: np.ndarray, r: float, s: int):
            sys.path.insert(0, str(ROOT / "scripts"))
            from importlib import import_module
            path = import_module("10_generate_synthetic").synthetic_path(generator_run(regime, aug), r, s)
            syn = pd.read_parquet(path)
            return concat_synthetic(Z, y, tf.transform(syn).astype(np.float32), syn["y"].to_numpy(np.int64))
        return loader

    if "generators" in cfg:  # trace : run générateur effectivement utilisé par variante
        resolved = {reg: {aug: generator_run(reg, aug) for aug in m if lam_choice.get(reg) or m[aug] != "auto"}
                    for reg, m in cfg["generators"].items()}
        (out / "generators_resolved.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    test = load_split("test")
    models = args.models or cfg["models"]
    for regime in cfg["regimes"]:
        train = load_split("train", f"{regime}_train_ids")
        val = load_split("val", f"{regime}_val_ids")
        for aug in cfg["augmenters"]:
            fn = make_augmenter(aug, rare, cfg, make_loader(regime))
            for ratio in ([0] if aug == "none" else cfg["ratios"]):
                for model in models:
                    for seed in cfg["seeds"]:
                        tag = run_tag(regime, aug, ratio, model, seed)
                        if tag in done:
                            continue
                        set_seed(seed)
                        res = run_one(train, {"test": test, "val": val}, fn, ratio, model, seed,
                                      cfg["classifiers"])
                        np.savez_compressed(pred_dir / f"{tag}.npz", **res["preds"])
                        keys = {"regime": regime, "augmenter": aug, "ratio": ratio, "model": model, "seed": seed}
                        extra = {"n_train": res["n_train"], "n_added": res["n_added"],
                                 "seconds": round(res["seconds"], 1)}
                        row = per_run_row(tag, keys, test.y, res["preds"]["test"], classes, rare, extra)
                        pd.DataFrame([row]).to_csv(runs_csv, mode="a", header=not runs_csv.exists(), index=False)
                        print(f"{tag}: F1m={row['f1_macro']:.4f} Rrare={row['recall_rare']:.4f} "
                              f"({res['seconds']:.0f}s)", flush=True)

    runs = pd.read_csv(runs_csv)
    agg = aggregate(runs, pred_dir, test.y, len(classes), rare, cfg["bootstrap"],
                    ["regime", "augmenter", "ratio", "model"])
    agg.to_csv(out / "summary.csv", index=False)
    cols = ["regime", "augmenter", "ratio", "model", "f1_macro_mean", "f1_macro_std", "f1_macro_ci_lo",
            "f1_macro_ci_hi", "recall_rare_mean", "recall_rare_ci_lo", "recall_rare_ci_hi"]
    (out / "summary.md").write_text(agg[cols].round(4).to_markdown(index=False), encoding="utf-8")
    print(agg[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
