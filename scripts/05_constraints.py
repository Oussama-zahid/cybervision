"""Étape 5 — Vérification empirique du catalogue de contraintes sur le réel.

Décision de conservation sur l'ensemble d'ajustement (train réduit N=50) ; taux sur le train complet
donnés à titre d'information. Sorties : results/constraints_catalog.csv, data/processed/constraints_kept.json,
data/processed/postprocess.json (seuils « zéro exact »), results/zero_snap_thresholds.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constraints.catalog import build_catalog, respect_table  # noqa: E402
from src.data.features import FeatureTransformer  # noqa: E402
from src.eval.postprocess import zero_snap_thresholds  # noqa: E402
from src.utils import load_config, project_path, write_json  # noqa: E402


def main() -> None:
    cfg = load_config()
    spec = load_config("configs/constraints.yaml")
    proc = project_path(Path(cfg["paths"]["processed_dir"]) / "x").parent
    feats = load_config(proc / "features.json")["features"]
    train = pd.read_parquet(proc / "train.parquet")
    fit_ids = np.load(project_path(Path(cfg["paths"]["splits_dir"]) / f"{cfg['fit_set']}.npy"))
    fit = train[train["raw_id"].isin(fit_ids)]

    cat = build_catalog(spec, feats)
    t_fit = respect_table(cat, fit, fit["label"])
    t_all = respect_table(cat, train, train["label"])
    t = t_fit.copy()
    t["rate_full_train"] = t_all["rate"]
    t["min_class_rate_full_train"] = t_all["min_class_rate"]
    t["kept"] = (t["rate"] >= spec["keep"]["min_rate"]) & (t["min_class_rate"] >= spec["keep"]["min_class_rate"])
    t.index.name = "constraint"
    t.to_csv(project_path(Path(cfg["paths"]["results_dir"]) / "constraints_catalog.csv"))
    write_json({"kept": t.index[t["kept"]].tolist(), "rejected": t.index[~t["kept"]].tolist(),
                "rule": spec["keep"], "fit_set": cfg["fit_set"]}, proc / "constraints_kept.json")
    snap = zero_snap_thresholds(fit, FeatureTransformer.load(proc / "transformer.json"))
    write_json({"zero_snap": snap, "fit_set": cfg["fit_set"],
                "rule": "variable non entière, masse en 0 >= 1 % : |x| < min_positif / 2 -> 0"},
               proc / "postprocess.json")
    pd.Series(snap, name="seuil").rename_axis("feature").to_csv(
        project_path(Path(cfg["paths"]["results_dir"]) / "zero_snap_thresholds.csv"))
    print(f"zéro exact : {len(snap)} variables")
    pd.set_option("display.width", 250)
    print(t.groupby("kind")["kept"].agg(["sum", "size"]).to_string())
    print(t.loc[~t["kept"] | (t["rate"] < 1), ["kind", "rate", "min_class_rate", "worst_class",
                                                "rate_full_train", "kept"]].to_string())


if __name__ == "__main__":
    main()
