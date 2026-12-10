"""Étape 4 — Sélection des variables, transformation réversible, tables traitées (sans IP ni Timestamp).

Ajustement sur le train réduit N=50 (inclus dans tous les trains) ; val/test seulement transformés.
Sorties : data/processed/{train,val,test}.parquet, transformer.json, features.json,
results/feature_selection.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.clean import feature_columns  # noqa: E402
from src.data.encode8x8 import padding_mask  # noqa: E402
from src.data.features import FeatureTransformer, select_features  # noqa: E402
from src.utils import load_config, project_path, write_json  # noqa: E402


def main() -> None:
    cfg = load_config()
    paths, fc = cfg["paths"], cfg["features"]
    df = pd.read_parquet(project_path(Path(paths["interim_dir"]) / "flows_split.parquet"))
    cols = feature_columns(df, cfg["ingest"]["id_columns"] + ["part"], cfg["clean"]["drop_duplicate_columns"])
    fit_ids = np.load(project_path(Path(paths["splits_dir"]) / f"{cfg['fit_set']}.npy"))
    fit = df[df["raw_id"].isin(fit_ids)]
    assert (fit["part"] == "train").all(), "l'ensemble d'ajustement doit être dans le train"

    sel = select_features(fit, cols, fc["priority"], fc["max_features"], fc["min_unique_train"],
                          fc["redundancy_spearman"])
    tf = FeatureTransformer(sel.selected).fit(fit, fc["heavy_tail_ratio"])
    proc = project_path(Path(paths["processed_dir"]) / "x").parent
    tf.save(proc / "transformer.json")

    classes = cfg["classes"]
    cid = {c: i for i, c in enumerate(classes)}
    for part in ("train", "val", "test"):
        sub = df[df["part"] == part]
        out = sub[sel.selected].astype(np.float64).copy()
        out["label"] = sub["Label"].to_numpy()
        out["y"] = sub["Label"].map(cid).astype(np.int64).to_numpy()
        out["raw_id"] = sub["raw_id"].to_numpy()
        out.reset_index(drop=True).to_parquet(proc / f"{part}.parquet", index=False)

    write_json({"features": sel.selected, "n_features": len(sel.selected), "classes": classes,
                "fit_set": cfg["fit_set"], "matrix": {"side": 8, "order": "row-major",
                                                     "mask": padding_mask(len(sel.selected)).tolist()}},
               proc / "features.json")

    rows = [{"feature": f, "status": "retenue", "position": i, "log1p": tf.log[i], "shift": tf.shift[i],
             "entier": tf.integer[i], "raison": ""} for i, f in enumerate(sel.selected)]
    rows += [{"feature": f, "status": "exclue", "raison": r} for f, r in sel.dropped.items()]
    pd.DataFrame(rows).to_csv(project_path(Path(paths["results_dir"]) / "feature_selection.csv"), index=False)
    print(f"{len(sel.selected)} variables retenues, {len(sel.dropped)} exclues ; log1p sur {sum(tf.log)}")
    for f, r in sel.dropped.items():
        print(f"  - {f}: {r}")


if __name__ == "__main__":
    main()
