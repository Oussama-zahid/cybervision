"""Étape 3 — Nettoyage, sous-échantillonnage de traitabilité, partition temporelle FIGÉE, régime réduit.

Sorties :
- data/interim/flows_split.parquet  (features + méta, SANS IP/ports/Flow ID, colonne `part`)
- data/splits/{train,val,test}_ids.npy, data/splits/reduced_N{n}_{train,val}_ids.npy (raw_id, versionnés)
- data/splits/manifest.json (effectifs + SHA256), results/cleaning_report.md, results/split_windows.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.clean import (CleanReport, apply_label_policy, deduplicate,  # noqa: E402
                            drop_invalid_rows, feature_columns)
from src.data.split import reduce_rare, subsample_for_tractability, temporal_split  # noqa: E402
from src.utils import load_config, project_path, sha256_file, write_json  # noqa: E402


def save_ids(ids: np.ndarray, name: str, splits_dir: Path, manifest: dict) -> None:
    """Sauvegarde un tableau d'identifiants et note son empreinte."""
    p = splits_dir / f"{name}.npy"
    np.save(p, np.sort(ids.astype(np.int64)))
    manifest["files"][p.name] = {"n": int(len(ids)), "sha256": sha256_file(p)}


def main() -> None:
    cfg = load_config()
    paths = cfg["paths"]
    df = pd.read_parquet(project_path(Path(paths["interim_dir"]) / "flows_raw.parquet"))
    feats = feature_columns(df, cfg["ingest"]["id_columns"], cfg["clean"]["drop_duplicate_columns"])
    df = df[feats + ["Timestamp", "file", "row_in_file", "raw_id", "Label"]]  # IP/ports/Flow ID retirés

    rep = CleanReport()
    n0 = df["Label"].replace(cfg["labels"]["rename"]).value_counts()
    df = apply_label_policy(df, cfg["labels"]["rename"], cfg["labels"]["exclude"], rep)
    df = drop_invalid_rows(df, feats, cfg["clean"]["negative_allowed"], rep)
    df = deduplicate(df, feats, rep)
    n_clean = df["Label"].value_counts()
    df = subsample_for_tractability(df, cfg["subsample"]["benign_total"], cfg["subsample"]["cap"], cfg["seed"])
    n_sub = df["Label"].value_counts()

    sp = cfg["split"]
    df["part"] = temporal_split(df, sp["window_keys"], sp["test_frac"], sp["val_frac_of_train"], sp["time_unit"])
    assert df["part"].notna().all()

    splits_dir = project_path(Path(paths["splits_dir"]) / "x").parent
    manifest: dict = {"description": "raw_id = index de ligne après concaténation des CSV triés par nom "
                                     "(lignes vides retirées) ; voir src/data/ingest.py", "files": {}}
    for part in ("train", "val", "test"):
        save_ids(df.loc[df["part"] == part, "raw_id"].to_numpy(), f"{part}_ids", splits_dir, manifest)

    red = cfg["reduced"]
    val_ratio = sp["val_frac_of_train"] / (1 - sp["val_frac_of_train"])
    for n in red["n_per_class"]:
        tr = df[df["part"] == "train"]
        save_ids(reduce_rare(tr, red["rare_classes"], n, cfg["seed"]), f"reduced_N{n}_train_ids", splits_dir,
                 manifest)
        n_val = int(np.ceil(n * val_ratio))
        save_ids(reduce_rare(df[df["part"] == "val"], red["rare_classes"], n_val, cfg["seed"]),
                 f"reduced_N{n}_val_ids", splits_dir, manifest)
        manifest[f"reduced_N{n}"] = {"train_per_rare_class": n, "val_per_rare_class": n_val}

    counts = df.groupby(["Label", "part"]).size().unstack(fill_value=0)[["train", "val", "test"]]
    manifest["counts"] = counts.to_dict(orient="index")
    write_json(manifest, Path(paths["splits_dir"]) / "manifest.json")

    out_parquet = project_path(Path(paths["interim_dir"]) / "flows_split.parquet")
    df.to_parquet(out_parquet, index=False)

    win = df.groupby(sp["window_keys"] + ["part"]).agg(n=("raw_id", "size"), t_min=("Timestamp", "min"),
                                                       t_max=("Timestamp", "max")).reset_index()
    win.to_csv(project_path(Path(paths["results_dir"]) / "split_windows.csv"), index=False)

    summary = pd.DataFrame({"avant": n0}).join(rep.to_frame(), how="left").fillna(0).astype(int)
    summary["après nettoyage"] = n_clean.reindex(summary.index).fillna(0).astype(int)
    summary["après sous-échant."] = n_sub.reindex(summary.index).fillna(0).astype(int)
    summary = summary.join(counts, how="left").fillna(0).astype(int)
    lines = ["# Rapport de nettoyage et de partition", "", "Généré par `scripts/03_clean_split.py`.", "",
             "Ordre : regroupement/exclusion de classes → lignes invalides → conflits de labels → doublons "
             "(features + label, première occurrence chronologique conservée) → sous-échantillonnage de "
             "traitabilité → partition temporelle.", "", summary.to_markdown() if hasattr(summary, "to_markdown")
             else summary.to_string(), "",
             f"Fractions effectives : train {counts['train'].sum() / counts.values.sum():.3f}, "
             f"val {counts['val'].sum() / counts.values.sum():.3f}, test {counts['test'].sum() / counts.values.sum():.3f}.",
             "", "Fichiers d'index et SHA256 : `data/splits/manifest.json`."]
    project_path(Path(paths["results_dir"]) / "cleaning_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(summary.to_string())
    print(f"-> {out_parquet}")


if __name__ == "__main__":
    main()
