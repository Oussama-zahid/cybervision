"""Étape 2 — Audit des données brutes -> results/data_audit.md (tous les chiffres sont calculés ici)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import load_config, project_path  # noqa: E402

META = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Timestamp",
        "Timestamp_raw", "file", "row_in_file", "raw_id", "Label"]


def raw_headers(raw_dir: Path) -> dict[str, list[str]]:
    """En-têtes bruts (avant strip) de chaque CSV."""
    out = {}
    for f in sorted(raw_dir.glob("*.csv")):
        with open(f, encoding="latin-1") as fh:
            out[f.name.split(".")[0]] = fh.readline().rstrip("\n").split(",")
    return out


def line_counts(raw_dir: Path) -> pd.Series:
    """Nombre de lignes de données (hors en-tête) de chaque CSV brut."""
    out = {}
    for f in sorted(raw_dir.glob("*.csv")):
        with open(f, "rb") as fh:
            out[f.name.split(".")[0]] = sum(1 for _ in fh) - 1
    return pd.Series(out)


def md_table(df: pd.DataFrame) -> str:
    """Rendu Markdown minimal d'un DataFrame (index inclus)."""
    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row.to_list()]) + " |")
    return "\n".join(lines)


def main() -> None:
    cfg = load_config()
    raw_dir = project_path(cfg["paths"]["raw_dir"])
    df = pd.read_parquet(project_path(Path(cfg["paths"]["interim_dir"]) / "flows_raw.parquet"))
    feats = [c for c in df.columns if c not in META]
    X = df[feats].to_numpy(dtype=np.float64)
    L: list[str] = ["# Audit des données brutes CIC-IDS2017 (TrafficLabelling)", "",
                    "Généré par `scripts/02_audit.py` à partir de `data/raw/`. Aucun chiffre saisi à la main.", ""]

    hdr = raw_headers(raw_dir)
    first = next(iter(hdr.values()))
    L += ["## 1. Fichiers et colonnes", "",
          f"- {len(hdr)} fichiers CSV, {len(first)} colonnes chacun ; en-têtes identiques entre fichiers : "
          f"{all(h == first for h in hdr.values())}.",
          f"- Colonnes dont le nom commence par une espace : {sum(c != c.lstrip() for c in first)} "
          "(noms nettoyés par `strip`).",
          f"- Colonne dupliquée : `Fwd Header Length` apparaît deux fois (pandas la renomme `Fwd Header Length.1`) ; "
          f"valeurs identiques sur toutes les lignes : {bool((df['Fwd Header Length'] == df['Fwd Header Length.1']).all())}.",
          "- Lignes entièrement vides supprimées à l'ingestion (lignes CSV hors en-tête vs lignes lues) :", "",
          md_table(pd.DataFrame({"lignes_csv": line_counts(raw_dir),
                                 "lignes_lues": df["file"].value_counts()})), "",
          f"- Total de lignes lues : {len(df):,}.", ""]

    per_file = df.groupby(["file", "Label"]).size().unstack(fill_value=0)
    L += ["## 2. Distribution des labels par fichier", "", md_table(per_file.T), "",
          "Total par label :", "", md_table(df["Label"].value_counts().to_frame("n")), ""]

    fmt = df["Timestamp_raw"].str.replace(r"\d", "9", regex=True)
    tsf = df.assign(fmt=fmt).groupby(["file", "fmt"]).size().unstack(fill_value=0)
    rng = df.groupby("file")["Timestamp"].agg(["min", "max"])
    L += ["## 3. Timestamp", "",
          "Formats rencontrés (chiffres remplacés par 9) :", "", md_table(tsf), "",
          "- Résolution : minute (secondes uniquement pour le lundi).",
          f"- Horloge 12 h **sans AM/PM** : une heure < {cfg['ingest']['pm_threshold']} est interprétée comme "
          "l'après-midi (+12 h). Plages obtenues après correction :", "", md_table(rng), "",
          "- Les lignes ne sont pas triées chronologiquement dans les fichiers (tri explicite avant partition).", ""]

    win = df[df["Label"] != "BENIGN"].groupby(["file", "Label"])["Timestamp"].agg(["min", "max", "size"])
    L += ["Fenêtres d'attaque (après correction) :", "", md_table(win), ""]

    nan = pd.Series(np.isnan(X).sum(axis=0), index=feats)
    inf = pd.Series(np.isinf(X).sum(axis=0), index=feats)
    neg = pd.Series((np.nan_to_num(X, nan=0.0) < 0).sum(axis=0), index=feats)
    bad = pd.DataFrame({"NaN": nan, "inf": inf, "negatifs": neg})
    bad = bad[(bad > 0).any(axis=1)]
    dur0 = df["Flow Duration"] <= 0
    nonfin = ~np.isfinite(X).all(axis=1)
    L += ["## 4. Valeurs manquantes, infinies, négatives", "", md_table(bad), "",
          f"- Lignes avec NaN/inf : {int(nonfin.sum()):,} ; parmi elles, `Flow Duration` = 0 : "
          f"{int((nonfin & (df['Flow Duration'] == 0)).sum()):,} (débits indéfinis).",
          f"- Lignes avec `Flow Duration` ≤ 0 : {int(dur0.sum()):,}.",
          "- `Init_Win_bytes_*` = -1 : valeur sentinelle (fenêtre inconnue), conservée.", ""]
    bylab = pd.DataFrame({"n": df["Label"].value_counts(),
                          "NaN/inf": df.loc[nonfin, "Label"].value_counts()}).fillna(0).astype(int)
    L += ["Lignes non finies par label :", "", md_table(bylab), ""]

    nun = df[feats].replace([np.inf, -np.inf], np.nan).nunique()
    L += ["## 5. Colonnes constantes (sur l'ensemble brut)", "",
          ", ".join(f"`{c}`" for c in nun[nun <= 1].index), "",
          "(La suppression effective est décidée sur le TRAIN dans `src/data/features.py`.)", ""]

    full_dup = int(df.duplicated(subset=[c for c in df.columns if c not in
                                         ("Timestamp", "file", "row_in_file", "raw_id")]).sum())
    fd = [c for c in feats if c != "Fwd Header Length.1"]
    feat_dup = df.duplicated(subset=fd + ["Label"])
    L += ["## 6. Doublons", "",
          f"- Doublons exacts sur toutes les colonnes brutes (y c. IP, ports, Timestamp) : {full_dup:,}.",
          f"- Doublons sur (features + label), identifiants retirés : {int(feat_dup.sum()):,}.", "",
          md_table(pd.DataFrame({"n": df["Label"].value_counts(),
                                 "doublons_features": df.loc[feat_dup, "Label"].value_counts()})
                   .fillna(0).astype(int)), "",
          "Le doublonnage sur les features seules est la définition pertinente : les identifiants ne sont pas des "
          "features, deux vecteurs identiques de part et d'autre de la coupure constitueraient une fuite.", ""]

    out = project_path(Path(cfg["paths"]["results_dir"]) / "data_audit.md")
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
