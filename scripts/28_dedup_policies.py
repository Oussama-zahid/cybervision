"""Étape 28 — Deux politiques pour les flux ambigus (mêmes variables, étiquettes différentes), dont PortScan.

Politique 1 (celle du projet, étape 3) : tous les flux d'un groupe ambigu sont supprimés, puis les doublons
(variables + étiquette) sont réduits à leur première occurrence chronologique.
Politique 2 (« première occurrence ») : chaque groupe de flux aux variables identiques, quelles que soient leurs
étiquettes, est réduit à son premier flux chronologique, qui garde son étiquette.
Les deux politiques partent des mêmes lignes (regroupement des classes et lignes invalides retirées, comme à
l'étape 3). Seuls des effectifs sont écrits ; la partition et les expériences restent celles de la politique 1.
Sorties : results/dedup_policies.csv (effectifs par classe), results/dedup_policies.json (détail des groupes
ambigus), results/dedup_policies.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.clean import CleanReport, apply_label_policy, deduplicate, drop_invalid_rows, feature_columns  # noqa: E402
from src.utils import load_config, project_path, write_json  # noqa: E402

DESCRIBE = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets"]
FLAGS = ["SYN Flag Count", "RST Flag Count", "ACK Flag Count", "FIN Flag Count", "PSH Flag Count"]


def first_occurrence(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Politique 2 : un seul flux par vecteur de variables, le premier dans le temps (son étiquette est gardée)."""
    out = df.sort_values(["Timestamp", "file", "row_in_file"], kind="stable")
    key = pd.util.hash_pandas_object(out[feats], index=False).to_numpy()
    return out.loc[~pd.Series(key).duplicated(keep="first").to_numpy()]


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(project_path(Path(cfg["paths"]["interim_dir"]) / "flows_raw.parquet"))
    feats = feature_columns(df, cfg["ingest"]["id_columns"], cfg["clean"]["drop_duplicate_columns"])
    df = df[feats + ["Timestamp", "file", "row_in_file", "raw_id", "Label"]]
    rep = CleanReport()
    df = apply_label_policy(df, cfg["labels"]["rename"], cfg["labels"]["exclude"], rep)
    df = drop_invalid_rows(df, feats, cfg["clean"]["negative_allowed"], rep)
    base = df["Label"].value_counts()

    p1 = deduplicate(df, feats, CleanReport())["Label"].value_counts()
    p2 = first_occurrence(df, feats)["Label"].value_counts()
    out = pd.DataFrame({"lignes valides": base, "politique 1 (ambigus supprimés)": p1,
                        "politique 2 (première occurrence)": p2}).fillna(0).astype(int)
    out = out.sort_values("lignes valides", ascending=False)
    out.index.name = "Label"
    res = project_path(cfg["paths"]["results_dir"])
    out.to_csv(res / "dedup_policies.csv")

    # Détail des groupes ambigus (vecteurs de variables portant plusieurs étiquettes)
    srt = df.sort_values(["Timestamp", "file", "row_in_file"], kind="stable")
    key = pd.util.hash_pandas_object(srt[feats], index=False).to_numpy()
    g = pd.DataFrame({"key": key, "Label": srt["Label"].to_numpy()})
    amb = g.groupby("key", sort=False)["Label"].transform("nunique").to_numpy() > 1
    ga = g.loc[amb]
    first_lab = ga.groupby("key", sort=False)["Label"].first()
    labels_per_group = ga.groupby("key", sort=False)["Label"].agg(lambda s: " + ".join(sorted(set(s))))
    ps = ga["Label"] == "PortScan"
    ps_groups = set(ga.loc[ps, "key"])
    ps_rows = srt.loc[amb].loc[ps.to_numpy()]
    detail = {
        "ambiguous_rows": int(amb.sum()),
        "ambiguous_groups": int(ga["key"].nunique()),
        "ambiguous_rows_by_label": ga["Label"].value_counts().astype(int).to_dict(),
        "group_label_sets": labels_per_group.value_counts().astype(int).to_dict(),
        "portscan": {
            "rows_total_valid": int(base.get("PortScan", 0)),
            "rows_ambiguous": int(ps.sum()),
            "share_ambiguous": float(ps.sum() / base.get("PortScan", 1)),
            "groups_with_portscan": len(ps_groups),
            "groups_first_label": first_lab.loc[list(ps_groups)].value_counts().astype(int).to_dict(),
            "benign_rows_in_these_groups": int(((ga["Label"] == "BENIGN") & ga["key"].isin(ps_groups)).sum()),
            "median_ambiguous": {c: float(np.median(ps_rows[c])) for c in DESCRIBE if c in ps_rows},
            "median_all_valid": {c: float(np.median(df.loc[df["Label"] == "PortScan", c])) for c in DESCRIBE
                                 if c in df},
            "share_flag_positive_ambiguous": {c: float((ps_rows[c] > 0).mean()) for c in FLAGS if c in ps_rows},
            "share_flag_positive_all_valid": {c: float((df.loc[df["Label"] == "PortScan", c] > 0).mean())
                                              for c in FLAGS if c in df},
            "after_policy_1": int(p1.get("PortScan", 0)),
            "after_policy_2": int(p2.get("PortScan", 0)),
            "share_removed_policy_1": float(1 - p1.get("PortScan", 0) / base.get("PortScan", 1)),
            "same_label_duplicates_removed": int(base.get("PortScan", 0) - ps.sum() - p1.get("PortScan", 0)),
        },
        "rare_classes_max_abs_difference": int(max(abs(p2.get(c, 0) - p1.get(c, 0))
                                                   for c in cfg["reduced"]["rare_classes"])),
    }
    write_json(detail, Path(cfg["paths"]["results_dir"]) / "dedup_policies.json")
    md = ["# Flux ambigus : deux politiques de dédoublonnage", "", "Généré par `scripts/28_dedup_policies.py`.", "",
          out.to_markdown(), "", f"Groupes ambigus : {detail['ambiguous_groups']} ({detail['ambiguous_rows']} lignes).",
          f"PortScan : {ps.sum()} lignes ambiguës sur {base.get('PortScan', 0)} ; premier flux des groupes : "
          f"{detail['portscan']['groups_first_label']}."]
    (res / "dedup_policies.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(out.to_string())
    print({k: v for k, v in detail.items() if k != "group_label_sets"})


if __name__ == "__main__":
    main()
