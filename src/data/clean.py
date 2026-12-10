"""Nettoyage : politique de labels, lignes invalides, doublons et conflits de labels.

Toutes les règles sont indépendantes de la partition (elles ne regardent pas les étiquettes de test
pour choisir quoi que ce soit) et sont appliquées AVANT la partition.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

META_COLUMNS = ["Timestamp", "file", "row_in_file", "raw_id", "Label"]


@dataclass
class CleanReport:
    """Compte des lignes retirées à chaque étape, par label."""

    steps: list[tuple[str, pd.Series]] = field(default_factory=list)

    def add(self, name: str, removed: pd.Series) -> None:
        """Enregistre les lignes retirées (Series de labels)."""
        self.steps.append((name, removed.value_counts()))

    def to_frame(self) -> pd.DataFrame:
        """Tableau label x étape."""
        if not self.steps:
            return pd.DataFrame()
        return pd.DataFrame({n: s for n, s in self.steps}).fillna(0).astype(int)


def feature_columns(df: pd.DataFrame, id_columns: list[str], drop: list[str]) -> list[str]:
    """Colonnes numériques candidates (hors identifiants, méta et colonnes dupliquées)."""
    excluded = set(id_columns) | set(META_COLUMNS) | set(drop) | {"Timestamp_raw"}
    return [c for c in df.columns if c not in excluded]


def apply_label_policy(df: pd.DataFrame, rename: dict[str, str], exclude: list[str],
                       report: CleanReport) -> pd.DataFrame:
    """Regroupe (rename) puis exclut des classes."""
    out = df.copy()
    out["Label"] = out["Label"].replace(rename)
    mask = out["Label"].isin(exclude)
    report.add("classe exclue", out.loc[mask, "Label"])
    return out.loc[~mask]


def drop_invalid_rows(df: pd.DataFrame, feats: list[str], negative_allowed: list[str],
                      report: CleanReport) -> pd.DataFrame:
    """Supprime les lignes à valeur non finie (débits indéfinis quand Flow Duration = 0)
    et celles ayant une valeur négative physiquement impossible."""
    X = df[feats].to_numpy(dtype=np.float64)
    nonfinite = ~np.isfinite(X).all(axis=1)
    report.add("NaN/inf (Flow Duration = 0)", df.loc[nonfinite, "Label"])
    neg_cols = [i for i, c in enumerate(feats) if c not in negative_allowed]
    with np.errstate(invalid="ignore"):
        negative = (X[:, neg_cols] < 0).any(axis=1) & ~nonfinite
    report.add("valeur négative impossible", df.loc[negative, "Label"])
    return df.loc[~(nonfinite | negative)]


def deduplicate(df: pd.DataFrame, feats: list[str], report: CleanReport) -> pd.DataFrame:
    """Retire les groupes de features identiques à labels contradictoires, puis les doublons
    exacts (features + label) en gardant la première occurrence chronologique."""
    out = df.sort_values(["Timestamp", "file", "row_in_file"], kind="stable")
    # Clé de hachage 64 bits du vecteur de features (probabilité de collision ~ n²/2^65, négligeable).
    key = pd.util.hash_pandas_object(out[feats], index=False).to_numpy()
    tmp = pd.DataFrame({"key": key, "Label": out["Label"].to_numpy()})
    n_labels = tmp.groupby("key", sort=False)["Label"].transform("nunique").to_numpy()
    conflict = n_labels > 1
    report.add("conflit de labels", out.loc[conflict, "Label"])
    out, tmp = out.loc[~conflict], tmp.loc[~conflict]
    dup = tmp.duplicated(subset=["key", "Label"], keep="first").to_numpy()
    report.add("doublon (features + label)", out.loc[dup, "Label"])
    return out.loc[~dup]
