"""Post-traitement IDENTIQUE pour toutes les variantes (A, B, C) et mesure des violations avant/après.

Opérations (volontairement minimales, pour que l'apport de B reste mesurable) :
1. inverse de la transformation (espace brut) ;
2. arrondi des variables entières (détectées entières sur l'ensemble d'ajustement) ;
3. clip à la borne inférieure physique (0, ou -1 pour les sentinelles Init_Win) ;
4. variables binaires ramenées dans [0, 1] ;
5. « zéro exact » (v2) : pour une variable décimale ayant une masse en 0 dans l'ensemble d'ajustement,
   une valeur < moitié de la plus petite valeur positive observée est ramenée à 0 (équivalent de l'arrondi) ;
6. catégorie la plus proche (v2) : une variable catégorielle du catalogue (`in_set`, p. ex. Protocol ∈ {0, 6, 17})
   est ramenée à la modalité valide la plus proche (équivalent catégoriel de l'arrondi).
Aucune contrainte d'ordre ou d'égalité n'est réparée.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.constraints.catalog import Constraint, violation_matrix
from src.data.features import FeatureTransformer


def to_raw(Z: np.ndarray, tf: FeatureTransformer) -> pd.DataFrame:
    """Espace normalisé -> DataFrame brut (avant post-traitement)."""
    return pd.DataFrame(tf.inverse_transform(Z), columns=tf.features)


def zero_snap_thresholds(fit: pd.DataFrame, tf: FeatureTransformer, min_zero_mass: float = 0.01) -> dict[str, float]:
    """Seuils « zéro exact » ajustés sur l'ensemble d'ajustement (variables non entières uniquement)."""
    out = {}
    for f, is_int in zip(tf.features, tf.integer):
        v = fit[f].to_numpy(dtype=np.float64)
        if not is_int and (v == 0).mean() >= min_zero_mass and (v > 0).any():
            out[f] = float(v[v > 0].min() / 2.0)
    return out


def postprocess(raw: pd.DataFrame, tf: FeatureTransformer, spec: dict,
                snap: dict[str, float] | None = None) -> pd.DataFrame:
    """Applique arrondi, clip et zéro exact (voir docstring du module)."""
    out = raw.copy()
    for f, thr in (snap or {}).items():
        v = out[f].to_numpy()
        out[f] = np.where(np.abs(v) < thr, 0.0, v)
    for f, is_int in zip(tf.features, tf.integer):
        if is_int:
            out[f] = np.round(out[f])
        lo = -1.0 if f in spec["nonneg_except"] else 0.0
        out[f] = np.maximum(out[f], lo)
        if f in spec["binary"]:
            out[f] = np.minimum(out[f], 1.0)
    for f, vals in spec.get("in_set", {}).items():
        if f in out.columns:
            v = np.asarray(vals, dtype=np.float64)
            x = out[f].to_numpy(dtype=np.float64)
            out[f] = v[np.argmin(np.abs(x[:, None] - v[None, :]), axis=1)]
    return out


def violation_summary(cat: list[Constraint], raw: pd.DataFrame) -> dict[str, float]:
    """Taux de lignes violant au moins une contrainte, par type, et global (avec / sans intégralité)."""
    V = violation_matrix(cat, raw)
    kinds = pd.Series({c.name: c.kind for c in cat})
    res = {f"rows_any[{k}]": float(V.loc[:, kinds[kinds == k].index].any(axis=1).mean()) for k in kinds.unique()}
    non_int = kinds[kinds != "integer"].index
    res["rows_any[all]"] = float(V.any(axis=1).mean())
    res["rows_any[all_but_integer]"] = float(V.loc[:, non_int].any(axis=1).mean())
    res["cell_rate[all_but_integer]"] = float(V.loc[:, non_int].to_numpy().mean())
    return res
