"""Post-traitement IDENTIQUE pour toutes les variantes (A, B, C) et mesure des violations avant/après.

Opérations (volontairement minimales, pour que l'apport de B reste mesurable) :
1. inverse de la transformation (espace brut) ;
2. arrondi des variables entières (détectées entières sur l'ensemble d'ajustement) ;
3. clip à la borne inférieure physique (0, ou -1 pour les sentinelles Init_Win) ;
4. variables binaires ramenées dans [0, 1].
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


def postprocess(raw: pd.DataFrame, tf: FeatureTransformer, spec: dict) -> pd.DataFrame:
    """Applique arrondi + clip (voir docstring du module)."""
    out = raw.copy()
    for f, is_int in zip(tf.features, tf.integer):
        if is_int:
            out[f] = np.round(out[f])
        lo = -1.0 if f in spec["nonneg_except"] else 0.0
        out[f] = np.maximum(out[f], lo)
        if f in spec["binary"]:
            out[f] = np.minimum(out[f], 1.0)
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
