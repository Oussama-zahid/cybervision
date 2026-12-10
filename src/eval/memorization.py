"""Mémorisation : distance au plus proche enregistrement d'entraînement (DCR), quasi-doublons, doublons exacts.

Toutes les distances sont euclidiennes dans l'espace normalisé (variables à variance unitaire sur l'ensemble
d'ajustement), calculées **à l'intérieur d'une même classe** (un synthétique de classe c n'est comparé qu'aux
lignes réelles de classe c).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def nn_distance(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Distance de chaque ligne de A à sa plus proche voisine dans B."""
    nn = NearestNeighbors(n_neighbors=1).fit(B)
    return nn.kneighbors(A, return_distance=True)[0][:, 0]


def dcr_by_class(Zq: np.ndarray, yq: np.ndarray, Zr: np.ndarray, yr: np.ndarray,
                 classes: list[int]) -> np.ndarray:
    """DCR de chaque ligne requête (classes ``classes``) vers les lignes réelles de même classe ; NaN ailleurs."""
    out = np.full(len(Zq), np.nan)
    for c in classes:
        q, r = yq == c, yr == c
        if q.any() and r.any():
            out[q] = nn_distance(Zq[q], Zr[r])
    return out


def row_keys(df: pd.DataFrame, cols: list[str], decimals: int = 6) -> np.ndarray:
    """Clé de hachage 64 bits par ligne (valeurs arrondies à ``decimals`` pour neutraliser le bruit flottant)."""
    vals = df[cols].astype(np.float64).round(decimals)
    return pd.util.hash_pandas_object(vals, index=False).to_numpy()


def exact_match_mask(query: pd.DataFrame, ref: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Vrai si la ligne de ``query`` existe à l'identique (sur ``cols``) dans ``ref``."""
    return np.isin(row_keys(query, cols), row_keys(ref, cols))


def near_dup_threshold(dcr_val: np.ndarray, q: float) -> float:
    """Seuil de quasi-doublon : quantile ``q`` des DCR de lignes RÉELLES de validation (jamais du test)."""
    return float(np.quantile(dcr_val[np.isfinite(dcr_val)], q))


def dcr_summary(dcr_syn: np.ndarray, dcr_ref: np.ndarray, tau: float) -> dict[str, float]:
    """Résumé : médianes, rapport, part sous le seuil (synthétique vs référence réelle non vue)."""
    s, r = dcr_syn[np.isfinite(dcr_syn)], dcr_ref[np.isfinite(dcr_ref)]
    return {"dcr_median_syn": float(np.median(s)), "dcr_median_ref": float(np.median(r)),
            "dcr_ratio_median": float(np.median(s) / max(np.median(r), 1e-12)),
            "dcr_p05_syn": float(np.quantile(s, 0.05)), "dcr_p05_ref": float(np.quantile(r, 0.05)),
            "near_dup_rate_syn": float((s <= tau).mean()), "near_dup_rate_ref": float((r <= tau).mean()),
            "dcr_zero_rate_syn": float((s <= 1e-9).mean())}
