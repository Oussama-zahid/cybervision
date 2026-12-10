"""Encodage table ↔ matrice 8×8.

Ordre : celui de la liste de variables sélectionnées (fixe, sauvegardé dans data/processed/features.json),
rempli ligne par ligne (row-major). Les cases au-delà du nombre de variables sont du padding à 0,
signalé par un masque (1 = variable réelle, 0 = padding).
NB : cette mise en matrice ne crée aucune relation spatiale physique entre variables voisines.
"""
from __future__ import annotations

import numpy as np

SIDE = 8


def padding_mask(n_features: int, side: int = SIDE) -> np.ndarray:
    """Masque (side, side) : 1.0 sur les cases occupées par une variable."""
    if n_features > side * side:
        raise ValueError(f"{n_features} variables > {side * side} cases")
    m = np.zeros(side * side, dtype=np.float32)
    m[:n_features] = 1.0
    return m.reshape(side, side)


def to_matrix(X: np.ndarray, side: int = SIDE) -> np.ndarray:
    """(n, d) -> (n, side, side), padding à 0."""
    n, d = X.shape
    if d > side * side:
        raise ValueError(f"{d} variables > {side * side} cases")
    out = np.zeros((n, side * side), dtype=X.dtype)
    out[:, :d] = X
    return out.reshape(n, side, side)


def from_matrix(M: np.ndarray, n_features: int) -> np.ndarray:
    """(n, side, side) -> (n, d) en ignorant le padding."""
    return M.reshape(M.shape[0], -1)[:, :n_features]
