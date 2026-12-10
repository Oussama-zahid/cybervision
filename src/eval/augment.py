"""Augmentation des classes rares : SMOTE (baseline) ou échantillons synthétiques fournis (générateurs).

Règle commune : pour chaque classe rare, on ajoute ``ratio × n_réel(classe)`` échantillons synthétiques,
dans l'espace normalisé. La quantité est donc identique entre SMOTE et les variantes A/B/C.
"""
from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE


def target_counts(y: np.ndarray, rare_ids: list[int], ratio: float) -> dict[int, int]:
    """Nombre synthétique à ajouter par classe rare."""
    return {c: int(round(ratio * int((y == c).sum()))) for c in rare_ids}


def smote_augment(Z: np.ndarray, y: np.ndarray, rare_ids: list[int], ratio: float, k_neighbors: int,
                  seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Renvoie (Z, y) réel + SMOTE (les lignes réelles d'abord, inchangées)."""
    add = target_counts(y, rare_ids, ratio)
    strategy = {c: int((y == c).sum()) + n for c, n in add.items()}
    sm = SMOTE(sampling_strategy=strategy, k_neighbors=k_neighbors, random_state=seed)
    Zr, yr = sm.fit_resample(Z, y)
    assert np.array_equal(Zr[: len(Z)], Z)
    return Zr.astype(np.float32), yr


def concat_synthetic(Z: np.ndarray, y: np.ndarray, Zs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Réel + synthétique fourni."""
    return np.concatenate([Z, Zs]).astype(np.float32), np.concatenate([y, ys])
