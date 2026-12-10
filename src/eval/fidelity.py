"""Métriques de fidélité marginale et jointe (KS, Wasserstein-1, écart de corrélations)."""
from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance


def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    """Statistique de Kolmogorov-Smirnov à deux échantillons (sup |F_a - F_b|)."""
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    fa = np.searchsorted(a, grid, side="right") / len(a)
    fb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)))


def ks_per_feature(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """KS colonne par colonne."""
    return np.array([ks_stat(X[:, j], Y[:, j]) for j in range(X.shape[1])])


def w1_per_feature(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Wasserstein-1 colonne par colonne (dans l'espace fourni, typiquement normalisé)."""
    return np.array([wasserstein_distance(X[:, j], Y[:, j]) for j in range(X.shape[1])])


def corr_frobenius(X: np.ndarray, Y: np.ndarray) -> float:
    """||corr(X) - corr(Y)||_F (variables constantes -> corrélation 0)."""
    def corr(A: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.corrcoef(A, rowvar=False)
        return np.nan_to_num(c)
    return float(np.linalg.norm(corr(X) - corr(Y)))


def class_mean_ks(Zs: np.ndarray, ys: np.ndarray, Zr: np.ndarray, yr: np.ndarray, classes: list[int]) -> float:
    """KS moyen (variables puis classes, poids égaux) entre synthétique et réel de même classe."""
    vals = [ks_per_feature(Zs[ys == c], Zr[yr == c]).mean() for c in classes
            if (ys == c).any() and (yr == c).any()]
    return float(np.mean(vals))


def class_mean_w1(Zs: np.ndarray, ys: np.ndarray, Zr: np.ndarray, yr: np.ndarray, classes: list[int]) -> float:
    """W1 moyen (variables puis classes, poids égaux), espace normalisé (variables à variance unitaire)."""
    vals = [w1_per_feature(Zs[ys == c], Zr[yr == c]).mean() for c in classes
            if (ys == c).any() and (yr == c).any()]
    return float(np.mean(vals))
