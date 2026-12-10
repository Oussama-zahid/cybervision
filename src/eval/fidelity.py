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


def discriminator_auc(Zr: np.ndarray, Zs: np.ndarray, seed: int = 0, folds: int = 5) -> float:
    """AUC (validation croisée stratifiée) d'un LightGBM distinguant réel (0) et synthétique (1).

    0,5 = indiscernable ; 1,0 = parfaitement séparable. Les deux échantillons doivent être de même taille.
    """
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score
    X = np.concatenate([Zr, Zs])
    t = np.r_[np.zeros(len(Zr)), np.ones(len(Zs))]
    clf = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=10,
                         random_state=seed, verbose=-1)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    p = cross_val_predict(clf, X, t, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(t, p))
