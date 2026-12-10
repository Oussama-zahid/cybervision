"""Métriques par matrice de confusion et intervalles de confiance par bootstrap sur le test."""
from __future__ import annotations

import numpy as np


def confusion(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    """Matrice de confusion k×k (lignes = vrai, colonnes = prédit)."""
    return np.bincount(y * k + p, minlength=k * k).reshape(k, k)


def per_class(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Précision, rappel, F1 par classe (0 si indéfini)."""
    tp = np.diag(cm).astype(np.float64)
    pred, true = cm.sum(axis=0), cm.sum(axis=1)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return {"precision": prec, "recall": rec, "f1": f1}


def summary(y: np.ndarray, p: np.ndarray, k: int, rare: list[int]) -> dict[str, float]:
    """F1 macro, rappel macro des classes rares, précision macro, exactitude."""
    cm = confusion(y, p, k)
    m = per_class(cm)
    return {"f1_macro": float(m["f1"].mean()), "recall_rare": float(m["recall"][rare].mean()),
            "f1_rare": float(m["f1"][rare].mean()), "precision_macro": float(m["precision"].mean()),
            "accuracy": float(np.trace(cm) / cm.sum())}


def bootstrap_ci(y: np.ndarray, preds: list[np.ndarray], k: int, rare: list[int], n_boot: int, alpha: float,
                 seed: int) -> dict[str, tuple[float, float]]:
    """IC (percentile) des métriques moyennées sur les graines : mêmes rééchantillons du test pour chaque graine."""
    rng = np.random.default_rng(seed)
    n = len(y)
    keys = ["f1_macro", "recall_rare", "f1_rare"]
    acc = {key: np.empty(n_boot) for key in keys}
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals = [summary(y[idx], p[idx], k, rare) for p in preds]
        for key in keys:
            acc[key][b] = np.mean([v[key] for v in vals])
    q = (alpha / 2, 1 - alpha / 2)
    return {key: (float(np.quantile(a, q[0])), float(np.quantile(a, q[1]))) for key, a in acc.items()}
