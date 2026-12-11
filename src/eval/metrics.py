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


def paired_bootstrap_diff(y: np.ndarray, preds_a: list[np.ndarray], preds_b: list[np.ndarray], k: int,
                          rare: list[int], n_boot: int, alpha: float, seed: int,
                          keys: tuple[str, ...] = ("f1_macro", "recall_rare")) -> dict[str, dict[str, float]]:
    """Différence appariée (A - B) des métriques moyennées sur les graines, mêmes rééchantillons du test.

    Renvoie, par métrique : diff observée, IC percentile, p bilatéral bootstrap (2 × min(P(d <= 0), P(d >= 0))).
    """
    def stat(idx: np.ndarray, preds: list[np.ndarray]) -> dict[str, float]:
        vals = [summary(y[idx], p[idx], k, rare) for p in preds]
        return {key: float(np.mean([v[key] for v in vals])) for key in keys}

    rng = np.random.default_rng(seed)
    n = len(y)
    full = np.arange(n)
    obs_a, obs_b = stat(full, preds_a), stat(full, preds_b)
    acc = {key: np.empty(n_boot) for key in keys}
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        sa, sb = stat(idx, preds_a), stat(idx, preds_b)
        for key in keys:
            acc[key][b] = sa[key] - sb[key]
    out = {}
    for key, d in acc.items():
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        out[key] = {"diff": obs_a[key] - obs_b[key], "ci_lo": float(np.quantile(d, alpha / 2)),
                    "ci_hi": float(np.quantile(d, 1 - alpha / 2)), "p_boot": float(min(1.0, p))}
    return out


def holm(pvals: np.ndarray) -> np.ndarray:
    """Correction de Holm-Bonferroni (p ajustées, monotones, plafonnées à 1)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj
