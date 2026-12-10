"""Grille d'utilité : entraînement des classifieurs sur réel (+ augmentation), évaluation sur le test réel.

Chaque exécution (régime, augmentation, ratio, modèle, graine) est sauvegardée dès qu'elle se termine
(reprise automatique en cas d'interruption). L'agrégation calcule moyenne ± écart-type sur les graines
et un IC 95 % bootstrap du test sur la métrique moyennée.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.eval.augment import smote_augment
from src.eval.classifiers import make_classifier
from src.eval.data import Split
from src.eval.metrics import bootstrap_ci, confusion, per_class, summary

Augmenter = Callable[[np.ndarray, np.ndarray, float, int], tuple[np.ndarray, np.ndarray]]


def make_augmenter(name: str, rare_ids: list[int], cfg: dict[str, Any],
                   synthetic_loader: Callable[..., tuple[np.ndarray, np.ndarray]] | None = None) -> Augmenter:
    """Fabrique la fonction d'augmentation (Z, y, ratio, seed) -> (Z', y')."""
    if name == "none":
        return lambda Z, y, r, s: (Z, y)
    if name == "smote":
        return lambda Z, y, r, s: smote_augment(Z, y, rare_ids, r, cfg["smote"]["k_neighbors"], s)
    if synthetic_loader is None:
        raise ValueError(f"augmentation {name} : chargeur synthétique requis")
    return lambda Z, y, r, s: synthetic_loader(name, Z, y, r, s)


def run_tag(regime: str, aug: str, ratio: float, model: str, seed: int) -> str:
    """Identifiant unique d'une exécution."""
    return f"{regime}__{aug}__r{ratio:g}__{model}__s{seed}"


def run_one(train: Split, evals: dict[str, Split], aug_fn: Augmenter, ratio: float, model: str, seed: int,
            clf_params: dict[str, Any]) -> dict[str, Any]:
    """Entraîne un classifieur et renvoie les prédictions sur chaque partition d'évaluation."""
    t0 = time.time()
    Z, y = aug_fn(train.Z, train.y, ratio, seed)
    clf = make_classifier(model, seed, clf_params[model])
    clf.fit(Z, y)
    preds = {k: clf.predict(s.Z).astype(np.int64) for k, s in evals.items()}
    return {"preds": preds, "n_train": int(len(y)), "n_added": int(len(y) - len(train.y)),
            "seconds": time.time() - t0}


def per_run_row(tag: str, keys: dict[str, Any], y_true: np.ndarray, pred: np.ndarray, classes: list[str],
                rare: list[int], extra: dict[str, Any]) -> dict[str, Any]:
    """Ligne de résultats d'une exécution (test) : résumé + métriques par classe."""
    k = len(classes)
    row = {"tag": tag, **keys, **extra, **summary(y_true, pred, k, rare)}
    m = per_class(confusion(y_true, pred, k))
    for i, c in enumerate(classes):
        for name in ("recall", "precision", "f1"):
            row[f"{name}[{c}]"] = float(m[name][i])
    return row


def aggregate(runs: pd.DataFrame, pred_dir: Path, y_test: np.ndarray, k: int, rare: list[int],
              boot: dict[str, Any], group: list[str]) -> pd.DataFrame:
    """Moyenne ± écart-type sur les graines et IC bootstrap du test (métrique moyennée sur les graines)."""
    rows = []
    for key, g in runs.groupby(group, sort=False):
        preds = [np.load(pred_dir / f"{t}.npz")["test"] for t in g["tag"]]
        ci = bootstrap_ci(y_test, preds, k, rare, boot["n"], boot["alpha"], boot["seed"])
        row = dict(zip(group, key if isinstance(key, tuple) else (key,)))
        row["n_seeds"] = len(g)
        for m in ("f1_macro", "recall_rare", "f1_rare", "precision_macro"):
            row[f"{m}_mean"], row[f"{m}_std"] = g[m].mean(), g[m].std(ddof=1) if len(g) > 1 else 0.0
            if m in ci:
                row[f"{m}_ci_lo"], row[f"{m}_ci_hi"] = ci[m]
        for c in [col for col in g.columns if col.startswith(("recall[", "f1["))]:
            row[c] = g[c].mean()
        rows.append(row)
    return pd.DataFrame(rows)
