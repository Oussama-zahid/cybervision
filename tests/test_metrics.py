"""Tests des métriques (comparaison à scikit-learn) et de l'augmentation SMOTE."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, recall_score

from src.eval.augment import smote_augment, target_counts
from src.eval.metrics import bootstrap_ci, summary


def test_summary_matches_sklearn() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 3000)
    p = np.where(rng.random(3000) < 0.7, y, rng.integers(0, 5, 3000))
    s = summary(y, p, 5, rare=[3, 4])
    assert np.isclose(s["f1_macro"], f1_score(y, p, average="macro"))
    assert np.isclose(s["recall_rare"], recall_score(y, p, labels=[3, 4], average="macro"))


def test_bootstrap_ci_contains_point_estimate() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 2000)
    p = np.where(rng.random(2000) < 0.8, y, rng.integers(0, 3, 2000))
    ci = bootstrap_ci(y, [p], 3, [2], n_boot=200, alpha=0.05, seed=0)
    f1 = summary(y, p, 3, [2])["f1_macro"]
    assert ci["f1_macro"][0] < f1 < ci["f1_macro"][1]


def test_smote_quantity_and_real_rows_untouched() -> None:
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(600, 4)).astype(np.float32)
    y = np.array([0] * 500 + [1] * 50 + [2] * 50)
    Zr, yr = smote_augment(Z, y, [1, 2], ratio=4, k_neighbors=5, seed=0)
    assert np.array_equal(Zr[:600], Z)
    assert target_counts(y, [1, 2], 4) == {1: 200, 2: 200}
    assert (yr == 1).sum() == 250 and (yr == 2).sum() == 250 and (yr == 0).sum() == 500
