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


def test_paired_bootstrap_identical_is_zero() -> None:
    from src.eval.metrics import paired_bootstrap_diff
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    p = np.where(rng.random(300) < 0.8, y, (y + 1) % 3)
    r = paired_bootstrap_diff(y, [p], [p.copy()], 3, [1, 2], 200, 0.05, 0)
    assert r["f1_macro"]["diff"] == 0 and r["f1_macro"]["ci_lo"] == 0 and r["f1_macro"]["ci_hi"] == 0


def test_paired_bootstrap_detects_better_model() -> None:
    from src.eval.metrics import paired_bootstrap_diff
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 2000)
    good = np.where(rng.random(2000) < 0.95, y, (y + 1) % 3)
    bad = np.where(rng.random(2000) < 0.70, y, (y + 1) % 3)
    r = paired_bootstrap_diff(y, [good], [bad], 3, [1, 2], 300, 0.05, 0)["f1_macro"]
    assert r["diff"] > 0 and r["ci_lo"] > 0 and r["p_boot"] < 0.01


def test_holm() -> None:
    from src.eval.metrics import holm
    assert np.allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
