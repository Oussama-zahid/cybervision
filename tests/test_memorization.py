"""Tests de la mémorisation (DCR, doublons exacts) et du discriminateur réel/synthétique."""
import numpy as np
import pandas as pd

from src.eval.fidelity import discriminator_auc
from src.eval.memorization import dcr_by_class, exact_match_mask, near_dup_threshold


def test_dcr_zero_for_copies_and_class_restricted() -> None:
    rng = np.random.default_rng(0)
    Zr = rng.normal(size=(50, 4)); yr = np.r_[np.zeros(25, int), np.ones(25, int)]
    d = dcr_by_class(Zr[:10], yr[:10], Zr, yr, [0, 1])
    assert np.allclose(d, 0)
    # une copie d'une ligne de classe 1 étiquetée 0 n'est pas à distance 0 (comparaison intra-classe)
    d2 = dcr_by_class(Zr[30:31], np.array([0]), Zr, yr, [0, 1])
    assert d2[0] > 0


def test_dcr_nan_outside_classes() -> None:
    Z = np.eye(3); y = np.array([0, 1, 2])
    d = dcr_by_class(Z, y, Z, y, [1])
    assert np.isnan(d[0]) and d[1] == 0 and np.isnan(d[2])


def test_exact_match_mask() -> None:
    a = pd.DataFrame({"x": [1.0, 2.0, 3.0], "z": [0.0, 0.0, 1.0]})
    b = pd.DataFrame({"x": [3.0, 2.0000000001], "z": [1.0, 0.0]})
    assert exact_match_mask(a, b, ["x", "z"]).tolist() == [False, True, True]


def test_near_dup_threshold_quantile() -> None:
    assert near_dup_threshold(np.r_[np.arange(100.0), np.nan], 0.05) == np.quantile(np.arange(100.0), 0.05)


def test_discriminator_auc_bounds() -> None:
    rng = np.random.default_rng(1)
    same = discriminator_auc(rng.normal(size=(300, 3)), rng.normal(size=(300, 3)))
    far = discriminator_auc(rng.normal(size=(300, 3)), rng.normal(5, 1, size=(300, 3)))
    assert 0.35 < same < 0.65 and far > 0.99
