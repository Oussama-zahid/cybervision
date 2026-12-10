"""Tests : encodage 8×8 aller-retour, transformation inverse, ajustement sur le train seul."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data.encode8x8 import from_matrix, padding_mask, to_matrix
from src.data.features import FeatureTransformer, select_features
from src.utils import ROOT, load_config

PROC = ROOT / "data" / "processed"


def _toy(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a = rng.lognormal(3, 2, n).round()
    return pd.DataFrame({"a": a, "a_copy": a * 2, "b": rng.normal(0, 1, n), "c": np.ones(n),
                         "w": rng.choice([-1, 8192, 65535], n).astype(float)})


@pytest.mark.parametrize("d", [1, 49, 53, 64])
def test_matrix_roundtrip(d: int) -> None:
    X = np.random.default_rng(1).normal(size=(37, d)).astype(np.float32)
    M = to_matrix(X)
    assert M.shape == (37, 8, 8)
    assert np.array_equal(from_matrix(M, d), X)
    mask = padding_mask(d)
    assert mask.sum() == d and np.all(M.reshape(37, -1)[:, d:] == 0)


def test_matrix_too_many_features() -> None:
    with pytest.raises(ValueError):
        to_matrix(np.zeros((2, 65)))


def test_selection_drops_constant_and_redundant() -> None:
    df = _toy()
    res = select_features(df, ["a", "a_copy", "b", "c", "w"], priority=[], max_features=64, min_unique=2,
                          rho_max=0.99)
    assert res.selected == ["a", "b", "w"]
    assert "c" in res.dropped and "a_copy" in res.dropped


def test_transform_inverse_roundtrip() -> None:
    df = _toy()
    tf = FeatureTransformer(["a", "b", "w"]).fit(df, heavy_tail_ratio=10.0)
    Z = tf.transform(df)
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-9) and np.allclose(Z.std(axis=0), 1, atol=1e-9)
    assert np.allclose(tf.inverse_transform(Z), df[["a", "b", "w"]].to_numpy(), rtol=1e-9, atol=1e-6)
    assert tf.shift[2] == 1.0 and tf.log[0]


def test_transform_fitted_only_on_fit_set() -> None:
    fit, other = _toy(seed=0), _toy(seed=1) * 3.0
    tf = FeatureTransformer(["a", "b"]).fit(fit, heavy_tail_ratio=10.0)
    tf2 = FeatureTransformer(["a", "b"]).fit(fit, heavy_tail_ratio=10.0)
    tf2.transform(other)  # transformer ne modifie pas les paramètres
    assert tf.mean == tf2.mean and tf.std == tf2.std


@pytest.mark.skipif(not (PROC / "transformer.json").exists(), reason="données traitées absentes")
def test_saved_transformer_matches_fit_set_only() -> None:
    """Les paramètres sauvegardés = ceux recalculés sur le seul ensemble d'ajustement (train réduit N=50)."""
    cfg = load_config()
    tf = FeatureTransformer.load(PROC / "transformer.json")
    fit_ids = np.load(ROOT / cfg["paths"]["splits_dir"] / f"{cfg['fit_set']}.npy")
    train = pd.read_parquet(PROC / "train.parquet")
    assert set(fit_ids) <= set(train["raw_id"])
    fit = train[train["raw_id"].isin(fit_ids)]
    ref = FeatureTransformer(tf.features).fit(fit, cfg["features"]["heavy_tail_ratio"])
    assert np.allclose(ref.mean, tf.mean) and np.allclose(ref.std, tf.std) and ref.log == tf.log
    val = pd.read_parquet(PROC / "val.parquet")
    assert not set(val["raw_id"]) & set(fit_ids)
    meta = json.loads((PROC / "features.json").read_text(encoding="utf-8"))
    assert meta["features"] == tf.features and len(tf.features) <= 64
    Z = tf.transform(val)
    assert np.allclose(tf.inverse_transform(Z), val[tf.features].to_numpy(), rtol=1e-7, atol=1e-4)
