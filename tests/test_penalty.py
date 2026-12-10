"""Tests de la pénalité différentiable : cohérence avec le vérificateur et différentiabilité."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.constraints.catalog import build_catalog, numpy_ops
from src.constraints.penalty import PlausibilityPenalty, TorchInverse
from src.data.features import FeatureTransformer
from src.utils import load_config
from tests.test_constraints import VALID

SPEC = load_config("configs/constraints.yaml")
FEATS = list(VALID)


def _setup(n: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    base = pd.DataFrame([VALID] * n)
    noise = pd.DataFrame(rng.normal(1.0, 0.3, size=base.shape), columns=FEATS)
    df = (base * noise.abs()).round(0)
    tf = FeatureTransformer(FEATS).fit(df, heavy_tail_ratio=10.0)
    cat = build_catalog(SPEC, FEATS)
    pen = PlausibilityPenalty(cat, tf, {f: float(df[f].std()) for f in FEATS}, df)
    return df, tf, cat, pen


def test_torch_inverse_matches_numpy() -> None:
    df, tf, _, _ = _setup()
    Z = tf.transform(df)
    x = TorchInverse(tf, z_margin=1e9)(torch.tensor(Z, dtype=torch.float32)).double().numpy()
    assert np.allclose(x, tf.inverse_transform(Z), rtol=1e-4, atol=1e-2)


def _reference(c, cols: dict, sd: dict) -> np.ndarray:
    """Résidu normalisé de référence (numpy, contrainte par contrainte)."""
    ops = numpy_ops()
    with np.errstate(all="ignore"):
        r = np.asarray(c.residual(cols, ops), dtype=np.float64)
        if c.kind in ("nonneg", "bound", "binary", "in_set"):
            r = r / (sd[c.features[0]] + 1e-6)
        elif c.kind == "order":
            r = r / (np.abs(cols[c.params["a"]]) + np.abs(cols[c.params["b"]]) + 1.0)
        else:
            r = r / (np.abs(c.params["lhs"](cols, ops)) + np.abs(c.params["rhs"](cols, ops)) + 1.0)
    return np.nan_to_num(r)


def test_vectorized_residuals_match_catalog() -> None:
    df, tf, cat, pen = _setup()
    Z = torch.tensor(tf.transform(df), dtype=torch.float32)
    R = pen.residuals(Z).double().numpy()
    x = pen.inv(Z).double().numpy()
    cols = {f: x[:, i] for i, f in enumerate(FEATS)}
    sd = {f: float(df[f].std()) for f in FEATS}
    by_name = {c.name: c for c in cat}
    for j, name in enumerate(pen.names):
        ref = _reference(by_name[name], cols, sd)
        assert np.allclose(R[:, j], ref, rtol=1e-3, atol=1e-4), name
    assert set(pen.names) == {c.name for c in cat if c.differentiable}
    assert (R > 0).any()  # le bruit crée des violations : le test n'est pas trivial


def test_penalty_zero_on_valid_and_positive_gradient_on_violation() -> None:
    _, tf, _, pen = _setup()
    valid = pd.DataFrame([VALID])
    z = torch.tensor(tf.transform(valid), dtype=torch.float32)
    assert float(pen(z)) < 1e-6
    bad = valid.copy()
    bad["Fwd Packet Length Mean"] = 1000.0  # > Max
    zb = torch.tensor(tf.transform(bad), dtype=torch.float32, requires_grad=True)
    p = pen(zb)
    p.backward()
    assert float(p) > 0 and float(zb.grad.abs().sum()) > 0


def test_no_nan_gradient_on_degenerate_rows() -> None:
    """Lignes hors condition (durée 0, 1 paquet) et valeurs extrêmes : gradient fini partout."""
    _, tf, _, pen = _setup()
    bad = pd.DataFrame([dict(VALID, **{"Flow Duration": 0.0, "Total Fwd Packets": 1.0, "Total Backward Packets": 0.0})])
    z = torch.tensor(tf.transform(bad), dtype=torch.float32)
    z = torch.cat([z, torch.full_like(z, 50.0), torch.full_like(z, -50.0)]).requires_grad_(True)
    p = pen(z)
    p.backward()
    assert torch.isfinite(p) and torch.isfinite(z.grad).all()


def test_nonfinite_synthetic_counts_as_violation() -> None:
    cat = build_catalog(SPEC, FEATS)
    from src.constraints.catalog import violation_matrix
    row = dict(VALID, **{"Fwd IAT Mean": float("nan")})
    V = violation_matrix(cat, pd.DataFrame([row]))
    assert V.iloc[0]["Fwd IAT Min <= Fwd IAT Mean"] and V.iloc[0]["fwd_iat_mean"]
