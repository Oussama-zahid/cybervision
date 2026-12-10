"""Tests du post-traitement commun (arrondi, clip, binaires, zéro exact)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import FeatureTransformer
from src.eval.postprocess import postprocess, zero_snap_thresholds
from src.utils import load_config

SPEC = load_config("configs/constraints.yaml")


def _tf() -> tuple[FeatureTransformer, pd.DataFrame]:
    rng = np.random.default_rng(0)
    fit = pd.DataFrame({
        "Total Fwd Packets": rng.integers(1, 20, 500).astype(float),
        "FIN Flag Count": rng.integers(0, 2, 500).astype(float),
        "Fwd Packet Length Std": np.where(rng.random(500) < 0.7, 0.0, rng.uniform(0.5, 300, 500)),
        "Init_Win_bytes_forward": rng.choice([-1.0, 8192.0], 500),
    })
    return FeatureTransformer(list(fit.columns)).fit(fit, 10.0), fit


def test_zero_snap_threshold_only_for_zero_inflated_decimals() -> None:
    tf, fit = _tf()
    snap = zero_snap_thresholds(fit, tf)
    assert set(snap) == {"Fwd Packet Length Std"}
    assert np.isclose(snap["Fwd Packet Length Std"], fit.loc[fit["Fwd Packet Length Std"] > 0, "Fwd Packet Length Std"].min() / 2)


def test_postprocess_rules() -> None:
    tf, fit = _tf()
    snap = zero_snap_thresholds(fit, tf)
    raw = pd.DataFrame({"Total Fwd Packets": [2.4, -3.0], "FIN Flag Count": [1.7, -0.2],
                        "Fwd Packet Length Std": [0.1, 42.0], "Init_Win_bytes_forward": [-5.0, 8191.6]})
    out = postprocess(raw, tf, SPEC, snap)
    assert out["Total Fwd Packets"].tolist() == [2.0, 0.0]
    assert out["FIN Flag Count"].tolist() == [1.0, 0.0]
    assert out["Fwd Packet Length Std"].tolist() == [0.0, 42.0]
    assert out["Init_Win_bytes_forward"].tolist() == [-1.0, 8192.0]


def test_postprocess_nearest_category() -> None:
    tf = FeatureTransformer(["Protocol"])
    tf.integer, tf.features = [True], ["Protocol"]
    raw = pd.DataFrame({"Protocol": [7.2, 12.0, 2.4, 3.6, 16.0, -1.0]})
    out = postprocess(raw, tf, SPEC)
    assert out["Protocol"].tolist() == [6.0, 17.0, 0.0, 6.0, 17.0, 0.0]
