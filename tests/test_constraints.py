"""Tests du vérificateur de contraintes : chaque type détecte une violation construite à la main."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.constraints.catalog import build_catalog, violation_matrix
from src.utils import load_config

SPEC = load_config("configs/constraints.yaml")

VALID = {
    "Flow Duration": 1_000_000.0, "Total Fwd Packets": 4.0, "Total Backward Packets": 2.0,
    "Total Length of Fwd Packets": 400.0, "Total Length of Bwd Packets": 0.0 + 300.0,
    "Fwd Packet Length Max": 200.0, "Fwd Packet Length Min": 0.0, "Fwd Packet Length Mean": 100.0,
    "Bwd Packet Length Max": 200.0, "Bwd Packet Length Min": 100.0, "Bwd Packet Length Mean": 150.0,
    "Min Packet Length": 0.0, "Max Packet Length": 200.0, "Packet Length Mean": 100.0,
    "Flow IAT Mean": 200_000.0, "Flow IAT Max": 500_000.0, "Flow IAT Min": 10.0,
    "Fwd IAT Total": 900_000.0, "Fwd IAT Mean": 300_000.0, "Fwd IAT Max": 600_000.0, "Fwd IAT Min": 100.0,
    "Flow Bytes/s": 700.0, "Flow Packets/s": 6.0, "Bwd Packets/s": 2.0, "Protocol": 6.0,
    "FIN Flag Count": 1.0, "act_data_pkt_fwd": 2.0, "Init_Win_bytes_forward": -1.0,
}
FEATS = list(VALID)


def _cat():
    return build_catalog(SPEC, FEATS)


def _check(**changes: float) -> pd.Series:
    row = dict(VALID, **changes)
    return violation_matrix(_cat(), pd.DataFrame([row])).iloc[0]


def test_valid_row_has_no_violation() -> None:
    v = _check()
    assert not v.any(), v[v].index.tolist()


@pytest.mark.parametrize("changes, expected", [
    ({"Fwd IAT Min": -5.0}, "ge0[Fwd IAT Min]"),
    ({"Init_Win_bytes_forward": -2.0}, "ge-1[Init_Win_bytes_forward]"),
    ({"FIN Flag Count": 0.5}, "bin[FIN Flag Count]"),
    ({"Protocol": 7.0}, "set[Protocol]"),
    ({"act_data_pkt_fwd": 2.5}, "int[act_data_pkt_fwd]"),
    ({"Fwd Packet Length Mean": 250.0}, "Fwd Packet Length Mean <= Fwd Packet Length Max"),
    ({"Flow IAT Min": 300_000.0}, "Flow IAT Min <= Flow IAT Mean"),
    ({"Total Length of Fwd Packets": 800.0}, "total_fwd_bytes"),
    ({"Flow Bytes/s": 5000.0}, "flow_bytes_rate"),
    ({"Total Fwd Packets": 0.0}, "ge1[Total Fwd Packets]"),
])
def test_each_kind_detects_violation(changes: dict, expected: str) -> None:
    v = _check(**changes)
    assert v[expected], f"{expected} non détectée"


def test_equality_tolerance() -> None:
    # 0,5 % d'écart < rtol = 1 % -> respecté
    assert not _check(**{"Flow Bytes/s": 700.0 * 1.005})["flow_bytes_rate"]


def test_conditional_equality_skipped() -> None:
    v = _check(**{"Total Backward Packets": 0.0, "Total Length of Bwd Packets": 50.0})
    assert v["no_bwd_no_bwd_bytes"]
    v = _check(**{"Total Backward Packets": 2.0, "Total Length of Bwd Packets": 300.0})
    assert not v["no_bwd_no_bwd_bytes"]


def test_vectorized_counts() -> None:
    df = pd.DataFrame([VALID] * 10)
    df.loc[:2, "Fwd IAT Min"] = -1.0
    V = violation_matrix(_cat(), df)
    assert int(V["ge0[Fwd IAT Min]"].sum()) == 3
    assert np.all(V.drop(columns="ge0[Fwd IAT Min]").sum().to_numpy() == 0)
