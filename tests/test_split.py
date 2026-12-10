"""Tests de partition : non-chevauchement, ordre temporel, règle de minute, fichiers figés."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.ingest import parse_timestamp
from src.data.split import reduce_rare, temporal_split
from src.utils import ROOT, sha256_file

SPLITS = ROOT / "data" / "splits"


def _toy() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 1000
    t = pd.Timestamp("2017-07-05 09:00") + pd.to_timedelta(rng.integers(0, 120, n), unit="min")
    return pd.DataFrame({"Timestamp": t, "file": rng.choice(["a", "b"], n),
                         "Label": rng.choice(["X", "Y"], n), "raw_id": np.arange(n)})


def test_parse_timestamp_pm_rule() -> None:
    s = pd.Series(["7/7/2017 3:56", "6/7/2017 9:15", "03/07/2017 01:02:03"])
    out = parse_timestamp(s, pm_threshold=8)
    assert list(out.dt.hour) == [15, 9, 13]
    assert list(out.dt.month) == [7, 7, 7]


def test_temporal_split_order_and_minutes() -> None:
    df = _toy()
    part = temporal_split(df, ["file", "Label"], 0.3, 0.15)
    df["part"] = part
    for _, g in df.groupby(["file", "Label"]):
        m = g["Timestamp"].dt.floor("min")
        tr, va, te = (m[g["part"] == p] for p in ("train", "val", "test"))
        assert tr.max() < va.min() < te.min() or (len(va) == 0 and tr.max() < te.min())
        assert set(tr) & set(te) == set() and set(va) & set(te) == set() and set(tr) & set(va) == set()
        assert 0.2 < len(te) / len(g) < 0.4


def test_reduce_rare_subset() -> None:
    df = _toy()
    ids = reduce_rare(df, ["X"], 50, seed=0)
    sub = df[df["raw_id"].isin(ids)]
    assert (sub["Label"] == "X").sum() == 50
    assert (sub["Label"] == "Y").sum() == (df["Label"] == "Y").sum()
    assert set(reduce_rare(df, ["X"], 20, seed=0)) <= set(ids)  # emboîtement


@pytest.mark.skipif(not (SPLITS / "manifest.json").exists(), reason="partitions non générées")
def test_frozen_splits_disjoint_and_hashes() -> None:
    man = json.loads((SPLITS / "manifest.json").read_text(encoding="utf-8"))
    for name, meta in man["files"].items():
        assert sha256_file(SPLITS / name) == meta["sha256"], name
    tr, va, te = (set(np.load(SPLITS / f"{p}_ids.npy")) for p in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    for n in (200, 50):
        red = SPLITS / f"reduced_N{n}_train_ids.npy"
        if red.exists():
            assert set(np.load(red)) <= tr
            assert set(np.load(SPLITS / f"reduced_N{n}_val_ids.npy")) <= va
    assert set(np.load(SPLITS / "reduced_N50_train_ids.npy")) <= set(np.load(SPLITS / "reduced_N200_train_ids.npy"))


@pytest.mark.skipif(not (ROOT / "data/interim/flows_split.parquet").exists(), reason="parquet absent")
def test_temporal_order_on_real_split() -> None:
    df = pd.read_parquet(ROOT / "data/interim/flows_split.parquet",
                         columns=["Timestamp", "file", "Label", "part"])
    df["m"] = df["Timestamp"].dt.floor("min")
    for _, g in df.groupby(["file", "Label"]):
        mx = g.groupby("part")["m"].agg(["min", "max"])
        assert mx.loc["train", "max"] < mx.loc["test", "min"]
        if "val" in mx.index:
            assert mx.loc["train", "max"] < mx.loc["val", "min"] and mx.loc["val", "max"] < mx.loc["test", "min"]
