"""Chargement des tables traitées et passage en espace normalisé."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.constraints.catalog import Constraint, build_catalog
from src.data.features import FeatureTransformer
from src.utils import ROOT, load_config


@dataclass
class Split:
    """Données d'une partition : brut, normalisé, étiquettes."""

    raw: pd.DataFrame
    Z: np.ndarray
    y: np.ndarray


def processed_dir() -> Path:
    """Dossier data/processed."""
    return ROOT / load_config()["paths"]["processed_dir"]


def load_meta() -> dict:
    """features.json (variables, classes, masque 8×8)."""
    return json.loads((processed_dir() / "features.json").read_text(encoding="utf-8"))


def load_transformer() -> FeatureTransformer:
    """Transformer ajusté sur l'ensemble d'ajustement."""
    return FeatureTransformer.load(processed_dir() / "transformer.json")


def load_split(part: str, ids_name: str | None = None) -> Split:
    """Charge ``part`` (train/val/test), éventuellement restreint aux raw_id de data/splits/<ids_name>.npy."""
    df = pd.read_parquet(processed_dir() / f"{part}.parquet")
    if ids_name:
        ids = np.load(ROOT / load_config()["paths"]["splits_dir"] / f"{ids_name}.npy")
        df = df[df["raw_id"].isin(ids)].reset_index(drop=True)
    tf = load_transformer()
    return Split(raw=df, Z=tf.transform(df).astype(np.float32), y=df["y"].to_numpy(dtype=np.int64))


def load_zero_snap() -> dict[str, float]:
    """Seuils « zéro exact » du post-traitement (data/processed/postprocess.json)."""
    p = processed_dir() / "postprocess.json"
    return json.loads(p.read_text(encoding="utf-8"))["zero_snap"] if p.exists() else {}


def load_kept_catalog(features: list[str]) -> list[Constraint]:
    """Catalogue restreint aux contraintes conservées (respectées par le réel, cf. scripts/05_constraints.py)."""
    spec = load_config("configs/constraints.yaml")
    kept = set(json.loads((processed_dir() / "constraints_kept.json").read_text(encoding="utf-8"))["kept"])
    return [c for c in build_catalog(spec, features) if c.name in kept]
