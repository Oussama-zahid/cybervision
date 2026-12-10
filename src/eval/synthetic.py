"""Accès commun aux données synthétiques (fichiers des générateurs A/B/C et lignes SMOTE).

Utilisé par la grille d'utilité, la fidélité et la mémorisation pour garantir que les trois analyses
portent exactement sur les mêmes lignes synthétiques.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.eval.augment import smote_augment
from src.eval.data import Split
from src.utils import ROOT, load_run_config


def synthetic_path(run: str, ratio: float, seed: int) -> Path:
    """Chemin du fichier synthétique post-traité d'un run générateur (produit par scripts/10_generate_synthetic.py)."""
    cfg = load_run_config(ROOT / "configs" / "gan" / f"{run}.yaml")
    return ROOT / "data" / "synthetic" / cfg["variant"] / cfg["regime"] / f"{run}_r{ratio:g}_s{seed}.parquet"


def synthetic_meta(run: str) -> dict[str, Any]:
    """Métadonnées (<run>_meta.json) d'un run générateur."""
    cfg = load_run_config(ROOT / "configs" / "gan" / f"{run}.yaml")
    p = ROOT / "data" / "synthetic" / cfg["variant"] / cfg["regime"] / f"{run}_meta.json"
    return json.loads(p.read_text(encoding="utf-8"))


def load_lambda_choice() -> dict[str, Any]:
    """Choix de lambda par régime (results/gan/lambda_choice.json, fait sur la validation)."""
    p = ROOT / "results" / "gan" / "lambda_choice.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def generator_run(generators: dict[str, dict[str, str]], regime: str, variant: str) -> str:
    """Run générateur d'une variante ; ``auto`` (B) = lambda retenu sur la validation."""
    name = generators[regime][variant]
    return load_lambda_choice()[regime]["chosen_run"] if name == "auto" else name


def smote_rows(train: Split, rare: list[int], ratio: float, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Lignes SMOTE seules (espace normalisé), identiques à celles de la grille d'utilité."""
    Z, y = smote_augment(train.Z, train.y, rare, ratio, k, seed)
    return Z[len(train.Z):], y[len(train.y):]


def load_synthetic(run: str, ratio: float, seed: int) -> pd.DataFrame:
    """Fichier synthétique post-traité (espace brut + colonnes label, y)."""
    return pd.read_parquet(synthetic_path(run, ratio, seed))
