"""Sélection de variables (≤ 64) et transformation réversible (décalage, log1p, standardisation).

Tout est ajusté sur un ensemble d'ajustement fourni par l'appelant (le train réduit N=50,
inclus dans tous les trains utilisés) — jamais sur la validation ni le test.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class SelectionResult:
    """Variables retenues (ordre fixe) et motif d'exclusion des autres."""

    selected: list[str]
    dropped: dict[str, str] = field(default_factory=dict)


def ordered_candidates(cols: list[str], priority: list[str]) -> list[str]:
    """Ordre de parcours : variables prioritaires d'abord, puis ordre d'origine des colonnes."""
    head = [c for c in priority if c in cols]
    return head + [c for c in cols if c not in head]


def select_features(fit: pd.DataFrame, cols: list[str], priority: list[str], max_features: int,
                    min_unique: int, rho_max: float) -> SelectionResult:
    """Retire les variables constantes puis, de façon gloutonne, les redondantes (|Spearman| ≥ ``rho_max``).

    Les variables de ``priority`` (nécessaires au catalogue de contraintes) sont exemptées de l'élagage
    par redondance : elles sont gardées si elles ne sont pas constantes.
    """
    res = SelectionResult(selected=[])
    order = ordered_candidates(cols, priority)
    nun = fit[order].nunique()
    alive = []
    for c in order:
        if nun[c] < min_unique:
            res.dropped[c] = "constante sur l'ensemble d'ajustement"
        else:
            alive.append(c)
    ranks = fit[alive].rank(method="average").to_numpy(dtype=np.float64)
    rho = np.abs(np.corrcoef(ranks, rowvar=False))
    kept_idx: list[int] = []
    for i, c in enumerate(alive):
        hit = [] if c in priority else [j for j in kept_idx if rho[i, j] >= rho_max]
        if hit:
            j = max(hit, key=lambda k: rho[i, k])
            res.dropped[c] = f"redondante avec '{alive[j]}' (|rho|={rho[i, j]:.4f})"
        elif len(kept_idx) >= max_features:
            res.dropped[c] = f"au-delà de {max_features} variables"
        else:
            kept_idx.append(i)
    res.selected = [alive[i] for i in kept_idx]
    return res


@dataclass
class FeatureTransformer:
    """z = (log1p(x + shift) si log sinon x + shift - mean) / std ; inverse exacte."""

    features: list[str]
    shift: list[float] = field(default_factory=list)
    log: list[bool] = field(default_factory=list)
    mean: list[float] = field(default_factory=list)
    std: list[float] = field(default_factory=list)
    integer: list[bool] = field(default_factory=list)
    lo: list[float] = field(default_factory=list)
    hi: list[float] = field(default_factory=list)

    def fit(self, df: pd.DataFrame, heavy_tail_ratio: float) -> "FeatureTransformer":
        """Ajuste décalage, choix log, moyenne/écart-type et bornes observées sur ``df``."""
        X = df[self.features].to_numpy(dtype=np.float64)
        mn = X.min(axis=0)
        self.shift = [float(max(0.0, -m)) for m in mn]
        Xs = X + np.asarray(self.shift)
        q50, q99 = np.quantile(Xs, 0.5, axis=0), np.quantile(Xs, 0.99, axis=0)
        mx = Xs.max(axis=0)
        self.log = [bool(a / (m + 1) > heavy_tail_ratio or b / (a + 1) > heavy_tail_ratio)
                    for a, m, b in zip(q99, q50, mx)]
        T = self._forward_unscaled(X)
        self.mean = T.mean(axis=0).tolist()
        sd = T.std(axis=0)
        self.std = np.where(sd > 0, sd, 1.0).tolist()
        self.integer = [bool(np.all(np.equal(np.mod(X[:, j], 1), 0))) for j in range(X.shape[1])]
        self.lo, self.hi = X.min(axis=0).tolist(), X.max(axis=0).tolist()
        return self

    def _forward_unscaled(self, X: np.ndarray) -> np.ndarray:
        Xs = X + np.asarray(self.shift)
        lg = np.asarray(self.log)
        out = Xs.copy()
        out[:, lg] = np.log1p(np.maximum(Xs[:, lg], 0.0))
        return out

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Espace brut -> espace normalisé (float64)."""
        if isinstance(X, pd.DataFrame):
            X = X[self.features].to_numpy(dtype=np.float64)
        return (self._forward_unscaled(X) - np.asarray(self.mean)) / np.asarray(self.std)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Espace normalisé -> espace brut (sans arrondi ni clip : le post-traitement est séparé)."""
        T = np.asarray(Z, dtype=np.float64) * np.asarray(self.std) + np.asarray(self.mean)
        lg = np.asarray(self.log)
        T[:, lg] = np.expm1(np.clip(T[:, lg], None, 50.0))
        return T - np.asarray(self.shift)

    def save(self, path: str | Path) -> None:
        """Sérialise en JSON."""
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "FeatureTransformer":
        """Recharge depuis JSON."""
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
