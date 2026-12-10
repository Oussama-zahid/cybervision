"""Pénalité de plausibilité différentiable (variante B).

z (normalisé) --inverse différentiable--> x (espace brut) --catalogue--> résidus ReLU des violations.
Les résidus sont rendus sans échelle :
- bornes / binaires / ensembles : résidu / écart-type brut de la variable (ensemble d'ajustement) ;
- ordre a ≤ b : résidu / (|a| + |b| + 1) ; égalité lhs ≈ rhs : résidu / (|lhs| + |rhs| + 1)
  (dénominateurs dans l'unité de la contrainte).
Les contraintes d'intégralité (non différentiables) sont exclues : elles relèvent du post-traitement.

Bornes, binaires et ordres sont évalués de façon vectorisée (un seul noyau par type) ; les autres
contraintes passent par la fonction de résidu du catalogue. ``tests/test_penalty.py`` vérifie que le
résultat est identique à l'évaluation contrainte par contrainte.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from src.constraints.catalog import Constraint, numpy_ops
from src.data.features import FeatureTransformer


def torch_ops() -> SimpleNamespace:
    """Équivalents torch des opérations du catalogue."""
    return SimpleNamespace(abs=torch.abs, maximum=torch.maximum, minimum=torch.minimum,
                           where=torch.where, round=torch.round, relu=torch.relu)


class TorchInverse(torch.nn.Module):
    """Inverse différentiable du FeatureTransformer (z -> espace brut)."""

    def __init__(self, tf: FeatureTransformer, clip_log: float = 30.0, z_margin: float = 3.0) -> None:
        super().__init__()
        lo = tf.transform(np.asarray([tf.lo], dtype=np.float64))[0]
        hi = tf.transform(np.asarray([tf.hi], dtype=np.float64))[0]
        # z écrêté à [min_train - marge, max_train + marge] : évite les débordements (expm1) -> NaN
        self.register_buffer("zlo", torch.tensor(lo - z_margin, dtype=torch.float32))
        self.register_buffer("zhi", torch.tensor(hi + z_margin, dtype=torch.float32))
        self.register_buffer("mean", torch.tensor(tf.mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(tf.std, dtype=torch.float32))
        self.register_buffer("shift", torch.tensor(tf.shift, dtype=torch.float32))
        self.register_buffer("log", torch.tensor(tf.log, dtype=torch.bool))
        self.clip_log = clip_log

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = torch.maximum(torch.minimum(z, self.zhi), self.zlo)
        t = z * self.std + self.mean
        t = torch.where(self.log, torch.expm1(torch.clamp(t, max=self.clip_log)), t)
        return t - self.shift


def _idx(names: list[str], index: dict[str, int]) -> torch.Tensor:
    return torch.tensor([index[f] for f in names], dtype=torch.long)


class PlausibilityPenalty(torch.nn.Module):
    """Moyenne (sur contraintes et lignes) des résidus normalisés de violation."""

    def __init__(self, catalog: list[Constraint], tf: FeatureTransformer, raw_std: dict[str, float],
                 ref: pd.DataFrame) -> None:
        """``ref`` : lignes réelles (ensemble d'ajustement) servant de valeurs sûres hors condition ``when``."""
        super().__init__()
        self.inv = TorchInverse(tf)
        self.index = {f: i for i, f in enumerate(tf.features)}
        cons = [c for c in catalog if c.differentiable]
        self.lower = [c for c in cons if c.kind in ("nonneg", "bound")]
        self.binary = [c for c in cons if c.kind == "binary"]
        self.order = [c for c in cons if c.kind == "order"]
        self.other = [c for c in cons if c.kind not in ("nonneg", "bound", "binary", "order")]
        self.names = [c.name for c in self.lower + self.binary + self.order + self.other]
        sd = torch.tensor([raw_std[f] + 1e-6 for f in tf.features], dtype=torch.float32)
        self.register_buffer("sd", sd)
        self.register_buffer("lo_idx", _idx([c.features[0] for c in self.lower], self.index))
        self.register_buffer("lo_val", torch.tensor([c.params["lo"] for c in self.lower], dtype=torch.float32))
        self.register_buffer("bin_idx", _idx([c.features[0] for c in self.binary], self.index))
        self.register_buffer("a_idx", _idx([c.params["a"] for c in self.order], self.index))
        self.register_buffer("b_idx", _idx([c.params["b"] for c in self.order], self.index))
        self.eps = self.order[0].params["eps"] if self.order else 0.0
        self.ops = torch_ops()
        # Valeurs sûres par égalité conditionnelle : une ligne réelle satisfaisant ``when`` (gradients sans NaN)
        self.safe: dict[str, dict[str, float]] = {}
        np_ops = numpy_ops()
        for c in self.other:
            w = c.params.get("when")
            if w is None:
                continue
            with np.errstate(all="ignore"):
                ok = np.asarray(w({f: ref[f].to_numpy(dtype=np.float64) for f in c.features}, np_ops), dtype=bool)
            row = ref.loc[ok].iloc[0]
            self.safe[c.name] = {f: float(row[f]) for f in c.features}

    def residuals(self, z: torch.Tensor) -> torch.Tensor:
        """(n, n_contraintes) résidus normalisés ≥ 0, colonnes dans l'ordre de ``self.names``."""
        x = self.inv(z.float())
        parts = []
        xl = x[:, self.lo_idx]
        parts.append(torch.relu(self.lo_val - xl) / self.sd[self.lo_idx])
        xb = x[:, self.bin_idx]
        parts.append(torch.minimum(xb.abs(), (xb - 1.0).abs()) / self.sd[self.bin_idx])
        xa, xc = x[:, self.a_idx], x[:, self.b_idx]
        parts.append(torch.relu(xa - xc - self.eps * (xc.abs() + 1.0)) / (xa.abs() + xc.abs() + 1.0))
        cols = {f: x[:, i] for f, i in self.index.items()}
        for c in self.other:
            cc = cols
            if c.name in self.safe:  # hors condition : valeurs sûres (finies) -> pas de NaN dans les gradients
                with torch.no_grad():
                    ok = c.params["when"](cols, self.ops)
                cc = dict(cols)
                for f, v in self.safe[c.name].items():
                    cc[f] = torch.where(ok, cols[f], torch.full_like(cols[f], v))
            r = c.residual(cc, self.ops)
            if c.kind == "in_set":
                r = r / self.sd[self.index[c.features[0]]]
            else:
                lhs, rhs = c.params["lhs"](cc, self.ops), c.params["rhs"](cc, self.ops)
                r = r / (lhs.abs() + rhs.abs() + 1.0)
                if c.name in self.safe:
                    r = torch.where(ok, r, torch.zeros_like(r))
            parts.append(r.unsqueeze(1))
        return torch.nan_to_num(torch.cat(parts, dim=1), nan=0.0, posinf=0.0, neginf=0.0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.residuals(z).mean()
