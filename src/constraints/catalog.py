"""Catalogue de contraintes de plausibilité et vérificateur (espace brut).

Chaque contrainte expose ``residual(cols)`` : quantité de violation ≥ 0 (0 = respectée, au-delà de la
tolérance fixée). Les opérations sont écrites pour fonctionner sur des tableaux numpy ET des tenseurs
torch (via le module ``xp`` passé en argument), afin de réutiliser le même catalogue pour la pénalité
différentiable (variante B).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import pandas as pd

_COL = re.compile(r"\{([^}]+)\}")


def numpy_ops() -> SimpleNamespace:
    """Fonctions élémentaires numpy."""
    return SimpleNamespace(abs=np.abs, maximum=np.maximum, minimum=np.minimum, where=np.where,
                           round=np.round, relu=lambda x: np.maximum(x, 0.0))


@dataclass
class Constraint:
    """Une contrainte : nom, type, variables impliquées et fonction de résidu."""

    name: str
    kind: str
    features: list[str]
    fn: Callable[[dict[str, Any], SimpleNamespace], Any] = field(repr=False)
    differentiable: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    def residual(self, cols: dict[str, Any], ops: SimpleNamespace | None = None) -> Any:
        """Violation ≥ 0 par ligne."""
        return self.fn(cols, ops or numpy_ops())


def _compile(expr: str) -> tuple[Callable[[dict[str, Any], SimpleNamespace], Any], list[str]]:
    """Compile une expression ``{Col} * 2`` en fonction (cols, ops) -> valeur."""
    names = _COL.findall(expr)
    py = _COL.sub(lambda m: f"c[{m.group(1)!r}]", expr)
    code = compile(py, "<constraint>", "eval")

    def fn(c: dict[str, Any], ops: SimpleNamespace) -> Any:
        return eval(code, {"__builtins__": {}}, {"c": c, "abs": ops.abs, "maximum": ops.maximum,
                                                 "minimum": ops.minimum, "where": ops.where})
    return fn, names


def build_catalog(spec: dict[str, Any], features: list[str]) -> list[Constraint]:
    """Construit toutes les contraintes candidates dont les variables sont disponibles."""
    cat: list[Constraint] = []
    avail = set(features)
    tol, eps = spec["tolerance"], spec["order_eps"]

    for f in features:
        lo = -1.0 if f in spec["nonneg_except"] else 0.0
        cat.append(Constraint(f"ge{int(lo)}[{f}]", "nonneg", [f],
                              lambda c, o, f=f, lo=lo: o.relu(lo - c[f]), params={"lo": lo}))
    for f in spec["integer"]:
        if f in avail:
            cat.append(Constraint(f"int[{f}]", "integer", [f],
                                  lambda c, o, f=f: o.abs(c[f] - o.round(c[f])) > 1e-6, differentiable=False))
    for f in spec["binary"]:
        if f in avail:
            cat.append(Constraint(f"bin[{f}]", "binary", [f],
                                  lambda c, o, f=f: o.minimum(o.abs(c[f]), o.abs(c[f] - 1.0))))
    for f, vals in spec["in_set"].items():
        if f in avail:
            def fn(c, o, f=f, vals=vals):
                d = o.abs(c[f] - float(vals[0]))
                for v in vals[1:]:
                    d = o.minimum(d, o.abs(c[f] - float(v)))
                return d
            cat.append(Constraint(f"set[{f}]", "in_set", [f], fn))
    for f, b in spec["ge_bound"].items():
        if f in avail:
            cat.append(Constraint(f"ge{b}[{f}]", "bound", [f], lambda c, o, f=f, b=b: o.relu(float(b) - c[f]),
                                  params={"lo": float(b)}))
    for a, b in spec["order"]:
        if a in avail and b in avail:
            cat.append(Constraint(f"{a} <= {b}", "order", [a, b],
                                  lambda c, o, a=a, b=b: o.relu(c[a] - c[b] - eps * (o.abs(c[b]) + 1.0)),
                                  params={"a": a, "b": b, "eps": eps}))
    for e in spec["equality"]:
        lhs, n1 = _compile(e["lhs"])
        rhs, n2 = _compile(e["rhs"])
        when, n3 = _compile(e["when"]) if e.get("when") else (None, [])
        names = sorted(set(n1 + n2 + n3))
        if not set(names) <= avail:
            continue

        def fn(c, o, lhs=lhs, rhs=rhs, when=when):
            r = rhs(c, o)
            gap = o.relu(o.abs(lhs(c, o) - r) - (tol["atol"] + tol["rtol"] * o.abs(r)))
            if when is None:
                return gap
            ok = when(c, o)
            return o.where(ok, gap, 0.0 * gap)
        cat.append(Constraint(e["name"], "equality", names, fn, params={"lhs": lhs, "rhs": rhs, "when": when}))
    return cat


def violation_matrix(cat: list[Constraint], df: pd.DataFrame) -> pd.DataFrame:
    """Booléens (n, n_contraintes) : True = contrainte violée.

    Une valeur d'entrée non finie (NaN/inf, p. ex. générateur divergent) viole toute contrainte qui l'implique.
    Un résidu non fini issu d'entrées finies (division par 0 hors condition ``when``) compte comme respect.
    """
    cols = {f: df[f].to_numpy(dtype=np.float64) for f in set().union(*(c.features for c in cat))}
    finite = {f: np.isfinite(v) for f, v in cols.items()}
    out = {}
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for c in cat:
            r = np.asarray(c.residual(cols), dtype=np.float64)
            bad_input = ~np.logical_and.reduce([finite[f] for f in c.features])
            out[c.name] = (np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0) > 0) | bad_input
    return pd.DataFrame(out, index=df.index)


def respect_table(cat: list[Constraint], df: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Taux de respect global et minimum par classe pour chaque contrainte."""
    V = violation_matrix(cat, df)
    per_class = (~V).groupby(labels.to_numpy()).mean()
    return pd.DataFrame({
        "kind": [c.kind for c in cat],
        "features": [" | ".join(c.features) for c in cat],
        "rate": (~V).mean().to_numpy(),
        "min_class_rate": per_class.min().to_numpy(),
        "worst_class": per_class.idxmin().to_numpy(),
        "differentiable": [c.differentiable for c in cat],
    }, index=[c.name for c in cat])
