"""Classifieurs d'évaluation (distincts de tout réseau utilisé pendant l'entraînement des générateurs)."""
from __future__ import annotations

from typing import Any

from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier


def make_classifier(name: str, seed: int, params: dict[str, Any]) -> Any:
    """Instancie un classifieur avec des hyperparamètres fixés et une graine."""
    p = dict(params)
    if name == "rf":
        return RandomForestClassifier(random_state=seed, **p)
    if name == "lgbm":
        return LGBMClassifier(random_state=seed, **p)
    if name == "mlp":
        p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
        return MLPClassifier(random_state=seed, **p)
    raise ValueError(f"classifieur inconnu : {name}")
