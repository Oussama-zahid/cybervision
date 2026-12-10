"""Sélection de checkpoint sur la VALIDATION (jamais le test).

Pour chaque instantané du générateur :
1. génération de ratio × n_train(c) lignes par classe rare, post-traitement standard ;
2. utilité val : RF (100 arbres, graine 0) entraîné sur train réduit + synthétique, F1 macro sur la val réduite ;
3. fidélité val (v2) : (KS moyen + W1 moyen) / 2, classes rares, synthétique vs val réelle, espace normalisé.
Règle : rang moyen (Borda) de F1 val et de la fidélité val ; égalité -> meilleur F1 val.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.constraints.catalog import Constraint
from src.data.features import FeatureTransformer
from src.eval.augment import target_counts
from src.eval.data import Split, load_zero_snap
from src.eval.fidelity import class_mean_ks, class_mean_w1
from src.eval.metrics import summary
from src.eval.postprocess import postprocess, to_raw, violation_summary


def synth_postprocessed(Zs: np.ndarray, tf: FeatureTransformer, spec: dict) -> tuple[np.ndarray, pd.DataFrame,
                                                                                    pd.DataFrame]:
    """Renvoie (Z post-traité, brut avant, brut après)."""
    before = to_raw(Zs, tf)
    after = postprocess(before, tf, spec, load_zero_snap())
    return tf.transform(after).astype(np.float32), before, after


def val_utility(train: Split, Zs: np.ndarray, ys: np.ndarray, val: Split, k: int, rare: list[int],
                n_estimators: int = 100) -> dict[str, float]:
    """F1 macro / rappel rares sur la val d'un RF entraîné sur réel + synthétique."""
    Z = np.concatenate([train.Z, Zs]) if len(Zs) else train.Z
    y = np.concatenate([train.y, ys]) if len(ys) else train.y
    clf = RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1, random_state=0).fit(Z, y)
    return summary(val.y, clf.predict(val.Z), k, rare)


def evaluate_snapshot(sample_fn, train: Split, val: Split, tf: FeatureTransformer, spec: dict,
                      cat: list[Constraint], rare: list[int], k: int, ratio: float, seed: int) -> dict[str, Any]:
    """Évalue un instantané : ``sample_fn(counts, seed) -> (Zs, ys)``."""
    counts = target_counts(train.y, rare, ratio)
    Zs, ys = sample_fn(counts, seed)
    Zpp, before, after = synth_postprocessed(Zs, tf, spec)
    u = val_utility(train, Zpp, ys, val, k, rare)
    vb, va = violation_summary(cat, before), violation_summary(cat, after)
    ks, w1 = class_mean_ks(Zpp, ys, val.Z, val.y, rare), class_mean_w1(Zpp, ys, val.Z, val.y, rare)
    return {"val_f1_macro": u["f1_macro"], "val_recall_rare": u["recall_rare"],
            "val_ks_rare": ks, "val_w1_rare": w1, "val_fid_rare": (ks + w1) / 2,
            "viol_before": vb["rows_any[all_but_integer]"], "viol_after": va["rows_any[all_but_integer]"]}


def borda_select(df: pd.DataFrame) -> int:
    """Indice de la ligne choisie : rang moyen (F1 val décroissant, fidélité val croissante)."""
    r = (df["val_f1_macro"].rank(ascending=False) + df["val_fid_rare"].rank(ascending=True)) / 2
    best = df.assign(_r=r).sort_values(["_r", "val_f1_macro"], ascending=[True, False])
    return int(best.index[0])
