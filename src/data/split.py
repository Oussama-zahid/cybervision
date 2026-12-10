"""Sous-échantillonnage de traitabilité et partition temporelle par fenêtre (fichier, classe).

Règle : dans chaque fenêtre, les flux sont regroupés par minute (résolution du Timestamp).
On coupe à la frontière de minute dont la fraction cumulée est la plus proche de la cible,
de sorte qu'aucune minute ne soit partagée entre deux partitions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def subsample_for_tractability(df: pd.DataFrame, benign_total: int, caps: dict[str, int],
                               seed: int) -> pd.DataFrame:
    """Tirage uniforme sans remise : BENIGN réparti proportionnellement par fichier,
    classes listées dans ``caps`` plafonnées (dans chaque fichier, au prorata)."""
    rng = np.random.default_rng(seed)
    keep: list[np.ndarray] = []
    for (file, label), g in df.groupby(["file", "Label"], sort=True):
        if label == "BENIGN":
            n_benign = int((df["Label"] == "BENIGN").sum())
            target = int(round(benign_total * len(g) / n_benign))
        elif label in caps:
            n_lab = int((df["Label"] == label).sum())
            target = int(round(caps[label] * len(g) / n_lab))
        else:
            target = len(g)
        idx = g.index.to_numpy()
        if target < len(g):
            idx = np.sort(rng.choice(idx, size=target, replace=False))
        keep.append(idx)
    return df.loc[np.concatenate(keep)]


def minute_cut(times: pd.Series, frac: float, unit: str = "min") -> pd.Timestamp:
    """Retourne la dernière minute incluse dans la première partie (fraction cumulée ≈ ``frac``).

    Garantit au moins une minute de chaque côté quand la fenêtre en contient au moins deux.
    """
    counts = times.dt.floor(unit).value_counts().sort_index()
    cum = counts.cumsum().to_numpy() / counts.sum()
    if len(counts) == 1:
        return counts.index[0]
    best = int(np.argmin(np.abs(cum[:-1] - frac)))  # jamais la dernière minute
    return counts.index[best]


def temporal_split(df: pd.DataFrame, keys: list[str], test_frac: float, val_frac_of_train: float,
                   unit: str = "min") -> pd.Series:
    """Assigne 'train' / 'val' / 'test' à chaque ligne, fenêtre par fenêtre."""
    part = pd.Series(index=df.index, dtype=object)
    for _, g in df.groupby(keys, sort=True):
        t = g["Timestamp"]
        cut = minute_cut(t, 1.0 - test_frac, unit)
        first = t.dt.floor(unit) <= cut
        part.loc[g.index[~first.to_numpy()]] = "test"
        tr = g.loc[first.to_numpy()]
        if tr["Timestamp"].dt.floor(unit).nunique() >= 2:
            cut_v = minute_cut(tr["Timestamp"], 1.0 - val_frac_of_train, unit)
            is_fit = (tr["Timestamp"].dt.floor(unit) <= cut_v).to_numpy()
        else:
            is_fit = np.ones(len(tr), dtype=bool)
        part.loc[tr.index[is_fit]] = "train"
        part.loc[tr.index[~is_fit]] = "val"
    return part


def reduce_rare(train: pd.DataFrame, rare: list[str], n: int, seed: int) -> np.ndarray:
    """raw_id du sous-ensemble réduit : chaque classe rare tirée uniformément à ``n`` lignes, autres intactes.

    Le tirage prend les ``n`` premiers éléments d'une permutation qui ne dépend que de la graine :
    les sous-ensembles sont donc emboîtés (N=50 ⊂ N=200), ce qui permet d'ajuster le prétraitement
    sur le plus petit d'entre eux.
    """
    rng = np.random.default_rng(seed)
    ids: list[np.ndarray] = []
    for label, g in train.groupby("Label", sort=True):
        r = g["raw_id"].to_numpy()
        perm = rng.permutation(r)
        if label in rare:
            r = perm[:n]
        ids.append(np.sort(r))
    return np.sort(np.concatenate(ids))
