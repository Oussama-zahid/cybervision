"""Étape 11 — Fidélité des données synthétiques (classes rares), mêmes lignes que la grille d'utilité.

Pour chaque régime et chaque variante (SMOTE, A, B, C) au ratio r (défaut 1 : autant de synthétiques que de
réels réduits par classe, ce qui rend la comparaison avec le plancher réel à taille égale) et chaque graine :
- KS et W1 moyens par variable puis par classe rare (espace normalisé) ;
- écart de corrélations ||corr_syn - corr_ref||_F moyen par classe rare ;
- AUC d'un discriminateur réel/synthétique (LightGBM, CV 5 plis, réel apparié en effectif par classe) ;
- violations du catalogue (lignes violant >= 1 contrainte non entière, par type) avant / après post-traitement.
Références réelles (jamais utilisées pour une sélection) :
- ``heldout`` : lignes rares du train temporel NON retenues dans les sous-ensembles réduits (même période,
  jamais vues par aucun générateur) — référence principale ;
- ``test`` : lignes rares du test (période ultérieure ; inclut le décalage temporel, cf. Bot).
Plancher « réel » : le train réduit lui-même comparé aux mêmes références (même effectif que r = 1).
Usage : python scripts/11_fidelity.py [--config configs/utility.yaml] [--ratio 1] [--seeds 0 1 2]
Sorties : results/fidelity/{fidelity_runs.csv, summary.csv, summary.md, ks_per_feature.csv}
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.data import Split, load_kept_catalog, load_meta, load_split, load_transformer, load_zero_snap  # noqa: E402
from src.eval.fidelity import (class_mean_ks, class_mean_w1, corr_frobenius, discriminator_auc,  # noqa: E402
                               ks_per_feature)
from src.eval.postprocess import postprocess, to_raw, violation_summary  # noqa: E402
from src.eval.synthetic import generator_run, load_synthetic, smote_rows, synthetic_meta  # noqa: E402
from src.utils import ROOT, load_config, load_run_config  # noqa: E402

CAP_REF = 1000  # lignes de référence max. par classe (sous-échantillon fixe, graine 0)


def heldout_reference(rare: list[int], cap: int, seed: int = 0) -> Split:
    """Lignes rares du train complet hors sous-ensemble réduit N200 (qui contient N50)."""
    full = load_split("train")
    ids = set(np.load(ROOT / load_config()["paths"]["splits_dir"] / "reduced_N200_train_ids.npy"))
    keep = (~full.raw["raw_id"].isin(ids).to_numpy()) & np.isin(full.y, rare)
    return cap_per_class(Split(full.raw[keep].reset_index(drop=True), full.Z[keep], full.y[keep]), cap, seed)


def cap_per_class(s: Split, cap: int, seed: int) -> Split:
    """Sous-échantillon d'au plus ``cap`` lignes par classe (déterministe)."""
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.permutation(np.flatnonzero(s.y == c))[:cap] for c in np.unique(s.y)])
    idx.sort()
    return Split(s.raw.iloc[idx].reset_index(drop=True), s.Z[idx], s.y[idx])


def matched_real(ref: Split, ys: np.ndarray, seed: int) -> np.ndarray:
    """Réel apparié : autant de lignes de référence que de synthétiques, classe par classe."""
    rng = np.random.default_rng(seed)
    parts = []
    for c in np.unique(ys):
        pool = np.flatnonzero(ref.y == c)
        parts.append(rng.choice(pool, size=int((ys == c).sum()), replace=len(pool) < (ys == c).sum()))
    return ref.Z[np.concatenate(parts)]


def fidelity_row(Zs: np.ndarray, ys: np.ndarray, ref: Split, rare: list[int], seed: int) -> dict[str, float]:
    """Métriques de fidélité d'un échantillon (espace normalisé) contre une référence réelle."""
    frob = [corr_frobenius(Zs[ys == c], ref.Z[ref.y == c]) for c in rare if (ys == c).sum() > 2]
    return {"ks_rare": class_mean_ks(Zs, ys, ref.Z, ref.y, rare),
            "w1_rare": class_mean_w1(Zs, ys, ref.Z, ref.y, rare),
            "corr_frob_rare": float(np.mean(frob)),
            "disc_auc": discriminator_auc(matched_real(ref, ys, seed), Zs, seed)}


def violation_cols(v: dict[str, float], when: str) -> dict[str, float]:
    """Aplatit un résumé de violations (préfixe before/after)."""
    return {f"viol_{when}:{k}": x for k, x in v.items() if k.startswith("rows_any") or k.startswith("cell")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/utility.yaml")
    ap.add_argument("--ratio", type=float, default=1.0)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="results/fidelity")
    args = ap.parse_args()
    cfg, dcfg = load_run_config(args.config), load_config()
    classes = load_meta()["classes"]
    rare = [classes.index(c) for c in dcfg["reduced"]["rare_classes"]]
    tf, spec, snap = load_transformer(), load_config("configs/constraints.yaml"), load_zero_snap()
    cat = load_kept_catalog(tf.features)
    test = load_split("test")
    refs = {"heldout": heldout_reference(rare, CAP_REF),
            "test": cap_per_class(Split(test.raw[np.isin(test.y, rare)].reset_index(drop=True),
                                        test.Z[np.isin(test.y, rare)], test.y[np.isin(test.y, rare)]), CAP_REF, 0)}
    rows, ksf = [], []
    for regime in cfg["regimes"]:
        train = load_split("train", f"{regime}_train_ids")
        m = np.isin(train.y, rare)
        samples = {("real_reduced", "-", -1): (train.Z[m], train.y[m], {"after": violation_summary(cat, train.raw[m])})}
        for s in args.seeds:
            Zs, ys = smote_rows(train, rare, args.ratio, cfg["smote"]["k_neighbors"], s)
            before = to_raw(Zs, tf)
            after = postprocess(before, tf, spec, snap)
            samples[("smote", "smote", s)] = (Zs, ys, {"before": violation_summary(cat, before),
                                                       "after": violation_summary(cat, after)})
        for v in [a for a in cfg["augmenters"] if a not in ("none", "smote")]:  # générateurs de la config
            try:
                run = generator_run(cfg["generators"], regime, v)
                meta = synthetic_meta(run)
            except (KeyError, FileNotFoundError) as e:
                print(f"[{regime}] variante {v} absente ({e!r}) : ignorée")
                continue
            for s in args.seeds:
                df = load_synthetic(run, args.ratio, s)
                viol = meta["files"][f"{run}_r{args.ratio:g}_s{s}.parquet"]["violations"]
                samples[(v, run, s)] = (tf.transform(df).astype(np.float32), df["y"].to_numpy(np.int64), viol)
        for (variant, run, s), (Zs, ys, viol) in samples.items():
            base = {"regime": regime, "variant": variant, "run": run, "seed": s, "n_syn": len(ys)}
            for v_when, v in viol.items():
                base.update(violation_cols(v, v_when))
            for rname, ref in refs.items():
                rows.append({**base, "reference": rname, **fidelity_row(Zs, ys, ref, rare, max(s, 0))})
                ks = np.mean([ks_per_feature(Zs[ys == c], ref.Z[ref.y == c]) for c in rare], axis=0)
                ksf.append({"regime": regime, "variant": variant, "seed": s, "reference": rname,
                            **dict(zip(tf.features, ks))})
            print(f"[{regime}] {variant} s{s} ok", flush=True)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "fidelity_runs.csv", index=False)
    pd.DataFrame(ksf).to_csv(out / "ks_per_feature.csv", index=False)
    metrics = ["ks_rare", "w1_rare", "corr_frob_rare", "disc_auc", "viol_before:rows_any[order]",
               "viol_before:cell_rate[all_but_integer]", "viol_after:rows_any[order]",
               "viol_after:rows_any[equality]", "viol_after:cell_rate[all_but_integer]"]
    metrics = [c for c in metrics if c in runs.columns]
    g = runs.groupby(["regime", "reference", "variant"], sort=False)[metrics]
    summ = g.mean().join(g.std().add_suffix("_sd")).reset_index()
    summ.to_csv(out / "summary.csv", index=False)
    (out / "summary.md").write_text(
        f"# Fidélité (classes rares, ratio {args.ratio:g}, moyenne sur graines ; écart-type dans summary.csv)\n\n"
        + summ[["regime", "reference", "variant"] + metrics].to_markdown(index=False, floatfmt=".3f") + "\n",
        encoding="utf-8")
    print(summ[["regime", "reference", "variant"] + metrics].to_string())


if __name__ == "__main__":
    main()
