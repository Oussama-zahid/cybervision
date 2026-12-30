"""Étape 12 — Mémorisation et fuites : DCR, quasi-doublons, doublons exacts, test ∉ train.

Pour chaque régime et variante (SMOTE, A, B, C) au ratio r (défaut 4 : le plus grand volume synthétique
utilisé dans la grille, cas le plus défavorable) et chaque graine :
- DCR = distance (espace normalisé, intra-classe) de chaque ligne synthétique rare à la plus proche ligne du
  train RÉDUIT (les seules lignes rares vues par le générateur) ; comparée à la DCR de lignes réelles jamais
  vues (« heldout » : train temporel hors sous-ensembles réduits) vers ce même train réduit ;
- seuil de quasi-doublon tau = quantile 5 % des DCR des lignes rares de VALIDATION réduite vers le train
  réduit (fixé sur la validation, jamais sur le test) ; taux de synthétiques sous tau vs réel heldout ;
- doublons exacts (espace brut post-traité) : synthétique ∈ train réduit, ∈ train complet, ∈ test ;
  doublons internes au synthétique.
Contrôles de partition : identifiants et lignes (variables + label, variables seules) communs train/val/test.
Usage : python scripts/12_memorization.py [--config configs/utility.yaml] [--ratio 4] [--seeds 0 1 2]
Sorties : results/memorization/{memorization_runs.csv, summary.csv, summary.md, thresholds.json,
          split_overlap.json, dcr_samples.parquet}
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.data import load_meta, load_split, load_transformer, load_zero_snap  # noqa: E402
from src.eval.memorization import (dcr_by_class, dcr_summary, near_dup_threshold,  # noqa: E402
                                   row_keys)
from src.eval.postprocess import postprocess, to_raw  # noqa: E402
from src.eval.synthetic import generator_run, load_synthetic, smote_rows  # noqa: E402
from src.utils import ROOT, load_config, load_run_config, write_json  # noqa: E402

TAU_Q = 0.05


def split_overlap(features: list[str]) -> dict[str, int]:
    """Recouvrements entre partitions : raw_id, lignes (variables retenues + label, variables seules).

La déduplication (étape 3) porte sur TOUTES les variables d'origine ; deux flux distincts peuvent donc
coïncider sur les 53 variables retenues : c'est mesuré ici, pas corrigé (partition gelée)."""
    parts = {p: load_split(p).raw for p in ("train", "val", "test")}
    out: dict[str, int] = {}
    for a, b in (("train", "test"), ("val", "test"), ("train", "val")):
        A, B = parts[a], parts[b]
        out[f"{a}∩{b}:raw_id"] = int(np.isin(B["raw_id"], A["raw_id"]).sum())
        for dec, tag in ((12, "strict"), (6, "round6")):  # strict ~ égalité exacte ; round6 = critère des synthétiques
            out[f"{a}∩{b}:features+label:{tag}"] = int(np.isin(row_keys(B, features + ["y"], dec),
                                                               row_keys(A, features + ["y"], dec)).sum())
            out[f"{a}∩{b}:features_only:{tag}"] = int(np.isin(row_keys(B, features, dec),
                                                              row_keys(A, features, dec)).sum())
    out["n_train"], out["n_val"], out["n_test"] = (len(parts[p]) for p in ("train", "val", "test"))
    return out


def heldout_rare(rare: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Lignes rares du train complet hors sous-ensemble réduit N200 (jamais vues par un générateur)."""
    full = load_split("train")
    ids = set(np.load(ROOT / load_config()["paths"]["splits_dir"] / "reduced_N200_train_ids.npy"))
    keep = (~full.raw["raw_id"].isin(ids).to_numpy()) & np.isin(full.y, rare)
    return full.Z[keep], full.y[keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/utility.yaml")
    ap.add_argument("--ratio", type=float, default=4.0)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="results/memorization")
    args = ap.parse_args()
    cfg, dcfg = load_run_config(args.config), load_config()
    classes = load_meta()["classes"]
    rare = [classes.index(c) for c in dcfg["reduced"]["rare_classes"]]
    tf, spec, snap = load_transformer(), load_config("configs/constraints.yaml"), load_zero_snap()
    feats = tf.features
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    write_json(split_overlap(feats), out / "split_overlap.json")
    full_keys = row_keys(load_split("train").raw, feats)
    test_keys = row_keys(load_split("test").raw, feats)
    Zh, yh = heldout_rare(rare)
    rows, taus, samples = [], {}, []
    for regime in cfg["regimes"]:
        train = load_split("train", f"{regime}_train_ids")
        val = load_split("val", f"{regime}_val_ids")
        mv = np.isin(val.y, rare)
        tau = near_dup_threshold(dcr_by_class(val.Z[mv], val.y[mv], train.Z, train.y, rare), TAU_Q)
        taus[regime] = {"tau": tau, "quantile": TAU_Q, "n_val_rare": int(mv.sum())}
        dcr_ref = dcr_by_class(Zh, yh, train.Z, train.y, rare)
        red_keys = row_keys(train.raw, feats)
        cand = {}
        for s in args.seeds:
            Zs, ys = smote_rows(train, rare, args.ratio, cfg["smote"]["k_neighbors"], s)
            raw = postprocess(to_raw(Zs, tf), tf, spec, snap)
            cand[("smote", "smote", s)] = (Zs, ys, raw)
        for v in [a for a in cfg["augmenters"] if a not in ("none", "smote")]:  # générateurs de la config
            try:
                run = generator_run(cfg["generators"], regime, v)
                dfs = {s: load_synthetic(run, args.ratio, s) for s in args.seeds}
            except (KeyError, FileNotFoundError) as e:
                print(f"[{regime}] variante {v} absente ({e!r}) : ignorée")
                continue
            for s, df in dfs.items():
                cand[(v, run, s)] = (tf.transform(df).astype(np.float32), df["y"].to_numpy(np.int64), df)
        for (variant, run, s), (Zs, ys, raw) in cand.items():
            d = dcr_by_class(Zs, ys, train.Z, train.y, rare)
            keys = row_keys(raw, feats)
            rows.append({"regime": regime, "variant": variant, "run": run, "seed": s, "n_syn": len(ys), "tau": tau,
                         **dcr_summary(d, dcr_ref, tau),
                         "exact_in_reduced_train": float(np.isin(keys, red_keys).mean()),
                         "exact_in_full_train": float(np.isin(keys, full_keys).mean()),
                         "exact_in_test": float(np.isin(keys, test_keys).mean()),
                         "internal_dup_rate": float(1 - len(np.unique(keys)) / len(keys))})
            if s == args.seeds[0]:
                samples.append(pd.DataFrame({"regime": regime, "variant": variant, "y": ys, "dcr": d}))
            print(f"[{regime}] {variant} s{s} ok", flush=True)
        samples.append(pd.DataFrame({"regime": regime, "variant": "real_heldout", "y": yh, "dcr": dcr_ref}))
    write_json(taus, out / "thresholds.json")
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "memorization_runs.csv", index=False)
    pd.concat(samples).to_parquet(out / "dcr_samples.parquet", index=False)
    metrics = ["dcr_median_syn", "dcr_median_ref", "dcr_ratio_median", "near_dup_rate_syn", "near_dup_rate_ref",
               "dcr_zero_rate_syn", "exact_in_reduced_train", "exact_in_full_train", "exact_in_test",
               "internal_dup_rate"]
    g = runs.groupby(["regime", "variant"], sort=False)[metrics]
    summ = g.mean().join(g.std().add_suffix("_sd")).reset_index()
    summ.to_csv(out / "summary.csv", index=False)
    (out / "summary.md").write_text(
        f"# Mémorisation (classes rares, ratio {args.ratio:g}, moyenne sur graines)\n\n"
        + summ[["regime", "variant"] + metrics].to_markdown(index=False, floatfmt=".4f")
        + "\n\nSeuils de quasi-doublon (validation) : " + str(taus) + "\n", encoding="utf-8")
    print(summ[["regime", "variant"] + metrics].to_string())


if __name__ == "__main__":
    main()
