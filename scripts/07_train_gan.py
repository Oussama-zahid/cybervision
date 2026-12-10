"""Étape 7 — Entraînement d'un WGAN-GP (A/B/C), sélection du checkpoint sur la validation, violations.

Usage : python scripts/07_train_gan.py --config configs/gan/A_N50.yaml [--skip-train] [--device cuda]
Sorties : runs/gan/<name>/ (état, instantanés, G_selected.pt) ; results/gan/<name>/ (log.csv, selection.csv,
selected.json, violations.json).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constraints.catalog import build_catalog  # noqa: E402
from src.constraints.penalty import PlausibilityPenalty  # noqa: E402
from src.eval.augment import target_counts  # noqa: E402
from src.eval.data import load_meta, load_split, load_transformer, processed_dir  # noqa: E402
from src.eval.postprocess import violation_summary  # noqa: E402
from src.eval.selection import borda_select, evaluate_snapshot, synth_postprocessed  # noqa: E402
from src.models.train import build_models, generate, train_gan  # noqa: E402
from src.utils import ROOT, load_config, load_run_config, write_json  # noqa: E402


def kept_catalog(features: list[str]) -> list:
    """Catalogue restreint aux contraintes conservées (respectées par le réel)."""
    spec = load_config("configs/constraints.yaml")
    kept = set(json.loads((processed_dir() / "constraints_kept.json").read_text(encoding="utf-8"))["kept"])
    return [c for c in build_catalog(spec, features) if c.name in kept]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_run_config(args.config)
    dcfg, meta = load_config(), load_meta()
    classes = meta["classes"]
    k = len(classes)
    rare = [classes.index(c) for c in dcfg["reduced"]["rare_classes"]]
    tf, spec = load_transformer(), load_config("configs/constraints.yaml")
    cat = kept_catalog(tf.features)
    run_dir, res_dir = ROOT / "runs" / "gan" / cfg["name"], ROOT / "results" / "gan" / cfg["name"]
    res_dir.mkdir(parents=True, exist_ok=True)

    train = load_split("train", f"{cfg['regime']}_train_ids")  # MÊME sous-ensemble que le classifieur réel seul
    val = load_split("val", f"{cfg['regime']}_val_ids")

    penalty = None
    if cfg["plaus"]["lambda"] > 0:
        fit = load_split("train", dcfg["fit_set"]).raw
        raw_std = {f: float(fit[f].std()) for f in tf.features}
        penalty = PlausibilityPenalty(cat, tf, raw_std, fit[tf.features])

    info = {}
    if not args.skip_train:
        info = train_gan(cfg, train.Z, train.y, k, run_dir, penalty, args.device)
        print(f"entraînement : {info['seconds']:.0f} s sur {info['device']}", flush=True)

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    G, _ = build_models(cfg, train.Z.shape[1], k)
    rows = []
    for snap in sorted((run_dir / "snapshots").glob("G_*.pt")):
        G.load_state_dict(torch.load(snap, map_location="cpu"))
        fn = lambda counts, seed: generate(G, counts, cfg["model"]["z_dim"], seed, dev)  # noqa: E731
        r = evaluate_snapshot(fn, train, val, tf, spec, cat, rare, k, cfg["select"]["ratio"], cfg["select"]["seed"])
        r["iter"] = int(snap.stem.split("_")[1])
        rows.append(r)
        print(f"  it {r['iter']}: F1val={r['val_f1_macro']:.4f} KS={r['val_ks_rare']:.4f} W1={r['val_w1_rare']:.4f} "
              f"viol {r['viol_before']:.3f}->{r['viol_after']:.3f}", flush=True)
    sel = pd.DataFrame(rows).sort_values("iter").reset_index(drop=True)
    sel.to_csv(res_dir / "selection.csv", index=False)
    best = sel.loc[borda_select(sel)]
    best_it = int(best["iter"])
    shutil.copy(run_dir / "snapshots" / f"G_{best_it:06d}.pt", run_dir / "G_selected.pt")

    # Violations détaillées au checkpoint retenu (avant / après post-traitement)
    G.load_state_dict(torch.load(run_dir / "G_selected.pt", map_location="cpu"))
    Zs, ys = generate(G, target_counts(train.y, rare, cfg["select"]["ratio"]), cfg["model"]["z_dim"],
                      cfg["select"]["seed"], dev)
    _, before, after = synth_postprocessed(Zs, tf, spec)
    write_json({"before": violation_summary(cat, before), "after": violation_summary(cat, after),
                "real_train_reference": violation_summary(cat, train.raw[tf.features])},
               res_dir / "violations.json")
    write_json({"name": cfg["name"], "variant": cfg["variant"], "regime": cfg["regime"],
                "selected_iter": best_it, "selection_rule": "Borda(F1 val desc, (KS+W1)/2 val asc)",
                **{c: float(best[c]) for c in sel.columns if c != "iter"}, "train_info": info, "config": cfg},
               res_dir / "selected.json")
    if (run_dir / "log.csv").exists():
        shutil.copy(run_dir / "log.csv", res_dir / "log.csv")
    print(f"retenu : itération {best_it}")


if __name__ == "__main__":
    main()
