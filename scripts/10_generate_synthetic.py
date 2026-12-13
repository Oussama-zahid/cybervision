"""Étape 10 — Données synthétiques livrables (post-traitées) à partir du générateur retenu d'un run.

Pour chaque ratio r et graine s : r × n_train(c) lignes par classe rare c (même quantité que SMOTE),
graine de génération = 1000 + s. Espace brut post-traité + label, une ligne par flux synthétique.
Usage : python scripts/10_generate_synthetic.py --run B_N50_l10 [--ratios 1 4] [--seeds 0 1 2]
Sorties : data/synthetic/<variante>/<régime>/<run>_r<r>_s<s>.parquet + <run>_meta.json
(sha256 = fichier ; content_sha256 = contenu seul, stable d'une version de pandas à l'autre)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.augment import target_counts  # noqa: E402
from src.eval.data import load_kept_catalog, load_meta, load_split, load_transformer, load_zero_snap  # noqa: E402
from src.eval.synthetic import synthetic_path  # noqa: E402
from src.eval.postprocess import postprocess, to_raw, violation_summary  # noqa: E402
from src.models.train import build_models, generate  # noqa: E402
from src.utils import ROOT, load_config, load_run_config, sha256_file, write_json  # noqa: E402


def content_sha256(df: pd.DataFrame) -> str:
    """Empreinte du contenu (valeurs et colonnes), indépendante des métadonnées parquet (version de pandas)."""
    h = hashlib.sha256("|".join(df.columns).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ratios", nargs="*", type=float, default=[1, 4])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    cfg = load_run_config(ROOT / "configs" / "gan" / f"{args.run}.yaml")
    meta, dcfg = load_meta(), load_config()
    classes = meta["classes"]
    rare = [classes.index(c) for c in dcfg["reduced"]["rare_classes"]]
    tf, spec, snap = load_transformer(), load_config("configs/constraints.yaml"), load_zero_snap()
    cat = load_kept_catalog(tf.features)
    train = load_split("train", f"{cfg['regime']}_train_ids")
    G, _ = build_models(cfg, train.Z.shape[1], len(classes))
    gpath = ROOT / "runs" / "gan" / args.run / "G_selected.pt"
    if not gpath.exists():  # clone du dépôt sans runs/ : poids publiés (identiques, cf. models_release/manifest.json)
        gpath = ROOT / "models_release" / f"{args.run}_G_selected.pt"
    G.load_state_dict(torch.load(gpath, map_location="cpu"))
    files = {}
    for r in args.ratios:
        counts = target_counts(train.y, rare, r)
        for s in args.seeds:
            Zs, ys = generate(G, counts, cfg["model"]["z_dim"], 1000 + s, "cpu")
            before = to_raw(Zs, tf)
            df = postprocess(before, tf, spec, snap)
            viol = {"before": violation_summary(cat, before), "after": violation_summary(cat, df)}
            df["label"] = np.array(classes)[ys]
            df["y"] = ys
            out = synthetic_path(args.run, r, s)
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out, index=False)
            files[out.name] = {"n": len(df), "ratio": r, "seed": s, "generation_seed": 1000 + s,
                               "sha256": sha256_file(out), "content_sha256": content_sha256(df), "violations": viol}
    sel = json.loads((ROOT / "results" / "gan" / args.run / "selected.json").read_text(encoding="utf-8"))
    write_json({"run": args.run, "variant": cfg["variant"], "regime": cfg["regime"],
                "generator_weights": str(gpath.relative_to(ROOT)), "generator_sha256": sha256_file(gpath),
                "selected_iter": sel["selected_iter"], "config": cfg, "rare_classes": dcfg["reduced"]["rare_classes"],
                "quantity_rule": "ratio × n_train(classe) par classe rare", "postprocess": "src/eval/postprocess.py",
                "space": "brut (unités CICFlowMeter), post-traité", "files": files},
               ROOT / "data" / "synthetic" / cfg["variant"] / cfg["regime"] / f"{args.run}_meta.json")
    print(f"{args.run}: {len(files)} fichiers -> data/synthetic/{cfg['variant']}/{cfg['regime']}/")


if __name__ == "__main__":
    main()
