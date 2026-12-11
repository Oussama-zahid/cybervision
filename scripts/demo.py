"""Démonstration en direct (soutenance, ≈ 5 min) : version courte du pipeline, même code que l'article.

Usage : python scripts/demo.py [--pause] [--iters 300] [--skip-tests]
Étapes : tests -> données -> mini-entraînement WGAN-GP (C, N50) -> génération + post-traitement + fidélité
(mini-générateur vs générateur livré) -> utilité (réel / SMOTE / C, LightGBM, graine 0, r = 4) comparée aux résultats
de l'article -> reconstruction de l'article et contrôle des nombres.
Toutes les sorties vont dans runs/demo/ (non versionné) : aucun fichier livré n'est modifié.
Prérequis : étapes 01 à 05 et 10 déjà exécutées (data/processed/, data/synthetic/), runs/gan/C_N50/G_selected.pt.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constraints.penalty import PlausibilityPenalty  # noqa: E402
from src.eval.augment import target_counts  # noqa: E402
from src.eval.data import load_kept_catalog, load_meta, load_split, load_transformer  # noqa: E402
from src.eval.fidelity import class_mean_ks, class_mean_w1  # noqa: E402
from src.eval.postprocess import violation_summary  # noqa: E402
from src.eval.selection import synth_postprocessed  # noqa: E402
from src.models.train import build_models, generate, train_gan  # noqa: E402
from src.utils import ROOT, load_config, load_run_config  # noqa: E402

DEMO = ROOT / "runs" / "demo"
PY = sys.executable


def step(title: str, pause: bool) -> float:
    """Affiche un titre d'étape (et attend Entrée si --pause)."""
    if pause:
        input("\n[Entrée pour continuer] ")
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)
    return time.time()


def done(t0: float) -> None:
    print(f"-> {time.time() - t0:.0f} s", flush=True)


def run(args: list[str]) -> None:
    """Lance un script du projet ; arrête la démo en cas d'échec."""
    r = subprocess.run([PY, *args], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"échec : {' '.join(args)}")


def show_data() -> None:
    """Effectifs de la partition figée et des classes rares du régime N50."""
    meta, dcfg = load_meta(), load_config()
    classes = meta["classes"]
    tr, va, te = load_split("train", "reduced_N50_train_ids"), load_split("val", "reduced_N50_val_ids"), load_split("test")
    print(f"53 variables ; train N50 = {len(tr.y):,} lignes ; val N50 = {len(va.y):,} ; test = {len(te.y):,}")
    rows = [(c, int((tr.y == i).sum()), int((te.y == i).sum())) for i, c in enumerate(classes)
            if c in dcfg["reduced"]["rare_classes"]]
    print(pd.DataFrame(rows, columns=["classe rare", "train N50", "test"]).to_string(index=False))


def mini_train(iters: int) -> tuple[dict, Path]:
    """Mini-entraînement de la variante C (N50) avec le code de l'article, budget réduit."""
    cfg = load_run_config("configs/gan/C_N50.yaml")
    cfg["name"] = "demo_C_N50"
    cfg["train"].update(iters=iters, log_every=max(iters // 6, 1), snapshot_every=iters, ckpt_every=iters)
    tf, dcfg = load_transformer(), load_config()
    train = load_split("train", f"{cfg['regime']}_train_ids")
    fit = load_split("train", dcfg["fit_set"]).raw
    penalty = PlausibilityPenalty(load_kept_catalog(tf.features), tf,
                                  {f: float(fit[f].std()) for f in tf.features}, fit[tf.features])
    run_dir = DEMO / "gan_C_N50"
    shutil.rmtree(run_dir, ignore_errors=True)  # départ à zéro (dossier de démo uniquement)
    info = train_gan(cfg, train.Z, train.y, len(load_meta()["classes"]), run_dir, penalty)
    log = pd.read_csv(run_dir / "log.csv")
    print(log[["iter", "loss_D", "loss_G", "w_est", "plaus", "aux_G", "sec"]].round(3).to_string(index=False))
    print(f"{info['iters']} itérations en {info['seconds']:.0f} s sur {info['device']} "
          f"(l'article : 20 000 itérations, sélection du checkpoint sur la validation)")
    return cfg, run_dir / "snapshots" / f"G_{iters:06d}.pt"


def compare_generators(cfg: dict, mini: Path) -> None:
    """Génère r = 4 × n_train par classe rare, post-traite, mesure violations et fidélité vs validation."""
    tf, spec = load_transformer(), load_config("configs/constraints.yaml")
    cat = load_kept_catalog(tf.features)
    classes, dcfg = load_meta()["classes"], load_config()
    rare = [classes.index(c) for c in dcfg["reduced"]["rare_classes"]]
    train, val = load_split("train", "reduced_N50_train_ids"), load_split("val", "reduced_N50_val_ids")
    G, _ = build_models(cfg, train.Z.shape[1], len(classes))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for name, path in [(f"mini ({cfg['train']['iters']} it.)", mini),
                       ("livré (C_N50 retenu)", ROOT / "runs" / "gan" / "C_N50" / "G_selected.pt")]:
        G.load_state_dict(torch.load(path, map_location="cpu"))
        Zs, ys = generate(G, target_counts(train.y, rare, 4), cfg["model"]["z_dim"], 1234, dev)
        Zpp, before, after = synth_postprocessed(Zs, tf, spec)
        vb, va = violation_summary(cat, before), violation_summary(cat, after)
        rows.append({"générateur": name, "lignes": len(ys),
                     "KS val (↓)": class_mean_ks(Zpp, ys, val.Z, val.y, rare),
                     "W1 val (↓)": class_mean_w1(Zpp, ys, val.Z, val.y, rare),
                     "viol. ordre avant PP": vb["rows_any[order]"], "après PP": va["rows_any[order]"],
                     "viol. égalité après PP": va["rows_any[equality]"]})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("(KS, W1 : écart moyen synthétique vs validation réelle sur les classes rares ; 0 = identique.\n"
          " Violations : part des lignes violant au moins une contrainte du type ; le post-traitement commun\n"
          " corrige bornes, entiers et binaires, pas les égalités : limite discutée dans l'article.)")


def utility() -> None:
    """Sous-ensemble de la grille d'utilité, puis comparaison avec les exécutions de l'article."""
    out = DEMO / "utility"
    shutil.rmtree(out, ignore_errors=True)
    run(["scripts/06_utility.py", "--config", "configs/demo_utility.yaml", "--out", str(out.relative_to(ROOT)),
         "--pred-dir", str((out / "preds").relative_to(ROOT))])
    demo = pd.read_csv(out / "runs.csv").set_index("tag")
    ref = pd.read_csv(ROOT / "results" / "utility" / "main" / "runs.csv").set_index("tag").loc[demo.index]
    tab = pd.DataFrame({"augmentation": demo["augmenter"], "F1 macro (démo)": demo["f1_macro"],
                        "F1 macro (article)": ref["f1_macro"], "rappel rares (démo)": demo["recall_rare"],
                        "rappel Web Attack": demo["recall[Web Attack]"]})
    print(tab.round(4).to_string(index=False))
    same = np.allclose(demo["f1_macro"], ref["f1_macro"], rtol=0, atol=1e-12)
    print("résultats identiques à ceux de l'article :", "OUI" if same else "NON")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause", action="store_true", help="attendre Entrée entre les étapes")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()
    t_all = time.time()
    if not args.skip_tests:
        t = step("1. Tests unitaires (pytest)", False)
        run(["-m", "pytest", "-q"])
        done(t)
    t = step("2. Données : partition temporelle figée, régime réduit N = 50", args.pause)
    show_data()
    done(t)
    t = step(f"3. Mini-entraînement WGAN-GP, variante C (N50), {args.iters} itérations", args.pause)
    cfg, mini = mini_train(args.iters)
    done(t)
    t = step("4. Génération + post-traitement commun : mini-générateur vs générateur livré", args.pause)
    compare_generators(cfg, mini)
    done(t)
    t = step("5. Utilité sur le TEST réel : réel seul / + SMOTE / + C (LightGBM, graine 0, r = 4)", args.pause)
    utility()
    done(t)
    t = step("6. Article : chaque nombre est relu dans results/ puis contrôlé", args.pause)
    run(["scripts/17_build_article.py"])
    run(["scripts/18_check_numbers.py"])
    done(t)
    print(f"\nDémo terminée en {time.time() - t_all:.0f} s. Article : report/article.pdf")


if __name__ == "__main__":
    main()
