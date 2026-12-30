"""Étape 9 — Synthèse des générateurs : tableau des runs, choix de λ_plaus (règle de sweep_B.yaml), courbes.

Sorties : results/gan/summary.csv, results/gan/summary.md, results/gan/lambda_choice.json,
results/figures/training_curves.png. N'utilise que la validation et les logs d'entraînement.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.data import load_meta  # noqa: E402
from src.eval.figures import SERIES, plt, setup  # noqa: E402
from src.models.train import build_models  # noqa: E402
from src.utils import ROOT, load_config, write_json  # noqa: E402


def n_params(cfg: dict, n_features: int, n_classes: int) -> tuple[int, int]:
    """Nombre de paramètres entraînables de G et de D (tête auxiliaire comprise) pour une configuration."""
    G, D = build_models(cfg, n_features, n_classes)
    return tuple(sum(p.numel() for p in m.parameters() if p.requires_grad) for m in (G, D))


def active_seconds(log: Path, max_gap: float = 120.0) -> float:
    """Temps d'entraînement actif : somme des intervalles entre lignes de log < max_gap (exclut les mises en veille)."""
    if not log.exists():
        return float("nan")
    sec = pd.read_csv(log)["sec"]
    d = sec.diff().fillna(sec.iloc[0])
    return float(d[d < max_gap].sum())


def collect() -> pd.DataFrame:
    """Une ligne par run terminé (selected.json + violations.json)."""
    rows = []
    meta = load_meta()
    for d in sorted((ROOT / "results" / "gan").iterdir()):
        sel, vio = d / "selected.json", d / "violations.json"
        if not (d.is_dir() and sel.exists() and vio.exists()):
            continue
        s, v = json.loads(sel.read_text(encoding="utf-8")), json.loads(vio.read_text(encoding="utf-8"))
        n_g, n_d = n_params(s["config"], meta["n_features"], len(meta["classes"]))
        rows.append({
            "run": s["name"], "variant": s["variant"], "regime": s["regime"],
            "arch": s["config"]["model"].get("arch", "mlp"), "n_params_G": n_g, "n_params_D": n_d,
            "lambda_plaus": s["config"]["plaus"]["lambda"], "aux_weight": s["config"]["aux"]["weight"],
            "sampler": s["config"]["train"]["sampler"], "selected_iter": s["selected_iter"],
            "val_f1_macro": s["val_f1_macro"], "val_recall_rare": s["val_recall_rare"], "val_ks_rare": s["val_ks_rare"],
            "val_w1_rare": s.get("val_w1_rare"), "val_fid_rare": s.get("val_fid_rare"),
            "viol_rows_before": v["before"]["rows_any[all_but_integer]"],
            "viol_rows_after": v["after"]["rows_any[all_but_integer]"],
            "viol_cells_before": v["before"]["cell_rate[all_but_integer]"],
            "viol_cells_after": v["after"]["cell_rate[all_but_integer]"],
            "viol_rows_real_train": v["real_train_reference"]["rows_any[all_but_integer]"],
            "train_seconds": s.get("train_info", {}).get("seconds"), "device": s.get("train_info", {}).get("device"),
            "active_train_seconds": active_seconds(d / "log.csv"),
            **{f"before:{k}": val for k, val in v["before"].items() if k.startswith("rows_any[") and "all" not in k},
            **{f"after:{k}": val for k, val in v["after"].items() if k.startswith("rows_any[") and "all" not in k},
        })
    return pd.DataFrame(rows)


def choose_lambda(df: pd.DataFrame) -> dict:
    """Règle (sweep_B.yaml) : Borda(F1 val desc, fidélité val asc, violations avant post-traitement asc)."""
    rule = load_config("configs/gan/sweep_B.yaml")
    out = {}
    for regime in rule["regimes"]:
        b = df[(df["variant"] == "B") & (df["regime"] == regime)].copy()
        if b.empty:
            continue
        b["rank"] = (b["val_f1_macro"].rank(ascending=False) + b["val_fid_rare"].rank()
                     + b["viol_rows_before"].rank()) / 3
        b = b.sort_values(["rank", "val_f1_macro"], ascending=[True, False])
        out[regime] = {"chosen_run": b.iloc[0]["run"], "lambda": float(b.iloc[0]["lambda_plaus"]),
                       "complete": sorted(b["lambda_plaus"].tolist()) == sorted(rule["lambdas"]),
                       "ranks": b.set_index("run")["rank"].to_dict()}
    return out


def fig_curves(runs: list[str], out: Path) -> None:
    """W estimée et perte du générateur au fil des itérations (un trait par run)."""
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for i, run in enumerate(runs):
        p = ROOT / "results" / "gan" / run / "log.csv"
        if not p.exists():
            continue
        log = pd.read_csv(p)
        color = SERIES[i % len(SERIES)]
        axes[0].plot(log["iter"], log["w_est"], color=color, lw=1.5, label=run)
        axes[1].plot(log["iter"], log["loss_G"], color=color, lw=1.5, label=run)
    axes[0].set_title("Distance de Wasserstein estimée (E[D(réel)] − E[D(faux)])")
    axes[1].set_title("Perte adverse du générateur (−E[D(faux)])")
    for ax in axes:
        ax.set_xlabel("itérations du générateur")
    axes[1].legend(fontsize=7, ncol=1, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    df = collect()
    res = ROOT / "results" / "gan"
    df.to_csv(res / "summary.csv", index=False)
    cols = ["run", "selected_iter", "val_f1_macro", "val_recall_rare", "val_ks_rare", "val_w1_rare", "viol_rows_before",
            "viol_rows_after", "viol_rows_real_train", "train_seconds", "active_train_seconds", "device"]
    (res / "summary.md").write_text(df[cols].round(4).to_markdown(index=False), encoding="utf-8")
    write_json(choose_lambda(df), res / "lambda_choice.json")
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    fig_curves(df["run"].tolist(), ROOT / "results" / "figures" / "training_curves.png")
    print(df[cols].round(4).to_string(index=False))
    print(json.dumps(choose_lambda(df), indent=1))


if __name__ == "__main__":
    main()
