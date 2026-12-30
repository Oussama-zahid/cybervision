"""Étape 16 — Temps de calcul consommés (GPU local, GPU Kaggle, CPU de la grille d'utilité).

Sources : results/gan/summary.csv (temps actif d'entraînement), journaux des kernels Kaggle
(kaggle/out/*/*.log : GPU_SECONDS, CODE_VERSION, jobs), results/utility/{baselines,main,conv}/runs.csv
(secondes par exécution ; une exécution réutilisée d'une grille précédente n'est comptée qu'une fois).
Un lot Kaggle est « utilisé » si son empreinte de code est celle des résultats retenus (USED_CODE).
Usage : python scripts/16_compute_log.py   Sorties : results/compute.csv, results/compute.md
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import ROOT  # noqa: E402

USED_CODE = {"b99fc02": "A/B N200 retenus", "0e91f31": "C N200 retenu"}


def kaggle_rows() -> list[dict]:
    """Une ligne par lot Kaggle trouvé dans kaggle/out/."""
    rows = []
    for d in sorted((ROOT / "kaggle" / "out").glob("*")):
        logs = list(d.glob("*.log"))
        if not logs:
            continue
        txt = logs[0].read_text(encoding="utf-8", errors="ignore")
        gpu = re.findall(r"GPU_SECONDS=(\d+)", txt)
        code = re.findall(r"CODE_VERSION=([0-9a-f]+)", txt)
        jobs = sorted(set(re.findall(r"=== configs/gan/([A-Za-z0-9_.]+)\.yaml", txt)))
        code = code[0] if code else "v1 (sans empreinte)"
        rows.append({"poste": "Kaggle Tesla T4", "lot": d.name, "code": code, "jobs": " ".join(jobs),
                     "secondes": int(gpu[-1]) if gpu else 0,
                     "utilisé": USED_CODE.get(code, "non (bundle obsolète ou arrêté par le contrôle d'empreinte)")})
    return rows


def main() -> None:
    g = pd.read_csv(ROOT / "results" / "gan" / "summary.csv")
    rows = [{"poste": "GPU local RTX A2000", "lot": r.run, "code": "", "jobs": r.run,
             "secondes": round(r.active_train_seconds), "utilisé": "oui"} for _, r in g.iterrows()
            if "N200" not in r.run]
    kag = kaggle_rows()
    if not kag:  # journaux Kaggle non versionnés : ne pas écraser le registre existant
        sys.exit("kaggle/out/ absent : registre results/compute.* conservé tel quel")
    rows += kag
    for name, gens in (("baselines", None), ("main", ["A", "B", "C"]), ("conv", ["Cconv"])):
        u = pd.read_csv(ROOT / "results" / "utility" / name / "runs.csv")
        new = u if gens is None else u[u.augmenter.isin(gens)]  # exécutions réutilisées comptées une seule fois
        rows.append({"poste": "CPU local", "lot": f"grille d'utilité ({name})", "code": "", "jobs": f"{len(new)} exécutions",
                     "secondes": round(new["seconds"].sum()), "utilisé": "oui"})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "compute.csv", index=False)
    tot = df.groupby(["poste", df["utilisé"].str.startswith("non")])["secondes"].sum().unstack(fill_value=0)
    tot.columns = ["utilisé" if not c else "non utilisé" for c in tot.columns]
    (ROOT / "results" / "compute.md").write_text(
        "# Temps de calcul\n\n" + df.to_markdown(index=False) + "\n\n## Totaux (secondes)\n\n"
        + tot.to_markdown() + "\n", encoding="utf-8")
    print(tot)


if __name__ == "__main__":
    main()
