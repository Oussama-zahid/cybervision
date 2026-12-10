"""Diagnostic : rappel nul de Bot sur le test (glissement temporel). -> results/diagnostics/bot_shift.md

Analyse a posteriori, n'influence AUCUN choix de modèle ni de protocole.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.data import load_meta, load_split  # noqa: E402
from src.utils import ROOT  # noqa: E402

COLS = ["Flow Duration", "Total Fwd Packets", "Total Length of Fwd Packets", "Init_Win_bytes_forward",
        "Init_Win_bytes_backward"]


def main() -> None:
    cl = load_meta()["classes"]
    b = cl.index("Bot")
    df = pd.read_parquet(ROOT / "data/interim/flows_split.parquet", columns=["Timestamp", "Label", "part"] + COLS)
    bot = df[df["Label"] == "Bot"]
    span = bot.groupby("part")["Timestamp"].agg(["min", "max", "size"])
    med = bot.groupby("part")[COLS].median()
    tr = load_split("train", "reduced_N200_train_ids")
    nn = NearestNeighbors(n_neighbors=1).fit(tr.Z)
    rows = []
    for part, ids in [("val", "reduced_N200_val_ids"), ("test", None)]:
        s = load_split(part, ids)
        d, i = nn.kneighbors(s.Z[s.y == b])
        lab = np.array(cl)[tr.y[i[:, 0]]]
        rows.append({"partition": part, "n_bot": int((s.y == b).sum()), "plus_proche_voisin_BENIGN": int((lab == "BENIGN").sum()),
                     "plus_proche_voisin_Bot": int((lab == "Bot").sum()), "distance_mediane": float(np.median(d))})
    out = ROOT / "results/diagnostics/bot_shift.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join([
        "# Diagnostic : Bot (rappel test nul)", "", "Généré par `scripts/diag_bot_shift.py` (analyse a posteriori).", "",
        "## Fenêtres temporelles", "", span.to_markdown(), "", "## Médianes de quelques variables (espace brut)", "",
        med.to_markdown(), "", "## Plus proche voisin dans le train réduit N=200 (espace normalisé)", "",
        pd.DataFrame(rows).to_markdown(index=False), ""]), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
