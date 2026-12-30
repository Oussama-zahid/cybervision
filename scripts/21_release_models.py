"""Étape 21 — Publication des poids des générateurs retenus (versionnés dans models_release/).

Pour chacun des 13 runs (dont l'ablation convolutive Cconv_N50), copie runs/gan/<run>/G_selected.pt (générateur à l'instantané retenu sur la validation)
vers models_release/<run>_G_selected.pt et écrit models_release/manifest.json (variante, régime, itération retenue,
configuration complète, SHA256). Les instantanés intermédiaires, la critique et l'état d'optimisation restent dans
runs/ (non versionné, ≈ 190 Mo).
Usage : python scripts/21_release_models.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import ROOT, load_run_config, sha256_file, write_json  # noqa: E402

RUNS = ["A_N50", "B_N50_l0.1", "B_N50_l1", "B_N50_l10", "C_N50", "C_N50_noaux", "C_N50_nobal",
        "A_N200", "B_N200_l0.1", "B_N200_l1", "B_N200_l10", "C_N200", "Cconv_N50"]


def main() -> None:
    out = ROOT / "models_release"
    out.mkdir(exist_ok=True)
    lam = json.loads((ROOT / "results" / "gan" / "lambda_choice.json").read_text(encoding="utf-8"))
    used = {"A_N50", "C_N50", "A_N200", "C_N200", "Cconv_N50"} | {v["chosen_run"] for v in lam.values()}
    entries = {}
    for run in RUNS:
        src = ROOT / "runs" / "gan" / run / "G_selected.pt"
        dst = out / f"{run}_G_selected.pt"
        shutil.copy(src, dst)
        cfg = load_run_config(ROOT / "configs" / "gan" / f"{run}.yaml")
        sel = json.loads((ROOT / "results" / "gan" / run / "selected.json").read_text(encoding="utf-8"))
        entries[dst.name] = {"run": run, "variant": cfg["variant"], "regime": cfg["regime"],
                             "selected_iter": sel["selected_iter"], "used_for_synthetic_data": run in used,
                             "role": "ablation" if run.endswith(("noaux", "nobal")) else
                                     "ablation d'architecture (convolutif 8×8)" if cfg["variant"] == "Cconv" else
                                     ("balayage de λ (B)" if cfg["variant"] == "B" and run not in used else "générateur livré"),
                             "sha256": sha256_file(dst), "config": cfg}
        assert entries[dst.name]["sha256"] == sha256_file(src)
    write_json({"description": "Générateurs WGAN-GP conditionnels (state_dict PyTorch du générateur seul) à "
                               "l'instantané retenu sur la validation ; architecture : configs/gan/<run>.yaml, "
                               "src/models/wgan_gp_mlp.py (Cconv : src/models/wgan_gp_conv.py).", "files": entries}, out / "manifest.json")
    print(f"{len(entries)} générateurs -> models_release/")


if __name__ == "__main__":
    main()
