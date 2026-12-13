"""Étape 15 — Tableaux de l'article, générés depuis results/ (aucun chiffre saisi à la main).

Sorties : report/tables/*.md (inclus ou recopiés tels quels dans report/article.md).
Usage : python scripts/15_report_tables.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import ROOT, load_config  # noqa: E402

RES = ROOT / "results"
OUT = ROOT / "report" / "tables"
REG = {"reduced_N50": "N = 50", "reduced_N200": "N = 200"}
MOD = {"rf": "RF", "lgbm": "LightGBM", "mlp": "MLP"}
AUG = {"none": "réel seul", "smote": "SMOTE", "A": "A", "B": "B", "C": "C"}


def fr(x: float, nd: int = 3) -> str:
    """Nombre au format français (virgule décimale)."""
    return f"{x:.{nd}f}".replace(".", ",")


def ci(m: float, lo: float, hi: float, nd: int = 3) -> str:
    """Moyenne [IC]."""
    return f"{fr(m, nd)} [{fr(lo, nd)} ; {fr(hi, nd)}]"


def write(name: str, title: str, df: pd.DataFrame, note: str = "") -> None:
    """Écrit un tableau Markdown avec titre et note de source."""
    text = f"**{title}**\n\n{df.to_markdown(index=False)}\n"
    if note:
        text += f"\n{note}\n"
    (OUT / f"{name}.md").write_text(text, encoding="utf-8")


def t_data() -> None:
    """Effectifs par classe : brut, après nettoyage, train / val / test, train réduit."""
    rep = (RES / "cleaning_report.md").read_text(encoding="utf-8").splitlines()
    rows = [line for line in rep if line.startswith("|")]
    df = pd.DataFrame([[c.strip() for c in r.strip("|").split("|")] for r in rows[2:]],
                      columns=[c.strip() for c in rows[0].strip("|").split("|")])
    df = df[["Label", "avant", "après nettoyage", "après sous-échant.", "train", "val", "test"]]
    rare = load_config()["reduced"]["rare_classes"]
    df["train réduit (N = 50 / 200)"] = ["50 / 200" if lab in rare else ("exclue" if n == "0" else "tout")
                                         for lab, n in zip(df["Label"], df["après nettoyage"])]
    num = ["avant", "après nettoyage", "après sous-échant.", "train", "val", "test"]
    tot = {c: str(df[c].astype(int).sum()) for c in num}
    df = pd.concat([df, pd.DataFrame([{"Label": "**Total**", **tot, "train réduit (N = 50 / 200)": ""}])],
                   ignore_index=True)
    write("t1_data", "Tableau 1 — Effectifs par classe (flux)", df,
          "Source : `results/cleaning_report.md` (scripts/03_clean_split.py). Infiltration et Heartbleed exclues.")


def t_baselines() -> None:
    """Baselines du Jour 1 (RF, LightGBM, MLP ; réel seul et SMOTE)."""
    s = pd.read_csv(RES / "utility" / "baselines" / "summary.csv")
    rows = []
    for reg in REG:
        for mod in MOD:
            d = s[(s.regime == reg) & (s.model == mod)]
            row = {"Régime": REG[reg], "Modèle": MOD[mod]}
            for aug, ratio, lab in (("none", 0, "réel seul"), ("smote", 1, "+ SMOTE r = 1"), ("smote", 4, "+ SMOTE r = 4")):
                r = d[(d.augmenter == aug) & (d.ratio == ratio)].iloc[0]
                row[lab] = ci(r.f1_macro_mean, r.f1_macro_ci_lo, r.f1_macro_ci_hi)
            rows.append(row)
    write("t2_baselines", "Tableau 2 — Baselines : F1 macro test, moyenne de 3 graines [IC 95 % bootstrap]",
          pd.DataFrame(rows), "Source : `results/utility/baselines/summary.csv`.")


def t_gan() -> None:
    """Générateurs : checkpoint retenu et métriques de validation."""
    g = pd.read_csv(RES / "gan" / "summary.csv")
    lam = json.loads((RES / "gan" / "lambda_choice.json").read_text(encoding="utf-8"))
    chosen = {v["chosen_run"] for v in lam.values()}
    g["_reg"] = g.run.str.contains("N200")
    g = g.sort_values(["_reg", "run"])
    rows = []
    for _, r in g.iterrows():
        rows.append({"Run": r.run + (" (λ retenu)" if r.run in chosen else ""), "Itér. retenue": int(r.selected_iter),
                     "F1 macro val": fr(r.val_f1_macro), "Rappel rares val": fr(r.val_recall_rare),
                     "KS val": fr(r.val_ks_rare), "W1 val": fr(r.val_w1_rare),
                     "Temps actif (min)": fr(r.active_train_seconds / 60, 1),
                     "Machine": "Kaggle (Tesla T4)" if r._reg else "locale (RTX A2000)"})
    write("t3_gan", "Tableau 3 — Générateurs : checkpoint retenu sur la validation et métriques de validation",
          pd.DataFrame(rows), "Source : `results/gan/summary.csv`, `results/gan/lambda_choice.json`. "
          "KS / W1 : moyennes par variable puis par classe rare, synthétique vs validation réelle.")


def t_utility() -> None:
    """Grille principale : F1 macro test par régime, modèle, augmentation et ratio."""
    s = pd.read_csv(RES / "utility" / "main" / "summary.csv")
    rows = []
    for reg in REG:
        for aug in AUG:
            row = {"Régime": REG[reg], "Augmentation": AUG[aug]}
            for mod in ("lgbm", "mlp"):
                for ratio in (1, 4):
                    d = s[(s.regime == reg) & (s.model == mod) & (s.augmenter == aug)
                          & (s.ratio == (0 if aug == "none" else ratio))]
                    r = d.iloc[0]
                    row[f"{MOD[mod]} r = {ratio}"] = ("" if aug == "none" and ratio == 4
                                                      else ci(r.f1_macro_mean, r.f1_macro_ci_lo, r.f1_macro_ci_hi))
            rows.append(row)
    write("t4_utility", "Tableau 4 — Utilité : F1 macro test, moyenne de 3 graines [IC 95 % bootstrap]",
          pd.DataFrame(rows), "Source : `results/utility/main/summary.csv`. Réel seul : sans ajout (colonne r = 1).")


def t_paired() -> None:
    """Comparaisons appariées pré-spécifiées."""
    p = pd.read_csv(RES / "utility" / "main" / "paired.csv")
    rows = []
    for _, r in p.iterrows():
        rows.append({"Régime": REG[r.regime], "Modèle": MOD[r.model], "r": int(r.ratio),
                     "Comparaison": f"{AUG[r.a]} − {AUG[r.b]}",
                     "Δ F1 macro [IC 95 %]": f"{r.f1_macro_diff:+.4f} [{r.f1_macro_ci_lo:+.4f} ; {r.f1_macro_ci_hi:+.4f}]"
                     .replace(".", ",").replace("-", "−"),
                     "p Holm": fr(r.f1_macro_p_holm),
                     "Δ rappel rares": f"{r.recall_rare_diff:+.4f}".replace(".", ",").replace("-", "−")})
    write("t5_paired", "Tableau 5 — Comparaisons appariées (test réel, bootstrap apparié n = 1000, Holm sur 48 tests)",
          pd.DataFrame(rows), "Source : `results/utility/main/paired.csv` (scripts/13_compare.py).")


def t_recall() -> None:
    """Rappel test par classe rare (r = 4)."""
    s = pd.read_csv(RES / "utility" / "main" / "summary.csv")
    rare = load_config()["reduced"]["rare_classes"]
    rows = []
    for reg, mod in (("reduced_N50", "mlp"), ("reduced_N50", "lgbm"), ("reduced_N200", "lgbm"), ("reduced_N200", "mlp")):
        for aug in AUG:
            r = s[(s.regime == reg) & (s.model == mod) & (s.augmenter == aug) & (s.ratio == (0 if aug == "none" else 4))]
            r = r.iloc[0]
            rows.append({"Régime": REG[reg], "Modèle": MOD[mod], "Augm.": AUG[aug],
                         **{c: fr(r[f"recall[{c}]"], 2) for c in rare}})
    write("t6_recall", "Tableau 6 — Rappel test par classe rare (r = 4 ; moyenne de 3 graines)", pd.DataFrame(rows),
          "Source : `results/utility/main/summary.csv`.")


def t_fidelity() -> None:
    """Fidélité et plausibilité (r = 1)."""
    f = pd.read_csv(RES / "fidelity" / "summary.csv")
    fr_runs = pd.read_csv(RES / "fidelity" / "fidelity_runs.csv")
    vb = fr_runs.groupby(["regime", "reference", "variant"]).mean(numeric_only=True)
    lab = {"real_reduced": "réel réduit (plancher)", "smote": "SMOTE", "A": "A", "B": "B", "C": "C"}
    rows = []
    for ref in ("heldout", "test"):
        for reg in REG:
            for v in lab:
                r = f[(f.reference == ref) & (f.regime == reg) & (f.variant == v)].iloc[0]
                b = vb.loc[(reg, ref, v)]
                rows.append({"Référence": "réel jamais vu" if ref == "heldout" else "test", "Régime": REG[reg],
                             "Données": lab[v], "KS": fr(r.ks_rare), "W1": fr(r.w1_rare),
                             "‖Δcorr‖_F": fr(r.corr_frob_rare, 2), "AUC discr.": fr(r.disc_auc),
                             "Ordre avant → après PP": ("" if pd.isna(b.get("viol_before:rows_any[order]")) else
                                                        f"{fr(b['viol_before:rows_any[order]'], 2)} → ")
                             + fr(b["viol_after:rows_any[order]"], 2),
                             "Égalité après PP": fr(b["viol_after:rows_any[equality]"], 2)})
    write("t7_fidelity", "Tableau 7 — Fidélité et plausibilité des classes rares (r = 1, moyenne de 3 graines)",
          pd.DataFrame(rows), "Source : `results/fidelity/summary.csv`, `fidelity_runs.csv`. Violations : part des "
          "lignes violant ≥ 1 contrainte du type ; le réel en viole 0 (catalogue retenu sur le réel). "
          "Plancher : train réduit lui-même (non post-traité).")


def t_memo() -> None:
    """Mémorisation."""
    m = pd.read_csv(RES / "memorization" / "summary.csv")
    taus = json.loads((RES / "memorization" / "thresholds.json").read_text(encoding="utf-8"))
    rows = []
    for _, r in m.iterrows():
        rows.append({"Régime": REG[r.regime], "Données": AUG.get(r.variant, r.variant),
                     "DCR médiane synth.": fr(r.dcr_median_syn, 4), "DCR médiane réel jamais vu": fr(r.dcr_median_ref, 4),
                     "Rapport": fr(r.dcr_ratio_median, 2), "Quasi-doublons synth.": fr(r.near_dup_rate_syn),
                     "Quasi-doublons réel": fr(r.near_dup_rate_ref), "Doublons exacts (train / test)":
                     f"{fr(r.exact_in_full_train)} / {fr(r.exact_in_test)}"})
    note = ("Source : `results/memorization/summary.csv`, `thresholds.json`. r = 4, 3 graines. Seuils de "
            "quasi-doublon (quantile 5 % des DCR de validation) : "
            + " ; ".join(f"{REG[k]} : {v['tau']:.2e}".replace(".", ",") for k, v in taus.items()) + ".")
    write("t8_memorization", "Tableau 8 — Mémorisation (DCR intra-classe vers le train réduit)", pd.DataFrame(rows), note)


def t_robustness() -> None:
    """Stabilité des comparaisons N50 sous un décalage de ±1 ulp des lignes ajoutées."""
    st = pd.read_csv(RES / "robustness" / "paired_stability.csv")
    sgn = lambda x: f"{x:+.3f}".replace(".", ",").replace("-", "−")  # noqa: E731
    rows = [{"Modèle": MOD[r.model], "r": int(r.ratio), "Comparaison": f"{AUG[r.a]} − {AUG[r.b]}",
             "Δ F1 grille": sgn(r.f1_macro_diff), "p Holm": fr(r.f1_macro_p_holm),
             "Δ min ; max (± 1 ulp)": f"{sgn(r.diff_min)} ; {sgn(r.diff_max)}",
             "Signe stable": "oui" if r.sign_stable else "non"} for r in st.itertuples()]
    write("t9_robustness", "Tableau 9 — N = 50 : différences de F1 macro (moyenne de 3 graines) sous un décalage d'un ulp "
          "des lignes ajoutées", pd.DataFrame(rows),
          "Δ min ; max : sur toutes les combinaisons de versions (telle quelle, +1 ulp, −1 ulp) des deux méthodes. "
          "Source : `results/robustness/paired_stability.csv` (scripts/20_robustness.py).")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (t_data, t_baselines, t_gan, t_utility, t_paired, t_recall, t_fidelity, t_memo, t_robustness):
        f()
    print(f"tableaux -> {OUT}")


if __name__ == "__main__":
    main()
