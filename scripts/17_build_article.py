"""Étape 17 — Assemble report/article.md à partir de report/article_src.md.

Aucun nombre décimal de l'article n'est saisi à la main : le texte source contient des références résolues ici
dans les fichiers de résultats.
- {{table:NOM}}                         -> report/tables/NOM.md
- {{u:REG|MODELE|AUG|RATIO[|COL[|FMT]]}} -> results/utility/main/summary.csv (défaut f1_macro_mean, .3f)
- {{p:REG|MODELE|RATIO|A|B[|COL[|FMT]]}} -> results/utility/main/paired.csv (défaut f1_macro_diff, +.4f)
- {{g:RUN|COL[|FMT]}}                    -> results/gan/summary.csv (.3f)
- {{f:REF|REG|VARIANTE|COL[|FMT]}}       -> results/fidelity/summary.csv (.3f)
- {{m:REG|VARIANTE|COL[|FMT]}}           -> results/memorization/summary.csv (.2f)
- {{r:REG|MODELE|AUG|CLASSE[|FMT]}}      -> rappel test par classe (ratio 4 ; réel seul : sans ajout) (.2f)
- {{csv:CHEMIN|FILTRES|COL|FMT}}         -> valeur d'un CSV (FILTRES : col=val;col2=val2)
- {{count:CHEMIN|FILTRES}}               -> nombre de lignes d'un CSV (col=val ; col^=préfixe)
- {{agg:CHEMIN|FILTRES|COL|min|FMT}}      -> agrégat (min, max, mean) d'une colonne sur les lignes filtrées
- {{json:CHEMIN|cle.sous_cle|FMT}}       -> valeur d'un JSON
REG : N50 ou N200. FMT : format Python (.3f, +.4f, int, pct1 = pourcentage à 1 décimale) ; virgule décimale en
français, point décimal (et virgule des milliers) en anglais : build(src, lang="en") — utilisé par
scripts/25_build_docs.py pour l'article IEEE.
Usage : python scripts/17_build_article.py
"""
from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import ROOT  # noqa: E402

REG = {"N50": "reduced_N50", "N200": "reduced_N200"}
LANG = "fr"  # langue de formatage des nombres (fr : virgule décimale ; en : point décimal)
PLACEHOLDER = re.compile(r"\{\{([a-z]+):([^}]*)\}\}")


@lru_cache(maxsize=None)
def csv(path: str) -> pd.DataFrame:
    """CSV du projet (mis en cache)."""
    return pd.read_csv(ROOT / path)


def fmt(x: float, spec: str) -> str:
    """Formate selon LANG : français (virgule décimale, espace insécable des milliers) ou anglais (point
    décimal, virgule des milliers) ; signe moins typographique dans les deux cas."""
    if spec == "int":
        s = f"{int(round(x)):,}"
        return s if LANG == "en" else s.replace(",", " ")
    s = f"{100 * x:.{int(spec[3:])}f}" if spec.startswith("pct") else format(x, spec)
    return (s if LANG == "en" else s.replace(".", ",")).replace("-", "−")


def one(df: pd.DataFrame, filters: dict[str, object], what: str) -> pd.Series:
    """Ligne unique satisfaisant les filtres (erreur sinon)."""
    m = pd.Series(True, index=df.index)
    for k, v in filters.items():
        col = df[k]
        num = pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)
        m &= (col == float(v)) if num else (col.astype(str) == str(v))
    sel = df[m]
    if len(sel) != 1:
        raise KeyError(f"{what} : {len(sel)} ligne(s) pour {filters}")
    return sel.iloc[0]


def parse_filters(s: str) -> dict[str, str]:
    """'a=1;b=x' -> {'a': '1', 'b': 'x'}."""
    return dict(kv.split("=", 1) for kv in s.split(";") if kv)


def mask(df: pd.DataFrame, filters: str) -> pd.Series:
    """Masque booléen pour 'col=val;col2^=préfixe' (comparaison textuelle)."""
    m = pd.Series(True, index=df.index)
    for cond in (c for c in filters.split(";") if c):
        if "^=" in cond:
            k, v = cond.split("^=", 1)
            m &= df[k].astype(str).str.startswith(v)
        else:
            k, v = cond.split("=", 1)
            m &= df[k].astype(str) == v
    return m


def resolve(kind: str, arg: str) -> str:
    """Résout une référence en texte."""
    a = arg.split("|")
    if kind == "table":
        return (ROOT / "report" / "tables" / f"{arg}.md").read_text(encoding="utf-8").strip()
    if kind == "u":
        col, spec = (a[4] if len(a) > 4 else "f1_macro_mean"), (a[5] if len(a) > 5 else ".3f")
        r = one(csv("results/utility/main/summary.csv"),
                {"regime": REG[a[0]], "model": a[1], "augmenter": a[2], "ratio": a[3]}, "u")
        return fmt(r[col], spec)
    if kind == "p":
        col, spec = (a[5] if len(a) > 5 else "f1_macro_diff"), (a[6] if len(a) > 6 else "+.4f")
        r = one(csv("results/utility/main/paired.csv"),
                {"regime": REG[a[0]], "model": a[1], "ratio": a[2], "a": a[3], "b": a[4]}, "p")
        return fmt(r[col], spec)
    if kind == "g":
        r = one(csv("results/gan/summary.csv"), {"run": a[0]}, "g")
        return fmt(r[a[1]], a[2] if len(a) > 2 else ".3f")
    if kind == "f":
        r = one(csv("results/fidelity/summary.csv"), {"reference": a[0], "regime": REG[a[1]], "variant": a[2]}, "f")
        return fmt(r[a[3]], a[4] if len(a) > 4 else ".3f")
    if kind == "m":
        r = one(csv("results/memorization/summary.csv"), {"regime": REG[a[0]], "variant": a[1]}, "m")
        return fmt(r[a[2]], a[3] if len(a) > 3 else ".2f")
    if kind == "r":
        ratio = 0 if a[2] == "none" else 4
        r = one(csv("results/utility/main/summary.csv"),
                {"regime": REG[a[0]], "model": a[1], "augmenter": a[2], "ratio": ratio}, "r")
        return fmt(r[f"recall[{a[3]}]"], a[4] if len(a) > 4 else ".2f")
    if kind == "csv":
        r = one(csv(a[0]), parse_filters(a[1]), "csv")
        return fmt(float(r[a[2]]), a[3])
    if kind == "count":
        return fmt(int(mask(csv(a[0]), a[1]).sum()), "int")
    if kind == "agg":
        df = csv(a[0])
        sel = df.loc[mask(df, a[1]), a[2]]
        if sel.empty or a[3] not in ("min", "max", "mean"):
            raise KeyError(f"agg : aucune ligne ou agrégat inconnu pour {a[1]} / {a[3]}")
        return fmt(float(getattr(sel, a[3])()), a[4] if len(a) > 4 else ".3f")
    if kind == "json":
        obj = json.loads((ROOT / a[0]).read_text(encoding="utf-8"))
        for k in a[1].split("."):
            obj = obj[k]
        return fmt(float(obj), a[2] if len(a) > 2 else ".3f")
    raise ValueError(f"référence inconnue : {kind}")


def build(src: str, lang: str = "fr") -> str:
    """Remplace toutes les références ; échoue si l'une est introuvable ou ambiguë."""
    global LANG
    LANG = lang
    try:
        out = PLACEHOLDER.sub(lambda m: resolve(m.group(1), m.group(2)), src)
    finally:
        LANG = "fr"
    assert "{{" not in out, "référence non résolue"
    return out


def main() -> None:
    src = (ROOT / "report" / "article_src.md").read_text(encoding="utf-8")
    (ROOT / "report" / "article.md").write_text(build(src), encoding="utf-8")
    print(f"report/article.md ({len(PLACEHOLDER.findall(src))} références résolues)")


if __name__ == "__main__":
    main()
