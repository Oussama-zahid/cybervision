"""Étape 18 — Contrôle des nombres de l'article.

1. Les nombres DÉCIMAUX du texte doivent tous provenir de références résolues par scripts/17_build_article.py
   (lecture dans results/ à l'assemblage) : tout nombre décimal saisi à la main dans report/article_src.md est
   signalé, sauf s'il figure dans le corpus restreint ci-dessous (paramètres de configuration, fractions de
   partition).
2. Les entiers > 20 saisis à la main doivent figurer dans le corpus restreint (configs, rapports de nettoyage et
   d'audit, temps de calcul, diagnostics, seuils, manifeste).
Le script mesure aussi le taux de fausse correspondance du corpus restreint (nombres aléatoires), pour que le
contrôle soit interprétable. Les tableaux sont générés depuis results/ et ne sont pas contrôlés ici.
Usage : python scripts/18_check_numbers.py [--src report/article_src.md] [--lang fr|en]
        (code de sortie 1 s'il reste des nombres non retrouvés). La fonction check_source() est aussi utilisée par
        scripts/25_build_docs.py (rapport et article IEEE).
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import ROOT  # noqa: E402

NUM_TEXT_EN = re.compile(r"(?<![\w.,])[-−+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d])|(?<![\w.,])[-−+]?\d+(?:\.\d+)?(?![\d])")
NUM_TEXT = re.compile(r"(?<![\w.,])[-−+]?\d{1,3}(?:[  ]\d{3})+(?:,\d+)?(?![\d,])|(?<![\w.,])[-−+]?\d+(?:,\d+)?(?![\d])")
THOUSANDS = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?!\d|\.\d)")
NUM_CORPUS = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?")
CORPUS = ["configs", "results/cleaning_report.md", "results/data_audit.md", "results/compute.md",
          "results/diagnostics/bot_shift.md", "results/memorization/thresholds.json",
          "results/memorization/split_overlap.json", "data/splits/manifest.json", "results/environment.json"]


def corpus_values() -> list[float]:
    """Valeurs numériques du corpus restreint (séparateurs de milliers « , » gérés)."""
    files: list[Path] = []
    for c in CORPUS:
        p = ROOT / c
        files += sorted(p.rglob("*.yaml")) if p.is_dir() else [p]
    vals: set[float] = set()
    for f in files:
        txt = f.read_text(encoding="utf-8", errors="ignore")
        for tok in THOUSANDS.findall(txt):
            vals.add(float(tok.replace(",", "")))
        for tok in NUM_CORPUS.findall(THOUSANDS.sub(" ", txt)):
            vals.add(abs(float(tok)))
    return sorted(vals)


def to_float(tok: str, lang: str = "fr") -> tuple[float, int]:
    """Jeton (français : virgule décimale ; anglais : point décimal, virgule des milliers) -> (|valeur|, décimales)."""
    if lang == "en":
        t = re.sub(r"[−+\-,]", "", tok)
        return abs(float(t)), (len(t.split(".")[1]) if "." in t else 0)
    t = re.sub(r"[−+\-  ]", "", tok)
    return abs(float(t.replace(",", "."))), (len(t.split(",")[1]) if "," in t else 0)


def matches(x: float, dec: int, vals: list[float], pct: bool) -> bool:
    """Vrai si une valeur du corpus, arrondie comme le jeton, lui est égale (pourcentage : v×100 ou (1−v)×100,
    p. ex. niveau de confiance 95 % <-> alpha 0,05)."""
    return any(round(c, dec) == round(x, dec) for v in vals
               for c in ((v, v * 100, (1 - v) * 100) if pct else (v,)))


def check_source(src: str, lang: str = "fr") -> tuple[list[tuple[int, str, str]], int, int]:
    """Nombres saisis à la main dans une source à références : (non retrouvés, nombres contrôlés, références)."""
    text = re.split(r"^#+ (?:Références|References)\b.*$", src, flags=re.M)[0]
    text = re.sub(r"\{\{[a-z]+:[^}]*\}\}", " ", text)  # références résolues depuis results/
    # balisage de scripts/25_build_docs.py : directives, renvois, étiquettes et attributs
    text = re.sub(r"^:::.*$", " ", text, flags=re.M)
    text = re.sub(r"\[\[[a-z]+:[\w-]+\]\]|\{[#.][^}]*\}|\{-\}", " ", text)
    text = re.sub(r"`[^`]*`|\([^)]*\.(?:png|jpg)\)(?:\{[^}]*\})?|\[\d+(?:[–-]\d+)?(?:, ?\d+)*\]", " ", text)
    pattern = NUM_TEXT_EN if lang == "en" else NUM_TEXT
    vals = corpus_values()
    missing, checked = [], 0
    for line_no, line in enumerate(text.splitlines(), 1):
        for m in pattern.finditer(line):
            x, dec = to_float(m.group(0), lang)
            if dec == 0 and x <= 20:
                continue
            checked += 1
            pct = line[m.end():m.end() + 3].strip().startswith("%")
            if not matches(x, dec, vals, pct):
                missing.append((line_no, m.group(0).strip(), line.strip()[:100]))
    return missing, checked, len(re.findall(r"\{\{[a-z]+:[^}]*\}\}", src))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="report/article_src.md")
    ap.add_argument("--lang", choices=["fr", "en"], default="fr")
    args = ap.parse_args()
    src = (ROOT / args.src).read_text(encoding="utf-8")
    missing, checked, refs = check_source(src, args.lang)
    vals = corpus_values()
    rng = random.Random(0)
    fp_int = sum(matches(rng.randint(21, 300000), 0, vals, False) for _ in range(500)) / 500
    fp_dec = sum(matches(round(rng.random(), 3), 3, vals, False) for _ in range(500)) / 500
    for m in missing:
        print(f"NON RETROUVÉ l.{m[0]} : {m[1]!r} — {m[2]}")
    print(f"{refs} références lues dans results/ ; {checked} nombres saisis contrôlés ; {len(missing)} non retrouvé(s)")
    print(f"taux de fausse correspondance du corpus restreint : entiers {fp_int:.1%}, décimaux à 3 chiffres {fp_dec:.1%}")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
