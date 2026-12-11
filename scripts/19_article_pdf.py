"""Étape 19 — Version HTML et PDF de l'article (report/article.md -> report/article.html, report/article.pdf).

Conversion Markdown -> HTML (bibliothèque `markdown`, tableaux), puis impression PDF par Edge/Chrome headless avec
un profil isolé dans runs/ (fonctionne même si le navigateur est déjà ouvert).
Usage : python scripts/19_article_pdf.py [--pdf report/article.pdf]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import markdown

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import ROOT  # noqa: E402

CSS = """
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #191919;
       max-width: 900px; margin: 24px auto; padding: 0 16px; }
h1 { font-size: 18pt; line-height: 1.25; } h2 { font-size: 14pt; margin-top: 1.6em; border-bottom: 1px solid #e6e6e6; }
h3 { font-size: 11.5pt; margin-top: 1.2em; }
table { border-collapse: collapse; font-size: 8pt; margin: 0.6em 0 1em; }
th, td { border-bottom: 1px solid #e6e6e6; padding: 2px 6px; text-align: right; }
th { color: #666666; font-weight: 600; } td:first-child, th:first-child { text-align: left; }
img { max-width: 100%; margin: 0.4em 0 1em; }
blockquote { color: #666666; border-left: 3px solid #e6e6e6; margin: 0; padding-left: 12px; font-size: 9pt; }
code { font-size: 9pt; background: #f5f5f5; padding: 0 3px; }
@media print { h2 { page-break-after: avoid; } table, img { page-break-inside: avoid; } }
"""


def to_html(md_path: Path, html_path: Path) -> None:
    """Markdown -> HTML autonome (images en chemins relatifs à report/)."""
    body = markdown.markdown(md_path.read_text(encoding="utf-8"), extensions=["tables", "sane_lists"])
    html_path.write_text(f"<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'><title>CyberVision Gen</title>"
                         f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")


def to_pdf(html_path: Path, pdf: Path) -> None:
    """Impression PDF via Edge (ou Chrome) headless, profil isolé dans runs/."""
    profile = ROOT / "runs" / "edge_profile"
    profile.mkdir(parents=True, exist_ok=True)
    for exe in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Google\Chrome\Application\chrome.exe"]:
        if Path(exe).exists():
            if pdf.exists():
                pdf.unlink()
            subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={profile}",
                            f"--print-to-pdf={pdf}", html_path.as_uri()], check=True, timeout=180)
            for _ in range(60):  # Edge peut rendre la main avant la fin de l'écriture
                if pdf.exists() and pdf.stat().st_size > 0:
                    return
                time.sleep(1)
            raise RuntimeError("PDF non produit")
    raise FileNotFoundError("Edge/Chrome introuvable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="report/article.pdf")
    args = ap.parse_args()
    html = ROOT / "report" / "article.html"
    to_html(ROOT / "report" / "article.md", html)
    to_pdf(html, ROOT / args.pdf)
    print(f"-> {html}\n-> {ROOT / args.pdf}")


if __name__ == "__main__":
    main()
