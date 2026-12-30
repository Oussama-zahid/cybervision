"""Étape 26 — Rapport en LaTeX (projet Overleaf), depuis la même source que le rapport Word.

Source : report/rapport_src.md (Markdown restreint décrit dans scripts/25_build_docs.py). Même chaîne de contrôle :
références {{...}} résolues depuis results/ (étape 17), nombres saisis à la main contrôlés (étape 18, échec si un
nombre est introuvable), tableaux calculés par src/report/tables.py. La numérotation (chapitres, figures, tableaux,
équations) et les renvois sont laissés à LaTeX (\\label / \\ref) ; les citations [n] deviennent des \\cite.
Le document compile avec pdfLaTeX (compilateur par défaut d'Overleaf) comme avec XeLaTeX / LuaLaTeX.
Usage : python scripts/26_build_latex.py
Sorties : report/latex/ (main.tex, figures/) et report/rapport_latex.zip (projet à importer dans Overleaf)
"""
from __future__ import annotations

import importlib.util
import re
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.report.tables import make  # noqa: E402
from src.utils import ROOT  # noqa: E402

SRC = ROOT / "report" / "rapport_src.md"
OUT = ROOT / "report" / "latex"
ZIP = ROOT / "report" / "rapport_latex.zip"
ACCENT, FILL = "1E7B3C", "E3F1E6"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B25 = load("25_build_docs")

# Équations : écriture LaTeX de chaque équation de la source (clé {#eq:...}) ; une équation sans traduction arrête
# la génération.
EQ_TEX = {
    "eq:critic": r"L_D = \mathbb{E}\big[D(\tilde{x}, y)\big] - \mathbb{E}\big[D(x, y)\big]"
                 r" + \lambda_{\mathrm{GP}}\, \mathbb{E}\Big[\big(\lVert \nabla_{\hat{x}} D(\hat{x}, y)\rVert_2 - 1\big)^2\Big]",
    "eq:gen": r"L_G = -\mathbb{E}\big[D(G(z, y), y)\big]",
    "eq:plaus": r"L_G^{B} = -\mathbb{E}\big[D(G(z, y), y)\big] + \lambda \cdot"
                r" \mathbb{E}\Big[\operatorname{moyenne}_k\, r_k\big(G(z, y)\big)\Big]",
}

# ------------------------------------------------------------------------------------------------ texte -> LaTeX
SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
MATH = {"λ": r"\lambda", "τ": r"\tau", "ε": r"\varepsilon", "α": r"\alpha", "β": r"\beta", "μ": r"\mu",
        "σ": r"\sigma", "Δ": r"\Delta", "≤": r"\leq", "≥": r"\geq", "≠": r"\neq", "≈": r"\approx", "×": r"\times",
        "→": r"\rightarrow", "←": r"\leftarrow", "⊂": r"\subset", "∈": r"\in", "−": "-", "±": r"\pm", "‖": r"\|",
        "∇": r"\nabla", "𝔼": r"\mathbb{E}", "↑": r"\uparrow", "↓": r"\downarrow", "∞": r"\infty", "·": r"\cdot",
        "∑": r"\sum", "√": r"\surd", "⌊": r"\lfloor", "⌋": r"\rfloor", "µ": r"\mu"}
TEXT = {"\xa0": "~", "\u202f": r"\,", "\u2009": r"\,", "…": r"\ldots{}", "’": "'", "‘": "`", "“": "``", "”": "''",
        "\u2011": "-", "°": r"\textdegree{}"}
SUP = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+"))
SUB = dict(zip("₀₁₂₃₄₅₆₇₈₉ₖᵢⱼ", "0123456789kij"))
# Caractères transmis tels quels (pris en charge par inputenc utf8 + T1, et par XeLaTeX / LuaLaTeX).
PASS = set("àâäçéèêëîïôöùûüÿœæÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸŒÆ«»—–")
CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
REFTOK = re.compile("\x01(fig|tab|sec|eq):([\\w-]+)\x01")
N_REFS = 0  # nombre d'entrées bibliographiques (fixé avant le rendu)


def esc(s: str, lang: str) -> str:
    """Texte brut -> LaTeX (caractères spéciaux, symboles en mode mathématique, espaces de la ponctuation)."""
    s = re.sub(r"(\w)\u0303", lambda m: f"\x02\\tilde{{{m.group(1)}}}\x03", s)
    s = re.sub(r"(\w)\u0302", lambda m: f"\x02\\hat{{{m.group(1)}}}\x03", s)
    if lang == "fr":  # babel-french place lui-même l'espace insécable avant : ; ! ?
        s = re.sub(r"[ \xa0]+([:;!?])", r"\1", s)
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "\x02":
            j = s.index("\x03", i)
            out.append(r"\(" + s[i + 1:j] + r"\)")
            i = j + 1
            continue
        if c in SUP or c in SUB:
            table = SUP if c in SUP else SUB
            j = i
            while j < len(s) and s[j] in table:
                j += 1
            txt = "".join(table[x] for x in s[i:j])
            out.append((r"\textsuperscript{" if table is SUP else r"\textsubscript{") + txt + "}")
            i = j
            continue
        if c in SPECIAL:
            out.append(SPECIAL[c])
        elif c in MATH:
            out.append(r"\(" + MATH[c] + r"\)")
        elif c in TEXT:
            out.append(TEXT[c])
        elif c == ":" and lang == "fr" and 0 < i < len(s) - 1 and not s[i - 1].isspace() and not s[i + 1].isspace():
            out.append(r"{\NoAutoSpacing :}")  # « arXiv:1411.1784 », « 14:00 » : pas d'espace ajoutée
        elif ord(c) < 128 or c in PASS:
            out.append(c)
        else:
            raise ValueError(f"caractère sans équivalent LaTeX : {c!r} (U+{ord(c):04X}) dans {s[:80]!r}")
        i += 1
    return "".join(out)


def code(s: str) -> str:
    """Code en ligne : police à chasse fixe, coupure possible après / et _ ."""
    parts = []
    for c in s:
        if c in SPECIAL:
            parts.append(SPECIAL[c])
        elif c in MATH:
            parts.append(r"\(" + MATH[c] + r"\)")
        elif c in SUP or c in SUB:
            parts.append((r"\textsuperscript{" + SUP[c] if c in SUP else r"\textsubscript{" + SUB[c]) + "}")
        elif c in TEXT:
            parts.append(TEXT[c])
        elif ord(c) < 128 or c in PASS:
            parts.append(c)
        else:
            raise ValueError(f"caractère sans équivalent LaTeX dans du code : {c!r} (U+{ord(c):04X}) dans {s!r}")
    t = "".join(parts)
    return r"\texttt{" + t.replace("/", r"/\allowbreak{}").replace(r"\_", r"\_\allowbreak{}") + "}"


def plain(t: str, lang: str, cites: bool) -> str:
    """Segment de texte : renvois (\\ref), citations (\\cite) puis échappement."""
    out, pos = [], 0
    pat = re.compile(REFTOK.pattern + (r"|" + CITE.pattern if cites else ""))
    for m in pat.finditer(t):
        out.append(esc(t[pos:m.start()], lang))
        if m.group(1):
            kind, key = m.group(1), m.group(2)
            if out and out[-1].endswith(" "):
                out[-1] = out[-1][:-1] + "~"
            out.append(rf"\eqref{{{kind}:{key}}}" if kind == "eq" else rf"\ref{{{kind}:{key}}}")
        else:
            nums = [int(x) for x in re.split(r"\s*,\s*", m.group(3))]
            if all(1 <= n <= N_REFS for n in nums):
                if out and out[-1].endswith(" "):
                    out[-1] = out[-1][:-1] + "~"
                out.append(r"\cite{" + ",".join(f"r{n}" for n in nums) + "}")
            else:  # intervalle, par ex. [0, 1]
                out.append(esc(m.group(0), lang))
        pos = m.end()
    out.append(esc(t[pos:], lang))
    return "".join(out)


def tex(text: str, lang: str, cites: bool = True) -> str:
    """Texte à balisage léger (gras, italique, code, indices, renvois [[...]]) -> LaTeX."""
    text = B25.REF.sub(lambda m: f"\x01{m.group(1)}:{m.group(2)}\x01", text)
    B25.LANG = lang
    parts = []
    for r in B25.inline(text):
        if r.get("code"):
            s = code(r["t"])
        else:
            s = plain(r["t"], lang, cites)
            if r.get("sub"):
                s = r"\textsubscript{" + s + "}"
            if r.get("sup"):
                s = r"\textsuperscript{" + s + "}"
        if r.get("i"):
            s = r"\emph{" + s + "}"
        if r.get("b"):
            s = r"\textbf{" + s + "}"
        parts.append(s)
    return "".join(parts)


# ------------------------------------------------------------------------------------------------ tableaux
def tabular(header: list[str], rows: list[list[str]], align: str, weights: list[float], bold: set, rules: set,
            lang: str, size: float, caption: str | None = None, key: str | None = None, note: str = "") -> str:
    """Tableau à filets (booktabs), largeur du texte, colonnes proportionnelles aux poids de src/report/tables.py."""
    n = len(header)
    mean = sum(weights) / n
    ra = {"l": r"\raggedright", "r": r"\raggedleft", "c": r"\centering"}
    spec = "".join(rf">{{{ra[a]}\arraybackslash\hsize={w / mean:.3f}\hsize}}X" for a, w in zip(align, weights))
    cell = lambda t: tex(t, lang, cites=False)  # noqa: E731
    head = r"\rowcolor{headfill} " + " & ".join(r"\textbf{" + cell(h) + "}" for h in header) + r" \\"
    body = []
    for i, r in enumerate(rows):
        cells = [(r"\textbf{" + cell(c) + "}") if (i, j) in bold and c.strip() else cell(c) for j, c in enumerate(r)]
        body.append(" & ".join(cells) + r" \\" + (r" \midrule" if i in rules and i < len(rows) - 1 else ""))
    font = rf"\fontsize{{{size:g}}}{{{size * 1.25:.1f}}}\selectfont"
    long_ = len(rows) > 28
    lines = []
    if long_:  # tableau long : peut s'étendre sur plusieurs pages, en-tête répété
        lines += [r"\begingroup" + font, rf"\begin{{xltabular}}{{\linewidth}}{{{spec}}}"]
        if caption:
            lines.append(rf"\caption{{{caption}}}" + (rf"\label{{{key}}}" if key else "") + r" \\")
        lines += [r"\toprule", head, r"\midrule", r"\endfirsthead", r"\toprule", head, r"\midrule", r"\endhead",
                  r"\bottomrule", r"\endlastfoot", *body, r"\end{xltabular}"]
        if note:
            lines.append(r"\vspace{-0.6\baselineskip}{\footnotesize\itshape " + note + r"\par}")
        lines.append(r"\endgroup")
        return "\n".join(lines)
    inner = [rf"\begin{{tabularx}}{{\linewidth}}{{{spec}}}", r"\toprule", head, r"\midrule", *body, r"\bottomrule",
             r"\end{tabularx}"]
    if caption is None:
        return "\n".join([r"\begin{center}" + font, *inner, r"\end{center}"])
    lines = [r"\begin{table}[!htbp]", r"\centering", rf"\caption{{{caption}}}" + (rf"\label{{{key}}}" if key else ""),
             font, *inner]
    if note:
        lines.append(r"\par\vspace{3pt}{\footnotesize\itshape\raggedright " + note + r"\par}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ document
PREAMBLE = r"""%% Rapport CyberVision Gen — généré par scripts/26_build_latex.py depuis report/rapport_src.md.
%% Tous les nombres sont lus dans results/ au moment de la génération : modifier la source puis régénérer.
%% Compile avec pdfLaTeX (défaut d'Overleaf), XeLaTeX ou LuaLaTeX.
\documentclass[11pt,a4paper,openany]{report}
\usepackage{iftex}
\ifPDFTeX
  \usepackage[utf8]{inputenc}
  \usepackage[T1]{fontenc}
  \usepackage{lmodern}
\else
  \usepackage{fontspec}
\fi
\usepackage[english,french]{babel}
\usepackage[a4paper,margin=2.5cm,headheight=14pt]{geometry}
\usepackage{microtype}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage[table]{xcolor}
\usepackage{booktabs,array,tabularx,xltabular}
\usepackage{enumitem}
\usepackage{titlesec}
\usepackage{fancyhdr}
\usepackage[font=small,labelfont={bf,color=accent},labelsep=endash]{caption}
\usepackage{cite}
\usepackage[hidelinks]{hyperref}
\usepackage{bookmark}

\definecolor{accent}{HTML}{@ACCENT@}
\definecolor{headfill}{HTML}{@FILL@}
\addto\captionsfrench{%
  \renewcommand\tablename{Tableau}%
  \renewcommand\listtablename{Liste des tableaux}%
  \renewcommand\listfigurename{Liste des figures}%
  \renewcommand\contentsname{Table des matières}%
  \renewcommand\bibname{Références}}
\frenchsetup{StandardLists=true}
\hypersetup{colorlinks=true,linkcolor=accent,citecolor=accent,urlcolor=accent,
  pdftitle={@PDFTITLE@},pdfauthor={@PDFAUTHOR@}}

\titleformat{\chapter}[block]{\normalfont\LARGE\bfseries\color{accent}}{\chaptertitlename~\thechapter~---}{0.4em}{}
  [\vspace{2pt}{\color{accent}\titlerule[0.8pt]}]
\titleformat{name=\chapter,numberless}[block]{\normalfont\LARGE\bfseries\color{accent}}{}{0pt}{}
  [\vspace{2pt}{\color{accent}\titlerule[0.8pt]}]
\titlespacing*{\chapter}{0pt}{0pt}{18pt}
\titleformat{\section}{\normalfont\Large\bfseries\color{accent}}{\thesection}{0.6em}{}
\titleformat{\subsection}{\normalfont\large\bfseries\color{black!80}}{\thesubsection}{0.6em}{}
\setlist{itemsep=2pt,topsep=4pt}
\setlength{\parskip}{4pt}
\renewcommand{\arraystretch}{1.15}
\widowpenalty=10000 \clubpenalty=10000

\fancypagestyle{main}{\fancyhf{}%
  \fancyhead[R]{\small\itshape\color{black!55}@RUNNING@}%
  \fancyfoot[C]{\small\thepage}\renewcommand\headrulewidth{0.4pt}}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\small\thepage}\renewcommand\headrulewidth{0pt}}

\begin{document}
"""


def cover(meta: dict, lang: str) -> str:
    e = lambda t: esc(str(t), lang)  # noqa: E731
    authors = r" \\ ".join(e(a) for a in meta["authors"])
    return "\n".join([
        r"\begin{titlepage}", r"\centering",
        rf"\includegraphics[width=6cm]{{figures/{Path(meta['logo']).name}}}\par\vspace{{2.2cm}}",
        rf"{{\large\scshape {e(meta['kind'])}\par}}\vspace{{0.2cm}}",
        rf"{{\large {e(meta['fiche'])}\par}}\vspace{{1.2cm}}",
        r"{\color{accent}\rule{\linewidth}{1pt}}\par\vspace{0.5cm}",
        rf"{{\fontsize{{30}}{{36}}\selectfont\bfseries\color{{accent}} {e(meta['title'])}\par}}\vspace{{0.5cm}}",
        rf"{{\Large {e(meta['subtitle'])}\par}}\vspace{{0.5cm}}",
        r"{\color{accent}\rule{\linewidth}{1pt}}\par", r"\vfill",
        r"\begin{minipage}[t]{0.48\linewidth}\raggedright",
        rf"{{\large\bfseries {e(meta['by_label'])}}}\par\vspace{{4pt}}{{\large {authors}}}", r"\end{minipage}\hfill",
        r"\begin{minipage}[t]{0.48\linewidth}\raggedleft",
        rf"{{\large\bfseries {e(meta['sup_label'])}}}\par\vspace{{4pt}}{{\large {e(meta['supervisor'])}}}",
        r"\end{minipage}", r"\vfill", rf"{{\large {e(meta['year'])}\par}}", r"\end{titlepage}", ""])


def render(blocks: list[dict], meta: dict) -> tuple[str, list[Path]]:
    lang, out, figs = "fr", [], []
    heads = {1: "chapter", 2: "section", 3: "subsection"}
    skip_heading = False
    for b in blocks:
        t = b["t"]
        if t in ("lang_en", "lang_fr"):
            lang = t[-2:]
            out.append(r"\selectlanguage{" + ("english" if lang == "en" else "french") + "}")
        elif t == "cover":
            out.append(cover(meta, lang))
        elif t == "section":
            if b["kind"] == "front":
                out.append(r"\pagenumbering{roman}\pagestyle{plain}")
            else:
                out.append(r"\clearpage\pagenumbering{arabic}\pagestyle{main}")
        elif t in ("toc", "lof", "lot"):
            out.append({"toc": r"\tableofcontents", "lof": r"\listoffigures", "lot": r"\listoftables"}[t])
        elif t == "pagebreak":
            out.append(r"\clearpage")
        elif t == "h":
            if b["text"] in ("Références", "References"):
                skip_heading = True  # titre porté par l'environnement thebibliography
                continue
            cmd, title = heads[b["level"]], tex(b["text"], lang, cites=False)
            if b["numbered"]:
                out.append(rf"\{cmd}{{{title}}}" + (rf"\label{{{b['key']}}}" if b.get("key") else ""))
            else:
                out.append(rf"\{cmd}*{{{title}}}\addcontentsline{{toc}}{{{cmd}}}{{{title}}}")
        elif t == "p":
            body = tex(b["text"], lang)
            style = b["style"]
            if style in ("keywords", "noindent"):
                body = r"\noindent " + body
            elif style == "note":
                body = r"{\small\itshape " + body + "}"
            elif style == "quote":
                body = r"\begin{quote}" + body + r"\end{quote}"
            elif style == "center":
                body = r"\begin{center}" + body + r"\end{center}"
            out.append(body)
        elif t == "list":
            env = "enumerate" if b["ordered"] else "itemize"
            out.append("\n".join([rf"\begin{{{env}}}", *[r"  \item " + tex(x, lang) for x in b["items"]],
                                  rf"\end{{{env}}}"]))
        elif t == "refs":
            assert skip_heading
            items = []
            for k, x in enumerate(b["items"], 1):
                m = re.match(r"^\[(\d+)\]\s*", x)
                assert m and int(m.group(1)) == k, f"référence mal numérotée : {x[:40]}"
                items.append(rf"\bibitem{{r{k}}} " + tex(x[m.end():], lang, cites=False))
            out.append("\n".join([r"\begin{thebibliography}{99}",
                                  r"\addcontentsline{toc}{chapter}{\bibname}", *items, r"\end{thebibliography}"]))
            skip_heading = False
        elif t == "table_ref":
            opts = {k: v for k, v in b["opts"].items() if k not in ("key", "full", "size")}
            d = make(b["name"], lang, **opts).to_dict()
            note = tex(d["note"], lang) if d["note"] else ""
            if d["source"]:
                note = (note + " " if note else "") + r"Source~: " + code(d["source"]) + "."
            out.append(tabular(d["header"], d["rows"], d["align"], d["weights"], {tuple(x) for x in d["bold"]},
                               set(d["rules"]), lang, float(b["opts"].get("size", 8.5)),
                               caption=tex(d["caption"], lang, cites=False), key=b["opts"].get("key"), note=note))
        elif t == "mdtable":
            ncol = len(b["header"])
            lens = [max([max(map(len, b["header"][j].split()), default=1)] + [len(r[j]) for r in b["rows"]])
                    for j in range(ncol)]
            out.append(tabular(b["header"], b["rows"], "l" * ncol, [min(max(n, 6), 60) for n in lens], set(), set(),
                               lang, float(b["opts"].get("size", 9)),
                               caption=tex(b["caption"], lang, cites=False) if b["caption"] else None,
                               key=b.get("key")))
        elif t == "img":
            p = ROOT / b["path"]
            figs.append(p)
            w = float(b["opts"].get("width", 6.3))
            width = r"\linewidth" if w >= 6.2 else f"{w / 6.3:.2f}\\linewidth"
            key = b["opts"].get("key")
            out.append("\n".join([r"\begin{figure}[!htbp]", r"\centering",
                                  rf"\includegraphics[width={width}]{{figures/{p.name}}}",
                                  rf"\caption{{{tex(b['caption'], lang, cites=False)}}}" + (rf"\label{{{key}}}" if key else ""),
                                  r"\end{figure}"]))
        elif t == "eq":
            if b.get("key") not in EQ_TEX:
                raise KeyError(f"équation sans écriture LaTeX : {b.get('key')} ({b['text']})")
            out.append("\n".join([r"\begin{equation}", EQ_TEX[b["key"]], rf"\label{{{b['key']}}}", r"\end{equation}"]))
        else:
            raise ValueError(f"bloc non pris en charge : {t}")
    return "\n\n".join(out), figs


def main() -> None:
    global N_REFS
    a17, a18 = B25.load_step("17_build_article"), B25.load_step("18_check_numbers")
    meta, body = B25.split_front(SRC.read_text(encoding="utf-8"))
    missing, checked, refs, resolved = [], 0, 0, ""
    for lang, seg in B25.segments(body, "fr"):
        mi, ch, rf = a18.check_source(seg, lang)
        missing, checked, refs = missing + mi, checked + ch, refs + rf
        resolved += f"\n::: lang_{lang}\n" + a17.build(seg, lang)
    for m in missing:
        print(f"NON RETROUVÉ : {m[1]!r} — {m[2]}")
    if missing:
        sys.exit(f"{SRC.name} : {len(missing)} nombre(s) saisi(s) introuvable(s) dans le corpus restreint")
    blocks = B25.parse(resolved)
    N_REFS = sum(len(b["items"]) for b in blocks if b["t"] == "refs")
    doc, figs = render(blocks, meta)
    pre = (PREAMBLE.replace("@ACCENT@", ACCENT).replace("@FILL@", FILL)
           .replace("@RUNNING@", esc(meta["running"], "fr"))
           .replace("@PDFTITLE@", esc(f"{meta['title']} — {meta['kind']}", "fr"))
           .replace("@PDFAUTHOR@", esc(meta["creator"], "fr")))
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "figures").mkdir(parents=True)
    (OUT / "main.tex").write_text(pre + doc + "\n\n\\end{document}\n", encoding="utf-8", newline="\n")
    for p in [*figs, ROOT / meta["logo"]]:
        shutil.copy2(p, OUT / "figures" / p.name)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(OUT).as_posix())
    n_tab = len(re.findall(r"\\begin\{(?:table|xltabular)\}", doc))
    print(f"{SRC.relative_to(ROOT).as_posix()} : {refs} références lues dans results/, {checked} nombres saisis "
          f"contrôlés, {n_tab} tableaux, {len(figs)} figures")
    print(f"-> {(OUT / 'main.tex').relative_to(ROOT).as_posix()}, {ZIP.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
