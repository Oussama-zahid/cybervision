"""Étape 25 — Rapport (français) et article IEEE (anglais) au format Word et PDF.

Sources : report/rapport_src.md (fr) et report/article_ieee_src.md (en), en Markdown restreint :
- en-tête YAML entre deux lignes « --- » (titre, auteurs, année...) ;
- # / ## / ### titres numérotés automatiquement ; « {-} » : non numéroté ; « {#sec:x} » : étiquette ;
- directives « ::: cover | titleblock | toc | lof | lot | pagebreak | section front|main|cols1|cols2 » ;
- « ::: table NOM [key=tab:x] [full] [size=7.5] [option=valeur] » : tableau de src/report/tables.py, calculé
  depuis results/ au moment de la génération ;
- ![légende](chemin.png){width=6 key=fig:x full} ; $$ équation $$ {#eq:x} ;
- renvois [[fig:x]] [[tab:x]] [[sec:x]] [[eq:x]] (numéros calculés dans l'ordre d'apparition) ;
- « Table: légende {#tab:x} » avant un tableau Markdown ; {.abstract} {.keywords} {.note} en tête de paragraphe ;
- **gras**, *italique*, `code`, ~indice~, ^exposant^.
Chaîne : références {{...}} résolues par scripts/17_build_article.py (build(src, lang)) ; nombres saisis à la main
contrôlés par scripts/18_check_numbers.py (check_source, échec si un nombre est introuvable) ; blocs JSON
(runs/docs/) -> tools/docgen/build.js (docx) -> Word (champs, table des matières, export PDF) via
tools/docgen/word_finish.ps1.
Usage : python scripts/25_build_docs.py [--only rapport|article] [--no-pdf]
Sorties : report/rapport.docx, report/rapport.pdf, report/article_ieee.docx, report/article_ieee.pdf
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.report.tables import make  # noqa: E402
from src.utils import ROOT  # noqa: E402

DOCS = {
    "rapport": {"src": "report/rapport_src.md", "lang": "fr", "profile": "report", "out": "report/rapport"},
    "article": {"src": "report/article_ieee_src.md", "lang": "en", "profile": "ieee", "out": "report/article_ieee"},
}
INLINE = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*|`([^`]+)`|~([^~\s][^~]*)~|\^([^^\s][^^]*)\^")
REF = re.compile(r"\[\[(fig|tab|sec|eq):([\w-]+)\]\]")
ATTR = re.compile(r"\s*\{([^}]*)\}\s*$")


def load_step(name: str):
    """Importe un script d'étape (nom commençant par un chiffre)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def roman(n: int) -> str:
    out = ""
    for v, r in ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
                 (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= v:
            out, n = out + r, n - v
    return out


LANG = "fr"  # langue typographique du document en cours (fixée par build_one)


def typo(text: str) -> str:
    """Espaces insécables : milliers, « N = 50 », guillemets et ponctuation haute (français)."""
    nb = "\xa0"
    for _ in range(2):
        text = re.sub(r"(\d) (\d{3})(?!\d)", rf"\1{nb}\2", text)
    text = re.sub(r"(?<![\w])([NrkλτpαQ]) = ", rf"\1{nb}={nb}", text)
    if LANG == "fr":
        text = re.sub(r" ([:;!?»%])", rf"{nb}\1", text).replace("« ", "«" + nb)
    return text


def inline(text: str) -> list[dict]:
    """Texte avec balisage léger -> liste de segments typés (typographie appliquée hors code)."""
    return [r if r.get("code") else dict(r, t=typo(r["t"])) for r in _inline(text)]


def _inline(text: str) -> list[dict]:
    out, pos = [], 0
    for m in INLINE.finditer(text):
        if m.start() > pos:
            out.append({"t": text[pos:m.start()]})
        b, i, code, sub, sup = m.groups()
        if b is not None:
            out += [dict(r, b=True) for r in _inline(b)]
        elif i is not None:
            out += [dict(r, i=True) for r in _inline(i)]
        elif code is not None:
            out.append({"t": code, "code": True})
        elif sub is not None:
            out.append({"t": sub, "sub": True})
        else:
            out.append({"t": sup, "sup": True})
        pos = m.end()
    if pos < len(text):
        out.append({"t": text[pos:]})
    return out


def attrs(s: str) -> tuple[str, dict[str, str]]:
    """'texte {a=1 b drapeau}' -> ('texte', {'a': '1', 'b': '', 'drapeau': ''}) ; '{#x}' -> key=x ; '{-}'."""
    m = ATTR.search(s)
    if not m:
        return s, {}
    out = {}
    for tok in m.group(1).split():
        if tok.startswith("#"):
            out["key"] = tok[1:]
        elif tok == "-":
            out["unnumbered"] = ""
        elif "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
        else:
            out[tok] = ""
    return s[:m.start()].rstrip(), out


def segments(body: str, default: str) -> list[tuple[str, str]]:
    """Découpe le corps aux lignes « ::: lang fr|en » : [(langue, texte), ...] (nombres formatés par langue)."""
    out, lang, buf = [], default, []
    for line in body.splitlines(keepends=True):
        m = re.fullmatch(r":::\s*lang\s+(fr|en)", line.strip())
        if m:
            out.append((lang, "".join(buf)))
            buf, lang = [], m.group(1)
        else:
            buf.append(line)
    out.append((lang, "".join(buf)))
    return out


def split_front(text: str) -> tuple[dict, str]:
    """En-tête YAML -> (méta, corps)."""
    if text.startswith("---"):
        _, head, body = text.split("---", 2)
        return yaml.safe_load(head), body
    return {}, text


# ------------------------------------------------------------------------------------------------ analyse
def parse(body: str) -> list[dict]:
    """Corps Markdown restreint -> blocs bruts (texte non encore découpé en segments)."""
    lines, blocks, para, i = body.splitlines(), [], [], 0
    caption, in_refs = None, False

    def flush() -> None:
        if para:
            text = " ".join(para)
            style = "body"
            m = re.match(r"^\{\.(\w+)\}\s*", text)
            if m:
                style, text = m.group(1), text[m.end():]
            blocks.append({"t": "p", "text": text, "style": style})
            para.clear()

    while i < len(lines):
        s = lines[i].strip()
        if not s:
            flush()
            i += 1
            continue
        if in_refs and not s.startswith("#") and not s.startswith(":::"):
            blocks[-1]["items"].append(s)
            i += 1
            continue
        if s.startswith(":::"):
            flush()
            parts = s[3:].split()
            name, args = parts[0], parts[1:]
            if name == "table":
                opts = dict(a.split("=", 1) if "=" in a else (a, "") for a in args[1:])
                blocks.append({"t": "table_ref", "name": args[0], "opts": opts})
            elif name == "section":
                blocks.append({"t": "section", "kind": args[0]})
            else:
                blocks.append({"t": name})
            i += 1
            continue
        m = re.match(r"^(#{1,3}) (.*)$", s)
        if m:
            flush()
            text, a = attrs(m.group(2))
            blocks.append({"t": "h", "level": len(m.group(1)), "text": text, "numbered": "unnumbered" not in a,
                           "key": a.get("key")})
            in_refs = text in ("Références", "References")
            if in_refs:
                blocks.append({"t": "refs", "items": []})
            i += 1
            continue
        if s.startswith("!["):
            flush()
            rest, a = attrs(s)
            m = re.match(r"^!\[(.*)\]\((.*)\)$", rest)
            blocks.append({"t": "img", "caption": m.group(1), "path": m.group(2), "opts": a})
            i += 1
            continue
        if s.startswith("$$"):
            flush()
            rest, a = attrs(s)
            blocks.append({"t": "eq", "text": rest.strip("$ ").strip(), "key": a.get("key")})
            i += 1
            continue
        if s.startswith("Table:"):
            flush()
            caption = attrs(s[len("Table:"):].strip())
            i += 1
            continue
        if s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            cap, a = caption or ("", {})
            blocks.append({"t": "mdtable", "caption": cap, "key": a.get("key"), "header": rows[0], "rows": rows[1:],
                           "opts": a})
            caption = None
            continue
        if re.match(r"^(?:[-*]|\d+\.) ", s):
            flush()
            ordered = bool(re.match(r"^\d+\. ", s))
            items = []
            while i < len(lines) and lines[i].strip():
                t = lines[i].strip()
                if re.match(r"^(?:[-*]|\d+\.) ", t):
                    items.append(re.sub(r"^(?:[-*]|\d+\.) ", "", t))
                else:
                    items[-1] += " " + t
                i += 1
            blocks.append({"t": "list", "ordered": ordered, "items": items})
            continue
        if s.startswith(">"):
            flush()
            quote = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip().lstrip(">").strip())
                i += 1
            blocks.append({"t": "p", "text": " ".join(quote), "style": "quote"})
            continue
        para.append(s)
        i += 1
    flush()
    return blocks


# ------------------------------------------------------------------------------------------------ numérotation
def number(blocks: list[dict], profile: str, lang: str) -> dict[str, str]:
    """Numérote titres, figures, tableaux et équations ; renvoie les étiquettes -> texte du renvoi."""
    labels: dict[str, str] = {}
    ch = sec = sub = fig = tab = eq = 0
    word = {"fr": "Chapitre", "en": "Chapter"}[lang]
    for b in blocks:
        if b["t"] == "h" and b["numbered"]:
            if b["level"] == 1:
                ch, sec, sub = ch + 1, 0, 0
                b["text"] = f"{roman(ch)}. {b['text']}" if profile == "ieee" else f"{word} {ch} — {b['text']}"
                ref = roman(ch) if profile == "ieee" else str(ch)
            elif b["level"] == 2:
                sec, sub = sec + 1, 0
                b["text"] = f"{chr(64 + sec)}. {b['text']}" if profile == "ieee" else f"{ch}.{sec} {b['text']}"
                ref = f"{roman(ch)}-{chr(64 + sec)}" if profile == "ieee" else f"{ch}.{sec}"
            else:
                sub += 1
                b["text"] = f"{sub}) {b['text']}" if profile == "ieee" else f"{ch}.{sec}.{sub} {b['text']}"
                ref = f"{roman(ch)}-{chr(64 + sec)}{sub}" if profile == "ieee" else f"{ch}.{sec}.{sub}"
            if b.get("key"):
                labels[b["key"]] = ref
        elif b["t"] == "img":
            fig += 1
            b["number"] = fig
            if b["opts"].get("key"):
                labels[b["opts"]["key"]] = str(fig)
        elif b["t"] == "mdtable" and not b["caption"]:
            continue  # tableau Markdown sans « Table: » : ni légende ni numéro (glossaire)
        elif b["t"] in ("table_ref", "mdtable"):
            tab += 1
            b["number"] = tab
            key = b["opts"].get("key") if b["t"] == "table_ref" else b.get("key")
            if key:
                labels[key] = roman(tab) if profile == "ieee" else str(tab)
        elif b["t"] == "eq":
            eq += 1
            b["number"] = eq
            if b.get("key"):
                labels[b["key"]] = f"({eq})"
    return labels


def subst(text: str, labels: dict[str, str]) -> str:
    def rep(m: re.Match) -> str:
        key = f"{m.group(1)}:{m.group(2)}"
        if key not in labels:
            raise KeyError(f"renvoi sans cible : {key}")
        return labels[key]
    return REF.sub(rep, text)


# ------------------------------------------------------------------------------------------------ rendu JSON
def render(blocks: list[dict], labels: dict[str, str], profile: str, lang: str) -> list[dict]:
    """Blocs bruts -> blocs JSON pour tools/docgen/build.js (segments typés, tableaux calculés, tailles d'images)."""
    out, list_no = [], 0
    s = lambda t: inline(subst(t, labels))  # noqa: E731
    titles = {"toc": ("Table des matières", "Contents"), "lof": ("Liste des figures", "List of figures"),
              "lot": ("Liste des tableaux", "List of tables")}
    for b in blocks:
        t = b["t"]
        full = profile == "ieee" and "full" in b.get("opts", {})
        if full:
            out.append({"t": "section", "kind": "cols1"})
        if t == "h":
            out.append({"t": "h", "level": b["level"], "text": subst(b["text"], labels)})
        elif t == "p":
            out.append({"t": "p", "runs": s(b["text"]), "style": b["style"]})
        elif t == "list":
            list_no += 1
            out.append({"t": "list", "ordered": b["ordered"], "instance": list_no, "items": [s(x) for x in b["items"]]})
        elif t == "refs":
            out.append({"t": "refs", "items": [s(x) for x in b["items"]]})
        elif t == "table_ref":
            opts = {k: v for k, v in b["opts"].items() if k not in ("key", "full", "size")}
            d = make(b["name"], lang, **opts).to_dict()
            note = d["note"]
            if profile == "report" and d["source"]:
                note = (note + " " if note else "") + ("Source : " if lang == "fr" else "Source: ") + f"`{d['source']}`."
            out.append({"t": "table", "number": b["number"], "caption": s(d["caption"]), "full": full,
                        "size": float(b["opts"]["size"]) if "size" in b["opts"] else None,
                        "note": s(note) if note else [],
                        "table": {"header": [s(h) for h in d["header"]], "rows": [[s(c) for c in r] for r in d["rows"]],
                                  "align": d["align"], "bold": d["bold"], "rules": d["rules"], "weights": d["weights"]}})
        elif t == "mdtable":
            ncol = len(b["header"])
            lens = [max([max(map(len, b["header"][j].split()), default=1)] + [len(r[j]) for r in b["rows"]])
                    for j in range(ncol)]
            out.append({"t": "table", "number": b.get("number"), "caption": s(b["caption"]), "full": full,
                        "size": float(b["opts"]["size"]) if "size" in b["opts"] else None, "note": [],
                        "table": {"header": [s(h) for h in b["header"]], "rows": [[s(c) for c in r] for r in b["rows"]],
                                  "align": "l" * ncol, "bold": [], "rules": [],
                                  "weights": [min(max(n, 6), 60) for n in lens]}})
        elif t == "img":
            p = ROOT / b["path"]
            w, h = Image.open(p).size
            out.append({"t": "img", "number": b["number"], "caption": s(b["caption"]), "path": str(p), "w_px": w,
                        "h_px": h, "type": p.suffix.lstrip(".").replace("jpeg", "jpg"), "full": full,
                        "width": float(b["opts"]["width"]) if "width" in b["opts"] else None, "alt": b["caption"]})
        elif t == "eq":
            out.append({"t": "eq", "number": b["number"], "runs": s(b["text"])})
        elif t in titles:
            out.append({"t": t, "title": titles[t][lang == "en"],
                        "label": {"lof": "Figure", "lot": "Tableau" if lang == "fr" else "Table"}.get(t)})
        else:
            out.append(b)
        if full:
            out.append({"t": "section", "kind": "cols2"})
    return out


def build_one(name: str, pdf: bool) -> None:
    global LANG
    cfg = DOCS[name]
    LANG = cfg["lang"]
    a17, a18 = load_step("17_build_article"), load_step("18_check_numbers")
    raw = (ROOT / cfg["src"]).read_text(encoding="utf-8")
    meta, body = split_front(raw)
    missing, checked, refs, resolved = [], 0, 0, ""
    for lang, seg in segments(body, cfg["lang"]):  # « ::: lang en » : passage écrit dans l'autre langue
        mi, ch, rf = a18.check_source(seg, lang)
        missing, checked, refs = missing + mi, checked + ch, refs + rf
        resolved += a17.build(seg, lang)
    for m in missing:
        print(f"NON RETROUVÉ : {m[1]!r} — {m[2]}")
    if missing:
        sys.exit(f"{cfg['src']} : {len(missing)} nombre(s) saisi(s) introuvable(s) dans le corpus restreint")
    blocks = parse(resolved)
    labels = number(blocks, cfg["profile"], cfg["lang"])
    meta = dict(meta)
    if meta.get("logo"):
        lp = ROOT / meta["logo"]
        w, h = Image.open(lp).size
        meta["logo"] = {"path": str(lp), "w_px": w, "h_px": h}
    doc = {"profile": cfg["profile"], "lang": cfg["lang"], "meta": meta,
           "blocks": render(blocks, labels, cfg["profile"], cfg["lang"])}
    jdir = ROOT / "runs" / "docs"
    jdir.mkdir(parents=True, exist_ok=True)
    jpath = jdir / f"{name}.json"
    jpath.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    docx, pdf_path = ROOT / f"{cfg['out']}.docx", ROOT / f"{cfg['out']}.pdf"
    subprocess.run(["node", str(ROOT / "tools" / "docgen" / "build.js"), str(jpath), str(docx)], check=True,
                   cwd=ROOT / "tools" / "docgen")
    n_fig = sum(b["t"] == "img" for b in doc["blocks"])
    n_tab = sum(b["t"] == "table" for b in doc["blocks"])
    print(f"{cfg['src']} : {refs} références lues dans results/, {checked} nombres saisis contrôlés, "
          f"{n_tab} tableaux, {n_fig} figures")
    if pdf:
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                            str(ROOT / "tools" / "docgen" / "word_finish.ps1"), str(docx), str(pdf_path)],
                           capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            sys.exit(f"Word : échec\n{r.stdout}\n{r.stderr}")
        print(f"{pdf_path.relative_to(ROOT).as_posix()} ({r.stdout.strip()})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(DOCS))
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()
    for name in ([args.only] if args.only else DOCS):
        build_one(name, not args.no_pdf)


if __name__ == "__main__":
    main()
