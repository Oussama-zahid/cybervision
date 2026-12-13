// Mise en page Word (.docx) du rapport et de l'article IEEE à partir du JSON produit par scripts/25_build_docs.py.
// Le JSON contient des blocs déjà résolus (texte, tableaux formatés, chemins d'images) : ce script ne calcule
// aucun nombre, il ne fait que la typographie. Usage : node build.js <entrée.json> <sortie.docx>
"use strict";
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, BorderStyle, ShadingType,
  AlignmentType, HeadingLevel, TableOfContents, SimpleField, Header, Footer, PageNumber, NumberFormat, SectionType,
  LevelFormat, TabStopType, VerticalAlign, Tab,
} = require("docx");

const [, , inPath, outPath] = process.argv;
const doc = JSON.parse(fs.readFileSync(inPath, "utf8"));

const A4 = { width: 11906, height: 16838 };
const PROFILES = {
  report: {
    font: "Calibri", head: "Cambria", mono: "Consolas", size: 22, color: "1E7B3C", ink: "222222", soft: "666666",
    margin: { top: 1418, bottom: 1418, left: 1418, right: 1418 }, cols: 1, colSpace: 0,
    tableSize: 17, captionSize: 19, noteSize: 16, fill: "E3F1E6", lineSpacing: 288, after: 140, indent: 0,
  },
  ieee: {
    font: "Times New Roman", head: "Times New Roman", mono: "Courier New", size: 20, color: "000000", ink: "000000",
    soft: "000000", margin: { top: 1077, bottom: 1440, left: 811, right: 811 }, cols: 2, colSpace: 239,
    tableSize: 15, captionSize: 16, noteSize: 14, fill: null, lineSpacing: 240, after: 0, indent: 202,
  },
};
const P = PROFILES[doc.profile];
const FULL = A4.width - P.margin.left - P.margin.right;
const COL = P.cols === 2 ? Math.floor((FULL - P.colSpace) / 2) : FULL;

// ------------------------------------------------------------------------------------------------ texte
function runs(list, extra = {}) {
  return (list || []).map((r) => new TextRun({
    text: r.t, bold: r.b || extra.bold, italics: r.i || extra.italics,
    font: r.code ? P.mono : (extra.font || undefined), size: r.code ? (extra.size || P.size) - 2 : extra.size,
    subScript: r.sub, superScript: r.sup, color: extra.color, smallCaps: extra.smallCaps,
  }));
}
const plain = (t, extra = {}) => runs([{ t }], extra);

function para(block) {
  const st = block.style || "body";
  const base = { children: runs(block.runs), alignment: AlignmentType.JUSTIFIED };
  if (st === "abstract") {
    return new Paragraph({ ...base, children: runs(block.runs, { bold: doc.profile === "ieee", size: doc.profile === "ieee" ? 18 : undefined }),
      spacing: { after: doc.profile === "ieee" ? 100 : P.after }, indent: { firstLine: doc.profile === "ieee" ? P.indent : 0 } });
  }
  if (st === "keywords") {
    return new Paragraph({ ...base, children: runs(block.runs, { bold: doc.profile === "ieee", size: doc.profile === "ieee" ? 18 : undefined }),
      spacing: { before: 60, after: 160 }, indent: { firstLine: doc.profile === "ieee" ? P.indent : 0 } });
  }
  if (st === "center") return new Paragraph({ ...base, alignment: AlignmentType.CENTER });
  if (st === "note") {
    return new Paragraph({ ...base, children: runs(block.runs, { italics: true, color: P.soft }),
      indent: { left: 360, right: 360 }, spacing: { before: 60, after: 160 } });
  }
  if (st === "quote") {
    return new Paragraph({ ...base, indent: { left: 567, right: 567 }, spacing: { before: 120, after: 160 },
      border: { left: { style: BorderStyle.SINGLE, size: 12, color: P.color, space: 8 } } });
  }
  if (st === "noindent") return new Paragraph({ ...base, indent: { firstLine: 0 } });
  return new Paragraph(base);
}

function heading(block) {
  const lvl = [HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3][block.level - 1];
  return new Paragraph({ heading: lvl, children: plain(block.text) });
}

// ------------------------------------------------------------------------------------------------ légendes
function caption(kind, number, text) {
  // kind : fig | tab ; le numéro est un champ SEQ (mis à jour par Word), valeur en cache = numéro calculé.
  if (doc.profile === "ieee") {
    if (kind === "tab") {
      return [
        new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 0 },
          children: [new TextRun({ text: "TABLE ", size: P.captionSize }),
            new SimpleField("SEQ Table \\* ROMAN \\* MERGEFORMAT", toRoman(number))] }),
        new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { after: 60 },
          children: runs(text, { size: P.captionSize, smallCaps: true }) }),
      ];
    }
    return [new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { before: 60, after: 160 },
      children: [new TextRun({ text: "Fig. ", size: P.captionSize }), new SimpleField("SEQ Figure \\* ARABIC \\* MERGEFORMAT", String(number)),
        new TextRun({ text: ". ", size: P.captionSize }), ...runs(text, { size: P.captionSize })] })];
  }
  const label = kind === "tab" ? (doc.lang === "fr" ? "Tableau" : "Table") : "Figure";
  const sep = doc.lang === "fr" ? " : " : ": ";
  return [new Paragraph({ style: "Caption", alignment: AlignmentType.CENTER, keepNext: kind === "tab",
    spacing: kind === "tab" ? { before: 200, after: 80 } : { before: 60, after: 240 },
    children: [new TextRun({ text: label + " ", bold: true }), new SimpleField(`SEQ ${label} \\* ARABIC \\* MERGEFORMAT`, String(number)),
      new TextRun({ text: sep, bold: true }), ...runs(text)] })];
}

function toRoman(n) {
  const m = [[1000, "M"], [900, "CM"], [500, "D"], [400, "CD"], [100, "C"], [90, "XC"], [50, "L"], [40, "XL"],
    [10, "X"], [9, "IX"], [5, "V"], [4, "IV"], [1, "I"]];
  let s = "";
  for (const [v, r] of m) while (n >= v) { s += r; n -= v; }
  return s;
}

// ------------------------------------------------------------------------------------------------ tableaux
function widths(weights, total) {
  const w = weights.map((x) => Math.pow(x, 0.85));
  const sum = w.reduce((a, b) => a + b, 0);
  const out = w.map((x) => Math.floor((x / sum) * total));
  out[out.length - 1] += total - out.reduce((a, b) => a + b, 0);
  return out;
}

function table(block) {
  const t = block.table;
  const total = block.full ? FULL : COL;
  const cw = widths(t.weights, total);
  const size = block.size ? Math.round(block.size * 2) : P.tableSize;
  const AL = { l: AlignmentType.LEFT, c: AlignmentType.CENTER, r: AlignmentType.RIGHT };
  const thick = { style: BorderStyle.SINGLE, size: 8, color: P.ink };
  const thin = { style: BorderStyle.SINGLE, size: 4, color: doc.profile === "ieee" ? "000000" : "9DBFA5" };
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const bold = new Set(t.bold.map(([i, j]) => `${i},${j}`));
  const rules = new Set(t.rules);
  const nrow = t.rows.length;
  // « lié au suivant » : tout le tableau s'il est court (il ne sera pas coupé), sinon ses dernières lignes (la note
  // ne se retrouve jamais seule en haut d'une page)
  const keep = (i) => nrow <= 22 || i >= nrow - 3;
  const cell = (content, j, opts) => new TableCell({
    width: { size: cw[j], type: WidthType.DXA },
    margins: { top: 30, bottom: 30, left: 70, right: 70 },
    verticalAlign: VerticalAlign.CENTER,
    shading: opts.header && P.fill ? { fill: P.fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
    borders: { top: opts.top || none, bottom: opts.bottom || none, left: none, right: none },
    children: [new Paragraph({ alignment: opts.header ? AlignmentType.CENTER : AL[t.align[j]] || AlignmentType.LEFT,
      spacing: { before: 0, after: 0, line: 240 }, indent: { firstLine: 0 }, run: { size }, keepNext: opts.keep,
      children: content.length ? runs(content, { size, bold: opts.header || opts.bold }) : [new TextRun({ text: "", size })] })],
  });
  const rows = [new TableRow({ tableHeader: true, cantSplit: true,
    children: t.header.map((h, j) => cell(h, j, { header: true, top: thick, bottom: thin, keep: true })) })];
  t.rows.forEach((r, i) => rows.push(new TableRow({ cantSplit: true,
    children: r.map((c, j) => cell(c, j, { bold: bold.has(`${i},${j}`), keep: keep(i),
      bottom: i === nrow - 1 ? thick : (rules.has(i) ? thin : undefined) })) })));
  const out = [...(block.number ? caption("tab", block.number, block.caption) : []),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: cw, rows, alignment: AlignmentType.CENTER })];
  const note = [];
  if (block.note && block.note.length) note.push(...block.note);
  if (note.length) {
    out.push(new Paragraph({ alignment: AlignmentType.LEFT, spacing: { before: 60, after: 200 }, keepLines: true,
      indent: { firstLine: 0 }, children: runs(note, { size: P.noteSize, italics: doc.profile !== "ieee", color: P.soft }) }));
  } else {
    out.push(new Paragraph({ spacing: { before: 0, after: 160 }, children: [] }));
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ figures
function figure(block) {
  const maxW = (block.full ? FULL : COL) / 1440;
  const wIn = Math.min(block.width || maxW, maxW);
  const hIn = wIn * block.h_px / block.w_px;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 }, indent: { firstLine: 0 },
      children: [new ImageRun({ type: block.type, data: fs.readFileSync(block.path),
        transformation: { width: Math.round(wIn * 96), height: Math.round(hIn * 96) },
        altText: { title: "figure", description: block.alt || "", name: "figure" } })] }),
    ...caption("fig", block.number, block.caption),
  ];
}

function equation(block) {
  const w = P.cols === 2 && !block.full ? COL : FULL;
  return new Paragraph({
    tabStops: [{ type: TabStopType.CENTER, position: Math.round(w / 2) }, { type: TabStopType.RIGHT, position: w }],
    spacing: { before: 100, after: 100 }, indent: { firstLine: 0 },
    children: [new TextRun({ children: [new Tab()] }), ...runs(block.runs, { font: "Cambria Math" }),
      new TextRun({ children: [new Tab(), `(${block.number})`] })],
  });
}

function list(block) {
  return block.items.map((it) => new Paragraph({
    numbering: { reference: block.ordered ? "numbers" : "bullets", level: 0, instance: block.ordered ? block.instance : undefined },
    alignment: it.some((r) => r.code) ? AlignmentType.LEFT : AlignmentType.JUSTIFIED,
    spacing: { after: doc.profile === "ieee" ? 20 : 60 }, indent: undefined,
    children: runs(it),
  }));
}

function refs(block) {
  return block.items.map((it) => new Paragraph({
    alignment: AlignmentType.JUSTIFIED, spacing: { after: doc.profile === "ieee" ? 20 : 80 },
    indent: { left: doc.profile === "ieee" ? 360 : 567, hanging: doc.profile === "ieee" ? 360 : 567 },
    children: runs(it, { size: doc.profile === "ieee" ? 16 : 20 }),
  }));
}

// ------------------------------------------------------------------------------------------------ blocs spéciaux
function frontTitle(text) {
  return new Paragraph({ style: "FrontTitle", pageBreakBefore: true, children: plain(text) });
}

function cover() {
  const m = doc.meta;
  const out = [];
  if (m.logo) {
    out.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 600 },
      children: [new ImageRun({ type: "jpg", data: fs.readFileSync(m.logo.path),
        transformation: { width: Math.round(3.4 * 96), height: Math.round(3.4 * 96 * m.logo.h_px / m.logo.w_px) },
        altText: { title: "logo", description: "EMSI", name: "logo" } })] }));
  }
  const c = (text, size, opts = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: opts.before || 0, after: opts.after || 120 },
    border: opts.rule ? { bottom: { style: BorderStyle.SINGLE, size: 12, color: P.color, space: 12 } } : undefined,
    children: plain(text, { size, bold: opts.bold, color: opts.color, italics: opts.italics, font: opts.font }) });
  out.push(c(m.kind, 26, { color: P.soft, after: 400, before: 400 }));
  out.push(c(m.title, 60, { bold: true, color: P.color, font: P.head, after: 200 }));
  out.push(c(m.subtitle, 28, { font: P.head, after: 300, rule: true }));
  out.push(c(m.fiche, 24, { italics: true, color: P.soft, before: 200, after: 1000 }));
  out.push(new Paragraph({ alignment: AlignmentType.LEFT, indent: { left: 1134 }, spacing: { after: 80 },
    children: plain(m.by_label, { bold: true, size: 24 }) }));
  for (const a of m.authors) {
    out.push(new Paragraph({ alignment: AlignmentType.LEFT, indent: { left: 1700 }, spacing: { after: 40 }, children: plain(a, { size: 24 }) }));
  }
  out.push(new Paragraph({ alignment: AlignmentType.LEFT, indent: { left: 1134 }, spacing: { before: 300, after: 80 },
    children: [...plain(m.sup_label, { bold: true, size: 24 }), ...plain(" " + m.supervisor, { size: 24 })] }));
  out.push(c(m.year, 24, { before: 1600, color: P.soft }));
  return out;
}

function titleBlock() {
  const m = doc.meta;
  const out = [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
    children: plain(m.title, { size: 48 }) })];
  out.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 }, children: plain(m.authors.join(", "), { size: 22 }) }));
  // L'espace avant le résumé est porté par la dernière ligne d'affiliation : le paragraphe vide qui suit porte le
  // saut de section continu, et Word n'en affiche pas l'espacement.
  m.affiliation.forEach((line, i) => {
    out.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: i === m.affiliation.length - 1 ? 280 : 0 },
      children: plain(line, { size: 20, italics: true }) }));
  });
  out.push(new Paragraph({ spacing: { after: 240 }, children: [] }));
  return out;
}

// ------------------------------------------------------------------------------------------------ sections
const sections = [];
let cur = null;
function newSection(kind) {
  cur = { kind, children: [] };
  sections.push(cur);
}
newSection(doc.profile === "ieee" ? "title" : "cover");
let afterSection = false;

for (const b of doc.blocks) {
  switch (b.t) {
    case "section": newSection(b.kind); break;
    case "cover": cur.children.push(...cover()); break;
    case "titleblock": cur.children.push(...titleBlock()); break;
    case "h": cur.children.push(heading(b)); break;
    case "p": cur.children.push(para(b)); break;
    case "list": cur.children.push(...list(b)); break;
    case "table": cur.children.push(...table(b)); break;
    case "img": cur.children.push(...figure(b)); break;
    case "eq": cur.children.push(equation(b)); break;
    case "refs": cur.children.push(...refs(b)); break;
    case "pagebreak": cur.children.push(new Paragraph({ pageBreakBefore: true, children: [] })); break;
    case "toc":
      cur.children.push(frontTitle(b.title));
      cur.children.push(new TableOfContents(b.title, { hyperlink: true, headingStyleRange: "1-3" }));
      break;
    case "lof":
    case "lot":
      cur.children.push(frontTitle(b.title));
      cur.children.push(new TableOfContents(b.title, { hyperlink: true, captionLabelIncludingNumbers: b.label }));
      break;
    default: throw new Error("bloc inconnu : " + b.t);
  }
}

function headerFor(kind) {
  if (doc.profile !== "report" || kind !== "main") return undefined;
  return { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
    border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "9DBFA5", space: 4 } },
    children: plain(doc.meta.running, { size: 16, color: P.soft, italics: true }) })] }) };
}
function footerFor(kind) {
  if (doc.profile !== "report" || kind === "cover") return undefined;
  return { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
    children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: P.soft })] })] }) };
}

const docSections = sections.filter((s) => s.children.length).map((s, k) => {
  const cols = doc.profile === "ieee" ? (s.kind === "cols2" ? 2 : 1) : 1;
  const props = {
    page: { size: A4, margin: P.margin,
      pageNumbers: s.kind === "front" ? { start: 1, formatType: NumberFormat.LOWER_ROMAN }
        : s.kind === "main" ? { start: 1, formatType: NumberFormat.DECIMAL } : undefined },
    column: cols === 2 ? { count: 2, space: P.colSpace, equalWidth: true } : undefined,
  };
  if (doc.profile === "ieee" && k > 0) props.type = SectionType.CONTINUOUS;
  return { properties: props, headers: headerFor(s.kind), footers: footerFor(s.kind), children: s.children };
});

const headingRun = (size, extra = {}) => ({ font: P.head, size, color: P.color, ...extra });
const styles = doc.profile === "report" ? {
  default: { document: { run: { font: P.font, size: P.size, color: P.ink } } },
  paragraphStyles: [
    { id: "Normal", name: "Normal", run: { font: P.font, size: P.size },
      paragraph: { spacing: { after: P.after, line: P.lineSpacing } } },
    { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: headingRun(36, { bold: true }),
      paragraph: { pageBreakBefore: true, keepNext: true, keepLines: true, spacing: { before: 0, after: 360 },
        border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: P.color, space: 6 } }, outlineLevel: 0 } },
    { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: headingRun(28, { bold: true }), paragraph: { keepNext: true, keepLines: true, spacing: { before: 320, after: 140 }, outlineLevel: 1 } },
    { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: headingRun(24, { bold: true, color: "333333" }), paragraph: { keepNext: true, keepLines: true, spacing: { before: 240, after: 100 }, outlineLevel: 2 } },
    { id: "Caption", name: "Caption", basedOn: "Normal", next: "Normal", run: { size: P.captionSize, color: "333333" },
      paragraph: { spacing: { before: 60, after: 200 } } },
    { id: "FrontTitle", name: "Front Title", basedOn: "Normal", next: "Normal",
      run: headingRun(36, { bold: true }), paragraph: { spacing: { before: 0, after: 360 },
        border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: P.color, space: 6 } } } },
  ],
} : {
  default: { document: { run: { font: P.font, size: P.size } } },
  paragraphStyles: [
    { id: "Normal", name: "Normal", run: { font: P.font, size: P.size },
      paragraph: { spacing: { after: 0, line: P.lineSpacing }, indent: { firstLine: P.indent } } },
    { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: P.font, size: 20, smallCaps: true },
      paragraph: { alignment: AlignmentType.CENTER, keepNext: true, keepLines: true, spacing: { before: 200, after: 100 }, indent: { firstLine: 0 }, outlineLevel: 0 } },
    { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: P.font, size: 20, italics: true },
      paragraph: { keepNext: true, keepLines: true, spacing: { before: 120, after: 60 }, indent: { firstLine: 0 }, outlineLevel: 1 } },
    { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: P.font, size: 20, italics: true },
      paragraph: { keepNext: true, spacing: { before: 60, after: 0 }, indent: { firstLine: P.indent }, outlineLevel: 2 } },
    { id: "Caption", name: "Caption", basedOn: "Normal", next: "Normal", run: { size: P.captionSize },
      paragraph: { indent: { firstLine: 0 } } },
    { id: "FrontTitle", name: "Front Title", basedOn: "Normal", next: "Normal", run: { size: 20, bold: true } },
  ],
};

const numbering = { config: [
  { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: doc.profile === "ieee" ? 300 : 567, hanging: doc.profile === "ieee" ? 200 : 283 } } } }] },
  { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: doc.profile === "ieee" ? 300 : 567, hanging: doc.profile === "ieee" ? 240 : 340 } } } }] },
] };

const out = new Document({
  creator: doc.meta.creator, title: doc.meta.title, description: doc.meta.subtitle || "",
  styles, numbering, sections: docSections,
});
Packer.toBuffer(out)
  .then((buf) => { fs.writeFileSync(outPath, buf); console.log("écrit : " + outPath); })
  .catch((e) => { console.error(e); process.exit(1); });
