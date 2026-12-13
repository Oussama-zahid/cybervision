// Présentation de soutenance : JSON produit par scripts/27_build_slides.py (textes et chiffres déjà lus dans
// results/) -> report/soutenance.pptx. Gabarits « CONTENU » (clair) et « SOMBRE », thème aux couleurs du rapport.
// Usage : node build_deck.js deck.json sortie.pptx
"use strict";
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const JSZip = require(require.resolve("jszip", { paths: [path.dirname(require.resolve("pptxgenjs"))] }));

const [, , jsonPath, outPath] = process.argv;
const deck = JSON.parse(fs.readFileSync(jsonPath, "utf8"));

const COL = {
  ink: "1B1F1D", dark: "0F3B24", dark2: "185232", green: "1E7B3C", light: "7FB77E", pale: "CFE6D5", tint: "EEF5F0",
  orange: "D9731A", orangeTint: "FCEFE3", red: "B03A2E", gray: "5F6E66", grid: "E1E7E3", white: "FFFFFF",
};
const HEAD = "Cambria", BODY = "Calibri", MONO = "Courier New";
const W = 13.333, MX = 0.6, CW = W - 2 * MX, Y0 = 1.45, Y1 = 6.75;
const LOGO = path.join(deck.root, deck.logo), LOGO_AR = deck.logo_size[0] / deck.logo_size[1];

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.author = "ZAHID Oussama, ZITOUNI Ayoub, KELLAL Saad";
pres.title = "CyberVision Gen — Soutenance";
pres.subject = "Fiche 11 — WGAN-GP conditionnel sur CIC-IDS2017";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

pres.defineSlideMaster({
  title: "CONTENU",
  background: { color: COL.white },
  objects: [
    { image: { path: LOGO, x: MX, y: 6.98, h: 0.3, w: 0.3 * LOGO_AR, altText: "Logo EMSI" } },
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.38, w: CW, h: 0.85, fontFace: HEAD,
      fontSize: 28, bold: true, color: COL.dark, valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: W - MX - 0.6, y: 6.98, w: 0.6, h: 0.3, fontFace: BODY, fontSize: 11, color: COL.gray, align: "right" },
});
pres.defineSlideMaster({ title: "SOMBRE", background: { color: COL.dark }, objects: [] });

// ------------------------------------------------------------------------------------------------ outils
function rich(text, base = {}) {
  // **gras**, ~indice~
  const out = [], re = /\*\*(.+?)\*\*|~([^~]+)~/g;
  let pos = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > pos) out.push({ text: text.slice(pos, m.index), options: { ...base } });
    out.push(m[1] !== undefined ? { text: m[1], options: { ...base, bold: true } }
      : { text: m[2], options: { ...base, subscript: true } });
    pos = re.lastIndex;
  }
  if (pos < text.length || !out.length) out.push({ text: text.slice(pos), options: { ...base } });
  return out;
}

function listRuns(items, base, space = 8) {
  const runs = [];
  items.forEach((it, i) => {
    const r = rich(it, base);
    r[0].options = { ...r[0].options, bullet: { indent: 16 }, paraSpaceAfter: space };
    if (i < items.length - 1) r[r.length - 1].options.breakLine = true;
    runs.push(...r);
  });
  return runs;
}

function text(slide, t, opts) {
  slide.addText(typeof t === "string" ? rich(t) : t,
    { isTextBox: true, margin: 0, fontFace: BODY, color: COL.ink, valign: "top", ...opts });
}

function card(slide, x, y, w, h, fill = COL.tint, name = "carte") {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 },
    rectRadius: 0.12, objectName: name });
}

function dot(slide, x, y, d, label, fill = COL.green, size = 16, color = COL.white) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0 },
    objectName: "pastille" });
  text(slide, label, { x, y, w: d, h: d, align: "center", valign: "middle", fontSize: size, bold: true, color,
    fontFace: HEAD });
}

function chartOpts(extra) {
  return {
    catAxisLabelFontFace: BODY, valAxisLabelFontFace: BODY, dataLabelFontFace: BODY, titleFontFace: BODY,
    legendFontFace: BODY, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 11,
    titleFontSize: 14, legendFontSize: 12, catAxisLabelColor: "404040", valAxisLabelColor: COL.gray,
    dataLabelColor: "404040", titleColor: COL.dark, valGridLine: { color: COL.grid, size: 0.75 },
    catGridLine: { style: "none" }, catAxisLineShow: true, catAxisLineColor: "BFC8C3", valAxisLineShow: false,
    showTitle: true, showValue: true, dataLabelPosition: "outEnd", ...extra,
  };
}

function seriesColors(n) { return n === 1 ? [COL.green] : [COL.green, COL.light, COL.orange].slice(0, n); }

// PowerPoint writes chart numbers with the decimal separator of the Windows locale (a "." on an English
// system), while the rest of the deck is in French. To get "0,553" on every machine, the values are
// multiplied by 10^d (d = decimals of the format) and the comma becomes a literal character of the format.
// The labels shown are exactly the values of the results files.
function frFmt(fmt) {
  const d = ((fmt.split(";")[0].split(".")[1]) || "").replace(/[^0#]/g, "").length;
  return { k: 10 ** d, code: fmt.replaceAll(".", String.raw`\,`) };
}
const scale = (v, k) => (v === undefined ? undefined : Number((v * k).toFixed(6)));

function addChart(slide, c, box) {
  const f = frFmt(c.fmt || "0.000");
  const data = c.series.map((s) => ({ name: s.name, labels: c.cats, values: s.values.map((v) => scale(v, f.k)) }));
  const opts = chartOpts({
    ...box, title: c.title, barDir: c.type === "bar" ? "bar" : "col", chartColors: seriesColors(data.length),
    showLegend: data.length > 1, legendPos: "b", dataLabelFormatCode: f.code, valAxisLabelFormatCode: f.code,
    catAxisOrientation: c.type === "bar" ? "maxMin" : "minMax", barGapWidthPct: 60,
  });
  if (c.min !== undefined) opts.valAxisMinVal = scale(c.min, f.k);
  if (c.max !== undefined) opts.valAxisMaxVal = scale(c.max, f.k);
  if (c.unit !== undefined) opts.valAxisMajorUnit = scale(c.unit, f.k);
  slide.addChart(pres.charts.BAR, data, opts);
}

function newSlide(d, master = "CONTENU") {
  const s = pres.addSlide({ masterName: master, sectionTitle: d.section });
  if (master === "CONTENU") s.addText(d.title, { placeholder: "title" });
  if (d.notes) s.addNotes(d.notes);
  return s;
}

function imageBox(size, maxW, maxH) {
  const ar = size[0] / size[1];
  let w = maxW, h = w / ar;
  if (h > maxH) { h = maxH; w = h * ar; }
  return { w, h };
}

// ------------------------------------------------------------------------------------------------ diapositives
const R = {
  title(d) {
    const s = newSlide(d, "SOMBRE");
    card(s, MX, 0.55, 3.7, 1.0, COL.white, "cadre du logo");
    s.addImage({ path: LOGO, x: MX + 0.22, y: 0.55 + 0.17, h: 0.66, w: 0.66 * LOGO_AR, altText: "Logo EMSI" });
    text(s, d.kicker, { x: MX, y: 2.05, w: CW, h: 0.4, fontSize: 16, color: COL.pale });
    text(s, d.title, { x: MX, y: 2.5, w: CW, h: 1.15, fontSize: 60, bold: true, color: COL.white, fontFace: HEAD });
    text(s, d.subtitle, { x: MX, y: 3.7, w: 9.6, h: 1.0, fontSize: 24, color: COL.pale, fontFace: HEAD });
    text(s, [{ text: "Réalisé par  ", options: { color: COL.pale, fontSize: 15 } },
      { text: d.members.join("  ·  "), options: { color: COL.white, fontSize: 20, bold: true } }],
      { x: MX, y: 5.25, w: CW, h: 0.45 });
    text(s, d.supervisor, { x: MX, y: 5.8, w: CW, h: 0.45, fontSize: 18, color: COL.white });
    text(s, d.year, { x: MX, y: 6.5, w: CW, h: 0.4, fontSize: 14, color: COL.pale });
  },

  agenda(d) {
    const s = newSlide(d);
    const w = (CW - 2 * 0.35) / 3, h = 2.35;
    d.items.forEach((it, i) => {
      const x = MX + (i % 3) * (w + 0.35), y = 1.6 + Math.floor(i / 3) * (h + 0.35);
      card(s, x, y, w, h, COL.tint, `partie ${i + 1}`);
      text(s, String(i + 1).padStart(2, "0"), { x: x + 0.35, y: y + 0.3, w: 1.5, h: 0.8, fontSize: 40, bold: true,
        color: COL.green, fontFace: HEAD });
      text(s, it, { x: x + 0.35, y: y + 1.2, w: w - 0.7, h: 0.95, fontSize: 20, bold: true, color: COL.dark });
    });
  },

  context(d) {
    const s = newSlide(d);
    const c = d.chart;
    s.addChart(pres.charts.BAR, [{ name: "Flux", labels: c.labels, values: c.values }], chartOpts({
      x: MX, y: Y0, w: 7.4, h: Y1 - Y0, title: c.title, barDir: "bar", chartColors: [COL.green], showLegend: false,
      valAxisLogScaleBase: 10, valAxisMinVal: 1, valAxisMaxVal: 100000000, catAxisOrientation: "maxMin",
      valAxisHidden: true, valGridLine: { style: "none" },
      // French thousands (a space), whatever the Windows locale: the space is a literal of the format
      dataLabelFormatCode: "[>=1000000]# ### ##0;[>=1000]# ##0;0", barGapWidthPct: 45, catAxisLabelFontSize: 11,
      dataLabelFontSize: 10,
    }));
    statColumn(s, d.stats, 8.35);
  },

  questions(d) {
    const s = newSlide(d);
    const w = (CW - 0.35) / 2, h = 1.95;
    d.cards.forEach((c, i) => {
      const x = MX + (i % 2) * (w + 0.35), y = Y0 + Math.floor(i / 2) * (h + 0.3);
      card(s, x, y, w, h, COL.tint, c.tag);
      dot(s, x + 0.3, y + 0.3, 0.8, c.tag, COL.green, 18);
      text(s, c.head, { x: x + 1.35, y: y + 0.3, w: w - 1.65, h: 0.45, fontSize: 20, bold: true, color: COL.dark });
      text(s, c.text, { x: x + 1.35, y: y + 0.82, w: w - 1.65, h: 1.0, fontSize: 15 });
    });
    text(s, d.footer, { x: MX, y: 6.0, w: CW, h: 0.65, fontSize: 15, color: COL.gray, valign: "middle" });
  },

  sota(d) {
    const s = newSlide(d);
    const n = d.cards.length, gap = 0.22, w = (CW - (n - 1) * gap) / n, h = Y1 - Y0;
    d.cards.forEach((c, i) => {
      const x = MX + i * (w + gap), y = Y0;
      card(s, x, y, w, h, COL.tint, c.head);
      text(s, c.head, { x: x + 0.2, y: y + 0.25, w: w - 0.4, h: 0.75, fontSize: 20, bold: true, color: COL.green,
        fontFace: HEAD, valign: "bottom" });
      text(s, c.who, { x: x + 0.2, y: y + 1.08, w: w - 0.4, h: 0.55, fontSize: 12, italic: true, color: COL.gray });
      text(s, "IDÉE", { x: x + 0.2, y: y + 1.75, w: w - 0.4, h: 0.3, fontSize: 11, bold: true, color: COL.gray,
        charSpacing: 1 });
      text(s, c.idea, { x: x + 0.2, y: y + 2.05, w: w - 0.4, h: 1.35, fontSize: 14 });
      card(s, x + 0.12, y + 3.45, w - 0.24, h - 3.57, COL.white, "repris");
      text(s, "DANS NOTRE PROJET", { x: x + 0.27, y: y + 3.6, w: w - 0.54, h: 0.3, fontSize: 11, bold: true,
        color: COL.green, charSpacing: 1 });
      text(s, c.take, { x: x + 0.27, y: y + 3.92, w: w - 0.54, h: 1.2, fontSize: 14, bold: true, color: COL.dark });
    });
  },

  image_points(d) {
    const s = newSlide(d);
    const maxW = 7.75, maxH = Y1 - Y0, b = imageBox(d.size, maxW, maxH);
    s.addImage({ path: path.join(deck.root, d.image), x: MX + (maxW - b.w) / 2, y: Y0 + (maxH - b.h) / 2, w: b.w, h: b.h,
      altText: d.title });
    const x = MX + maxW + 0.35, w = W - MX - x, gap = 0.25, h = (maxH - 2 * gap) / d.points.length;
    d.points.forEach((p, i) => {
      const y = Y0 + i * (h + gap);
      card(s, x, y, w, h, COL.tint, p.head);
      let tx = x + 0.25;
      if (p.tag) { dot(s, x + 0.22, y + 0.22, 0.62, p.tag, COL.green, 20); tx = x + 1.0; }
      text(s, p.head, { x: tx, y: y + 0.2, w: x + w - 0.2 - tx, h: 0.62, fontSize: 17, bold: true, color: COL.dark,
        valign: "middle" });
      text(s, p.text, { x: x + 0.25, y: y + 0.85, w: w - 0.45, h: h - 0.95, fontSize: 14 });
    });
  },

  stats4(d) {
    const s = newSlide(d);
    const bottom = d.footer ? 6.0 : Y1, w = (CW - 0.35) / 2, h = (bottom - Y0 - 0.3) / 2;
    d.stats.forEach((st, i) => {
      const x = MX + (i % 2) * (w + 0.35), y = Y0 + Math.floor(i / 2) * (h + 0.3);
      card(s, x, y, w, h, COL.tint, `chiffre ${i + 1}`);
      text(s, st.value, { x: x + 0.4, y: y + 0.25, w: w - 0.8, h: 0.85, fontSize: st.value.length > 14 ? 30 : 40,
        bold: true, color: COL.green,
        fontFace: HEAD, valign: "middle" });
      text(s, st.label, { x: x + 0.4, y: y + 1.15, w: w - 0.8, h: h - 1.3, fontSize: 15 });
    });
    if (d.footer) text(s, d.footer, { x: MX, y: 6.15, w: CW, h: 0.5, fontSize: 14, color: COL.gray, italic: true,
      valign: "middle" });
  },

  env_hp(d) {
    const s = newSlide(d);
    const lw = 5.55;
    card(s, MX, Y0, lw, Y1 - Y0, COL.tint, "matériel");
    text(s, d.left_head, { x: MX + 0.3, y: Y0 + 0.25, w: lw - 0.6, h: 0.45, fontSize: 20, bold: true, color: COL.green,
      fontFace: HEAD });
    text(s, listRuns(d.left, { fontSize: 14, color: COL.ink }, 10), { x: MX + 0.3, y: Y0 + 0.9, w: lw - 0.6,
      h: Y1 - Y0 - 1.1 });
    const tx = MX + lw + 0.35, tw = W - MX - tx;
    const head = d.table.header.map((h) => ({ text: h, options: { bold: true, color: COL.white, fill: { color: COL.green },
      fontSize: 13 } }));
    const rows = d.table.rows.map((r, i) => r.map((c, j) => ({ text: rich(c, { fontSize: 13, color: COL.ink, bold: j === 0 }),
      options: { fill: { color: i % 2 ? COL.white : COL.tint } } })));
    s.addTable([head, ...rows], { x: tx, y: Y0, w: tw, colW: [tw * 0.47, tw * 0.53], fontFace: BODY, fontSize: 13,
      margin: [0.05, 0.1, 0.05, 0.1], valign: "middle", border: { type: "none" }, rowH: 0.42 });
  },

  protocol(d) {
    const s = newSlide(d);
    const rh = 0.88, gap = 0.17;
    d.rows.forEach((r, i) => {
      const y = Y0 + i * (rh + gap);
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y, w: 2.4, h: rh, fill: { color: COL.green },
        line: { color: COL.green, width: 0 }, rectRadius: 0.12, objectName: r.head });
      text(s, r.head, { x: MX, y, w: 2.4, h: rh, fontSize: 19, bold: true, color: COL.white, align: "center",
        valign: "middle" });
      card(s, MX + 2.55, y, CW - 2.55, rh, COL.tint, `${r.head} : détail`);
      text(s, r.text, { x: MX + 2.8, y, w: CW - 3.0, h: rh, fontSize: 15, valign: "middle" });
    });
    const y = Y0 + 4 * (rh + gap) + 0.1;
    card(s, MX, y, CW, Y1 - y, COL.orangeTint, "règle du test");
    dot(s, MX + 0.3, y + (Y1 - y - 0.62) / 2, 0.62, "!", COL.orange, 22);
    text(s, d.callout, { x: MX + 1.15, y, w: CW - 1.4, h: Y1 - y, fontSize: 18, bold: true, color: COL.dark,
      valign: "middle" });
  },

  chart_two(d) {
    const s = newSlide(d);
    const all = d.charts.flatMap((c) => c.series.flatMap((x) => x.values));
    const lo = Math.floor((Math.min(0, ...all) - 0.006) * 100) / 100, hi = Math.ceil((Math.max(...all) + 0.006) * 100) / 100;
    const w = (CW - 0.4) / 2, h = 4.45, f = frFmt("+0.000;−0.000;0.000");
    d.charts.forEach((c, i) => {
      const data = c.series.map((x) => ({ name: x.name, labels: c.cats, values: x.values.map((v) => scale(v, f.k)) }));
      s.addChart(pres.charts.BAR, data, chartOpts({
        x: MX + i * (w + 0.4), y: Y0, w, h, title: c.title, titleFontSize: 18, barDir: "col",
        chartColors: seriesColors(2), showLegend: true, legendPos: "b", valAxisMinVal: scale(lo, f.k),
        valAxisMaxVal: scale(hi, f.k), valAxisMajorUnit: scale(0.02, f.k), dataLabelFormatCode: f.code,
        valAxisLabelFormatCode: f.code,
        barGapWidthPct: 70, catAxisLabelFontSize: 14,
      }));
    });
    text(s, d.caption, { x: MX, y: Y0 + h + 0.2, w: CW, h: Y1 - Y0 - h - 0.2, fontSize: 13, color: COL.gray });
  },

  chart_stats(d) {
    const s = newSlide(d);
    addChart(s, d.chart, { x: MX, y: Y0, w: 7.45, h: Y1 - Y0 });
    statColumn(s, d.stats, 8.4);
  },

  columns3(d) {
    const s = newSlide(d);
    const w = (CW - 2 * 0.3) / 3, fills = [COL.green, COL.red, COL.orange];
    d.columns.forEach((c, i) => {
      const x = MX + i * (w + 0.3);
      card(s, x, Y0, w, Y1 - Y0, COL.tint, c.head);
      dot(s, x + 0.3, Y0 + 0.3, 0.7, c.tag, fills[i], 26);
      text(s, c.head, { x: x + 1.2, y: Y0 + 0.3, w: w - 1.4, h: 0.7, fontSize: 22, bold: true, color: COL.dark,
        valign: "middle", fontFace: HEAD });
      text(s, listRuns(c.items, { fontSize: 16, color: COL.ink }, 12), { x: x + 0.3, y: Y0 + 1.35, w: w - 0.55,
        h: Y1 - Y0 - 1.6 });
    });
  },

  demo(d) {
    const s = newSlide(d);
    const n = d.steps.length, d0 = 0.9, x0 = MX + 0.95, x1 = W - MX - 0.95, cy = 2.05;
    s.addShape(pres.shapes.LINE, { x: x0, y: cy + d0 / 2, w: x1 - x0, h: 0, line: { color: COL.pale, width: 3 },
      objectName: "frise" });
    d.steps.forEach((st, i) => {
      const cx = x0 + (i * (x1 - x0)) / (n - 1);
      dot(s, cx - d0 / 2, cy, d0, String(i + 1), COL.green, 24);
      text(s, st.head, { x: cx - 0.98, y: cy + 1.1, w: 1.96, h: 0.4, fontSize: 17, bold: true, color: COL.dark,
        align: "center" });
      text(s, st.text, { x: cx - 0.98, y: cy + 1.55, w: 1.96, h: 1.1, fontSize: 14, align: "center" });
    });
    text(s, "Commande, dans le terminal de VS Code (Entrée entre les étapes)", { x: MX, y: 5.0, w: CW, h: 0.35,
      fontSize: 13, color: COL.gray });
    card(s, MX, 5.4, CW, 1.05, COL.dark, "commande");
    text(s, "> " + d.command, { x: MX + 0.4, y: 5.4, w: CW - 0.8, h: 1.05, fontSize: 22, color: COL.white,
      fontFace: MONO, valign: "middle" });
  },

  conclusion(d) {
    const s = newSlide(d, "SOMBRE");
    text(s, d.title, { x: MX, y: 0.45, w: CW, h: 0.85, fontSize: 34, bold: true, color: COL.white, fontFace: HEAD,
      valign: "middle" });
    const w = (CW - 0.35) / 2;
    [[d.left_head, d.left], [d.right_head, d.right]].forEach(([head, items], i) => {
      const x = MX + i * (w + 0.35);
      card(s, x, Y0 + 0.1, w, Y1 - Y0 - 0.1, COL.dark2, head);
      text(s, head, { x: x + 0.4, y: Y0 + 0.4, w: w - 0.8, h: 0.5, fontSize: 22, bold: true, color: COL.light,
        fontFace: HEAD });
      items.forEach((it, j) => {
        const y = Y0 + 1.2 + j * 1.6;
        dot(s, x + 0.4, y, 0.55, String(j + 1), COL.light, 18, COL.dark);
        text(s, it, { x: x + 1.2, y: y - 0.05, w: w - 1.6, h: 1.4, fontSize: 17, color: COL.white });
      });
    });
  },

  team(d) {
    const s = newSlide(d);
    const w = (CW - 2 * 0.3) / 3;
    d.members.forEach((m, i) => {
      const x = MX + i * (w + 0.3);
      card(s, x, Y0, w, Y1 - Y0, COL.tint, m.name);
      const initials = m.name.split(" ").map((p) => p[0]).join("");
      dot(s, x + 0.3, Y0 + 0.3, 0.95, initials, COL.green, 20);
      text(s, m.name, { x: x + 1.45, y: Y0 + 0.3, w: w - 1.6, h: 0.5, fontSize: 19, bold: true, color: COL.dark });
      text(s, m.role, { x: x + 1.45, y: Y0 + 0.8, w: w - 1.6, h: 0.45, fontSize: 15, color: COL.green, bold: true });
      text(s, listRuns(m.items, { fontSize: 15, color: COL.ink }, 12), { x: x + 0.3, y: Y0 + 1.6, w: w - 0.55,
        h: Y1 - Y0 - 1.8 });
    });
  },

  end(d) {
    const s = newSlide(d, "SOMBRE");
    text(s, d.title, { x: MX, y: 2.0, w: CW, h: 1.0, fontSize: 46, bold: true, color: COL.white, fontFace: HEAD,
      align: "center", valign: "middle" });
    text(s, d.subtitle, { x: MX, y: 3.05, w: CW, h: 0.7, fontSize: 30, color: COL.light, fontFace: HEAD, align: "center",
      valign: "middle" });
    text(s, d.members, { x: MX, y: 4.3, w: CW, h: 0.5, fontSize: 18, color: COL.white, align: "center" });
    const lw = 3.7;
    card(s, (W - lw) / 2, 5.4, lw, 1.0, COL.white, "cadre du logo");
    s.addImage({ path: LOGO, x: (W - 0.66 * LOGO_AR) / 2, y: 5.57, h: 0.66, w: 0.66 * LOGO_AR, altText: "Logo EMSI" });
  },

  refs(d) {
    const s = newSlide(d);
    const half = Math.ceil(d.items.length / 2), w = (CW - 0.4) / 2;
    [d.items.slice(0, half), d.items.slice(half)].forEach((items, i) => {
      const runs = items.map((it, j) => ({ text: it, options: { breakLine: j < items.length - 1, paraSpaceAfter: 8 } }));
      text(s, runs, { x: MX + i * (w + 0.4), y: Y0, w, h: Y1 - Y0, fontSize: 12, color: COL.ink });
    });
  },
};

function statColumn(s, stats, x) {
  const w = W - MX - x, gap = 0.25, h = (Y1 - Y0 - (stats.length - 1) * gap) / stats.length;
  stats.forEach((st, i) => {
    const y = Y0 + i * (h + gap);
    card(s, x, y, w, h, COL.tint, `chiffre ${i + 1}`);
    text(s, st.value, { x: x + 0.3, y: y + 0.15, w: w - 0.6, h: 0.65, fontSize: 30, bold: true, color: COL.green,
      fontFace: HEAD, valign: "middle" });
    text(s, st.label, { x: x + 0.3, y: y + 0.82, w: w - 0.6, h: h - 0.92, fontSize: 13 });
  });
}

// ------------------------------------------------------------------------------------------------ thème
async function patchTheme(file) {
  // pptxgenjs écrit la palette d'Office : on la remplace par celle du rapport (proposée dans PowerPoint).
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  const p = "ppt/theme/theme1.xml";
  const c = (n, v) => `<a:${n}><a:srgbClr val="${v}"/></a:${n}>`;
  const scheme = `<a:clrScheme name="CyberVision">${c("dk1", COL.ink)}${c("lt1", COL.white)}${c("dk2", COL.dark)}`
    + `${c("lt2", COL.tint)}${c("accent1", COL.green)}${c("accent2", COL.orange)}${c("accent3", COL.light)}`
    + `${c("accent4", COL.dark2)}${c("accent5", COL.gray)}${c("accent6", COL.red)}${c("hlink", COL.green)}`
    + `${c("folHlink", COL.dark)}</a:clrScheme>`;
  const xml = (await zip.file(p).async("string")).replace(/<a:clrScheme[\s\S]*?<\/a:clrScheme>/, scheme);
  zip.file(p, xml);
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

(async () => {
  let section = null;
  for (const d of deck.slides) {
    if (d.section && d.section !== section) { pres.addSection({ title: d.section }); section = d.section; }
    d.section = section;
    if (!R[d.kind]) throw new Error(`type de diapositive inconnu : ${d.kind}`);
    R[d.kind](d);
  }
  await pres.writeFile({ fileName: outPath });
  await patchTheme(outPath);
  console.log(`écrit : ${outPath}`);
})().catch((e) => { console.error(e); process.exit(1); });
