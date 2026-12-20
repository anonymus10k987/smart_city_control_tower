// Build the Word report from blocks.json (made by tex2blocks.py).
// Usage: node report/word/build_docx.js  ->  report/Project_report_692e1f34.docx
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType,
  WidthType, BorderStyle, ShadingType, Footer, PageNumber, LevelFormat, VerticalAlign, TableLayoutType,
} = require("docx");

const HERE = __dirname;
const OUT = path.join(HERE, "..", "Project_report_692e1f34.docx");
const blocks = JSON.parse(fs.readFileSync(path.join(HERE, "blocks.json"), "utf8"));

const BLUE = "1F4E9C";
const FONT = "Times New Roman";
const MONO = "Courier New";
const STAMP = "Amna Siddiqui (503743) | Faiza Ilyas (506156) | M. Abdullah (505231)";
const PAGE_W = 11906, PAGE_H = 16838, MARGIN = 1080, SIDE = 965;   // A4; 0.75 in top/bottom, 17 mm sides (IEEE A4)
const CONTENT = PAGE_W - 2 * SIDE;
const PX_PER_DXA = 96 / 1440;

// ---------------------------------------------------------------- runs
function runs(rs, opt = {}) {
  const size = opt.size || 20;                                  // half-points
  return rs.map((r) => new TextRun({
    text: r.t,
    font: r.code ? MONO : FONT,
    size: r.code ? Math.round(size * 0.9) : size,
    bold: !!(r.b || opt.bold),
    italics: !!(r.i || opt.italics),
    subScript: !!r.sub,
    superScript: !!r.sup,
    color: opt.color,
    smallCaps: !!opt.smallCaps,
  }));
}

function para(children, o = {}) {
  return new Paragraph({ children, ...o });
}

function stampPara() {
  return para([new TextRun({ text: STAMP, font: FONT, size: 14, color: BLUE })],
    { alignment: AlignmentType.CENTER, spacing: { before: 40, after: 160 } });
}

// ---------------------------------------------------------------- tables
const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const GRID = { top: thin, bottom: thin, left: thin, right: thin };
const NOBORDER = { top: none, bottom: none, left: none, right: none, insideHorizontal: none, insideVertical: none };

function parseSpec(spec) {
  const s = spec.replace(/@\{\}/g, "").replace(/>\{[^}]*\}/g, "").replace(/\|/g, "");
  const cols = [];
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (c === "p") {
      const j = s.indexOf("}", i);
      cols.push({ align: "l", fixed: parseFloat(s.slice(i + 2, j)) });   // cm
      i = j;
    } else if ("lrc".includes(c)) cols.push({ align: c });
  }
  return cols;
}

function textLen(rs) {
  return rs.reduce((a, r) => a + r.t.length, 0);
}

function prepTable(t) {
  const rename = { PublicEve: "Event", Roadworks: "Roadw.", Weather: "Weather" };
  if (t.label === "tab:cong" && t.header) t.header = t.header.map((c) => [{ ...c[0], t: rename[textOf(c)] || textOf(c) }]);
  const n = (t.header || t.rows[0]).length;
  const drop = [];
  for (let k = 0; k < n; k++) if (t.rows.every((r) => ["-", ""].includes(textOf(r[k] || []).trim()))) drop.push(k);
  if (drop.length) {
    const keep = (row) => row.filter((_, k) => !drop.includes(k));
    if (t.header) t.header = keep(t.header);
    t.rows = t.rows.map(keep);
    const sp = parseSpec(t.spec);
    t.specCols = keep(sp);
  }
  return t;
}

function buildTable(t, maxWidth) {
  prepTable(t);
  const ncol = (t.header || t.rows[0]).length;
  let spec = t.specCols || parseSpec(t.spec);
  // the wide congestion table was set as two halves for LaTeX; keep every column
  while (spec.length < ncol) spec.push({ align: "r" });
  spec = spec.slice(0, ncol);
  const size = t.small ? 15 : 17;                              // 7.5 pt / 8.5 pt
  const charW = size * 5.4;                                     // DXA per character (Times, a little bold)
  const pad = 180;
  const all = (t.header ? [t.header] : []).concat(t.rows);
  const longestWord = (rs) => Math.max(0, ...textOf(rs).split(/\s+/).map((w) => w.length));
  const natural = spec.map((c, k) => (c.fixed ? Math.round(c.fixed * 567)
    : Math.max(...all.map((r) => textLen(r[k] || []))) * charW + pad));
  const minW = spec.map((c, k) => Math.max(...all.map((r) => longestWord(r[k] || []))) * charW * 1.08 + pad);
  let widths = natural.map((w, k) => Math.max(w, minW[k]));
  let total = widths.reduce((a, b) => a + b, 0);
  if (total > maxWidth) {
    const base = minW.reduce((a, b) => a + b, 0);
    if (base >= maxWidth) {
      widths = minW.map((w) => w * maxWidth / base);
    } else {
      const extra = widths.map((w, k) => w - minW[k]);
      const ex = extra.reduce((a, b) => a + b, 0);
      widths = minW.map((w, k) => w + extra[k] * (maxWidth - base) / ex);
    }
  }
  widths = widths.map((w) => Math.max(Math.round(w), 300));
  total = widths.reduce((a, b) => a + b, 0);

  const align = (a) => (a === "r" ? AlignmentType.RIGHT : a === "c" ? AlignmentType.CENTER : AlignmentType.LEFT);
  const mkRow = (cells, header, keep) => new TableRow({
    tableHeader: header,
    cantSplit: true,
    children: cells.map((c, k) => new TableCell({
      width: { size: widths[k], type: WidthType.DXA },
      borders: GRID,
      shading: header ? { fill: "E7E6E6", type: ShadingType.CLEAR, color: "auto" } : undefined,
      margins: { top: 30, bottom: 30, left: 70, right: 70 },
      verticalAlign: VerticalAlign.CENTER,
      children: [para(runs(c, { size, bold: header }), {
        alignment: header ? AlignmentType.CENTER : align(spec[k].align),
        spacing: { before: 0, after: 0 },
        keepNext: keep,
      })],
    })),
  });
  const rows = [];
  // short tables stay in one piece; long ones may break across pages (header row repeats)
  const long = t.rows.length > 8;
  if (t.header) rows.push(mkRow(t.header, true, true));
  t.rows.forEach((r, k) => rows.push(mkRow(r, false, !long || k < 2 || k >= t.rows.length - 2)));
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: widths,
    layout: TableLayoutType.FIXED,
    alignment: AlignmentType.CENTER,
    rows,
  });
}

function tableCaption(t) {
  return [
    para([new TextRun({ text: `TABLE ${t.num}`, font: FONT, size: 16, color: BLUE, bold: true })],
      { alignment: AlignmentType.CENTER, spacing: { before: 160, after: 0 }, keepNext: true }),
    para(runs(t.caption, { size: 16, color: BLUE, smallCaps: true }),
      { alignment: AlignmentType.CENTER, spacing: { before: 0, after: 80 }, keepNext: true }),
  ];
}

function tableBlock(t) {
  return [...tableCaption(t), buildTable(t, CONTENT), stampPara()];
}

function tablePair(items) {
  const half = Math.floor((CONTENT - 300) / 2);
  const cell = (t) => new TableCell({
    width: { size: half, type: WidthType.DXA },
    borders: { top: none, bottom: none, left: none, right: none },
    children: [...tableCaption(t), buildTable(t, half - 100), stampPara()],
  });
  return [new Table({
    width: { size: CONTENT, type: WidthType.DXA },
    columnWidths: [half, CONTENT - half],
    borders: NOBORDER,
    rows: [new TableRow({ cantSplit: true, children: [cell(items[0]), new TableCell({
      width: { size: CONTENT - half, type: WidthType.DXA },
      borders: { top: none, bottom: none, left: none, right: none },
      children: [...tableCaption(items[1]), buildTable(items[1], half - 100), stampPara()],
    })] })],
  })];
}

// ---------------------------------------------------------------- figures
function image(it, widthDxa) {
  const wpx = Math.round(widthDxa * PX_PER_DXA);
  const hpx = Math.round(wpx * it.aspect);
  return new ImageRun({
    type: "png",
    data: fs.readFileSync(it.path),
    transformation: { width: wpx, height: hpx },
    altText: { title: `Figure ${it.num}`, description: textOf(it.caption), name: `fig${it.num}` },
  });
}

function textOf(rs) {
  return rs.map((r) => r.t).join("");
}

function figCaption(it) {
  return para([
    new TextRun({ text: `Fig. ${it.num}. `, font: FONT, size: 16, color: BLUE, bold: true }),
    ...runs(it.caption, { size: 16, color: BLUE }),
  ], { alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 } });
}

function figureBlock(b) {
  if (b.items.length === 1) {
    const it = b.items[0];
    return [para([image(it, CONTENT * Math.min(it.frac, 1))],
      { alignment: AlignmentType.CENTER, spacing: { before: 120, after: 0 }, keepNext: true }), figCaption(it)];
  }
  // side by side, scaled to the same height so the two pictures line up
  const gap = 300;
  const avail = (CONTENT - gap) * 0.97;
  let ws, cellW, tableW = CONTENT;
  if (b.items.every((it) => it.path.includes("ui_"))) {
    // screenshots: same size in every row, so a short row is not blown up
    ws = b.items.map((it) => Math.floor(CONTENT * it.frac));
    cellW = ws.map((w) => w + 140);
    tableW = cellW.reduce((a, c) => a + c, 0);
  } else {
    const h = avail / b.items.reduce((a, it) => a + 1 / it.aspect, 0);
    ws = b.items.map((it) => Math.floor(h / it.aspect));
    cellW = ws.map((w) => w + 120);
    cellW[cellW.length - 1] += CONTENT - cellW.reduce((a, c) => a + c, 0);
  }
  return [new Table({
    width: { size: tableW, type: WidthType.DXA },
    alignment: AlignmentType.CENTER,
    columnWidths: cellW,
    borders: NOBORDER,
    rows: [new TableRow({
      cantSplit: true,
      children: b.items.map((it, k) => new TableCell({
        width: { size: cellW[k], type: WidthType.DXA },
        borders: { top: none, bottom: none, left: none, right: none },
        verticalAlign: VerticalAlign.TOP,
        children: [para([image(it, ws[k])], { alignment: AlignmentType.CENTER, spacing: { before: 120, after: 0 } }),
          figCaption(it)],
      })),
    })],
  })];
}

// text on the left, code screenshot and its caption on the right
function codeFigBlock(b) {
  const it = b.item;
  const right = Math.round(CONTENT * 0.40);
  const left = CONTENT - right;
  const cellNo = { top: none, bottom: none, left: none, right: none };
  return [new Table({
    width: { size: CONTENT, type: WidthType.DXA },
    columnWidths: [left, right],
    borders: NOBORDER,
    rows: [new TableRow({ cantSplit: true, children: [
      new TableCell({ width: { size: left, type: WidthType.DXA }, borders: cellNo, margins: { left: 0, right: 160 },
        verticalAlign: VerticalAlign.CENTER,
        children: b.left.map((p) => para(runs(p.runs), { alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 245 }, spacing: { before: 0, after: 20 } })) }),
      new TableCell({ width: { size: right, type: WidthType.DXA }, borders: cellNo, margins: { left: 60, right: 0 },
        children: [para([image(it, right - 80)], { alignment: AlignmentType.CENTER, spacing: { before: 60, after: 0 } }), figCaption(it)] }),
    ] })],
  })];
}

// ---------------------------------------------------------------- algorithm
function algorithmBlock(b) {
  const rule = { style: BorderStyle.SINGLE, size: 8, color: "000000" };
  const children = [para([
    new TextRun({ text: `Algorithm ${b.num} `, font: FONT, size: 18, bold: true }),
    ...runs(b.caption, { size: 18 }),
  ], { spacing: { before: 40, after: 40 }, border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "000000", space: 2 } }, keepNext: true })];
  b.lines.forEach((l, k) => children.push(para([
    new TextRun({ text: `${k + 1}:`, font: FONT, size: 16 }),
    new TextRun({ text: "\t", font: FONT, size: 18 }),
    ...runs(l.runs, { size: 18 }),
  ], {
    spacing: { before: 0, after: 0 }, keepNext: k < b.lines.length - 1,
    indent: { left: 360 + l.indent * 300, hanging: 360 },
    tabStops: [{ type: "left", position: 360 + l.indent * 300 }],
  })));
  return [new Table({
    width: { size: CONTENT, type: WidthType.DXA },
    columnWidths: [CONTENT],
    borders: NOBORDER,
    rows: [new TableRow({ cantSplit: true, children: [new TableCell({
      width: { size: CONTENT, type: WidthType.DXA },
      borders: { top: rule, bottom: rule, left: none, right: none },
      margins: { top: 40, bottom: 60, left: 0, right: 0 },
      children,
    })] })],
  }), para([], { spacing: { before: 0, after: 120 } })];
}

// ---------------------------------------------------------------- document
const body = [];
for (const b of blocks) {
  switch (b.type) {
    case "title":
      body.push(para(runs(b.runs, { size: 44 }), { alignment: AlignmentType.CENTER, spacing: { before: 0, after: 240 } }));
      break;
    case "authors":
      b.lines.forEach((l, k) => body.push(para(runs(l, { size: k === 0 ? 22 : 20, italics: k > 0 }),
        { alignment: AlignmentType.CENTER, spacing: { before: 0, after: k === b.lines.length - 1 ? 240 : 0 } })));
      break;
    case "abstract":
      body.push(para([
        new TextRun({ text: "Abstract", font: FONT, size: 18, bold: true, italics: true }),
        new TextRun({ text: "—", font: FONT, size: 18, bold: true }),
        ...runs(b.runs, { size: 18, bold: true }),
      ], { alignment: AlignmentType.JUSTIFIED, spacing: { before: 0, after: 200 } }));
      break;
    case "h1":
      body.push(para([new TextRun({ text: b.text, font: FONT, size: 20, smallCaps: true, bold: true })], {
        alignment: AlignmentType.CENTER, spacing: { before: 240, after: 120 }, keepNext: true, keepLines: true,
        pageBreakBefore: !!b.newpage,
      }));
      break;
    case "h2":
      body.push(para([new TextRun({ text: b.text, font: FONT, size: 20, italics: true, bold: true })], {
        spacing: { before: 120, after: 60 }, keepNext: true, keepLines: true,
      }));
      break;
    case "p":
      body.push(para(runs(b.runs), {
        alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 245 }, spacing: { before: 0, after: 20, line: 240 },
      }));
      break;
    case "bullets":
      b.items.forEach((it) => body.push(para(runs(it), { numbering: { reference: "bullets", level: 0 }, spacing: { before: 0, after: 0 } })));
      break;
    case "table":
      body.push(...tableBlock(b));
      break;
    case "tablepair":
      body.push(...tablePair(b.items));
      break;
    case "figure":
      body.push(...figureBlock(b));
      break;
    case "codefig":
      body.push(...codeFigBlock(b));
      break;
    case "algorithm":
      body.push(...algorithmBlock(b));
      break;
    case "refs":
      b.items.forEach((r, k) => body.push(para([
        new TextRun({ text: `[${k + 1}]\t`, font: FONT, size: 16 }), ...runs(r, { size: 16 }),
      ], { indent: { left: 400, hanging: 400 }, tabStops: [{ type: "left", position: 400 }], spacing: { before: 0, after: 40 } })));
      break;
    default:
      throw new Error("unknown block " + b.type);
  }
}

const doc = new Document({
  creator: "Amna Siddiqui, Faiza Ilyas, M. Abdullah",
  title: textOf(blocks[0].runs),
  styles: { default: { document: { run: { font: FONT, size: 20 } } } },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 600, hanging: 300 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: PAGE_H }, margin: { top: MARGIN, bottom: MARGIN, left: SIDE, right: SIDE, footer: 500 } } },
    footers: { default: new Footer({ children: [para([
      new TextRun({ text: STAMP + "   –   ", font: FONT, size: 15, color: BLUE }),
      new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 15, color: BLUE }),
    ], { alignment: AlignmentType.CENTER })] }) },
    children: body,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log("wrote " + OUT);
});
