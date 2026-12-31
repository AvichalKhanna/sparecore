// exec-core's slide writer: a JSON spec on stdin -> a .pptx through PptxGenJS.
// {path, title, slides: [{title, bullets: [string | {text, level, ordered, plain}], text, code, table: [[...]], image, notes}]}
"use strict";
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const PALETTE = ["22A06B", "0EA5E9", "F59E0B", "8B5CF6", "EF4444", "14B8A6", "64748B"];

function readStdin() {
  return new Promise((resolve, reject) => {
    let data = "";
    process.stdin.setEncoding("utf8");
    process.stdin.on("data", (d) => (data += d));
    process.stdin.on("end", () => resolve(data));
    process.stdin.on("error", reject);
  });
}

// The default look: a dark title slide with a green accent, light content slides with an accent bar, a footer
// with the deck's name and the slide number, a dark closing slide. The viewer (app/preview.py) draws the same.
const T = {
  dark: "0F172A", dark2: "1E293B", accent: "22A06B", accent2: "86EFAC", ink: "0F172A", body: "334155",
  muted: "94A3B8", line: "E2E8F0", soft: "F8FAFC", zebra: "F1F5F9", font: "Segoe UI", head: "Segoe UI Semibold",
};
function kindOf(s, i, n) {
  if (s.layout) return String(s.layout);
  const empty = !bulletsOf(s).length && !s.code && !s.table && !s.image && !s.chart && !s.stats && !s.quote;
  if (i === 0) return "title";
  if (i === n - 1 && /^(thank|thanks|questions|q ?& ?a|the end|contact)/i.test(String(s.title || ""))) return "closing";
  if (empty && !s.text) return "section";
  return "content";
}
function bulletsOf(s) {
  let raw = s.bullets ?? s.points ?? s.items ?? [];
  if (typeof raw === "string") raw = raw.split(/\r?\n/).map((l) => l.replace(/^\s*(?:[-*\u2022]|\d+[.)])\s+/, "").trim()).filter(Boolean);
  else if (!Array.isArray(raw)) raw = [raw];
  return raw.map((b) => (typeof b === "string" ? { text: b } : b || {})).filter((b) => b.text !== undefined && b.text !== "");
}

(async () => {
  const spec = JSON.parse(await readStdin());
  const p = new pptxgen();
  p.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
  if (spec.title) p.title = spec.title;
  const W = 13.33, H = 7.5, X = 0.7, CW = W - 2 * X;
  const slides = spec.slides || [];
  const deckName = String(spec.title || (slides[0] && slides[0].title) || "");
  p.defineSlideMaster({
    title: "CONTENT", background: { color: "FFFFFF" },
    objects: [
      { rect: { x: 0, y: H - 0.5, w: W, h: 0.5, fill: { color: T.soft } } },
      { line: { x: 0, y: H - 0.5, w: W, h: 0, line: { color: T.line, width: 0.75 } } },
      { text: { text: deckName, options: { x: X, y: H - 0.47, w: 8, h: 0.44, fontSize: 10, color: T.muted, fontFace: T.font } } },
    ],
    slideNumber: { x: W - X - 0.6, y: H - 0.45, w: 0.6, h: 0.4, fontSize: 10, color: T.muted, fontFace: T.font, align: "right" },
  });
  slides.forEach((s0, i) => {
    const s = s0 || {};
    const kind = kindOf(s, i, slides.length);
    const bullets = bulletsOf(s);
    if (kind === "title" || kind === "closing" || kind === "section") {
      const sl = p.addSlide();
      sl.background = { color: T.dark };
      const cover = s.background || (kind === "title" ? s.image : null);
      if (cover && fs.existsSync(String(cover))) {
        sl.addImage({ path: String(cover), x: 0, y: 0, w: W, h: H, sizing: { type: "cover", w: W, h: H } });
        sl.addShape(p.ShapeType.rect, { x: 0, y: 0, w: W, h: H, fill: { color: T.dark, transparency: 28 }, line: { color: T.dark, transparency: 100 } });
      }
      // the accent: a bar at the left and two soft circles at the right
      sl.addShape(p.ShapeType.rect, { x: 0, y: 0, w: 0.22, h: H, fill: { color: T.accent }, line: { color: T.accent } });
      sl.addShape(p.ShapeType.ellipse, { x: W - 4.2, y: -1.6, w: 6, h: 6, fill: { color: T.accent, transparency: 86 }, line: { color: T.accent, transparency: 100 } });
      sl.addShape(p.ShapeType.ellipse, { x: W - 2.6, y: H - 2.9, w: 3.8, h: 3.8, fill: { color: T.accent2, transparency: 90 }, line: { color: T.accent2, transparency: 100 } });
      const sub = s.text || s.subtitle || (bullets[0] && bullets[0].text) || (kind === "title" ? spec.subtitle : "") || "";
      if (kind === "section")
        sl.addText(String(i + 1).padStart(2, "0"), { x: X + 0.2, y: 2.0, w: 3, h: 0.8, fontSize: 28, bold: true, color: T.accent, fontFace: T.head });
      sl.addText(String(s.title || spec.title || ""), {
        x: X + 0.2, y: kind === "title" ? 2.35 : 2.8, w: CW - 2.5, h: 1.6, fontSize: kind === "title" ? 44 : 38, bold: true,
        color: "FFFFFF", fontFace: T.head, valign: "bottom",
      });
      sl.addShape(p.ShapeType.rect, { x: X + 0.25, y: (kind === "title" ? 2.35 : 2.8) + 1.75, w: 1.2, h: 0.07, fill: { color: T.accent }, line: { color: T.accent } });
      if (sub) sl.addText(String(sub), { x: X + 0.2, y: (kind === "title" ? 2.35 : 2.8) + 1.95, w: CW - 3, h: 1.0, fontSize: 20, color: T.muted, fontFace: T.font, valign: "top" });
      const rest = kind === "title" ? bullets.slice(s.text || s.subtitle ? 0 : 1) : [];
      if (rest.length)
        sl.addText(rest.map((b) => String(b.text)).join("   \u00b7   "), { x: X + 0.2, y: H - 1.3, w: CW, h: 0.5, fontSize: 13, color: T.accent2, fontFace: T.font });
      if (s.notes) sl.addNotes(String(s.notes));
      return;
    }
    const sl = p.addSlide({ masterName: "CONTENT" });
    let y = 0.5;
    sl.addShape(p.ShapeType.rect, { x: X, y, w: 0.9, h: 0.08, fill: { color: T.accent }, line: { color: T.accent } });
    y += 0.2;
    if (s.title) {
      sl.addText(String(s.title), { x: X, y, w: CW, h: 0.9, fontSize: 30, bold: true, color: T.ink, fontFace: T.head, valign: "middle" });
      y += 1.15;
    }
    if (s.image && !fs.existsSync(String(s.image))) delete s.image;   // a missing image: the slide goes without it
    const wText = s.image || s.chart ? CW * 0.5 : CW;
    const hasTable = Array.isArray(s.table) && s.table.length;
    const bottom = H - 0.75;
    // big numbers: 2-4 cards in a row
    const stats = Array.isArray(s.stats) ? s.stats.filter((x) => x && (x.value !== undefined || x.label)) : [];
    if (stats.length) {
      const n = Math.min(stats.length, 4), gap = 0.3, cw = (CW - gap * (n - 1)) / n, ch = bullets.length ? 2.0 : 2.6;
      stats.slice(0, 4).forEach((x, k) => {
        const cx = X + k * (cw + gap);
        sl.addShape(p.ShapeType.roundRect, { x: cx, y, w: cw, h: ch, rectRadius: 0.12, fill: { color: T.soft }, line: { color: T.line, width: 0.75 } });
        sl.addShape(p.ShapeType.rect, { x: cx, y, w: cw, h: 0.07, fill: { color: PALETTE[k % PALETTE.length] }, line: { color: PALETTE[k % PALETTE.length] } });
        sl.addText(String(x.value ?? ""), { x: cx + 0.2, y: y + 0.25, w: cw - 0.4, h: ch * 0.5, fontSize: n > 3 ? 34 : 42, bold: true, color: PALETTE[k % PALETTE.length], fontFace: T.head, valign: "middle" });
        sl.addText(String(x.label ?? ""), { x: cx + 0.2, y: y + ch * 0.6, w: cw - 0.4, h: ch * 0.35, fontSize: 15, color: T.body, fontFace: T.font, valign: "top" });
      });
      y += ch + 0.3;
    }
    // a quote: large, with its author
    if (s.quote) {
      const q = typeof s.quote === "string" ? { text: s.quote } : s.quote;
      sl.addText("\u201C", { x: X - 0.1, y: y - 0.3, w: 1.2, h: 1.4, fontSize: 96, color: T.accent, fontFace: "Georgia", bold: true });
      sl.addText(String(q.text || ""), { x: X + 0.9, y, w: CW - 1.5, h: 2.6, fontSize: 28, italic: true, color: T.ink, fontFace: "Georgia", valign: "middle" });
      if (q.by) sl.addText("\u2014 " + String(q.by), { x: X + 0.9, y: y + 2.7, w: CW - 1.5, h: 0.5, fontSize: 16, color: T.muted, fontFace: T.font });
      y += 3.4;
    }
    if (bullets.length) {
      const h = hasTable ? 2.2 : s.code ? 2.3 : bottom - y - (s.text ? 1.0 : 0);
      const runs = (list) => list.map((b) => ({
        text: String(b.text),
        options: { bullet: b.plain ? false : b.ordered ? { type: "number" } : { code: "25A0", indent: 22 }, indentLevel: b.level || 0, breakLine: true,
                   color: b.level ? T.muted : T.body },
      }));
      const two = bullets.length > 6 && !s.image && !hasTable && !s.code;
      // the largest size (20 down to 12 pt) at which the bullets fit their box: lines estimated from the text's
      // length at an average character width of half the size, 1.2 line height, 10 pt after each bullet
      const colW = two ? CW / 2 - 0.2 : wText, perCol = two ? Math.ceil(bullets.length / 2) : bullets.length;
      const fits = (pt) => {
        const cols = two ? [bullets.slice(0, perCol), bullets.slice(perCol)] : [bullets];
        return cols.every((list) => {
          let inch = 0;
          for (const b of list) {
            const w = colW - 0.35 - (b.level || 0) * 0.4, cpl = Math.max(10, Math.floor((w * 72) / (pt * 0.5)));
            inch += Math.ceil(String(b.text).length / cpl) * (pt * 1.2) / 72 + 10 / 72;
          }
          return inch <= h;
        });
      };
      let size = 20;
      while (size > 12 && !fits(size)) size--;
      const opts = { y, h, fontSize: size, color: T.body, valign: "top", paraSpaceAfter: 10, fontFace: T.font };
      if (two) {
        const half = Math.ceil(bullets.length / 2);
        sl.addText(runs(bullets.slice(0, half)), { ...opts, x: X, w: CW / 2 - 0.2 });
        sl.addText(runs(bullets.slice(half)), { ...opts, x: X + CW / 2 + 0.2, w: CW / 2 - 0.2 });
      } else sl.addText(runs(bullets), { ...opts, x: X, w: wText });
      y += h + 0.15;
    }
    if (s.text) {
      sl.addShape(p.ShapeType.rect, { x: X, y, w: 0.06, h: 0.8, fill: { color: T.accent }, line: { color: T.accent } });
      sl.addText(String(s.text), { x: X + 0.2, y, w: wText - 0.2, h: 0.8, fontSize: 17, italic: true, color: T.body, valign: "middle", fontFace: T.font });
      y += 1.0;
    }
    if (s.code) {
      const h = Math.max(1.2, Math.min(bottom - y, 4));
      sl.addText(String(s.code), { x: X, y, w: wText, h, fontSize: 13, fontFace: "Consolas", color: "E2E8F0", fill: { color: T.dark }, valign: "top", margin: 12 });
      y += h + 0.15;
    }
    if (hasTable) {
      const rows = s.table.map((r, k) => (Array.isArray(r) ? r : [r]).map((c) => ({
        text: String(c ?? ""),
        options: k === 0 ? { bold: true, color: "FFFFFF", fill: { color: T.dark } } : { fill: { color: k % 2 ? "FFFFFF" : T.zebra } },
      })));
      sl.addTable(rows, { x: X, y, w: CW, fontSize: 14, color: T.ink, fontFace: T.font, border: { type: "solid", pt: 0.5, color: T.line }, autoPage: true });
    }
    if (s.chart && typeof s.chart === "object") {
      const c = s.chart, kind = String(c.type || "bar").toLowerCase();
      const labels = (c.labels || []).map(String);
      let series = Array.isArray(c.series) && c.series.length ? c.series : [{ name: c.title || "Value", values: c.values || [] }];
      series = series.map((x, k) => ({ name: String(x.name || `Series ${k + 1}`), labels, values: (x.values || []).map((v) => Number(v) || 0) }));
      const type = { bar: p.ChartType.bar, column: p.ChartType.bar, line: p.ChartType.line, pie: p.ChartType.pie, doughnut: p.ChartType.doughnut,
                     area: p.ChartType.area, scatter: p.ChartType.scatter, radar: p.ChartType.radar }[kind] || p.ChartType.bar;
      const side = bullets.length || s.text;
      const box = side ? { x: X + CW * 0.52, y: 1.55, w: CW * 0.48, h: bottom - 1.7 } : { x: X, y, w: CW, h: bottom - y - 0.1 };
      const round = kind === "pie" || kind === "doughnut";
      sl.addChart(type, series, {
        ...box, chartColors: PALETTE, barDir: kind === "bar" && c.horizontal ? "bar" : "col", barGapWidthPct: 60,
        showLegend: series.length > 1 || round, legendPos: round ? "r" : "b", legendFontSize: 12, legendColor: T.body, legendFontFace: T.font,
        showTitle: !!c.title, title: c.title ? String(c.title) : undefined, titleFontSize: 14, titleColor: T.ink, titleFontFace: T.font,
        catAxisLabelColor: T.body, valAxisLabelColor: T.muted, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
        catAxisLabelFontFace: T.font, valAxisLabelFontFace: T.font, valGridLine: { color: T.line, size: 0.75 }, catGridLine: { style: "none" },
        showValue: round || series.length === 1 && labels.length <= 8, dataLabelColor: round ? "FFFFFF" : T.body, dataLabelFontSize: 11,
        dataLabelFormatCode: c.unit ? `#,##0"${String(c.unit).replace(/"/g, "")}"` : "#,##0.##", showPercent: round && !c.unit,
        lineSize: 3, lineDataSymbolSize: 8, holeSize: 55,
      });
    }
    if (s.image) {
      // the picture at the right, a soft frame around it
      const bx = X + CW * 0.54, bw = CW * 0.46, by = 1.5, bh = bottom - 1.7;
      sl.addShape(p.ShapeType.roundRect, { x: bx - 0.08, y: by - 0.08, w: bw + 0.16, h: bh + 0.16, rectRadius: 0.1, fill: { color: T.soft }, line: { color: T.line, width: 0.75 } });
      sl.addImage({ path: String(s.image), x: bx, y: by, w: bw, h: bh, sizing: { type: "contain", w: bw, h: bh } });
      if (s.credit) sl.addText(String(s.credit), { x: bx, y: by + bh + 0.05, w: bw, h: 0.25, fontSize: 8, color: T.muted, fontFace: T.font, align: "right" });
    }
    if (s.notes) sl.addNotes(String(s.notes));
  });
  await p.writeFile({ fileName: spec.path });
  process.stdout.write(JSON.stringify({ ok: true, path: spec.path }) + "\n");
})().catch((e) => {
  process.stderr.write(String((e && e.stack) || e) + "\n");
  process.exit(1);
});
