//! Making files: DOCX (docx-rs), PDF (Typst), PPTX (PptxGenJS on Node), XLSX (rust_xlsxwriter), CSV,
//! Markdown, HTML, JSON, YAML, SVG (charts drawn here), ZIP. Every file is opened again after it is
//! written, and what was found in it is the answer: a file that does not open is an error.
use crate::extract;
use crate::md::{self, Block, Span};
use crate::pdf;
use crate::util::{self, io_err, R};
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

fn content(a: &Value) -> Result<&str, String> {
    // small models often name it otherwise
    for k in ["content", "text", "markdown", "body", "contents", "data"] {
        if let Some(v) = util::s(a, k) {
            return Ok(v);
        }
    }
    let got: Vec<&str> = a.as_object().map(|o| o.keys().map(|k| k.as_str()).collect()).unwrap_or_default();
    Err(format!(
        "the file's text is missing: send it in `content` (a string), with `path` for the file name. You sent: {}",
        if got.is_empty() { "no arguments".to_string() } else { got.join(", ") }
    ))
}
fn title_of(blocks: &[Block]) -> Option<String> {
    blocks.iter().find_map(|b| if let Block::Heading(_, s) = b { Some(md::plain(s)) } else { None })
}

pub fn create(a: &Value) -> R {
    let path = util::path(util::req(a, "path")?);
    let fmt = util::s(a, "format").map(|f| f.trim_start_matches('.').to_ascii_lowercase()).unwrap_or_else(|| util::ext(&path));
    if fmt.is_empty() {
        return Err("give the file an extension (.docx, .pdf, .pptx, .xlsx, .csv, .md, .html, .json, .yaml, .svg, .zip) or a format".into());
    }
    if let Some(d) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(d).map_err(|e| io_err(d, e))?;
    }
    match fmt.as_str() {
        "docx" => docx(&path, &md::parse(content(a)?))?,
        "pdf" => {
            let src = match util::s(a, "typst") {
                Some(t) if !t.trim().is_empty() => t.to_string(),
                _ => {
                    let blocks = md::parse(content(a)?);
                    pdf::typst_from(&blocks, title_of(&blocks).as_deref())
                }
            };
            let root = path.parent().filter(|d| !d.as_os_str().is_empty()).map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
            let bytes = pdf::compile(&src, &root)?;
            fs::write(&path, bytes).map_err(|e| io_err(&path, e))?;
        }
        "pptx" => pptx(&path, a)?,
        "xlsx" => xlsx(&path, a)?,
        "csv" | "tsv" => {
            let rows = a.get("rows").and_then(|r| r.as_array()).ok_or("`rows` (an array of rows) is required for csv")?;
            let mut w = csv::WriterBuilder::new().delimiter(if fmt == "tsv" { b'\t' } else { b',' }).from_path(&path).map_err(|e| io_err(&path, e))?;
            for r in rows {
                let cells: Vec<String> = r.as_array().map(|c| c.iter().map(cell_text).collect()).unwrap_or_else(|| vec![cell_text(r)]);
                w.write_record(&cells).map_err(|e| e.to_string())?;
            }
            w.flush().map_err(|e| io_err(&path, e))?;
        }
        "json" => {
            let v = match (a.get("data"), util::s(a, "content")) {
                (Some(d), _) => d.clone(),
                (None, Some(c)) => serde_json::from_str(c).map_err(|e| format!("content is not valid JSON: {e}"))?,
                _ => return Err("`data` (any JSON value) or `content` is required for json".into()),
            };
            fs::write(&path, serde_json::to_string_pretty(&v).unwrap_or_default()).map_err(|e| io_err(&path, e))?;
        }
        "yaml" | "yml" => {
            let text = match (a.get("data"), util::s(a, "content")) {
                (Some(d), _) => serde_yaml::to_string(d).map_err(|e| e.to_string())?,
                (None, Some(c)) => {
                    serde_yaml::from_str::<serde_yaml::Value>(c).map_err(|e| format!("content is not valid YAML: {e}"))?;
                    c.to_string()
                }
                _ => return Err("`data` or `content` is required for yaml".into()),
            };
            fs::write(&path, text).map_err(|e| io_err(&path, e))?;
        }
        "html" | "htm" => {
            let c = content(a)?;
            let page = if c.trim_start().starts_with('<') {
                c.to_string()
            } else {
                let mut body = String::new();
                pulldown_cmark::html::push_html(&mut body, pulldown_cmark::Parser::new_ext(c, pulldown_cmark::Options::ENABLE_TABLES));
                let title = title_of(&md::parse(c)).unwrap_or_else(|| "Document".into());
                format!(
                    "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>{}</title>\n<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#1f2937}}table{{border-collapse:collapse}}td,th{{border:1px solid #d1d5db;padding:.35rem .6rem}}th{{background:#f3f4f6}}pre{{background:#f6f8fa;padding:.8rem;overflow:auto}}code{{font-family:ui-monospace,Consolas,monospace}}</style>\n</head><body>\n{body}</body></html>\n",
                    util::xml_escape(&title)
                )
            };
            fs::write(&path, page).map_err(|e| io_err(&path, e))?;
        }
        "md" | "markdown" | "txt" | "text" => fs::write(&path, content(a)?).map_err(|e| io_err(&path, e))?,
        "svg" => {
            let svg = match (util::s(a, "content"), a.get("chart")) {
                (_, Some(c)) => chart(c)?,
                (Some(c), None) => c.to_string(),
                _ => return Err("`content` (SVG markup) or `chart` is required for svg".into()),
            };
            check_xml(&svg)?;
            fs::write(&path, svg).map_err(|e| io_err(&path, e))?;
        }
        "zip" => zip_files(&path, &util::strings(a, "files"))?,
        other => return Err(format!("{other} files cannot be made here: docx, pdf, pptx, xlsx, csv, tsv, md, txt, html, json, yaml, svg, zip")),
    }
    Ok(format!("created {} ({})\n{}", path.display(), crate::fsops::human(fs::metadata(&path).map(|m| m.len()).unwrap_or(0)), reopen(&path)?))
}

/// The file opened again: what is in it, or the error that it does not open.
pub fn reopen(p: &Path) -> R {
    match util::ext(p).as_str() {
        "json" => {
            serde_json::from_str::<Value>(&fs::read_to_string(p).map_err(|e| io_err(p, e))?).map_err(|e| format!("{} does not read back as JSON: {e}", p.display()))?;
            Ok("checked: reads back as JSON".into())
        }
        "svg" => {
            check_xml(&fs::read_to_string(p).map_err(|e| io_err(p, e))?)?;
            Ok("checked: well-formed SVG".into())
        }
        "html" | "htm" => {
            // a page is code: its lines and what it holds, not its few words of text
            let src = fs::read_to_string(p).map_err(|e| io_err(p, e))?;
            let low = src.to_lowercase();
            if !low.contains("<html") && !low.contains("<!doctype") && !low.contains("<body") {
                return Err(format!("{} was written but has no <html> or <body>: it may be cut off", p.display()));
            }
            let has: Vec<&str> = [("<script", "script"), ("<canvas", "canvas"), ("<style", "styles"), ("<svg", "svg")]
                .iter().filter(|(tag, _)| low.contains(tag)).map(|(_, n)| *n).collect();
            let closed = low.trim_end().ends_with("</html>");
            Ok(format!("checked: a web page of {} lines{}{}", src.lines().count(),
                if has.is_empty() { String::new() } else { format!(" with {}", has.join(", ")) },
                if closed { "" } else { "; note: it does not end with </html>" }))
        }
        _ => {
            let d = extract::extract(p).map_err(|e| format!("{} was written but does not open again: {e}", p.display()))?;
            let meta: Vec<String> = d.meta.iter().map(|(k, v)| format!("{k} {v}")).collect();
            Ok(format!("checked: opens again as {}; {}{} characters of text", d.kind, if meta.is_empty() { String::new() } else { meta.join(", ") + ", " }, d.text.chars().count()))
        }
    }
}

fn check_xml(x: &str) -> Result<(), String> {
    let mut r = quick_xml::Reader::from_str(x);
    let mut depth = 0i64;
    let mut seen_svg = false;
    loop {
        match r.read_event() {
            Ok(quick_xml::events::Event::Start(e)) => {
                if e.name().as_ref() == b"svg" {
                    seen_svg = true;
                }
                depth += 1
            }
            Ok(quick_xml::events::Event::Empty(e)) => {
                if e.name().as_ref() == b"svg" {
                    seen_svg = true;
                }
            }
            Ok(quick_xml::events::Event::End(_)) => depth -= 1,
            Ok(quick_xml::events::Event::Eof) => break,
            Err(e) => return Err(format!("the SVG is not well-formed XML at byte {}: {e}", r.buffer_position())),
            _ => {}
        }
    }
    if depth != 0 || !seen_svg {
        return Err("the SVG is not well-formed (no <svg> element, or tags left open)".into());
    }
    Ok(())
}

fn cell_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        o => o.to_string(),
    }
}

// ------------------------------------------------------------------ DOCX
fn runs(mut p: docx_rs::Paragraph, spans: &[Span], size: Option<usize>, bold: bool) -> docx_rs::Paragraph {
    use docx_rs::{BreakType, Run, RunFonts};
    for s in spans {
        for (i, piece) in s.text.split('\n').enumerate() {
            let mut r = Run::new();
            if i > 0 {
                r = r.add_break(BreakType::TextWrapping);
            }
            r = r.add_text(piece);
            if s.bold || bold {
                r = r.bold();
            }
            if s.italic {
                r = r.italic();
            }
            if s.code {
                r = r.fonts(RunFonts::new().ascii("Consolas").hi_ansi("Consolas"));
            }
            if let Some(z) = size {
                r = r.size(z);
            }
            p = p.add_run(r);
        }
    }
    p
}

fn docx(path: &Path, blocks: &[Block]) -> Result<(), String> {
    use docx_rs::{Docx, Paragraph, Run, RunFonts, Table, TableCell, TableRow};
    let mut doc = Docx::new();
    for b in blocks {
        match b {
            Block::Heading(l, s) => {
                let size = match l {
                    1 => 36,
                    2 => 30,
                    3 => 26,
                    _ => 24,
                };
                doc = doc.add_paragraph(runs(Paragraph::new(), s, Some(size), true));
            }
            Block::Para(s) => doc = doc.add_paragraph(runs(Paragraph::new(), s, None, false)),
            Block::Quote(s) => {
                let it: Vec<Span> = s.iter().map(|x| Span { italic: true, ..x.clone() }).collect();
                doc = doc.add_paragraph(runs(Paragraph::new().add_run(Run::new().add_text("    ")), &it, None, false));
            }
            Block::Item(num, depth, s) => {
                let mark = match num {
                    Some(n) => format!("{}{n}. ", "    ".repeat(*depth)),
                    None => format!("{}\u{2022} ", "    ".repeat(*depth)),
                };
                doc = doc.add_paragraph(runs(Paragraph::new().add_run(Run::new().add_text(mark)), s, None, false));
            }
            Block::Code(c) => {
                let mut p = Paragraph::new();
                for (i, line) in c.lines().enumerate() {
                    let mut r = Run::new();
                    if i > 0 {
                        r = r.add_break(docx_rs::BreakType::TextWrapping);
                    }
                    p = p.add_run(r.add_text(line).fonts(RunFonts::new().ascii("Consolas").hi_ansi("Consolas")).size(19));
                }
                doc = doc.add_paragraph(p);
            }
            Block::Table(rows) => {
                let cols = rows.iter().map(|r| r.len()).max().unwrap_or(1).max(1);
                let trs: Vec<TableRow> = rows
                    .iter()
                    .enumerate()
                    .map(|(i, r)| {
                        TableRow::new(
                            (0..cols)
                                .map(|c| {
                                    let t = r.get(c).cloned().unwrap_or_default();
                                    let run = if i == 0 { Run::new().add_text(t).bold() } else { Run::new().add_text(t) };
                                    TableCell::new().add_paragraph(Paragraph::new().add_run(run))
                                })
                                .collect(),
                        )
                    })
                    .collect();
                doc = doc.add_table(Table::new(trs)).add_paragraph(Paragraph::new());
            }
            Block::Rule => doc = doc.add_paragraph(Paragraph::new().add_run(Run::new().add_text("\u{2014}".repeat(20)))),
        }
    }
    let f = File::create(path).map_err(|e| io_err(path, e))?;
    doc.build().pack(f).map_err(|e| io_err(path, e))?;
    Ok(())
}

// ------------------------------------------------------------------ XLSX
fn xlsx(path: &Path, a: &Value) -> Result<(), String> {
    use rust_xlsxwriter::{Format, Workbook};
    let sheets: Vec<(String, Vec<Value>)> = match (a.get("sheets").and_then(|s| s.as_array()), a.get("rows").and_then(|r| r.as_array())) {
        (Some(s), _) => s
            .iter()
            .enumerate()
            .map(|(i, sh)| {
                (
                    sh.get("name").and_then(|n| n.as_str()).map(String::from).unwrap_or_else(|| format!("Sheet{}", i + 1)),
                    sh.get("rows").and_then(|r| r.as_array()).cloned().unwrap_or_default(),
                )
            })
            .collect(),
        (None, Some(r)) => vec![("Sheet1".into(), r.clone())],
        _ => return Err("`sheets` ([{name, rows}]) or `rows` (an array of rows) is required for xlsx".into()),
    };
    let header = util::b(a, "header", true);
    let mut wb = Workbook::new();
    let bold = Format::new().set_bold();
    for (name, rows) in &sheets {
        let ws = wb.add_worksheet();
        ws.set_name(name).map_err(|e| format!("sheet name {name}: {e}"))?;
        for (r, row) in rows.iter().enumerate() {
            let cells = row.as_array().cloned().unwrap_or_else(|| vec![row.clone()]);
            for (c, v) in cells.iter().enumerate() {
                let (r, c) = (r as u32, c as u16);
                let res = match v {
                    Value::Null => continue,
                    Value::Number(n) => ws.write_number(r, c, n.as_f64().unwrap_or(0.0)).map(|_| ()),
                    Value::Bool(b) => ws.write_boolean(r, c, *b).map(|_| ()),
                    Value::String(s) if s.starts_with('=') && s.len() > 1 => ws.write_formula(r, c, s.as_str()).map(|_| ()),
                    other => {
                        let t = cell_text(other);
                        if r == 0 && header {
                            ws.write_string_with_format(r, c, &t, &bold).map(|_| ())
                        } else {
                            ws.write_string(r, c, &t).map(|_| ())
                        }
                    }
                };
                res.map_err(|e| format!("{name} row {} column {}: {e}", r + 1, c + 1))?;
            }
        }
        ws.autofit();
    }
    wb.save(path).map_err(|e| io_err(path, e))
}

// ------------------------------------------------------------------ PPTX
/// The Node script that writes slides with PptxGenJS: SPARECORE_JS, or js/ beside the program or
/// above it (the source tree).
fn js_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("SPARECORE_JS") {
        return Some(PathBuf::from(d));
    }
    let exe = std::env::current_exe().ok()?;
    exe.ancestors().skip(1).take(4).map(|d| d.join("js")).find(|d| d.join("make_pptx.js").is_file())
}

fn slides_from(blocks: &[Block]) -> Vec<Value> {
    let mut slides: Vec<Value> = Vec::new();
    let mut cur: Option<Value> = None;
    for b in blocks {
        if let Block::Heading(l, s) = b {
            if *l <= 2 {
                slides.extend(cur.take());
                cur = Some(json!({"title": md::plain(s), "bullets": []}));
                continue;
            }
        }
        let c = cur.get_or_insert_with(|| json!({"title": "", "bullets": []}));
        match b {
            Block::Heading(_, s) | Block::Para(s) | Block::Quote(s) => {
                c["bullets"].as_array_mut().unwrap().push(json!({"text": md::plain(s), "level": 0, "plain": true}))
            }
            Block::Item(num, depth, s) => c["bullets"].as_array_mut().unwrap().push(json!({"text": md::plain(s), "level": depth, "ordered": num.is_some()})),
            Block::Table(rows) => c["table"] = json!(rows),
            Block::Code(t) => c["code"] = json!(t),
            Block::Rule => {}
        }
    }
    slides.extend(cur);
    slides
}

fn pptx(path: &Path, a: &Value) -> Result<(), String> {
    let slides = match (a.get("slides"), util::s(a, "content")) {
        (Some(s), _) if s.is_array() => s.clone(),
        (_, Some(c)) => Value::Array(slides_from(&md::parse(c))),
        _ => return Err("`slides` ([{title, bullets, table, image, notes}]) or `content` (Markdown: each # or ## starts a slide) is required for pptx".into()),
    };
    let dir = js_dir().ok_or("make_pptx.js was not found (set SPARECORE_JS to the folder that holds it)")?;
    if !dir.join("node_modules").join("pptxgenjs").is_dir() {
        return Err(format!("PptxGenJS is not installed: run `npm install` in {}", dir.display()));
    }
    let abs = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir().map_err(|e| e.to_string())?.join(path) };
    let spec = json!({"path": abs.to_string_lossy(), "title": util::s(a, "title").unwrap_or(""), "slides": slides});
    let mut cmd = std::process::Command::new("node");
    cmd.arg(dir.join("make_pptx.js")).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd.spawn().map_err(|e| format!("node could not start (Node.js is needed for .pptx): {e}"))?;
    child.stdin.take().ok_or("no stdin")?.write_all(spec.to_string().as_bytes()).map_err(|e| e.to_string())?;
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!("PptxGenJS failed: {}", util::cut(&String::from_utf8_lossy(&out.stderr), 2000)));
    }
    Ok(())
}

// ------------------------------------------------------------------ SVG charts
fn chart(c: &Value) -> Result<String, String> {
    let kind = c.get("type").and_then(|t| t.as_str()).unwrap_or("bar");
    let labels: Vec<String> = c.get("labels").and_then(|l| l.as_array()).map(|l| l.iter().map(cell_text).collect()).unwrap_or_default();
    let values: Vec<f64> = c.get("values").and_then(|v| v.as_array()).map(|v| v.iter().filter_map(|x| x.as_f64().or_else(|| x.as_str().and_then(|s| s.parse().ok()))).collect()).unwrap_or_default();
    if values.is_empty() {
        return Err("chart needs `values` (numbers) and `labels`".into());
    }
    let title = c.get("title").and_then(|t| t.as_str()).unwrap_or("");
    let unit = c.get("unit").and_then(|t| t.as_str()).unwrap_or("");
    let (w, h, l, r, t, b) = (720.0, 420.0, 64.0, 24.0, if title.is_empty() { 24.0 } else { 56.0 }, 72.0);
    let (pw, ph) = (w - l - r, h - t - b);
    let max = values.iter().cloned().fold(0.0f64, f64::max);
    let min = values.iter().cloned().fold(0.0f64, f64::min);
    let span = if max - min <= 0.0 { 1.0 } else { max - min };
    let y = |v: f64| t + ph - (v - min) / span * ph;
    let mut s = format!("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" font-family=\"system-ui, sans-serif\" font-size=\"12\">\n<rect width=\"{w}\" height=\"{h}\" fill=\"#ffffff\"/>\n");
    if !title.is_empty() {
        s.push_str(&format!("<text x=\"{l}\" y=\"32\" font-size=\"18\" font-weight=\"600\" fill=\"#111827\">{}</text>\n", util::xml_escape(title)));
    }
    for i in 0..=4 {
        let v = min + span * i as f64 / 4.0;
        let yy = y(v);
        s.push_str(&format!("<line x1=\"{l}\" x2=\"{}\" y1=\"{yy:.1}\" y2=\"{yy:.1}\" stroke=\"#e5e7eb\"/><text x=\"{}\" y=\"{:.1}\" text-anchor=\"end\" fill=\"#6b7280\">{}{}</text>\n", l + pw, l - 8.0, yy + 4.0, fmt_num(v), util::xml_escape(unit)));
    }
    let n = values.len() as f64;
    let step = pw / n;
    let zero = y(0.0f64.clamp(min, max));
    if kind == "line" {
        let pts: Vec<String> = values.iter().enumerate().map(|(i, v)| format!("{:.1},{:.1}", l + step * (i as f64 + 0.5), y(*v))).collect();
        s.push_str(&format!("<polyline fill=\"none\" stroke=\"#2563eb\" stroke-width=\"2.5\" points=\"{}\"/>\n", pts.join(" ")));
        for (i, v) in values.iter().enumerate() {
            s.push_str(&format!("<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"3.5\" fill=\"#2563eb\"/>\n", l + step * (i as f64 + 0.5), y(*v)));
        }
    } else {
        for (i, v) in values.iter().enumerate() {
            let x = l + step * i as f64 + step * 0.15;
            let (top, bot) = if *v >= 0.0 { (y(*v), zero) } else { (zero, y(*v)) };
            s.push_str(&format!("<rect x=\"{x:.1}\" y=\"{top:.1}\" width=\"{:.1}\" height=\"{:.1}\" rx=\"3\" fill=\"#2563eb\"/>\n", step * 0.7, (bot - top).max(0.5)));
            s.push_str(&format!("<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#111827\">{}</text>\n", x + step * 0.35, top - 6.0, fmt_num(*v)));
        }
    }
    for (i, lab) in labels.iter().enumerate().take(values.len()) {
        let x = l + step * (i as f64 + 0.5);
        s.push_str(&format!("<text x=\"{x:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#374151\">{}</text>\n", t + ph + 20.0, util::xml_escape(util::cut(lab, 24))));
    }
    s.push_str(&format!("<line x1=\"{l}\" x2=\"{}\" y1=\"{zero:.1}\" y2=\"{zero:.1}\" stroke=\"#9ca3af\"/>\n</svg>\n", l + pw));
    Ok(s)
}
fn fmt_num(v: f64) -> String {
    if v.abs() >= 100.0 || v.fract() == 0.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.2}").trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

// ------------------------------------------------------------------ ZIP
fn zip_files(path: &Path, files: &[String]) -> Result<(), String> {
    if files.is_empty() {
        return Err("`files` (paths of files or folders) is required for zip".into());
    }
    let mut zw = zip::ZipWriter::new(File::create(path).map_err(|e| io_err(path, e))?);
    let opt = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    let mut n = 0;
    for f in files {
        let p = util::path(f);
        let base = p.parent().map(Path::to_path_buf).unwrap_or_default();
        let entries: Vec<PathBuf> = if p.is_dir() {
            ignore::WalkBuilder::new(&p).hidden(false).build().flatten().filter(|e| e.file_type().is_some_and(|t| t.is_file())).map(|e| e.into_path()).collect()
        } else {
            vec![p.clone()]
        };
        for e in entries {
            let name = e.strip_prefix(&base).unwrap_or(&e).to_string_lossy().replace('\\', "/");
            let data = fs::read(&e).map_err(|x| io_err(&e, x))?;
            zw.start_file(name, opt).map_err(|x| x.to_string())?;
            zw.write_all(&data).map_err(|x| x.to_string())?;
            n += 1;
        }
    }
    zw.finish().map_err(|e| e.to_string())?;
    if n == 0 {
        return Err("no files were found to put in the zip".into());
    }
    Ok(())
}
