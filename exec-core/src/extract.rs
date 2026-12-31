//! Reading documents with a parser per format: DOCX and PPTX (their zip's XML), XLSX/XLS/ODS
//! (calamine), PDF (lopdf), ODT, HTML, CSV, text and code. Text, tables as rows, and metadata.
use crate::util::{self, io_err};
use quick_xml::events::Event;
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub struct Doc {
    pub kind: String,
    pub meta: Vec<(String, String)>,
    pub text: String,
}

pub const KINDS: &[&str] = &[
    "docx", "pptx", "xlsx", "xlsm", "xls", "ods", "odt", "odp", "pdf", "html", "htm", "csv", "tsv", "md", "txt", "json", "yaml", "yml", "xml", "rst", "tex",
    "log", "ini", "toml", "c", "h", "cpp", "hpp", "cc", "cu", "rs", "py", "js", "ts", "tsx", "jsx", "go", "java", "kt", "cs", "rb", "php", "swift", "sh", "ps1",
    "bat", "sql", "css", "scss", "vue", "svelte", "lua", "zig", "m", "mm", "r", "jl", "svg",
];

fn zip_text(za: &mut zip::ZipArchive<File>, name: &str) -> Option<String> {
    let mut f = za.by_name(name).ok()?;
    let mut s = String::new();
    f.read_to_string(&mut s).ok()?;
    Some(s)
}

/// The text of an OOXML/ODF part: paragraphs on lines, table cells split by " | ", rows on lines.
pub fn xml_text(xml: &str, para: &[&[u8]], text: &[&[u8]], cell: &[&[u8]], row: &[&[u8]]) -> String {
    let mut r = quick_xml::Reader::from_str(xml);
    r.config_mut().trim_text(false);
    let mut out = String::new();
    let mut in_text = 0i32;
    let any_text = text.is_empty();
    loop {
        match r.read_event() {
            Ok(Event::Start(e)) => {
                if text.contains(&e.name().as_ref()) {
                    in_text += 1;
                }
            }
            Ok(Event::End(e)) => {
                let n = e.name();
                let n = n.as_ref();
                if text.contains(&n) {
                    in_text -= 1;
                } else if para.contains(&n) {
                    out.push('\n');
                } else if cell.contains(&n) {
                    out.push_str(" | ");
                } else if row.contains(&n) {
                    out.push('\n');
                }
            }
            Ok(Event::Empty(e)) => match e.name().as_ref() {
                b"w:tab" | b"a:tab" | b"text:tab" => out.push('\t'),
                b"w:br" | b"a:br" | b"text:line-break" => out.push('\n'),
                b"text:s" => out.push(' '),
                _ => {}
            },
            Ok(Event::Text(t)) if in_text > 0 || any_text => {
                if let Ok(s) = t.unescape() {
                    out.push_str(&s);
                }
            }
            Ok(Event::CData(t)) if in_text > 0 || any_text => out.push_str(&String::from_utf8_lossy(&t)),
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }
    out
}

fn docx(p: &Path) -> Result<Doc, String> {
    let mut za = zip::ZipArchive::new(File::open(p).map_err(|e| io_err(p, e))?).map_err(|e| io_err(p, e))?;
    let body = zip_text(&mut za, "word/document.xml").ok_or("word/document.xml is missing: not a Word document")?;
    let text = xml_text(&body, &[b"w:p"], &[b"w:t"], &[b"w:tc"], &[b"w:tr"]);
    let mut meta = core_props(&mut za);
    let tables = body.matches("<w:tbl>").count() + body.matches("<w:tbl ").count();
    let images = (0..za.len()).filter(|&i| za.by_index(i).map(|f| f.name().starts_with("word/media/")).unwrap_or(false)).count();
    meta.push(("paragraphs".into(), body.matches("</w:p>").count().to_string()));
    meta.push(("tables".into(), tables.to_string()));
    meta.push(("images".into(), images.to_string()));
    let mut extra = String::new();
    for part in ["word/footnotes.xml", "word/comments.xml"] {
        if let Some(x) = zip_text(&mut za, part) {
            let t = xml_text(&x, &[b"w:p"], &[b"w:t"], &[], &[]);
            if !t.trim().is_empty() {
                extra.push_str(&format!("\n\n[{part}]\n{}", t.trim()));
            }
        }
    }
    Ok(Doc { kind: "docx".into(), meta, text: text + &extra })
}

fn core_props(za: &mut zip::ZipArchive<File>) -> Vec<(String, String)> {
    let mut meta = Vec::new();
    if let Some(x) = zip_text(za, "docProps/core.xml") {
        for (tag, name) in [("dc:title", "title"), ("dc:creator", "author"), ("dcterms:modified", "modified")] {
            let open = format!("<{tag}");
            if let Some(i) = x.find(&open) {
                if let Some(j) = x[i..].find('>') {
                    let rest = &x[i + j + 1..];
                    if let Some(k) = rest.find(&format!("</{tag}>")) {
                        let v = util::xml_unescape(&rest[..k]);
                        if !v.is_empty() {
                            meta.push((name.into(), v));
                        }
                    }
                }
            }
        }
    }
    meta
}

fn numbered(za: &mut zip::ZipArchive<File>, prefix: &str) -> Vec<(u32, String)> {
    let mut v: Vec<(u32, String)> = (0..za.len())
        .filter_map(|i| za.by_index(i).ok().map(|f| f.name().to_string()))
        .filter_map(|n| {
            let rest = n.strip_prefix(prefix)?.strip_suffix(".xml")?;
            rest.parse::<u32>().ok().map(|k| (k, n.clone()))
        })
        .collect();
    v.sort();
    v
}

fn pptx(p: &Path) -> Result<Doc, String> {
    let mut za = zip::ZipArchive::new(File::open(p).map_err(|e| io_err(p, e))?).map_err(|e| io_err(p, e))?;
    let slides = numbered(&mut za, "ppt/slides/slide");
    if slides.is_empty() {
        return Err("no slides found: not a PowerPoint file".into());
    }
    let notes: std::collections::HashMap<u32, String> = numbered(&mut za, "ppt/notesSlides/notesSlide").into_iter().collect();
    let mut text = String::new();
    let mut images = 0;
    for (k, name) in &slides {
        let x = zip_text(&mut za, name).unwrap_or_default();
        images += x.matches("<p:pic>").count();
        text.push_str(&format!("## Slide {k}\n{}\n", xml_text(&x, &[b"a:p"], &[b"a:t"], &[b"a:tc"], &[b"a:tr"]).trim()));
        if let Some(n) = notes.get(k).and_then(|n| zip_text(&mut za, n)) {
            let t = xml_text(&n, &[b"a:p"], &[b"a:t"], &[], &[]);
            let t = t.trim();
            if !t.is_empty() && t != k.to_string() {
                text.push_str(&format!("[notes] {t}\n"));
            }
        }
        text.push('\n');
    }
    let mut meta = core_props(&mut za);
    meta.push(("slides".into(), slides.len().to_string()));
    meta.push(("pictures".into(), images.to_string()));
    Ok(Doc { kind: "pptx".into(), meta, text })
}

fn odf(p: &Path, kind: &str) -> Result<Doc, String> {
    let mut za = zip::ZipArchive::new(File::open(p).map_err(|e| io_err(p, e))?).map_err(|e| io_err(p, e))?;
    let body = zip_text(&mut za, "content.xml").ok_or("content.xml is missing: not an OpenDocument file")?;
    let text = xml_text(&body, &[b"text:p", b"text:h"], &[], &[b"table:table-cell"], &[b"table:table-row"]);
    Ok(Doc { kind: kind.into(), meta: vec![], text })
}

fn sheets(p: &Path, kind: &str) -> Result<Doc, String> {
    use calamine::Reader;
    let mut wb = calamine::open_workbook_auto(p).map_err(|e| io_err(p, e))?;
    let names = wb.sheet_names().to_owned();
    let mut text = String::new();
    let mut meta = vec![("sheets".to_string(), names.join(", "))];
    for name in &names {
        let Ok(range) = wb.worksheet_range(name) else { continue };
        let (h, w) = range.get_size();
        meta.push((format!("{name}"), format!("{h} rows x {w} columns")));
        text.push_str(&format!("## Sheet {name} ({h} x {w})\n"));
        for row in range.rows().take(2000) {
            let cells: Vec<String> = row.iter().map(|c| c.to_string()).collect();
            text.push_str(cells.join("\t").trim_end());
            text.push('\n');
        }
        if h > 2000 {
            text.push_str(&format!("[{} more rows]\n", h - 2000));
        }
        text.push('\n');
    }
    Ok(Doc { kind: kind.into(), meta, text })
}

fn pdf(p: &Path) -> Result<Doc, String> {
    let doc = lopdf::Document::load(p).map_err(|e| io_err(p, e))?;
    let pages: Vec<u32> = doc.get_pages().keys().copied().collect();
    let mut text = String::new();
    let mut empty = 0;
    for &n in &pages {
        let t = doc.extract_text(&[n]).unwrap_or_default();
        if t.trim().is_empty() {
            empty += 1;
        }
        text.push_str(&format!("## Page {n}\n{}\n", t.trim()));
    }
    let mut meta = vec![("pages".to_string(), pages.len().to_string())];
    if doc.is_encrypted() {
        meta.push(("encrypted".into(), "yes".into()));
    }
    if empty > 0 && empty * 2 >= pages.len() {
        meta.push(("note".into(), format!("{empty} pages gave no text to this reader (scanned pages, or fonts it cannot decode)")));
    }
    Ok(Doc { kind: "pdf".into(), meta, text })
}

pub fn html_text(h: &str) -> String {
    let re_drop = regex::Regex::new(r"(?is)<(script|style|noscript|svg)\b.*?</(script|style|noscript|svg)>").unwrap();
    let re_block = regex::Regex::new(r"(?i)</?(p|div|br|li|tr|h[1-6]|section|article|header|footer|table|ul|ol|pre)\b[^>]*>").unwrap();
    let re_tag = regex::Regex::new(r"(?s)<[^>]*>").unwrap();
    let s = re_drop.replace_all(h, "");
    let s = re_block.replace_all(&s, "\n");
    let s = re_tag.replace_all(&s, "");
    let s = util::xml_unescape(&s);
    let mut out = String::new();
    let mut blank = 0;
    for l in s.lines() {
        let l = l.split_whitespace().collect::<Vec<_>>().join(" ");
        if l.is_empty() {
            blank += 1;
            if blank == 1 {
                out.push('\n');
            }
        } else {
            blank = 0;
            out.push_str(&l);
            out.push('\n');
        }
    }
    out
}

pub fn extract(p: &Path) -> Result<Doc, String> {
    if !p.is_file() {
        return Err(format!("{} is not a file", p.display()));
    }
    let e = util::ext(p);
    match e.as_str() {
        "docx" | "docm" | "dotx" => docx(p),
        "pptx" | "potx" => pptx(p),
        "xlsx" | "xlsm" | "xlsb" | "xls" | "ods" => sheets(p, &e),
        "odt" | "odp" => odf(p, &e),
        "pdf" => pdf(p),
        "png" | "jpg" | "jpeg" | "gif" | "webp" | "bmp" => {
            let (w, h) = image::image_dimensions(p).map_err(|x| io_err(p, x))?;
            Ok(Doc { kind: e, meta: vec![("size".into(), format!("{w} x {h} pixels"))], text: String::new() })
        }
        "zip" => {
            let mut za = zip::ZipArchive::new(File::open(p).map_err(|x| io_err(p, x))?).map_err(|x| io_err(p, x))?;
            let mut text = String::new();
            for i in 0..za.len().min(2000) {
                if let Ok(f) = za.by_index(i) {
                    text.push_str(&format!("{}  ({} bytes)\n", f.name(), f.size()));
                }
            }
            Ok(Doc { kind: e, meta: vec![("entries".into(), za.len().to_string())], text })
        }
        _ => {
            let bytes = std::fs::read(p).map_err(|x| io_err(p, x))?;
            if bytes.iter().take(8000).any(|&c| c == 0) {
                return Err(format!("{} is a binary file this tool cannot read", p.display()));
            }
            let s = String::from_utf8_lossy(&bytes).into_owned();
            let text = if e == "html" || e == "htm" { html_text(&s) } else { s };
            let lines = text.lines().count();
            Ok(Doc { kind: if e.is_empty() { "text".into() } else { e }, meta: vec![("lines".into(), lines.to_string())], text })
        }
    }
}

pub fn read_document(a: &serde_json::Value) -> util::R {
    let p = util::path(util::req(a, "path")?);
    let max = util::n(a, "max_chars", 40_000).clamp(1000, 400_000) as usize;
    let d = extract(&p)?;
    let mut out = format!("{} ({})\n", p.display(), d.kind);
    for (k, v) in &d.meta {
        out.push_str(&format!("{k}: {v}\n"));
    }
    out.push_str(&format!("characters: {}\n\n", d.text.chars().count()));
    out.push_str(&util::clip(&d.text, max));
    Ok(out)
}
