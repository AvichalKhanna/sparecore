//! PDF with Typst, compiled in this process (fonts built in): from Markdown, or from Typst source.
use crate::md::{Block, Span};
use crate::util;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use typst::diag::{FileError, FileResult};
use typst::foundations::{Bytes, Datetime};
use typst::layout::PagedDocument;
use typst::syntax::{FileId, Source, VirtualPath};
use typst::text::{Font, FontBook};
use typst::utils::LazyHash;
use typst::{Library, World};

struct Fonts {
    book: LazyHash<FontBook>,
    fonts: Vec<Font>,
}
fn fonts() -> &'static Fonts {
    static F: OnceLock<Fonts> = OnceLock::new();
    F.get_or_init(|| {
        let fonts: Vec<Font> = typst_assets::fonts().flat_map(|data| Font::iter(Bytes::new(data))).collect();
        Fonts { book: LazyHash::new(FontBook::from_fonts(&fonts)), fonts }
    })
}

struct Doc {
    lib: LazyHash<Library>,
    main: Source,
    root: PathBuf,
}
impl World for Doc {
    fn library(&self) -> &LazyHash<Library> {
        &self.lib
    }
    fn book(&self) -> &LazyHash<FontBook> {
        &fonts().book
    }
    fn main(&self) -> FileId {
        self.main.id()
    }
    fn source(&self, id: FileId) -> FileResult<Source> {
        if id == self.main.id() {
            return Ok(self.main.clone());
        }
        let p = id.vpath().resolve(&self.root).ok_or(FileError::AccessDenied)?;
        let t = std::fs::read_to_string(&p).map_err(|e| FileError::from_io(e, &p))?;
        Ok(Source::new(id, t))
    }
    fn file(&self, id: FileId) -> FileResult<Bytes> {
        let p = id.vpath().resolve(&self.root).ok_or(FileError::AccessDenied)?;
        std::fs::read(&p).map(Bytes::new).map_err(|e| FileError::from_io(e, &p))
    }
    fn font(&self, index: usize) -> Option<Font> {
        fonts().fonts.get(index).cloned()
    }
    fn today(&self, _offset: Option<i64>) -> Option<Datetime> {
        let (y, m, d) = util::today();
        Datetime::from_ymd(y, m, d)
    }
}

/// Typst source to PDF bytes; images and files it names are read from `root`.
pub fn compile(src: &str, root: &Path) -> Result<Vec<u8>, String> {
    let world = Doc {
        lib: LazyHash::new(Library::default()),
        main: Source::new(FileId::new(None, VirtualPath::new("main.typ")), src.to_string()),
        root: root.to_path_buf(),
    };
    let doc: PagedDocument = typst::compile(&world).output.map_err(|errs| {
        let mut s = String::from("Typst could not compile the document:");
        for e in errs.iter().take(8) {
            let at = world.main.range(e.span).map(|r| {
                let line = src[..r.start.min(src.len())].matches('\n').count() + 1;
                format!(" (line {line})")
            });
            s.push_str(&format!("\n- {}{}", e.message, at.unwrap_or_default()));
        }
        s
    })?;
    typst_pdf::pdf(&doc, &typst_pdf::PdfOptions::default()).map_err(|errs| {
        format!("the PDF could not be written: {}", errs.iter().map(|e| e.message.to_string()).collect::<Vec<_>>().join("; "))
    })
}

/// Text that Typst reads literally.
fn esc(t: &str) -> String {
    let mut o = String::with_capacity(t.len() + 8);
    for c in t.chars() {
        if matches!(c, '\\' | '*' | '_' | '`' | '$' | '#' | '@' | '<' | '>' | '[' | ']' | '~' | '=' | '-' | '+' | '/' | '"' | '\'') {
            o.push('\\');
        }
        o.push(c);
    }
    o
}
fn strlit(t: &str) -> String {
    format!("\"{}\"", t.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n").replace('\r', ""))
}
fn spans(v: &[Span]) -> String {
    let mut o = String::new();
    for s in v {
        if s.text.is_empty() {
            continue;
        }
        if s.code {
            o.push_str(&format!("#raw({})", strlit(&s.text)));
            continue;
        }
        let lines: Vec<String> = s.text.split('\n').map(esc).collect();
        let mut t = lines.join(" \\\n");
        if s.italic {
            t = format!("#emph[{t}]");
        }
        if s.bold {
            t = format!("#strong[{t}]");
        }
        o.push_str(&t);
    }
    o
}

/// Markdown blocks as a Typst document: A4, a serif body, tables with a header row.
pub fn typst_from(blocks: &[Block], title: Option<&str>) -> String {
    let mut o = String::from(
        "#set page(paper: \"a4\", margin: (x: 2.2cm, y: 2.4cm), numbering: \"1\")\n\
         #set text(font: \"Libertinus Serif\", size: 11pt)\n\
         #set par(justify: true)\n\
         #show raw: set text(font: \"DejaVu Sans Mono\", size: 9pt)\n\
         #show heading: set block(above: 1.2em, below: 0.7em)\n\n",
    );
    if let Some(t) = title.filter(|t| !t.is_empty()) {
        o.push_str(&format!("#set document(title: {})\n\n", strlit(t)));
    }
    let mut in_list = false;
    for b in blocks {
        let is_item = matches!(b, Block::Item(..));
        if in_list && !is_item {
            o.push('\n');
        }
        in_list = is_item;
        match b {
            Block::Heading(l, s) => o.push_str(&format!("{} {}\n\n", "=".repeat(*l as usize), spans(s))),
            Block::Para(s) => o.push_str(&format!("{}\n\n", spans(s))),
            Block::Quote(s) => o.push_str(&format!("#quote(block: true)[{}]\n\n", spans(s))),
            Block::Item(num, depth, s) => {
                let mark = match num {
                    Some(n) => format!("{n}."),
                    None => "-".into(),
                };
                o.push_str(&format!("{}{mark} {}\n", "  ".repeat(*depth), spans(s)));
            }
            Block::Code(c) => o.push_str(&format!("#block(fill: luma(245), inset: 8pt, radius: 3pt, width: 100%)[#raw(block: true, {})]\n\n", strlit(c))),
            Block::Table(rows) => {
                let cols = rows.iter().map(|r| r.len()).max().unwrap_or(1).max(1);
                o.push_str(&format!("#table(columns: {cols}, inset: 6pt, stroke: 0.5pt + luma(160),\n"));
                for (i, r) in rows.iter().enumerate() {
                    for c in 0..cols {
                        let t = esc(r.get(c).map(|s| s.as_str()).unwrap_or(""));
                        o.push_str(&if i == 0 { format!("  [#strong[{t}]],") } else { format!("  [{t}],") });
                    }
                    o.push('\n');
                }
                o.push_str(")\n\n");
            }
            Block::Rule => o.push_str("#line(length: 100%, stroke: 0.5pt + luma(160))\n\n"),
        }
    }
    o
}
