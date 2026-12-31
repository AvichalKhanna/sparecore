//! Markdown read into blocks once, then written as DOCX, Typst (for PDF) or slides.
use pulldown_cmark::{Event, HeadingLevel, Options, Parser, Tag, TagEnd};

#[derive(Clone, Default, Debug)]
pub struct Span {
    pub text: String,
    pub bold: bool,
    pub italic: bool,
    pub code: bool,
}

#[derive(Clone, Debug)]
pub enum Block {
    Heading(u8, Vec<Span>),
    Para(Vec<Span>),
    /// a list item: its number when the list is numbered, its depth (0 at the top)
    Item(Option<u64>, usize, Vec<Span>),
    Code(String),
    Table(Vec<Vec<String>>),
    Quote(Vec<Span>),
    Rule,
}

pub fn plain(spans: &[Span]) -> String {
    spans.iter().map(|s| s.text.as_str()).collect()
}

fn level(l: HeadingLevel) -> u8 {
    match l {
        HeadingLevel::H1 => 1,
        HeadingLevel::H2 => 2,
        HeadingLevel::H3 => 3,
        HeadingLevel::H4 => 4,
        HeadingLevel::H5 => 5,
        HeadingLevel::H6 => 6,
    }
}

pub fn parse(md: &str) -> Vec<Block> {
    let mut out = Vec::new();
    let mut spans: Vec<Span> = Vec::new();
    let (mut bold, mut ital, mut quote) = (0, 0, 0);
    let mut lists: Vec<Option<u64>> = Vec::new();
    let mut code: Option<String> = None;
    let mut table: Option<Vec<Vec<String>>> = None;
    let mut row: Vec<String> = Vec::new();
    let mut cell: Option<String> = None;

    fn item(out: &mut Vec<Block>, lists: &mut [Option<u64>], spans: &mut Vec<Span>) {
        if spans.iter().all(|s| s.text.trim().is_empty()) {
            spans.clear();
            return;
        }
        let depth = lists.len().saturating_sub(1);
        let num = match lists.last_mut() {
            Some(Some(n)) => {
                let k = *n;
                *n += 1;
                Some(k)
            }
            _ => None,
        };
        out.push(Block::Item(num, depth, std::mem::take(spans)));
    }

    for ev in Parser::new_ext(md, Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH) {
        match ev {
            Event::Start(Tag::Heading { .. }) | Event::Start(Tag::Paragraph) => {
                if !lists.is_empty() && !spans.is_empty() {
                    spans.push(Span { text: " ".into(), ..Default::default() });
                }
            }
            Event::End(TagEnd::Heading(l)) => out.push(Block::Heading(level(l), std::mem::take(&mut spans))),
            Event::End(TagEnd::Paragraph) => {
                if lists.is_empty() {
                    let s = std::mem::take(&mut spans);
                    out.push(if quote > 0 { Block::Quote(s) } else { Block::Para(s) });
                }
            }
            Event::Start(Tag::List(start)) => {
                if !lists.is_empty() {
                    item(&mut out, &mut lists, &mut spans);
                }
                lists.push(start);
            }
            Event::End(TagEnd::List { .. }) => {
                lists.pop();
            }
            Event::End(TagEnd::Item) => item(&mut out, &mut lists, &mut spans),
            Event::Start(Tag::Strong) => bold += 1,
            Event::End(TagEnd::Strong) => bold -= 1,
            Event::Start(Tag::Emphasis) => ital += 1,
            Event::End(TagEnd::Emphasis) => ital -= 1,
            Event::Start(Tag::BlockQuote { .. }) => quote += 1,
            Event::End(TagEnd::BlockQuote { .. }) => quote -= 1,
            Event::Start(Tag::CodeBlock { .. }) => code = Some(String::new()),
            Event::End(TagEnd::CodeBlock) => out.push(Block::Code(code.take().unwrap_or_default().trim_end().to_string())),
            Event::Start(Tag::Table { .. }) => table = Some(Vec::new()),
            Event::End(TagEnd::Table) => {
                if let Some(t) = table.take() {
                    out.push(Block::Table(t));
                }
            }
            Event::Start(Tag::TableHead) | Event::Start(Tag::TableRow) => row.clear(),
            Event::End(TagEnd::TableHead) | Event::End(TagEnd::TableRow) => {
                if let Some(t) = table.as_mut() {
                    t.push(std::mem::take(&mut row));
                }
            }
            Event::Start(Tag::TableCell) => cell = Some(String::new()),
            Event::End(TagEnd::TableCell) => row.push(cell.take().unwrap_or_default()),
            Event::Code(t) => {
                if let Some(c) = cell.as_mut() {
                    c.push_str(&t);
                } else {
                    spans.push(Span { text: t.to_string(), code: true, ..Default::default() });
                }
            }
            Event::Text(t) | Event::Html(t) | Event::InlineHtml(t) => {
                let is_code = false;
                if let Some(c) = code.as_mut() {
                    c.push_str(&t);
                } else if let Some(c) = cell.as_mut() {
                    c.push_str(&t);
                } else {
                    spans.push(Span { text: t.to_string(), bold: bold > 0, italic: ital > 0, code: is_code });
                }
            }
            Event::SoftBreak => {
                if let Some(c) = cell.as_mut() {
                    c.push(' ')
                } else {
                    spans.push(Span { text: " ".into(), ..Default::default() })
                }
            }
            Event::HardBreak => spans.push(Span { text: "\n".into(), ..Default::default() }),
            Event::Rule => out.push(Block::Rule),
            _ => {}
        }
    }
    if !spans.is_empty() {
        out.push(Block::Para(spans));
    }
    out
}
