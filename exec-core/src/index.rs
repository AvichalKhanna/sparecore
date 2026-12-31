//! A full-text index of documents (Tantivy): files are read with the format parsers in extract.rs,
//! cut into passages, and searched with BM25. The index lives in SPARECORE_DOCINDEX (unset:
//! <home>/.sparecore/docindex) and is updated in place: a file unchanged since it was indexed is skipped.
use crate::extract;
use crate::util::{self, R};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::{Schema, Value as _, STORED, STRING, TEXT};
use tantivy::snippet::SnippetGenerator;
use tantivy::{doc, Index, IndexWriter, TantivyDocument, Term};

fn dir() -> PathBuf {
    if let Some(d) = std::env::var_os("SPARECORE_DOCINDEX") {
        return PathBuf::from(d);
    }
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    home.join(".sparecore").join("docindex")
}

/// The past conversations' index (recall): SPARECORE_MEMORY, else beside the document index
fn mem_dir() -> PathBuf {
    std::env::var_os("SPARECORE_MEMORY").map(PathBuf::from).unwrap_or_else(|| dir().with_file_name("memory_index"))
}
/// Where the chat writes its transcripts: SPARECORE_SESSIONS
fn sessions_dir() -> Option<PathBuf> {
    std::env::var_os("SPARECORE_SESSIONS").map(PathBuf::from)
}

fn open() -> Result<Index, String> {
    open_in(&dir())
}
fn open_in(d: &Path) -> Result<Index, String> {
    let d = d.to_path_buf();
    std::fs::create_dir_all(&d).map_err(|e| util::io_err(&d, e))?;
    if d.join("meta.json").exists() {
        return Index::open_in_dir(&d).map_err(|e| format!("the index in {} could not be opened: {e}", d.display()));
    }
    let mut b = Schema::builder();
    b.add_text_field("path", STRING | STORED);
    b.add_u64_field("chunk", STORED);
    b.add_text_field("title", TEXT | STORED);
    b.add_text_field("body", TEXT | STORED);
    Index::create_in_dir(&d, b.build()).map_err(|e| e.to_string())
}

fn manifest_in(d: &Path) -> PathBuf {
    d.join("sparecore_files.json")
}
fn mtime(p: &Path) -> u64 {
    p.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0)
}

/// Passages of about `size` characters, cut where paragraphs or lines end.
fn chunks(text: &str, size: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for para in text.split("\n\n") {
        for line in para.lines() {
            if cur.len() + line.len() > size && !cur.trim().is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            if line.len() > size {
                let mut rest = line;
                while rest.len() > size {
                    let cut = util::cut(rest, size).len().max(1);
                    let cut = rest[..cut].rfind(' ').filter(|&i| i > size / 2).unwrap_or(cut);
                    out.push(rest[..cut].to_string());
                    rest = &rest[cut..];
                }
                cur.push_str(rest);
            } else {
                cur.push_str(line);
            }
            cur.push('\n');
        }
        cur.push('\n');
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

pub fn index_docs(a: &Value) -> R {
    index_into(&util::path(util::req(a, "path")?), &dir())
}

fn index_into(root: &Path, at: &Path) -> R {
    let root = root.canonicalize().map_err(|e| util::io_err(root, e))?;
    // Windows' canonical form starts with \\?\ : the plain path is what the model reads and writes
    let root = PathBuf::from(root.to_string_lossy().trim_start_matches(r"\\?\").to_string());
    let index = open_in(at)?;
    let schema = index.schema();
    let (fp, fc, ft, fb) = (
        schema.get_field("path").map_err(|e| e.to_string())?,
        schema.get_field("chunk").map_err(|e| e.to_string())?,
        schema.get_field("title").map_err(|e| e.to_string())?,
        schema.get_field("body").map_err(|e| e.to_string())?,
    );
    let mut man: BTreeMap<String, u64> = std::fs::read_to_string(manifest_in(at)).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
    let mut w: IndexWriter = index.writer_with_num_threads(1, 40_000_000).map_err(|e| e.to_string())?;
    let files: Vec<PathBuf> = if root.is_file() {
        vec![root.clone()]
    } else {
        ignore::WalkBuilder::new(&root)
            .hidden(true)
            .build()
            .flatten()
            .filter(|e| e.file_type().is_some_and(|t| t.is_file()))
            .map(|e| e.into_path())
            .filter(|p| extract::KINDS.contains(&util::ext(p).as_str()))
            .take(20_000)
            .collect()
    };
    let (mut added, mut same, mut failed, mut passages) = (0, 0, Vec::new(), 0);
    for f in &files {
        let key = f.to_string_lossy().into_owned();
        let t = mtime(f);
        if man.get(&key) == Some(&t) {
            same += 1;
            continue;
        }
        if f.metadata().map(|m| m.len()).unwrap_or(0) > 60 << 20 {
            failed.push(format!("{key}: larger than 60 MB"));
            continue;
        }
        w.delete_term(Term::from_field_text(fp, &key));
        match extract::extract(f) {
            Ok(d) => {
                let title = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                for (i, c) in chunks(&d.text, 1500).into_iter().enumerate() {
                    w.add_document(doc!(fp => key.clone(), fc => i as u64, ft => title.clone(), fb => c)).map_err(|e| e.to_string())?;
                    passages += 1;
                }
                man.insert(key, t);
                added += 1;
            }
            Err(e) => failed.push(e),
        }
    }
    w.commit().map_err(|e| e.to_string())?;
    let _ = std::fs::write(manifest_in(at), serde_json::to_string(&man).unwrap_or_default());
    let mut s = format!(
        "indexed {added} files ({passages} passages), {same} unchanged since last time; {} files in the index ({})",
        man.len(),
        at.display()
    );
    if !failed.is_empty() {
        s.push_str(&format!("\n{} could not be read:\n{}", failed.len(), failed.iter().take(20).cloned().collect::<Vec<_>>().join("\n")));
    }
    Ok(s)
}

pub fn search_docs(a: &Value) -> R {
    let q = util::req(a, "query")?;
    let limit = util::n(a, "limit", 8).clamp(1, 50) as usize;
    let index = open()?;
    let schema = index.schema();
    let (fp, fc, ft, fb) = (
        schema.get_field("path").map_err(|e| e.to_string())?,
        schema.get_field("chunk").map_err(|e| e.to_string())?,
        schema.get_field("title").map_err(|e| e.to_string())?,
        schema.get_field("body").map_err(|e| e.to_string())?,
    );
    let reader = index.reader().map_err(|e| e.to_string())?;
    let searcher = reader.searcher();
    if searcher.num_docs() == 0 {
        return Ok("the index is empty: index_docs a folder first".into());
    }
    let mut qp = QueryParser::for_index(&index, vec![ft, fb]);
    qp.set_field_boost(ft, 2.0);
    let (query, _errors) = qp.parse_query_lenient(q);
    let top = searcher.search(&query, &TopDocs::with_limit(limit)).map_err(|e| e.to_string())?;
    if top.is_empty() {
        return Ok(format!("nothing in the index matches \"{q}\""));
    }
    let mut gen = SnippetGenerator::create(&searcher, &*query, fb).map_err(|e| e.to_string())?;
    gen.set_max_num_chars(400);
    let mut out = String::new();
    for (i, (score, addr)) in top.into_iter().enumerate() {
        let d: TantivyDocument = searcher.doc(addr).map_err(|e| e.to_string())?;
        let path = d.get_first(fp).and_then(|v| v.as_str()).unwrap_or("?").to_string();
        let chunk = d.get_first(fc).and_then(|v| v.as_u64()).unwrap_or(0);
        let snip = gen.snippet_from_doc(&d);
        let mut text = snip.fragment().split_whitespace().collect::<Vec<_>>().join(" ");
        if text.is_empty() {
            text = d.get_first(fb).and_then(|v| v.as_str()).map(|s| util::cut(s, 400).split_whitespace().collect::<Vec<_>>().join(" ")).unwrap_or_default();
        }
        out.push_str(&format!("{}. {path} (passage {chunk}, score {score:.2})\n   {text}\n", i + 1));
    }
    Ok(out)
}

/// What was said in earlier conversations: the transcripts (SPARECORE_SESSIONS) brought up to date in their own
/// index, then the passages that best match the query, with the session they come from (its date and time).
pub fn recall(a: &Value) -> R {
    let q = util::req(a, "query")?;
    let limit = util::n(a, "limit", 5).clamp(1, 20) as usize;
    let sess = sessions_dir().ok_or("no transcripts are kept (SPARECORE_SESSIONS is not set)")?;
    if !sess.is_dir() {
        return Ok("no earlier conversations yet".into());
    }
    let at = mem_dir();
    index_into(&sess, &at)?;
    let index = open_in(&at)?;
    let schema = index.schema();
    let (fp, fb) = (schema.get_field("path").map_err(|e| e.to_string())?, schema.get_field("body").map_err(|e| e.to_string())?);
    let searcher = index.reader().map_err(|e| e.to_string())?.searcher();
    if searcher.num_docs() == 0 {
        return Ok("no earlier conversations yet".into());
    }
    let qp = QueryParser::for_index(&index, vec![fb]);
    let (query, _) = qp.parse_query_lenient(q);
    let top = searcher.search(&query, &TopDocs::with_limit(limit)).map_err(|e| e.to_string())?;
    if top.is_empty() {
        return Ok(format!("nothing in earlier conversations matches \"{q}\""));
    }
    let mut out = String::new();
    for (i, (_, addr)) in top.into_iter().enumerate() {
        let d: TantivyDocument = searcher.doc(addr).map_err(|e| e.to_string())?;
        let path = d.get_first(fp).and_then(|v| v.as_str()).unwrap_or("?");
        let session = Path::new(path).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let body = d.get_first(fb).and_then(|v| v.as_str()).unwrap_or("");
        out.push_str(&format!("[{}] session {session}\n{}\n\n", i + 1, util::clip(body.trim(), 1200)));
    }
    Ok(out)
}
