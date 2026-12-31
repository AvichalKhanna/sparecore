//! Native file operations: read, write, edit, list, find, grep. No shell in between.
use crate::util::{self, io_err, R};
use serde_json::Value;
use std::fs;
use std::path::Path;

const OFFICE: &[&str] = &["docx", "pptx", "xlsx", "xls", "xlsm", "ods", "odt", "pdf"];

pub fn read_file(a: &Value) -> R {
    let p = util::path(util::req(a, "path")?);
    let bytes = fs::read(&p).map_err(|e| io_err(&p, e))?;
    let e = util::ext(&p);
    if OFFICE.contains(&e.as_str()) {
        return Err(format!("{} is a .{e} file: use read_document", p.display()));
    }
    if bytes.iter().take(8000).any(|&c| c == 0) {
        return Err(format!("{} is binary ({} bytes)", p.display(), bytes.len()));
    }
    let text = String::from_utf8_lossy(&bytes);
    let off = util::n(a, "offset", 1).max(1) as usize;
    let lim = util::n(a, "limit", 2000).clamp(1, 20_000) as usize;
    let lines: Vec<&str> = text.lines().collect();
    let mut out = String::new();
    for (i, l) in lines.iter().enumerate().skip(off - 1).take(lim) {
        out.push_str(&format!("{:>6}\t{}\n", i + 1, util::cut(l, 2000)));
    }
    if off - 1 + lim < lines.len() {
        out.push_str(&format!("[lines {}-{} of {}: give offset to read on]\n", off, off - 1 + lim, lines.len()));
    }
    if lines.is_empty() {
        out.push_str("[the file is empty]\n");
    }
    Ok(out)
}

pub fn write_file(a: &Value) -> R {
    let p = util::path(util::req(a, "path")?);
    let content = util::s(a, "content").ok_or("`content` is required")?;
    if let Some(dir) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(dir).map_err(|e| io_err(dir, e))?;
    }
    let existed = p.exists();
    if util::b(a, "append", false) {
        // the rest of a file written in parts (a long file, or one whose writing was cut off)
        use std::io::Write;
        let mut f = fs::OpenOptions::new().create(true).append(true).open(&p).map_err(|e| io_err(&p, e))?;
        f.write_all(content.as_bytes()).map_err(|e| io_err(&p, e))?;
        let total = fs::read_to_string(&p).map(|t| t.lines().count()).unwrap_or(0);
        return Ok(format!("appended {} lines to {} (now {total} lines)", content.lines().count(), p.display()));
    }
    fs::write(&p, content).map_err(|e| io_err(&p, e))?;
    Ok(format!("{} {} ({} bytes, {} lines)", if existed { "replaced" } else { "created" }, p.display(), content.len(), content.lines().count()))
}

pub fn edit_file(a: &Value) -> R {
    let p = util::path(util::req(a, "path")?);
    let old = util::s(a, "old_text").filter(|s| !s.is_empty()).ok_or("`old_text` is required")?;
    let new = util::s(a, "new_text").ok_or("`new_text` is required")?;
    let all = util::b(a, "replace_all", false);
    let text = fs::read_to_string(&p).map_err(|e| io_err(&p, e))?;
    // a file with Windows line ends: the model's \n are matched as \r\n
    let (old, new) = if text.contains("\r\n") && !old.contains("\r\n") {
        (old.replace('\n', "\r\n"), new.replace("\r\n", "\n").replace('\n', "\r\n"))
    } else {
        (old.to_string(), new.to_string())
    };
    let count = text.matches(&old).count();
    if count == 0 {
        return Err(format!("old_text was not found in {}: read the file and copy the text exactly", p.display()));
    }
    if count > 1 && !all {
        return Err(format!("old_text is in {} {count} times: give more of the text around it, or replace_all", p.display()));
    }
    let out = if all { text.replace(&old, &new) } else { text.replacen(&old, &new, 1) };
    fs::write(&p, &out).map_err(|e| io_err(&p, e))?;
    Ok(format!("{}: {count} replacement{}", p.display(), if count == 1 { "" } else { "s" }))
}

fn walker(root: &Path, depth: Option<usize>) -> ignore::Walk {
    ignore::WalkBuilder::new(root).max_depth(depth).hidden(true).git_ignore(true).git_global(false).parents(true).build()
}
fn rel(root: &Path, p: &Path) -> String {
    p.strip_prefix(root).unwrap_or(p).to_string_lossy().replace('\\', "/")
}

pub fn list_dir(a: &Value) -> R {
    let root = util::path(util::s(a, "path").unwrap_or("."));
    if !root.is_dir() {
        return Err(format!("{} is not a folder", root.display()));
    }
    let depth = util::n(a, "depth", 1).clamp(1, 6) as usize;
    let mut out = Vec::new();
    let mut more = 0usize;
    for e in walker(&root, Some(depth)).flatten() {
        if e.depth() == 0 {
            continue;
        }
        if out.len() >= 1000 {
            more += 1;
            continue;
        }
        let r = rel(&root, e.path());
        if e.file_type().is_some_and(|t| t.is_dir()) {
            out.push(format!("{r}/"));
        } else {
            let size = e.metadata().map(|m| m.len()).unwrap_or(0);
            out.push(format!("{r}  ({})", human(size)));
        }
    }
    out.sort();
    let mut s = format!("{} ({} entries{})\n", root.display(), out.len() + more, if more > 0 { format!(", first 1000 shown") } else { String::new() });
    s.push_str(&out.join("\n"));
    Ok(s)
}

pub fn human(b: u64) -> String {
    match b {
        b if b >= 1 << 30 => format!("{:.1} GB", b as f64 / (1u64 << 30) as f64),
        b if b >= 1 << 20 => format!("{:.1} MB", b as f64 / (1u64 << 20) as f64),
        b if b >= 1 << 10 => format!("{:.1} KB", b as f64 / 1024.0),
        b => format!("{b} B"),
    }
}

pub fn find_files(a: &Value) -> R {
    let pat = util::req(a, "pattern")?;
    let root = util::path(util::s(a, "path").unwrap_or("."));
    let glob = globset::GlobBuilder::new(pat).literal_separator(false).case_insensitive(cfg!(windows)).build().map_err(|e| e.to_string())?.compile_matcher();
    let by_name = !pat.contains('/');
    let mut out = Vec::new();
    for e in walker(&root, None).flatten() {
        if !e.file_type().is_some_and(|t| t.is_file()) {
            continue;
        }
        let r = rel(&root, e.path());
        let hit = glob.is_match(&r) || (by_name && glob.is_match(e.file_name()));
        if hit {
            out.push(r);
            if out.len() >= 500 {
                break;
            }
        }
    }
    if out.is_empty() {
        return Ok(format!("no files match {pat} under {}", root.display()));
    }
    out.sort();
    Ok(format!("{} files{}\n{}", out.len(), if out.len() >= 500 { " (first 500)" } else { "" }, out.join("\n")))
}

pub fn grep(a: &Value) -> R {
    let pat = util::req(a, "pattern")?;
    let root = util::path(util::s(a, "path").unwrap_or("."));
    let re = regex::RegexBuilder::new(pat).case_insensitive(util::b(a, "ignore_case", false)).build().map_err(|e| e.to_string())?;
    let filter = match util::s(a, "glob") {
        Some(g) if !g.is_empty() => Some(globset::Glob::new(g).map_err(|e| e.to_string())?.compile_matcher()),
        _ => None,
    };
    let max = util::n(a, "max_results", 100).clamp(1, 1000) as usize;
    let mut out = Vec::new();
    let files: Vec<std::path::PathBuf> = if root.is_file() {
        vec![root.clone()]
    } else {
        walker(&root, None)
            .flatten()
            .filter(|e| e.file_type().is_some_and(|t| t.is_file()))
            .filter(|e| filter.as_ref().map_or(true, |g| g.is_match(e.file_name()) || g.is_match(rel(&root, e.path()))))
            .map(|e| e.into_path())
            .collect()
    };
    'files: for f in files {
        let Ok(bytes) = fs::read(&f) else { continue };
        if bytes.len() > 20 << 20 || bytes.iter().take(8000).any(|&c| c == 0) {
            continue;
        }
        let text = String::from_utf8_lossy(&bytes);
        for (i, line) in text.lines().enumerate() {
            if re.is_match(line) {
                out.push(format!("{}:{}: {}", rel(if root.is_file() { root.parent().unwrap_or(&root) } else { &root }, &f), i + 1, util::cut(line.trim_end(), 300)));
                if out.len() >= max {
                    break 'files;
                }
            }
        }
    }
    if out.is_empty() {
        return Ok(format!("no lines match /{pat}/ under {}", root.display()));
    }
    Ok(format!("{} matches{}\n{}", out.len(), if out.len() >= max { " (limit reached)" } else { "" }, out.join("\n")))
}
