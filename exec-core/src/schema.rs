//! The tools as the model sees them (OpenAI `tools`), and which of them change something on the
//! computer (the chat asks before those run). The text is fixed: the same system prompt every run,
//! so the engine reads it once and keeps it on disk.
use serde_json::{json, Value};

fn tool(name: &str, desc: &str, props: Value, required: &[&str]) -> Value {
    json!({"type": "function", "function": {"name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}})
}
fn st(d: &str) -> Value {
    json!({"type": "string", "description": d})
}
fn int(d: &str) -> Value {
    json!({"type": "integer", "description": d})
}

/// Tools that change files, run programs or reach the network: the user is asked first.
pub const ACTS: &[&str] = &["write_file", "edit_file", "shell", "exec", "create_artifact", "edit_document", "convert_document", "image_edit", "web_fetch", "web_search", "research", "process_stop"];

pub fn tools() -> Value {
    let shell_name = if cfg!(windows) { "PowerShell" } else { "bash" };
    Value::Array(vec![
        tool("read_file", "Read a text or code file, with line numbers.", json!({"path": st("file path"), "offset": int("first line, from 1"), "limit": int("lines to read (2000)")}), &["path"]),
        tool("write_file", "Create or replace a text file with the given content. A long file (over ~300 lines) is written in parts: the first part, then the rest with append: true.", json!({"path": st("file path"), "content": st("the whole new content, or the next part with append"), "append": {"type": "boolean", "description": "add content to the end of the file instead of replacing it"}}), &["path", "content"]),
        tool("edit_file", "Replace an exact piece of a text file. old_text must appear once unless replace_all.",
            json!({"path": st("file path"), "old_text": st("text to find, copied exactly"), "new_text": st("its replacement"), "replace_all": {"type": "boolean"}}), &["path", "old_text", "new_text"]),
        tool("list_dir", "List a folder's files and folders.", json!({"path": st("folder (.)"), "depth": int("levels (1)")}), &[]),
        tool("find_files", "Find files by glob pattern, e.g. **/*.rs or *.docx.", json!({"pattern": st("glob"), "path": st("folder (.)")}), &["pattern"]),
        tool("grep", "Search file contents with a regular expression.", json!({"pattern": st("regex"), "path": st("folder or file (.)"), "glob": st("only files matching, e.g. *.py"), "ignore_case": {"type": "boolean"}, "max_results": int("100")}), &["pattern"]),
        tool("process_list", "The programs started with background: true, and whether each still runs.", json!({}), &[]),
        tool("process_output", "The recent output of a background program.", json!({"id": st("its id, like bg1"), "max_chars": int("6000")}), &["id"]),
        tool("process_stop", "Stop a background program and everything it started.", json!({"id": st("its id, like bg1")}), &["id"]),
        tool("shell", &format!("Run a command in a persistent {shell_name} session (its folder and variables carry over between calls)."),
            json!({"command": st("the command"), "cwd": st("folder to run in"), "timeout_s": int("seconds (120)"), "background": {"type": "boolean", "description": "true: start it and return at once, it keeps running (GUI apps, servers, watchers); stop it later with process_stop"}}), &["command"]),
        tool("exec", "Start a program directly with arguments, no shell (exact arguments, no quoting).",
            json!({"background": {"type": "boolean", "description": "true: keep it running in the background (GUI apps, servers)"}, "program": st("program name or path"), "args": {"type": "array", "items": {"type": "string"}}, "cwd": st("folder"), "stdin": st("text to send to its input"), "timeout_s": int("seconds (120)")}), &["program"]),
        tool("recall", "Search the user's earlier conversations with you (saved transcripts): what was made, decided or said before. Use it when the user refers to past work.", json!({"query": st("words to look for"), "limit": int("5")}), &["query"]),
        tool("research", "Answer a question from the web in one step: several searches at once, the top pages read in parallel, and only the passages most relevant to the question returned, with numbered sources. Prefer this to web_search + web_fetch.", json!({"question": st("what to find out"), "queries": {"type": "array", "items": {"type": "string"}, "description": "up to 6 different search phrasings (default: the question)"}, "pages": int("6"), "max_tokens": int("1200")}), &["question"]),
        tool("web_search", "Search the web (several engines at once). Returns titles, links and snippets.", json!({"query": st("search words"), "queries": {"type": "array", "items": {"type": "string"}, "description": "more phrasings, searched at the same time"}, "max_results": int("8")}), &["query"]),
        tool("web_fetch", "Read web pages (up to 8 at once) as plain text, main content only.", json!({"url": st("http(s) address"), "urls": {"type": "array", "items": {"type": "string"}}, "max_chars": int("12000")}), &[]),
        tool("read_document", "Read a document's text, tables and metadata: docx, pptx, xlsx, xls, ods, odt, pdf, html, csv, text.", json!({"path": st("file path"), "max_chars": int("40000")}), &["path"]),
        tool("index_docs", "Add a folder's (or a file's) documents to the full-text search index. Unchanged files are skipped.", json!({"path": st("folder or file")}), &["path"]),
        tool("search_docs", "Search the indexed documents (BM25). Returns files and matching passages.", json!({"query": st("words or a phrase in quotes"), "limit": int("8")}), &["query"]),
        tool("create_artifact",
            "Create a file: docx, pdf, pptx, xlsx, csv, md, html, json, yaml, svg or zip. docx/pdf/html/md take Markdown `content` \
             (pdf also raw `typst`). pptx takes `slides` [{title, bullets, table, image, notes}] or Markdown (each #/## starts a slide). \
             xlsx takes `sheets` [{name, rows}] or `rows`; a string starting with = is a formula. csv takes `rows`. json/yaml take `data`. \
             svg takes SVG `content` or `chart` {type: bar|line, title, labels, values, unit}. zip takes `files`. The file is reopened to check it.",
            json!({"path": st("output file"), "format": st("when the extension does not say"), "content": st("Markdown or text"), "typst": st("Typst source (pdf)"),
                   "slides": {"type": "array", "items": {"type": "object"}}, "sheets": {"type": "array", "items": {"type": "object"}},
                   "rows": {"type": "array", "items": {"type": "array"}}, "data": {"description": "any JSON value"}, "chart": {"type": "object"},
                   "files": {"type": "array", "items": {"type": "string"}}, "title": st("document title")}), &["path"]),
        tool("edit_document", "Replace text inside a docx or pptx, keeping its formatting and everything else in the file.",
            json!({"path": st("the document"), "replacements": {"type": "array", "items": {"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}}}}, "output": st("save as (default: in place)")}), &["path", "replacements"]),
        tool("convert_document", "Convert a document with LibreOffice, e.g. docx to pdf, pptx to pdf, xlsx to csv.", json!({"path": st("input file"), "to": st("target format, e.g. pdf"), "out_dir": st("folder")}), &["path", "to"]),
        tool("image_edit", "Resize, crop, rotate, grayscale or convert an image (png, jpg, webp, gif, bmp).",
            json!({"path": st("input image"), "output": st("output (its extension sets the format)"), "width": int("pixels"), "height": int("pixels"), "keep_aspect": {"type": "boolean"},
                   "crop": {"type": "array", "items": {"type": "integer"}, "description": "[x, y, width, height]"}, "rotate": int("90, 180 or 270"), "grayscale": {"type": "boolean"}}), &["path"]),
    ])
}
