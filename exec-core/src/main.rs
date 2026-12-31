//! exec-core: SpareCore's tool runtime. One program, one JSON interface.
//!
//!   exec-core serve          requests on stdin, one JSON object a line: {"id": 1, "tool": "read_file", "args": {...}}
//!                            answers on stdout, a line each: {"id": 1, "ok": true, "output": "..."} or {"id": 1, "ok": false, "error": "..."}
//!                            requests run at once, side by side; shell commands one after another (one session)
//!   exec-core tools          the tools as OpenAI `tools` JSON, and which ask the user first
//!   exec-core call NAME JSON one tool, once (for testing)
mod edit;
mod exec;
mod extract;
mod fsops;
mod index;
mod make;
mod md;
mod pdf;
mod schema;
mod util;
mod web;

use serde_json::{json, Value};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::Mutex;

struct Ctx {
    shell: Mutex<Option<exec::Shell>>,
}

async fn blocking<F>(f: F) -> util::R
where
    F: FnOnce() -> util::R + Send + 'static,
{
    tokio::task::spawn_blocking(f).await.map_err(|e| format!("the tool stopped: {e}"))?
}

async fn dispatch(ctx: &Ctx, tool: &str, a: Value) -> util::R {
    match tool {
        "read_file" => blocking(move || fsops::read_file(&a)).await,
        "write_file" => blocking(move || fsops::write_file(&a)).await,
        "edit_file" => blocking(move || fsops::edit_file(&a)).await,
        "list_dir" => blocking(move || fsops::list_dir(&a)).await,
        "find_files" => blocking(move || fsops::find_files(&a)).await,
        "grep" => blocking(move || fsops::grep(&a)).await,
        "shell" if util::b(&a, "background", false) => exec::start_background(&a).await,
        "exec" if util::b(&a, "background", false) => exec::start_background(&a).await,
        "shell" => exec::shell(&ctx.shell, &a).await,
        "exec" => exec::exec(&a).await,
        "process_list" => exec::process_list(&a),
        "process_output" => exec::process_output(&a),
        "process_stop" => exec::process_stop(&a),
        "web_search" => blocking(move || web::search(&a)).await,
        "web_fetch" => blocking(move || web::fetch(&a)).await,
        "recall" => blocking(move || index::recall(&a)).await,
        "research" => blocking(move || web::research(&a)).await,
        "read_document" => blocking(move || extract::read_document(&a)).await,
        "index_docs" => blocking(move || index::index_docs(&a)).await,
        "search_docs" => blocking(move || index::search_docs(&a)).await,
        "create_artifact" => blocking(move || make::create(&a)).await,
        "edit_document" => blocking(move || edit::edit_document(&a)).await,
        "convert_document" => blocking(move || edit::convert_document(&a)).await,
        "image_edit" => blocking(move || edit::image_edit(&a)).await,
        _ => Err(format!("there is no tool named `{tool}`")),
    }
}

fn answer(id: &Value, r: util::R) -> Value {
    match r {
        Ok(o) => json!({"id": id, "ok": true, "output": util::clip(&o, 60_000)}),
        Err(e) => json!({"id": id, "ok": false, "error": util::clip(&e, 8_000)}),
    }
}

async fn serve() {
    let ctx = Arc::new(Ctx { shell: Mutex::new(None) });
    let out = Arc::new(Mutex::new(tokio::io::stdout()));
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let mut tasks = tokio::task::JoinSet::new();
    while let Ok(Some(line)) = lines.next_line().await {
        if line.trim().is_empty() {
            continue;
        }
        let (ctx, out) = (ctx.clone(), out.clone());
        tasks.spawn(async move {
            let reply = match serde_json::from_str::<Value>(&line) {
                Ok(req) => {
                    let id = req.get("id").cloned().unwrap_or(Value::Null);
                    let tool = req.get("tool").and_then(|t| t.as_str()).unwrap_or("").to_string();
                    let args = match req.get("args") {
                        Some(Value::String(s)) => serde_json::from_str(s).unwrap_or(Value::Null), // arguments as the model sent them
                        Some(v) => v.clone(),
                        None => json!({}),
                    };
                    if !args.is_object() {
                        answer(&id, Err("the arguments are not a JSON object".into()))
                    } else {
                        answer(&id, dispatch(&ctx, &tool, args).await)
                    }
                }
                Err(e) => answer(&Value::Null, Err(format!("the request is not JSON: {e}"))),
            };
            let mut o = out.lock().await;
            let _ = o.write_all(format!("{reply}\n").as_bytes()).await;
            let _ = o.flush().await;
        });
        while tasks.try_join_next().is_some() {}
    }
    exec::stop_all_background(); // the chat closed: nothing left running
    while tasks.join_next().await.is_some() {}
}

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        None | Some("serve") => serve().await,
        Some("tools") => println!("{}", json!({"tools": schema::tools(), "ask": schema::ACTS, "version": env!("CARGO_PKG_VERSION")})),
        Some("call") => {
            let tool = args.get(2).cloned().unwrap_or_default();
            let a: Value = match serde_json::from_str(args.get(3).map(String::as_str).unwrap_or("{}")) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("the arguments are not JSON: {e}");
                    std::process::exit(2);
                }
            };
            let ctx = Ctx { shell: Mutex::new(None) };
            match dispatch(&ctx, &tool, a).await {
                Ok(o) => println!("{o}"),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some("--version") => println!("exec-core {}", env!("CARGO_PKG_VERSION")),
        Some(other) => {
            eprintln!("unknown command {other}: exec-core [serve | tools | call NAME JSON | --version]");
            std::process::exit(2);
        }
    }
}
