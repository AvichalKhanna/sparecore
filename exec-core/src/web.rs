//! Web search, page reading and research, in this process: no search service to install.
//!
//! search: each query goes to every engine at once (DuckDuckGo's page, Wikipedia and Mwmbl's APIs;
//!   Brave's API with BRAVE_API_KEY; SPARECORE_SEARCH_URL: a SearXNG, RustXNG or FreeSearch). The
//!   answer is what arrived by the deadline (SPARECORE_SEARCH_MS, 1500 ms; when nothing has
//!   arrived, up to 5 s for the first), merged by reciprocal rank (a page several engines list
//!   ranks higher) and deduplicated by address. An engine that fails or is slow costs nothing more.
//! fetch: pages read in parallel, their main text taken out by rs-trafilatura (MIT/Apache-2.0).
//! research: search, the top pages read in parallel, their passages ranked against the question
//!   with BM25 (Tantivy, in memory), and only the best few hundred words returned: the model
//!   reads ~1,000 tokens instead of whole pages.
//! Results and pages are cached on disk (SPARECORE_WEBCACHE; searches 1 h, pages 24 h).
//!
//! Note: the engines' result pages are read as a browser would; their terms may not allow it.
//! An official API or a self-hosted SearXNG/RustXNG (SPARECORE_SEARCH_URL) is the clean setup.
use crate::util::{self, R};
use scraper::{Html, Selector};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Read;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

const UA: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

#[derive(Clone, Debug)]
pub struct Hit {
    pub title: String,
    pub url: String,
    pub snippet: String,
    pub engines: Vec<String>,
    pub score: f64,
}

fn agent(ms: u64) -> ureq::Agent {
    ureq::AgentBuilder::new().timeout(Duration::from_millis(ms)).user_agent(UA).redirects(5).build()
}
/// APIs that allow programs want them to say what they are
const API_UA: &str = "SpareCore-exec-core/0.1 (local AI agent tool)";
fn api_agent(ms: u64) -> ureq::Agent {
    ureq::AgentBuilder::new().timeout(Duration::from_millis(ms)).user_agent(API_UA).redirects(5).build()
}
fn http_err(e: ureq::Error) -> String {
    match e {
        ureq::Error::Status(code, _) => format!("HTTP {code}"),
        ureq::Error::Transport(t) => format!("{}", t.kind()),
    }
}
fn text_of(el: scraper::ElementRef) -> String {
    el.text().collect::<Vec<_>>().join(" ").split_whitespace().collect::<Vec<_>>().join(" ")
}
fn sel(s: &str) -> Selector {
    Selector::parse(s).expect("a fixed selector")
}
fn pct_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Some(v) = std::str::from_utf8(&b[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok()) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(if b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}
fn read_body(r: ureq::Response, max: u64) -> Result<Vec<u8>, String> {
    let mut v = Vec::new();
    r.into_reader().take(max).read_to_end(&mut v).map_err(|e| e.to_string())?;
    Ok(v)
}

// ------------------------------------------------------------------ the engines
/// DuckDuckGo challenges a program after a few searches: then it is left alone for 15 minutes
fn ddg_resting() -> Option<u64> {
    let t: u64 = std::fs::read_to_string(cache_dir().join("duckduckgo_rest")).ok()?.trim().parse().ok()?;
    let left = (t + 900).saturating_sub(now());
    (left > 0).then_some(left)
}
fn duckduckgo(q: &str, ms: u64) -> Result<Vec<Hit>, String> {
    if let Some(left) = ddg_resting() {
        return Err(format!("resting {}s more after a challenge", left));
    }
    let r = agent(ms).post("https://html.duckduckgo.com/html/").send_form(&[("q", q), ("kl", "wt-wt")]).map_err(http_err)?;
    let html = String::from_utf8_lossy(&read_body(r, 4 << 20)?).into_owned();
    let doc = Html::parse_document(&html);
    let (res, a, sn) = (sel("div.result"), sel("a.result__a"), sel(".result__snippet"));
    let mut out = Vec::new();
    for el in doc.select(&res) {
        if el.value().classes().any(|c| c == "result--ad") {
            continue;
        }
        let Some(link) = el.select(&a).next() else { continue };
        let href = link.value().attr("href").unwrap_or("");
        // links go through DuckDuckGo's redirect: the address is its uddg parameter
        let url = match href.find("uddg=") {
            Some(i) => pct_decode(href[i + 5..].split('&').next().unwrap_or("")),
            None => href.to_string(),
        };
        if !url.starts_with("http") {
            continue;
        }
        out.push(Hit { title: text_of(link), url, snippet: el.select(&sn).next().map(text_of).unwrap_or_default(), engines: vec!["duckduckgo".into()], score: 0.0 });
    }
    if out.is_empty() && html.contains("anomaly") {
        let _ = std::fs::create_dir_all(cache_dir());
        let _ = std::fs::write(cache_dir().join("duckduckgo_rest"), now().to_string());
        return Err("asked for a challenge (too many searches): resting 15 minutes".into());
    }
    Ok(out)
}

/// Brave's official API, with the user's own key (BRAVE_API_KEY)
fn brave_api(q: &str, ms: u64) -> Result<Vec<Hit>, String> {
    let key = std::env::var("BRAVE_API_KEY").map_err(|_| "no key".to_string())?;
    let v: Value = api_agent(ms)
        .get("https://api.search.brave.com/res/v1/web/search")
        .set("X-Subscription-Token", &key)
        .set("Accept", "application/json")
        .query("q", q)
        .query("count", "10")
        .call()
        .map_err(http_err)?
        .into_json()
        .map_err(|e| e.to_string())?;
    let strip = regex::Regex::new(r"<[^>]*>").unwrap();
    Ok(v.pointer("/web/results")
        .and_then(|r| r.as_array())
        .map(|r| {
            r.iter()
                .filter_map(|x| {
                    Some(Hit {
                        title: x.get("title")?.as_str()?.to_string(),
                        url: x.get("url")?.as_str()?.to_string(),
                        snippet: util::xml_unescape(&strip.replace_all(x.get("description").and_then(|d| d.as_str()).unwrap_or(""), "")),
                        engines: vec!["brave".into()],
                        score: 0.0,
                    })
                })
                .collect()
        })
        .unwrap_or_default())
}

/// Mwmbl: an open, independent index (small); free, no key
fn mwmbl(q: &str, ms: u64) -> Result<Vec<Hit>, String> {
    let v: Value = api_agent(ms).get("https://api.mwmbl.org/search/").query("s", q).call().map_err(http_err)?.into_json().map_err(|e| e.to_string())?;
    let join = |x: Option<&Value>| -> String {
        x.and_then(|t| t.as_array()).map(|t| t.iter().filter_map(|p| p.get("value").and_then(|v| v.as_str())).collect::<String>()).unwrap_or_default()
    };
    Ok(v.as_array()
        .map(|r| {
            r.iter()
                .take(10)
                .filter_map(|x| {
                    Some(Hit { title: join(x.get("title")), url: x.get("url")?.as_str()?.to_string(), snippet: join(x.get("extract")), engines: vec!["mwmbl".into()], score: 0.0 })
                })
                .collect()
        })
        .unwrap_or_default())
}

fn wikipedia(q: &str, ms: u64) -> Result<Vec<Hit>, String> {
    let v: Value = api_agent(ms).get("https://en.wikipedia.org/w/rest.php/v1/search/page").query("q", q).query("limit", "3").call().map_err(http_err)?.into_json().map_err(|e| e.to_string())?;
    let strip = regex::Regex::new(r"<[^>]*>").unwrap();
    Ok(v.get("pages")
        .and_then(|p| p.as_array())
        .map(|p| {
            p.iter()
                .filter_map(|x| {
                    let key = x.get("key")?.as_str()?;
                    Some(Hit {
                        title: x.get("title").and_then(|t| t.as_str()).unwrap_or(key).to_string(),
                        url: format!("https://en.wikipedia.org/wiki/{key}"),
                        snippet: util::xml_unescape(&strip.replace_all(x.get("excerpt").and_then(|e| e.as_str()).unwrap_or(""), "")),
                        engines: vec!["wikipedia".into()],
                        score: 0.0,
                    })
                })
                .collect()
        })
        .unwrap_or_default())
}

/// A SearXNG, RustXNG or FreeSearch: GET {url}/search with q, format=json; results[].{title,url,content}
fn service(base: &str, q: &str, ms: u64) -> Result<Vec<Hit>, String> {
    let v: Value = agent(ms)
        .get(&format!("{}/search", base.trim_end_matches('/')))
        .query("q", q)
        .query("format", "json")
        .query("max_results", "10")
        .call()
        .map_err(http_err)?
        .into_json()
        .map_err(|e| e.to_string())?;
    Ok(v.get("results")
        .and_then(|r| r.as_array())
        .map(|r| {
            r.iter()
                .filter_map(|x| {
                    Some(Hit {
                        title: x.get("title")?.as_str()?.to_string(),
                        url: x.get("url")?.as_str()?.to_string(),
                        snippet: x.get("content").and_then(|c| c.as_str()).unwrap_or("").to_string(),
                        engines: vec!["service".into()],
                        score: 0.0,
                    })
                })
                .collect()
        })
        .unwrap_or_default())
}

// ------------------------------------------------------------------ the cache
fn cache_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("SPARECORE_WEBCACHE") {
        return PathBuf::from(d);
    }
    if let Some(d) = std::env::var_os("SPARECORE_DOCINDEX") {
        return PathBuf::from(d).with_file_name("webcache");
    }
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    home.join(".sparecore").join("webcache")
}
fn key(kind: &str, s: &str) -> PathBuf {
    let mut h: u64 = 1469598103934665603;
    for b in kind.bytes().chain([0u8]).chain(s.bytes()) {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    cache_dir().join(format!("{kind}_{h:016x}.json"))
}
fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}
fn cache_get(kind: &str, s: &str, ttl: u64) -> Option<Value> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(key(kind, s)).ok()?).ok()?;
    if now().saturating_sub(v.get("t")?.as_u64()?) > ttl {
        return None;
    }
    v.get("v").cloned()
}
fn cache_put(kind: &str, s: &str, v: &Value) {
    let d = cache_dir();
    if std::fs::create_dir_all(&d).is_err() {
        return;
    }
    let _ = std::fs::write(key(kind, s), json!({"t": now(), "v": v}).to_string());
    // now and then: entries older than a week removed
    if now() % 37 == 0 {
        if let Ok(rd) = std::fs::read_dir(&d) {
            for e in rd.flatten() {
                if e.metadata().ok().and_then(|m| m.modified().ok()).and_then(|t| t.elapsed().ok()).is_some_and(|a| a.as_secs() > 7 * 86_400) {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
    }
}
fn hits_json(h: &[Hit]) -> Value {
    Value::Array(h.iter().map(|x| json!({"title": x.title, "url": x.url, "snippet": x.snippet, "engines": x.engines, "score": x.score})).collect())
}
fn hits_from(v: &Value) -> Vec<Hit> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|x| {
                    Some(Hit {
                        title: x.get("title")?.as_str()?.into(),
                        url: x.get("url")?.as_str()?.into(),
                        snippet: x.get("snippet").and_then(|s| s.as_str()).unwrap_or("").into(),
                        engines: x.get("engines").and_then(|e| e.as_array()).map(|e| e.iter().filter_map(|s| s.as_str().map(String::from)).collect()).unwrap_or_default(),
                        score: x.get("score").and_then(|s| s.as_f64()).unwrap_or(0.0),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

// ------------------------------------------------------------------ search
fn norm_url(u: &str) -> String {
    let u = u.split('#').next().unwrap_or(u);
    let u = u.trim_start_matches("https://").trim_start_matches("http://").trim_start_matches("www.");
    u.trim_end_matches('/').to_ascii_lowercase()
}

pub struct Searched {
    pub hits: Vec<Hit>,
    pub report: String,
}

/// Every query on every engine at once; what arrived by the deadline, merged.
pub fn search_many(queries: &[String], want: usize) -> Searched {
    let ck = queries.join("\u{1}");
    if let Some(v) = cache_get("search", &ck, 3600) {
        let hits = hits_from(&v);
        if !hits.is_empty() {
            return Searched { hits: hits.into_iter().take(want).collect(), report: "from the cache".into() };
        }
    }
    let deadline_ms: u64 = std::env::var("SPARECORE_SEARCH_MS").ok().and_then(|s| s.parse().ok()).unwrap_or(1500).clamp(300, 10_000);
    let ext = std::env::var("SPARECORE_SEARCH_URL").ok().filter(|s| !s.is_empty());
    let mut engines: Vec<(&str, fn(&str, u64) -> Result<Vec<Hit>, String>)> = vec![("duckduckgo", duckduckgo), ("wikipedia", wikipedia), ("mwmbl", mwmbl)];
    if std::env::var("BRAVE_API_KEY").is_ok_and(|k| !k.is_empty()) {
        engines.push(("brave", brave_api));
    }
    if let Ok(off) = std::env::var("SPARECORE_SEARCH_OFF") {
        engines.retain(|(n, _)| !off.split(',').any(|o| o.trim() == *n));
    }
    let (tx, rx) = mpsc::channel::<(String, usize, Result<Vec<Hit>, String>, u128)>();
    let t0 = Instant::now();
    let mut n = 0;
    let hard = deadline_ms.max(5000);
    for (qi, q) in queries.iter().enumerate() {
        for (name, f) in &engines {
            if *name == "duckduckgo" && qi >= 2 {
                continue; // a few searches at once is what gets it to challenge
            }
            let (tx, q, name, f) = (tx.clone(), q.clone(), name.to_string(), *f);
            std::thread::spawn(move || {
                let s = Instant::now();
                let r = f(&q, hard);
                let _ = tx.send((name, qi, r, s.elapsed().as_millis()));
            });
            n += 1;
        }
        if let Some(base) = ext.clone() {
            let (tx, q) = (tx.clone(), q.clone());
            std::thread::spawn(move || {
                let s = Instant::now();
                let r = service(&base, &q, hard);
                let _ = tx.send(("service".into(), qi, r, s.elapsed().as_millis()));
            });
            n += 1;
        }
    }
    drop(tx);
    let mut got: Vec<(String, usize, Vec<Hit>)> = Vec::new();
    let mut status: Vec<String> = Vec::new();
    let soft = Duration::from_millis(deadline_ms);
    let hard = Duration::from_millis(hard);
    for _ in 0..n {
        let el = t0.elapsed();
        // past the deadline: stop, unless nothing has come yet (then wait for the first, up to 5 s)
        let wait = if el < soft { soft - el } else if got.iter().all(|g| g.2.is_empty()) && el < hard { hard - el } else { break };
        match rx.recv_timeout(wait) {
            Ok((name, qi, Ok(h), ms)) => {
                status.push(format!("{name} {} in {ms} ms", h.len()));
                got.push((name, qi, h));
            }
            Ok((name, _, Err(e), ms)) => status.push(format!("{name} failed after {ms} ms ({})", util::cut(&e, 80))),
            Err(_) => break,
        }
    }
    // reciprocal rank fusion: each engine's list adds 1/(60 + rank) to a page
    let mut by: HashMap<String, Hit> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for (name, _, hits) in &got {
        for (rank, h) in hits.iter().enumerate() {
            let k = norm_url(&h.url);
            let e = by.entry(k.clone()).or_insert_with(|| {
                order.push(k.clone());
                Hit { engines: vec![], score: 0.0, ..h.clone() }
            });
            e.score += 1.0 / (60.0 + rank as f64);
            if !e.engines.contains(name) {
                e.engines.push(name.clone());
            }
            if e.snippet.len() < h.snippet.len() {
                e.snippet = h.snippet.clone();
            }
        }
    }
    let mut hits: Vec<Hit> = order.into_iter().filter_map(|k| by.remove(&k)).collect();
    hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    let report = format!("{} engines answered in {} ms ({})", got.len(), t0.elapsed().as_millis(), status.join(", "));
    if !hits.is_empty() {
        cache_put("search", &ck, &hits_json(&hits));
    }
    hits.truncate(want);
    Searched { hits, report }
}

fn queries_of(a: &Value) -> Result<Vec<String>, String> {
    let mut q = util::strings(a, "queries");
    if let Some(one) = util::s(a, "query").filter(|s| !s.trim().is_empty()) {
        q.insert(0, one.to_string());
    }
    q.retain(|s| !s.trim().is_empty());
    q.dedup();
    if q.is_empty() {
        return Err("`query` (or `queries`) is required".into());
    }
    q.truncate(6);
    Ok(q)
}

pub fn search(a: &Value) -> R {
    let qs = queries_of(a)?;
    let want = util::n(a, "max_results", 8).clamp(1, 30) as usize;
    let s = search_many(&qs, want);
    if s.hits.is_empty() {
        return Err(format!("no results for {} ({})", qs.join(" | "), s.report));
    }
    let mut out = format!("[{}]\n", s.report);
    for (i, h) in s.hits.iter().enumerate() {
        out.push_str(&format!("{}. {}\n   {}\n", i + 1, h.title, h.url));
        if !h.snippet.is_empty() {
            out.push_str(&format!("   {}\n", util::cut(&h.snippet, 300)));
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ reading pages
pub struct Page {
    pub url: String,
    pub title: String,
    pub text: String,
}

fn read_page(url: &str, ms: u64) -> Result<Page, String> {
    if let Some(v) = cache_get("page", url, 86_400) {
        return Ok(Page { url: url.into(), title: v["title"].as_str().unwrap_or("").into(), text: v["text"].as_str().unwrap_or("").into() });
    }
    // some sites (Wikipedia among them) refuse a program that looks like a browser: then as what it is
    let r = match agent(ms).get(url).call() {
        Err(ureq::Error::Status(403 | 429, _)) => api_agent(ms).get(url).call().map_err(http_err)?,
        r => r.map_err(http_err)?,
    };
    let ctype = r.header("content-type").unwrap_or("").to_ascii_lowercase();
    let body = read_body(r, 8 << 20)?;
    let page = if ctype.contains("pdf") || body.starts_with(b"%PDF") {
        let tmp = std::env::temp_dir().join(format!("exec_core_{}_{}.pdf", std::process::id(), now()));
        std::fs::write(&tmp, &body).map_err(|e| e.to_string())?;
        let d = crate::extract::extract(&tmp);
        let _ = std::fs::remove_file(&tmp);
        Page { url: url.into(), title: String::new(), text: d?.text }
    } else if ctype.contains("html") || ctype.is_empty() || body.trim_ascii_start().starts_with(b"<") {
        let opt = rs_trafilatura::Options { url: Some(url.to_string()), include_comments: false, ..Default::default() };
        match rs_trafilatura::extract_bytes_with_options(&body, &opt) {
            Ok(x) if x.content_text.trim().len() > 200 => Page { url: url.into(), title: x.metadata.title.unwrap_or_default(), text: x.content_text },
            // little main content found: the page's whole visible text
            _ => Page { url: url.into(), title: String::new(), text: crate::extract::html_text(&String::from_utf8_lossy(&body)) },
        }
    } else if ctype.starts_with("text/") || ctype.contains("json") {
        Page { url: url.into(), title: String::new(), text: String::from_utf8_lossy(&body).into_owned() }
    } else {
        return Err(format!("{ctype}: not a page to read"));
    };
    // lines trimmed, runs of blank lines made one
    let mut tidy = String::with_capacity(page.text.len());
    let mut blank = 0;
    for line in page.text.lines().map(str::trim) {
        if line.is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
        } else {
            blank = 0;
        }
        tidy.push_str(line);
        tidy.push('\n');
    }
    let page = Page { text: tidy.trim().to_string(), ..page };
    cache_put("page", url, &json!({"title": page.title, "text": page.text}));
    Ok(page)
}

/// Pages read in parallel; each by the deadline or not at all.
pub fn read_pages(urls: &[String], deadline_ms: u64) -> Vec<Result<Page, String>> {
    let (tx, rx) = mpsc::channel::<(usize, Result<Page, String>)>();
    for (i, u) in urls.iter().enumerate() {
        let (tx, u) = (tx.clone(), u.clone());
        std::thread::spawn(move || {
            let _ = tx.send((i, read_page(&u, deadline_ms)));
        });
    }
    drop(tx);
    let mut out: Vec<Option<Result<Page, String>>> = (0..urls.len()).map(|_| None).collect();
    let t0 = Instant::now();
    let dl = Duration::from_millis(deadline_ms + 500);
    for _ in 0..urls.len() {
        let el = t0.elapsed();
        if el >= dl {
            break;
        }
        match rx.recv_timeout(dl - el) {
            Ok((i, r)) => out[i] = Some(r),
            Err(_) => break,
        }
    }
    out.into_iter().map(|r| r.unwrap_or_else(|| Err("not read in time".into()))).collect()
}

pub fn fetch(a: &Value) -> R {
    let mut urls = util::strings(a, "urls");
    if let Some(u) = util::s(a, "url").filter(|u| !u.is_empty()) {
        urls.insert(0, u.to_string());
    }
    urls.retain(|u| u.starts_with("http://") || u.starts_with("https://"));
    if urls.is_empty() {
        return Err("`url` (or `urls`), starting with http:// or https://, is required".into());
    }
    urls.truncate(8);
    let max = util::n(a, "max_chars", 12_000).clamp(1000, 100_000) as usize / urls.len().max(1);
    let t0 = Instant::now();
    let pages = read_pages(&urls, 10_000);
    let mut out = format!("[read {} of {} pages in {} ms]\n", pages.iter().filter(|p| p.is_ok()).count(), urls.len(), t0.elapsed().as_millis());
    for (u, p) in urls.iter().zip(pages) {
        match p {
            Ok(p) => out.push_str(&format!("\n## {}\n{}\n\n{}\n", if p.title.is_empty() { &p.url } else { &p.title }, p.url, util::clip(p.text.trim(), max))),
            Err(e) => out.push_str(&format!("\n## {u}\n(could not be read: {})\n", util::cut(&e, 200))),
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ research
fn passages(text: &str, size: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for para in text.split('\n').map(str::trim).filter(|p| !p.is_empty()) {
        if cur.len() + para.len() > size && cur.len() > size / 3 {
            out.push(std::mem::take(&mut cur));
        }
        if para.len() > size * 2 {
            for piece in para.as_bytes().chunks(size) {
                out.push(String::from_utf8_lossy(piece).into_owned());
            }
            continue;
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(para);
    }
    if cur.len() > 40 {
        out.push(cur);
    }
    out
}

pub fn research(a: &Value) -> R {
    use tantivy::collector::TopDocs;
    use tantivy::query::QueryParser;
    use tantivy::schema::{Schema, Value as _, STORED, TEXT};
    use tantivy::{doc, Index, TantivyDocument};
    let question = util::req(a, "question")?.to_string();
    let mut qs = util::strings(a, "queries");
    if qs.is_empty() {
        qs.push(question.clone());
    }
    qs.truncate(6);
    let npages = util::n(a, "pages", 6).clamp(1, 12) as usize;
    let budget = util::n(a, "max_tokens", 1200).clamp(200, 6000) as usize * 4; // characters, ~4 a token
    let t0 = Instant::now();
    let s = search_many(&qs, npages.max(8));
    if s.hits.is_empty() {
        return Err(format!("the search found nothing ({})", s.report));
    }
    let t_search = t0.elapsed().as_millis();
    let urls: Vec<String> = s.hits.iter().take(npages).map(|h| h.url.clone()).collect();
    let pages = read_pages(&urls, util::n(a, "deadline_ms", 6000).clamp(1000, 30_000));
    let t_read = t0.elapsed().as_millis() - t_search;
    let read = pages.iter().filter(|p| p.is_ok()).count();

    // the passages, ranked against the question (and the queries) with BM25
    let mut sb = Schema::builder();
    let fb = sb.add_text_field("body", TEXT | STORED);
    let fs = sb.add_u64_field("src", STORED);
    let index = Index::create_in_ram(sb.build());
    let mut w = index.writer_with_num_threads(1, 15_000_000).map_err(|e| e.to_string())?;
    let mut total = 0usize;
    for (i, p) in pages.iter().enumerate() {
        if let Ok(p) = p {
            for ps in passages(&p.text, 700) {
                w.add_document(doc!(fb => ps, fs => i as u64)).map_err(|e| e.to_string())?;
                total += 1;
            }
        }
    }
    // a page that could not be read still has its search snippet
    for (i, h) in s.hits.iter().take(npages).enumerate() {
        if pages[i].is_err() && h.snippet.len() > 40 {
            w.add_document(doc!(fb => h.snippet.clone(), fs => i as u64)).map_err(|e| e.to_string())?;
            total += 1;
        }
    }
    w.commit().map_err(|e| e.to_string())?;
    let searcher = index.reader().map_err(|e| e.to_string())?.searcher();
    let qp = QueryParser::for_index(&index, vec![fb]);
    let (q, _) = qp.parse_query_lenient(&format!("{} {}", question, qs.join(" ")));
    let top = searcher.search(&q, &TopDocs::with_limit(60)).map_err(|e| e.to_string())?;
    let mut used = 0usize;
    let mut per: HashMap<u64, usize> = HashMap::new();
    let mut picked: Vec<(u64, String)> = Vec::new();
    for (_, addr) in top {
        let d: TantivyDocument = searcher.doc(addr).map_err(|e| e.to_string())?;
        let src = d.get_first(fs).and_then(|v| v.as_u64()).unwrap_or(0);
        let text = d.get_first(fb).and_then(|v| v.as_str()).unwrap_or("").to_string();
        let c = per.entry(src).or_insert(0);
        if *c >= 3 || used + text.len() > budget {
            continue; // at most 3 passages a page, within the budget
        }
        *c += 1;
        used += text.len();
        picked.push((src, text));
    }
    let mut out = format!(
        "[searched {} quer{} in {} ms: {}; read {read} of {} pages in {t_read} ms; {} passages ranked, {} kept]\n\nSources:\n",
        qs.len(),
        if qs.len() == 1 { "y" } else { "ies" },
        t_search,
        s.report,
        urls.len(),
        total,
        picked.len()
    );
    for (i, h) in s.hits.iter().take(npages).enumerate() {
        let why = match &pages[i] {
            Err(e) => format!(" (not read: {})", util::cut(e, 60)),
            Ok(_) => String::new(),
        };
        out.push_str(&format!("[{}] {} - {}{}\n", i + 1, h.title, h.url, why));
    }
    out.push_str("\nPassages (most relevant first):\n");
    for (src, text) in &picked {
        out.push_str(&format!("[{}] {}\n\n", src + 1, text.trim()));
    }
    if picked.is_empty() {
        out.push_str("(no passage matched the question; the sources above are the search's results)\n");
    }
    Ok(out)
}
