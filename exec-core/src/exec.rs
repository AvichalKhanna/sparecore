//! Command execution. `exec`: a program started directly (CreateProcessW on Windows, posix_spawn
//! elsewhere), no shell. `shell`: one persistent PowerShell (bash elsewhere) kept between calls, so
//! its folder and variables carry over and no shell starts per command. Every process runs in a Job
//! Object (a process group elsewhere): a timeout ends it and everything it started.
use crate::util::{self, R};
use serde_json::Value;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

#[cfg(windows)]
mod job {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{AssignProcessToJobObject, CreateJobObjectW, TerminateJobObject};
    /// A Windows Job Object: the processes it holds, and all they start, end together.
    pub struct Job(HANDLE);
    unsafe impl Send for Job {}
    unsafe impl Sync for Job {}
    impl Job {
        pub fn new() -> Option<Job> {
            let h = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if h.is_null() {
                None
            } else {
                Some(Job(h))
            }
        }
        pub fn assign(&self, child: &tokio::process::Child) {
            if let Some(h) = child.raw_handle() {
                unsafe { AssignProcessToJobObject(self.0, h as HANDLE) };
            }
        }
        pub fn kill(&self) {
            unsafe { TerminateJobObject(self.0, 1) };
        }
    }
    impl Drop for Job {
        fn drop(&mut self) {
            unsafe { CloseHandle(self.0) };
        }
    }
}

/// What ends a process tree: its Job Object on Windows, its process group elsewhere.
struct Tree {
    #[cfg(windows)]
    job: Option<job::Job>,
    #[cfg(unix)]
    pgid: Option<i32>,
}
impl Tree {
    fn of(child: &Child) -> Tree {
        #[cfg(windows)]
        {
            let job = job::Job::new();
            if let Some(j) = &job {
                j.assign(child);
            }
            Tree { job }
        }
        #[cfg(unix)]
        {
            Tree { pgid: child.id().map(|p| p as i32) }
        }
    }
    fn kill(&self) {
        #[cfg(windows)]
        if let Some(j) = &self.job {
            j.kill();
        }
        #[cfg(unix)]
        if let Some(p) = self.pgid {
            let _ = nix::sys::signal::killpg(nix::unistd::Pid::from_raw(p), nix::sys::signal::Signal::SIGKILL);
        }
    }
}

fn no_window(cmd: &mut Command) {
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    #[cfg(unix)]
    cmd.process_group(0);
}

/// A file opened with the app the system gives it (Windows: as Explorer would), left running.
fn open_default(p: &std::path::Path) -> R {
    // Explorer reads only a full Windows path (backslashes): anything else opens Documents instead
    let full = std::fs::canonicalize(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let shown = full.to_string_lossy().trim_start_matches(r"\\?\").to_string();
    let p = std::path::Path::new(&shown);
    #[cfg(windows)]
    let r = std::process::Command::new("explorer.exe").arg(p).spawn();
    #[cfg(target_os = "macos")]
    let r = std::process::Command::new("open").arg(p).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = std::process::Command::new("xdg-open").arg(p).spawn();
    r.map_err(|e| format!("{} could not be opened: {e}", p.display()))?;
    Ok(format!("opened {} with its default app", p.display()))
}

/// A web address opened in the default browser.
fn open_url(u: &str) -> R {
    #[cfg(windows)]
    let r = std::process::Command::new("explorer.exe").arg(u).spawn();
    #[cfg(target_os = "macos")]
    let r = std::process::Command::new("open").arg(u).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = std::process::Command::new("xdg-open").arg(u).spawn();
    r.map_err(|e| format!("{u} could not be opened: {e}"))?;
    Ok(format!("opened {u} in the browser"))
}

/// A program and its arguments, started directly: no shell between, no quoting to get wrong.
pub async fn exec(a: &Value) -> R {
    let prog = util::req(a, "program")?;
    // a document (pptx, pdf, docx, png, html...) is opened with its default app, as a double-click would
    let doc = util::path(prog);
    let runnable = ["exe", "com", "bat", "cmd", "ps1", "msi", "sh", ""].contains(&util::ext(&doc).as_str());
    if doc.is_file() && !runnable {
        return open_default(&doc);
    }
    let args = util::strings(a, "args");
    // "start", "open", "explorer", "Invoke-Item" with a file or a web address: opened as a double-click would
    // ("start" is part of cmd.exe and "ii" of PowerShell, not programs that can be run on their own)
    let opener = ["start", "open", "xdg-open", "explorer", "explorer.exe", "invoke-item", "ii"].contains(&prog.to_lowercase().as_str());
    if opener {
        for x in args.iter().filter(|x| !x.is_empty() && !x.starts_with('/') && !x.starts_with('-')) {
            if x.starts_with("http://") || x.starts_with("https://") {
                return open_url(x);
            }
            let f = util::path(x);
            if f.exists() {
                return open_default(&f);
            }
        }
        if prog.eq_ignore_ascii_case("start") {
            return Err("start is part of cmd.exe, not a program: give the file or web address to open as args, e.g. {\"program\": \"start\", \"args\": [\"C:\\\\path\\\\file.html\"]}".into());
        }
    }
    let timeout = util::n(a, "timeout_s", 120).clamp(1, 3600);
    let stdin = util::s(a, "stdin").map(String::from);
    let mut cmd = Command::new(prog);
    cmd.args(&args).stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(if stdin.is_some() { Stdio::piped() } else { Stdio::null() });
    if let Some(c) = util::s(a, "cwd").filter(|c| !c.is_empty()) {
        cmd.current_dir(util::path(c));
    }
    no_window(&mut cmd);
    let t0 = Instant::now();
    let mut child = cmd.spawn().map_err(|e| format!("{prog} could not start: {e}"))?;
    let tree = Tree::of(&child);
    if let (Some(text), Some(mut si)) = (stdin, child.stdin.take()) {
        tokio::spawn(async move {
            let _ = si.write_all(text.as_bytes()).await;
        });
    }
    let mut so = child.stdout.take().ok_or("no stdout")?;
    let mut se = child.stderr.take().ok_or("no stderr")?;
    let ro = tokio::spawn(async move {
        let mut b = Vec::new();
        let _ = so.read_to_end(&mut b).await;
        b
    });
    let re = tokio::spawn(async move {
        let mut b = Vec::new();
        let _ = se.read_to_end(&mut b).await;
        b
    });
    let status = tokio::time::timeout(Duration::from_secs(timeout), child.wait()).await;
    let timed_out = status.is_err();
    if timed_out {
        tree.kill();
        let _ = child.kill().await;
    }
    // a program that left something running in the background keeps the pipes open: what came
    // within 2 s is the output, and what it started keeps running
    let grace = Duration::from_secs(2);
    let out = tokio::time::timeout(grace, ro).await.ok().and_then(|r| r.ok()).unwrap_or_default();
    let err = tokio::time::timeout(grace, re).await.ok().and_then(|r| r.ok()).unwrap_or_default();
    let code = match status {
        Ok(Ok(s)) => s.code().map(|c| c.to_string()).unwrap_or_else(|| "none (killed)".into()),
        Ok(Err(e)) => format!("unknown ({e})"),
        Err(_) => format!("none: stopped after the {timeout} s limit"),
    };
    let mut s = format!("exit code {code} in {:.1} s\n", t0.elapsed().as_secs_f64());
    let (out, err) = (String::from_utf8_lossy(&out), String::from_utf8_lossy(&err));
    if !out.trim().is_empty() {
        s.push_str("--- stdout ---\n");
        s.push_str(&util::clip(&out, 30_000));
        s.push('\n');
    }
    if !err.trim().is_empty() {
        s.push_str("--- stderr ---\n");
        s.push_str(&util::clip(&err, 12_000));
        s.push('\n');
    }
    Ok(s)
}

/// The persistent shell: PowerShell on Windows (pwsh when installed), bash elsewhere.
pub struct Shell {
    child: Child,
    stdin: ChildStdin,
    out: BufReader<ChildStdout>,
    err: Arc<Mutex<Vec<u8>>>,
    tree: Tree,
    n: u64,
    pub name: String,
}

fn which(name: &str) -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(name)).find(|p| p.is_file())
}

impl Shell {
    pub async fn start() -> Result<Shell, String> {
        #[cfg(windows)]
        let (prog, args): (String, Vec<&str>) = {
            let p = which("pwsh.exe").map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|| "powershell.exe".into());
            (p, vec!["-NoLogo", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", "-"])
        };
        #[cfg(unix)]
        let (prog, args): (String, Vec<&str>) = ("bash".into(), vec!["--noprofile", "--norc"]);
        let mut cmd = Command::new(&prog);
        cmd.args(&args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        no_window(&mut cmd);
        let mut child = cmd.spawn().map_err(|e| format!("{prog} could not start: {e}"))?;
        let tree = Tree::of(&child);
        let stdin = child.stdin.take().ok_or("no stdin")?;
        let out = BufReader::new(child.stdout.take().ok_or("no stdout")?);
        let err = Arc::new(Mutex::new(Vec::new()));
        let mut se = child.stderr.take().ok_or("no stderr")?;
        let sink = err.clone();
        tokio::spawn(async move {
            let mut buf = [0u8; 4096];
            while let Ok(n) = se.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                let mut e = sink.lock().await;
                if e.len() < 1 << 20 {
                    e.extend_from_slice(&buf[..n]);
                }
            }
        });
        let name = std::path::Path::new(&prog).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or(prog.clone());
        let mut sh = Shell { child, stdin, out, err, tree, n: 0, name };
        #[cfg(windows)]
        sh.run("[Console]::OutputEncoding = [Text.Encoding]::UTF8; $OutputEncoding = [Text.Encoding]::UTF8; $ProgressPreference = 'SilentlyContinue'", 30).await?;
        #[cfg(unix)]
        sh.run("export PAGER=cat GIT_PAGER=cat", 30).await?;
        Ok(sh)
    }

    /// One command: (its output, its exit code, whether the time ran out: then the shell is gone)
    pub async fn run(&mut self, command: &str, timeout: u64) -> Result<(String, i64, bool), String> {
        self.n += 1;
        let tag = format!("__EXEC_CORE_DONE_{}_{}__", std::process::id(), self.n);
        let b64 = util::base64(command.as_bytes());
        #[cfg(windows)]
        let line = format!(
            "$__c = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{b64}')); $global:LASTEXITCODE = 0; $__ok = 1; \
             try {{ Invoke-Expression $__c 2>&1 | Out-String -Width 220 -Stream }} catch {{ $__ok = 0; $_ | Out-String -Width 220 -Stream }}; \
             Write-Output \"{tag} $__ok $global:LASTEXITCODE\"\n"
        );
        #[cfg(unix)]
        let line = format!("__c=$(printf '%s' '{b64}' | base64 -d); eval \"$__c\" 2>&1 </dev/null; echo \"{tag} 1 $?\"\n");
        self.stdin.write_all(line.as_bytes()).await.map_err(|e| format!("the shell has stopped: {e}"))?;
        self.stdin.flush().await.map_err(|e| format!("the shell has stopped: {e}"))?;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout);
        let mut out: Vec<u8> = Vec::new();
        let mut line_buf = Vec::new();
        loop {
            line_buf.clear();
            match tokio::time::timeout_at(deadline, self.out.read_until(b'\n', &mut line_buf)).await {
                Ok(Ok(0)) => return Err(format!("the shell ended. Its output:\n{}", String::from_utf8_lossy(&out))),
                Ok(Ok(_)) => {
                    let l = String::from_utf8_lossy(&line_buf);
                    if let Some(rest) = l.trim_end().strip_prefix(&tag) {
                        let mut it = rest.split_whitespace();
                        let ok = it.next() == Some("1");
                        let code: i64 = it.next().and_then(|c| c.parse().ok()).unwrap_or(0);
                        let mut text = String::from_utf8_lossy(&out).into_owned();
                        let mut e = self.err.lock().await;
                        if !e.is_empty() {
                            text.push_str(&String::from_utf8_lossy(&e));
                            e.clear();
                        }
                        return Ok((text, if ok { code } else if code != 0 { code } else { 1 }, false));
                    }
                    if out.len() < 8 << 20 {
                        out.extend_from_slice(&line_buf);
                    }
                }
                Ok(Err(e)) => return Err(format!("the shell's output could not be read: {e}")),
                Err(_) => {
                    self.tree.kill();
                    let _ = self.child.kill().await;
                    return Ok((String::from_utf8_lossy(&out).into_owned(), -1, true));
                }
            }
        }
    }
}

pub async fn shell(slot: &Mutex<Option<Shell>>, a: &Value) -> R {
    let command = util::req(a, "command")?;
    let timeout = util::n(a, "timeout_s", 120).clamp(1, 3600);
    let mut g = slot.lock().await;
    if g.is_none() {
        *g = Some(Shell::start().await?);
    }
    let sh = g.as_mut().unwrap();
    let mut full = String::new();
    if let Some(c) = util::s(a, "cwd").filter(|c| !c.is_empty()) {
        #[cfg(windows)]
        full.push_str(&format!("Set-Location -LiteralPath '{}'; ", c.replace('\'', "''")));
        #[cfg(unix)]
        full.push_str(&format!("cd '{}' && ", c.replace('\'', "'\\''")));
    }
    full.push_str(command);
    let t0 = Instant::now();
    let name = sh.name.clone();
    match sh.run(&full, timeout).await {
        Ok((text, code, timed_out)) => {
            if timed_out {
                *g = None;
            }
            let head = if timed_out {
                format!("stopped after the {timeout} s limit; the {name} session was restarted (its folder and variables are reset)\n")
            } else {
                format!("exit code {code} in {:.1} s\n", t0.elapsed().as_secs_f64())
            };
            Ok(format!("{head}{}", util::clip(text.trim_end(), 30_000)))
        }
        Err(e) => {
            *g = None; // a broken session: the next command starts a new one
            Err(e)
        }
    }
}

// ------------------------------------------------------------------ programs left running
// `exec` or `shell` with background: true start a program that outlives the call (a GUI app, a
// server, a watcher): it gets an id, its output is kept (the last 64 KB), and process_list,
// process_output and process_stop see to it. Each is in a Job Object of its own: stopping it ends
// everything it started. When the runtime ends (the chat closes) every one still running is stopped.
mod bg {
    use super::Tree;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::Instant;

    pub struct Bg {
        pub label: String,
        pub pid: u32,
        pub started: Instant,
        pub tree: Tree,
        pub out: Arc<Mutex<Vec<u8>>>,
        pub status: Arc<Mutex<Option<String>>>,
    }
    pub fn reg() -> &'static Mutex<HashMap<String, Bg>> {
        static R: OnceLock<Mutex<HashMap<String, Bg>>> = OnceLock::new();
        R.get_or_init(|| Mutex::new(HashMap::new()))
    }
    pub fn next_id() -> String {
        static N: AtomicU32 = AtomicU32::new(0);
        format!("bg{}", N.fetch_add(1, Ordering::Relaxed) + 1)
    }
    pub const KEEP: usize = 64 * 1024;
    pub fn push(buf: &Mutex<Vec<u8>>, data: &[u8]) {
        let mut b = buf.lock().unwrap();
        b.extend_from_slice(data);
        if b.len() > KEEP {
            let cut = b.len() - KEEP;
            b.drain(..cut);
        }
    }
}

fn shell_program() -> (String, Vec<String>) {
    #[cfg(windows)]
    {
        let exe = which("pwsh").map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|| "powershell".into());
        (exe, vec!["-NoLogo".into(), "-NoProfile".into(), "-NonInteractive".into(), "-ExecutionPolicy".into(), "Bypass".into(), "-Command".into()])
    }
    #[cfg(unix)]
    {
        ("bash".into(), vec!["-lc".into()])
    }
}

/// A program (or, with `command`, a shell command) started in the background: returns its id at once.
pub async fn start_background(a: &Value) -> R {
    let (prog, args, label) = if let Some(c) = util::s(a, "command") {
        let (sh, mut pre) = shell_program();
        pre.push(c.to_string());
        (sh, pre, c.to_string())
    } else {
        let p = util::req(a, "program")?.to_string();
        let args = util::strings(a, "args");
        let label = std::iter::once(p.clone()).chain(args.iter().cloned()).collect::<Vec<_>>().join(" ");
        (p, args, label)
    };
    let mut cmd = Command::new(&prog);
    cmd.args(&args).stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
    if let Some(c) = util::s(a, "cwd").filter(|c| !c.is_empty()) {
        cmd.current_dir(util::path(c));
    }
    no_window(&mut cmd); // a console program shows no window; a GUI program's own windows still open
    let mut child = cmd.spawn().map_err(|e| format!("{prog} could not start: {e}"))?;
    let tree = Tree::of(&child);
    let pid = child.id().unwrap_or(0);
    let out = Arc::new(std::sync::Mutex::new(Vec::new()));
    let status = Arc::new(std::sync::Mutex::new(None));
    for pipe in [child.stdout.take().map(|p| Box::new(p) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
                 child.stderr.take().map(|p| Box::new(p) as Box<dyn tokio::io::AsyncRead + Unpin + Send>)]
        .into_iter()
        .flatten()
    {
        let out = out.clone();
        tokio::spawn(async move {
            let mut pipe = pipe;
            let mut buf = [0u8; 8192];
            loop {
                match pipe.read(&mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => bg::push(&out, &buf[..n]),
                }
            }
        });
    }
    {
        let status = status.clone();
        tokio::spawn(async move {
            let s = match child.wait().await {
                Ok(s) => format!("exited, code {}", s.code().map(|c| c.to_string()).unwrap_or_else(|| "none".into())),
                Err(e) => format!("lost ({e})"),
            };
            let mut g = status.lock().unwrap();
            if g.is_none() {
                *g = Some(s);
            }
        });
    }
    let id = bg::next_id();
    bg::reg().lock().unwrap().insert(id.clone(), bg::Bg { label: label.clone(), pid, started: Instant::now(), tree, out: out.clone(), status: status.clone() });
    // a moment for it to fail at once (a wrong name, a missing file): then that is the answer
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let early = String::from_utf8_lossy(&out.lock().unwrap()).into_owned();
    let st = status.lock().unwrap().clone();
    let mut s = match st {
        Some(st) => format!("{id} ({label}) already {st}\n"),
        None => format!("started {id} in the background (pid {pid}): {label}\nIt keeps running while the chat goes on: process_output {id} shows its output, process_stop {id} ends it.\n"),
    };
    if !early.trim().is_empty() {
        s.push_str("--- output so far ---\n");
        s.push_str(&util::clip(&early, 4000));
        s.push('\n');
    }
    Ok(s)
}

pub fn process_list(_a: &Value) -> R {
    let reg = bg::reg().lock().unwrap();
    if reg.is_empty() {
        return Ok("no programs running in the background".into());
    }
    let mut ids: Vec<&String> = reg.keys().collect();
    ids.sort_by_key(|k| k.trim_start_matches("bg").parse::<u32>().unwrap_or(0));
    let mut s = String::new();
    for id in ids {
        let b = &reg[id];
        let st = b.status.lock().unwrap().clone().unwrap_or_else(|| "running".into());
        let secs = b.started.elapsed().as_secs();
        s.push_str(&format!("{id}  {st}  pid {}  {}m{:02}s  {} B of output  {}\n", b.pid, secs / 60, secs % 60, b.out.lock().unwrap().len(), util::cut(&b.label, 120)));
    }
    Ok(s)
}

pub fn process_output(a: &Value) -> R {
    let id = util::req(a, "id")?;
    let tail = util::n(a, "max_chars", 6000).clamp(200, 60_000) as usize;
    let reg = bg::reg().lock().unwrap();
    let b = reg.get(id).ok_or_else(|| format!("no background program {id} (process_list shows them)"))?;
    let text = String::from_utf8_lossy(&b.out.lock().unwrap()).into_owned();
    let st = b.status.lock().unwrap().clone().unwrap_or_else(|| "running".into());
    let shown = if text.len() > tail {
        let from = (text.len() - tail..text.len()).find(|&i| text.is_char_boundary(i)).unwrap_or(text.len());
        format!("...{}", &text[from..])
    } else {
        text
    };
    Ok(format!("{id} ({}): {st}\n{}", b.label, if shown.trim().is_empty() { "(no output yet)".to_string() } else { shown }))
}

pub fn process_stop(a: &Value) -> R {
    let id = util::req(a, "id")?;
    let mut reg = bg::reg().lock().unwrap();
    let b = reg.remove(id).ok_or_else(|| format!("no background program {id} (process_list shows them)"))?;
    let was = b.status.lock().unwrap().clone();
    b.tree.kill();
    Ok(match was {
        Some(st) => format!("{id} had {st} already; removed from the list"),
        None => format!("stopped {id} ({}) and everything it started", b.label),
    })
}

/// When the runtime ends: every background program still running stopped.
pub fn stop_all_background() {
    if let Ok(mut reg) = bg::reg().lock() {
        for (_, b) in reg.drain() {
            if b.status.lock().map(|s| s.is_none()).unwrap_or(true) {
                b.tree.kill();
            }
        }
    }
}
