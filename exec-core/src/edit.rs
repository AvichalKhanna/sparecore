//! Changing documents in place: text replaced inside a DOCX or PPTX's XML, so each run keeps its
//! formatting and nothing else in the file is rewritten; conversion through LibreOffice; images.
use crate::make;
use crate::util::{self, io_err, R};
use regex::Regex;
use serde_json::Value;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Each paragraph's text runs, read as one string: `old` found across runs is replaced, the new
/// text going into the first run it touches (its formatting), the others shortened. The XML,
/// and how many replacements were made.
fn replace_in_xml(xml: &str, para: &Regex, run: &Regex, reps: &[(String, String)], counts: &mut [usize]) -> String {
    let mut out = String::with_capacity(xml.len());
    let mut last = 0;
    for pm in para.find_iter(xml) {
        out.push_str(&xml[last..pm.start()]);
        last = pm.end();
        let p = pm.as_str();
        // the runs: (start of the open tag, end of the open tag, end of the text, the text)
        let mut nodes: Vec<(usize, usize, usize, String)> = run
            .captures_iter(p)
            .filter_map(|c| {
                let all = c.get(0)?;
                let inner = c.get(1)?;
                Some((all.start(), inner.start(), inner.end(), util::xml_unescape(inner.as_str())))
            })
            .collect();
        if nodes.is_empty() {
            out.push_str(p);
            continue;
        }
        let mut changed = vec![false; nodes.len()];
        for (ri, (old, new)) in reps.iter().enumerate() {
            let mut from = 0usize;
            loop {
                let joined: String = nodes.iter().map(|n| n.3.as_str()).collect();
                let Some(off) = joined[from..].find(old.as_str()) else { break };
                let (s, e) = (from + off, from + off + old.len());
                // the runs it covers, by their offsets in the joined text
                let mut pos = 0usize;
                let mut first = true;
                for (k, n) in nodes.iter_mut().enumerate() {
                    let (a, b) = (pos, pos + n.3.len());
                    pos = b;
                    if b <= s || a >= e {
                        continue;
                    }
                    let (ls, le) = (s.max(a) - a, e.min(b) - a);
                    let mut t = String::new();
                    t.push_str(&n.3[..ls]);
                    if first {
                        t.push_str(new);
                        first = false;
                    }
                    t.push_str(&n.3[le..]);
                    n.3 = t;
                    changed[k] = true;
                }
                counts[ri] += 1;
                from = s + new.len();
                if old.is_empty() {
                    break;
                }
            }
        }
        if !changed.iter().any(|&c| c) {
            out.push_str(p);
            continue;
        }
        let mut q = String::with_capacity(p.len());
        let mut at = 0;
        for (k, (open_s, inner_s, inner_e, text)) in nodes.iter().enumerate() {
            if !changed[k] {
                continue;
            }
            q.push_str(&p[at..*open_s]);
            let open = &p[*open_s..*inner_s];
            // Word drops spaces at a run's ends unless it is told to keep them
            if open.starts_with("<w:t") && !open.contains("xml:space") {
                q.push_str("<w:t xml:space=\"preserve\">");
            } else {
                q.push_str(open);
            }
            q.push_str(&util::xml_escape(text));
            at = *inner_e;
        }
        q.push_str(&p[at..]);
        out.push_str(&q);
    }
    out.push_str(&xml[last..]);
    out
}

pub fn edit_document(a: &Value) -> R {
    let input = util::path(util::req(a, "path")?);
    let output = util::s(a, "output").filter(|o| !o.is_empty()).map(util::path).unwrap_or_else(|| input.clone());
    let reps: Vec<(String, String)> = a
        .get("replacements")
        .and_then(|r| r.as_array())
        .ok_or("`replacements` ([{old, new}]) is required")?
        .iter()
        .filter_map(|r| Some((r.get("old")?.as_str()?.to_string(), r.get("new").and_then(|n| n.as_str()).unwrap_or("").to_string())))
        .filter(|(o, _)| !o.is_empty())
        .collect();
    if reps.is_empty() {
        return Err("`replacements` holds no {old, new} pair".into());
    }
    let kind = util::ext(&input);
    let (para, run, parts): (Regex, Regex, Regex) = match kind.as_str() {
        "docx" | "docm" => (
            Regex::new(r"(?s)<w:p[ >].*?</w:p>").unwrap(),
            Regex::new(r"(?s)<w:t(?:\s[^>]*)?>(.*?)</w:t>").unwrap(),
            Regex::new(r"^word/(document|header\d*|footer\d*|footnotes|endnotes)\.xml$").unwrap(),
        ),
        "pptx" => (
            Regex::new(r"(?s)<a:p>.*?</a:p>").unwrap(),
            Regex::new(r"(?s)<a:t(?:\s[^>]*)?>(.*?)</a:t>").unwrap(),
            Regex::new(r"^ppt/(slides/slide\d+|notesSlides/notesSlide\d+)\.xml$").unwrap(),
        ),
        _ => return Err(format!(".{kind} files are not changed in place here (docx and pptx are); for others, read it and write a new file")),
    };
    let mut za = zip::ZipArchive::new(File::open(&input).map_err(|e| io_err(&input, e))?).map_err(|e| io_err(&input, e))?;
    let tmp: PathBuf = output.with_extension(format!("{kind}.part"));
    let mut zw = zip::ZipWriter::new(File::create(&tmp).map_err(|e| io_err(&tmp, e))?);
    let opt = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    let mut counts = vec![0usize; reps.len()];
    let result = (|| -> Result<(), String> {
        for i in 0..za.len() {
            let mut f = za.by_index(i).map_err(|e| e.to_string())?;
            let name = f.name().to_string();
            if parts.is_match(&name) {
                let mut s = String::new();
                f.read_to_string(&mut s).map_err(|e| format!("{name}: {e}"))?;
                let new = replace_in_xml(&s, &para, &run, &reps, &mut counts);
                zw.start_file(name, opt).map_err(|e| e.to_string())?;
                zw.write_all(new.as_bytes()).map_err(|e| e.to_string())?;
            } else {
                zw.raw_copy_file(f).map_err(|e| e.to_string())?; // byte for byte: images, styles, everything else
            }
        }
        zw.finish().map_err(|e| e.to_string())?;
        Ok(())
    })();
    drop(za);
    if let Err(e) = result {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if counts.iter().all(|&c| c == 0) {
        let _ = fs::remove_file(&tmp);
        return Err("none of the old texts were found (a text split across paragraphs cannot be matched; read_document shows the text as it is)".into());
    }
    fs::rename(&tmp, &output).or_else(|_| fs::copy(&tmp, &output).map(|_| ()).and_then(|_| fs::remove_file(&tmp))).map_err(|e| io_err(&output, e))?;
    let mut s = format!("{} written\n", output.display());
    for ((o, _), c) in reps.iter().zip(&counts) {
        s.push_str(&format!("  \"{}\": {c} replaced{}\n", util::cut(o, 60), if *c == 0 { " (not found)" } else { "" }));
    }
    s.push_str(&make::reopen(&output)?);
    Ok(s)
}

fn soffice() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("SOFFICE").map(PathBuf::from).filter(|p| p.is_file()) {
        return Some(p);
    }
    let names: &[&str] = if cfg!(windows) { &["soffice.exe", "soffice.com"] } else { &["soffice", "libreoffice"] };
    if let Some(path) = std::env::var_os("PATH") {
        for d in std::env::split_paths(&path) {
            for n in names {
                if d.join(n).is_file() {
                    return Some(d.join(n));
                }
            }
        }
    }
    [
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
        "/usr/bin/soffice",
    ]
    .iter()
    .map(PathBuf::from)
    .find(|p| p.is_file())
}

pub fn convert_document(a: &Value) -> R {
    let input = util::path(util::req(a, "path")?);
    let to = util::req(a, "to")?.trim_start_matches('.').to_ascii_lowercase();
    if !input.is_file() {
        return Err(format!("{} is not a file", input.display()));
    }
    let office = soffice().ok_or("LibreOffice is not installed (it does the conversions; set SOFFICE to its soffice program if it is somewhere else)")?;
    let outdir = util::s(a, "out_dir").filter(|d| !d.is_empty()).map(util::path).or_else(|| input.parent().map(Path::to_path_buf)).unwrap_or_else(|| PathBuf::from("."));
    fs::create_dir_all(&outdir).map_err(|e| io_err(&outdir, e))?;
    let mut cmd = std::process::Command::new(&office);
    cmd.args(["--headless", "--norestore", "--convert-to", &to, "--outdir"]).arg(&outdir).arg(&input);
    cmd.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd.spawn().map_err(|e| format!("LibreOffice could not start: {e}"))?;
    let t0 = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if t0.elapsed().as_secs() > 180 => {
                let _ = child.kill();
                return Err("LibreOffice took longer than 3 minutes: stopped".into());
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(200)),
            Err(e) => return Err(e.to_string()),
        }
    }
    let stem = input.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let ext = to.split(':').next().unwrap_or(&to);
    let out = outdir.join(format!("{stem}.{ext}"));
    if !out.is_file() {
        let mut err = String::new();
        if let Some(mut e) = child.stderr.take() {
            let _ = e.read_to_string(&mut err);
        }
        return Err(format!("LibreOffice did not write {}: {}", out.display(), util::cut(&err, 1000)));
    }
    Ok(format!("converted to {}\n{}", out.display(), make::reopen(&out).unwrap_or_else(|e| e)))
}

pub fn image_edit(a: &Value) -> R {
    use image::imageops::FilterType;
    let input = util::path(util::req(a, "path")?);
    let output = util::s(a, "output").filter(|o| !o.is_empty()).map(util::path).unwrap_or_else(|| input.clone());
    let mut img = image::open(&input).map_err(|e| io_err(&input, e))?;
    let (w0, h0) = (img.width(), img.height());
    if let Some(c) = a.get("crop").and_then(|c| c.as_array()).filter(|c| c.len() == 4) {
        let v: Vec<u32> = c.iter().map(|x| x.as_u64().unwrap_or(0) as u32).collect();
        img = img.crop_imm(v[0], v[1], v[2].max(1), v[3].max(1));
    }
    match util::n(a, "rotate", 0) {
        90 => img = img.rotate90(),
        180 => img = img.rotate180(),
        270 => img = img.rotate270(),
        _ => {}
    }
    let (w, h) = (util::n(a, "width", 0) as u32, util::n(a, "height", 0) as u32);
    if w > 0 || h > 0 {
        let (cw, ch) = (img.width().max(1), img.height().max(1));
        let (tw, th) = match (w, h) {
            (0, h) => ((cw as u64 * h as u64 / ch as u64).max(1) as u32, h),
            (w, 0) => (w, (ch as u64 * w as u64 / cw as u64).max(1) as u32),
            (w, h) => (w, h),
        };
        img = if util::b(a, "keep_aspect", true) && w > 0 && h > 0 { img.resize(tw, th, FilterType::Lanczos3) } else { img.resize_exact(tw, th, FilterType::Lanczos3) };
    }
    if util::b(a, "grayscale", false) {
        img = img.grayscale();
    }
    let e = util::ext(&output);
    if (e == "jpg" || e == "jpeg") && img.color().has_alpha() {
        img = image::DynamicImage::ImageRgb8(img.to_rgb8()); // JPEG has no transparency
    }
    if let Some(d) = output.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(d).map_err(|x| io_err(d, x))?;
    }
    img.save(&output).map_err(|x| io_err(&output, x))?;
    Ok(format!("{} written: {} x {} pixels (was {w0} x {h0})", output.display(), img.width(), img.height()))
}
