"""Assets from the web, for the chat's tools: free images found on Wikimedia Commons, files downloaded into the
user's Downloads\\SpareCore folder, and the image links in a deck fetched before the deck is written.

These are tools of the app (not of exec-core): agent_tools adds them to the tool list, and the chat answers their
calls here. They go online, so they share the web permission (search, pages, research)."""
import hashlib
import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

AGENT = "SpareCore/0.2 (local assistant; image search)"
MAX_BYTES = 60 * 1024 * 1024
IMAGE_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/gif": ".gif", "image/webp": ".webp", "image/svg+xml": ".svg"}


def downloads():
    """The user's Downloads\\SpareCore folder (made when first needed)."""
    base = Path.home() / "Downloads"
    if os.name == "nt":
        try:   # the real Downloads folder, also when it was moved to another drive
            import ctypes
            from ctypes import wintypes
            guid = ctypes.c_byte * 16
            fid = guid(*bytes.fromhex("90E24D373F126545916439C4925E467B"))   # FOLDERID_Downloads {374DE290-123F-4565-9164-39C4925E467B}
            out = ctypes.c_wchar_p()
            if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(fid), 0, None, ctypes.byref(out)) == 0 and out.value:
                base = Path(out.value)
        except Exception:
            pass
    folder = base / "SpareCore"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


TOOLS = [
    {"type": "function", "function": {
        "name": "find_images",
        "description": "Find free-licensed photos and images on the web (Wikimedia Commons) for slides and documents. "
                       "Returns image links with their size and licence; put a link in a slide's image field (it is "
                       "downloaded for you) or save it with download.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "what the image shows, in English, e.g. 'arc reactor' or 'Iron Man suit'"},
            "count": {"type": "integer", "description": "how many (default 6, at most 12)"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "download",
        "description": "Download a file from the web (an image, a PDF, a dataset, an asset) into the user's "
                       "Downloads\\SpareCore folder. Returns the saved path.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string", "description": "http(s) link of the file"},
            "name": {"type": "string", "description": "file name to save as (optional)"},
            "folder": {"type": "string", "description": "a sub-folder of Downloads\\SpareCore (optional)"}},
            "required": ["url"]}}},
]
NAMES = {t["function"]["name"] for t in TOOLS}


def _get(url, limit=MAX_BYTES, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        kind = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        size = int(r.headers.get("Content-Length") or 0)
        if size > limit:
            raise ValueError(f"the file is {size / 1e6:.0f} MB, over the {limit // 1_000_000} MB limit")
        data = r.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"the file is over the {limit // 1_000_000} MB limit")
        return data, kind, r.geturl()


def find_images(query, count=6):
    count = max(1, min(int(count or 6), 12))
    params = {"action": "query", "format": "json", "generator": "search", "gsrnamespace": "6", "gsrlimit": str(min(count * 3, 36)),
              "gsrsearch": str(query), "prop": "imageinfo", "iiprop": "url|size|extmetadata|mime",
              "iiurlwidth": "1600"}
    import time
    for attempt in range(3):   # Commons sometimes answers "too busy": tried again after a pause
        data, _, _ = _get("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params), limit=5_000_000)
        reply = json.loads(data)
        if "error" not in reply:
            break
        if attempt == 2:
            return False, f"the image library (Wikimedia Commons) did not answer: {reply['error'].get('info', 'an error')}. Try again in a minute."
        time.sleep(2 + 3 * attempt)
    pages = sorted((reply.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    out = []
    for p in pages:
        info = (p.get("imageinfo") or [{}])[0]
        if info.get("mime") not in ("image/jpeg", "image/png", "image/webp"):
            continue
        meta = info.get("extmetadata") or {}
        lic = re.sub("<[^>]+>", "", (meta.get("LicenseShortName") or {}).get("value", "")).strip() or "see page"
        who = re.sub("<[^>]+>", "", (meta.get("Artist") or {}).get("value", "")).strip()[:60]
        out.append(f"- {p.get('title', '').replace('File:', '')}  {info.get('width')}x{info.get('height')}  licence: {lic}"
                   + (f"  by {who}" if who else "") + f"\n  image: {info.get('thumburl') or info.get('url')}")
        if len(out) >= count:
            break
    if not out:
        return False, f"no free images found for {query!r}: try simpler English words"
    return True, f"{len(out)} free images for {query!r} (Wikimedia Commons; credit the author when the licence asks):\n" + "\n".join(out)


def _name_for(url, kind, name=None):
    if name:
        clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "file"
    else:
        tail = urllib.parse.unquote(urllib.parse.urlparse(url).path.rsplit("/", 1)[-1])
        clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", tail).strip(" .")[:80] or "download"
    if "." not in clean[-6:] and kind in IMAGE_TYPES:
        clean += IMAGE_TYPES[kind]
    return clean


def download(url, name=None, folder=None):
    if not re.match(r"https?://", str(url or "")):
        return False, "only http(s) links can be downloaded"
    data, kind, final = _get(url)
    where = downloads()
    if folder:
        where = where / re.sub(r'[<>:"|?*\x00-\x1f]', "_", str(folder)).strip("/\\ .")
        where.mkdir(parents=True, exist_ok=True)
    path = where / _name_for(final, kind, name)
    if path.exists() and path.read_bytes() != data:
        path = path.with_name(f"{path.stem}-{hashlib.sha1(data).hexdigest()[:6]}{path.suffix}")
    path.write_bytes(data)
    return True, f"saved {path} ({len(data) / 1024:.0f} KB, {kind or 'unknown type'})"


def call(name, arguments):
    """(ok, text) for an app tool's call."""
    try:
        args = json.loads(arguments or "{}")
    except ValueError:
        return False, "the arguments were not valid JSON"
    try:
        if name == "find_images":
            return find_images(args.get("query", ""), args.get("count"))
        if name == "download":
            return download(args.get("url"), args.get("name"), args.get("folder"))
    except Exception as error:
        return False, f"{name} failed: {error}"
    return False, f"unknown tool {name}"


def deck_images(arguments):
    """The image links in a deck's slides: (new arguments with local paths, [links]). Nothing is fetched here;
    fetch_deck_images does that once the user allowed it."""
    try:
        args = json.loads(arguments or "{}")
    except ValueError:
        return arguments, []
    links = []
    for s in args.get("slides") or []:
        if isinstance(s, dict):
            for key in ("image", "background"):
                v = s.get(key)
                if isinstance(v, str) and re.match(r"https?://", v):
                    links.append(v)
    return args, links


def fetch_deck_images(arguments):
    """Each image link in the deck downloaded into Downloads\\SpareCore\\assets and swapped for its path; a link
    that fails is dropped from its slide (the deck is still written). (arguments, notes)."""
    args, links = deck_images(arguments)
    if not links:
        return arguments, []
    got, notes = {}, []
    for url in dict.fromkeys(links):
        try:
            ok, text = download(url, folder="assets")
            got[url] = text.split("saved ", 1)[1].rsplit(" (", 1)[0] if ok else None
        except Exception as error:
            got[url] = None
            notes.append(f"image {url[:60]} could not be downloaded ({error}); its slide has no image")
    for s in args.get("slides") or []:
        if isinstance(s, dict):
            for key in ("image", "background"):
                v = s.get(key)
                if isinstance(v, str) and v in got:
                    if got[v]:
                        s[key] = got[v]
                    else:
                        s.pop(key, None)
    return json.dumps(args, ensure_ascii=False), notes
