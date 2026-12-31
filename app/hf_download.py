"""One file from Hugging Face, resumable and checked against its SHA-256. Standard library only.

Taken from Colibri's setup_download.py (https://github.com/JustVugg/colibri, Apache License 2.0, Copyright 2026
Vincenzo Fornaro) and cut down for SpareCore engine: one file whose size and hash are already known, no login token,
no repository listing. The rules are Colibri's: a file is written to NAME.part and renamed only when its size and hash
are right, so a name without .part is always a whole file, and a second run continues where the first stopped.
"""
import hashlib
import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

CHUNK = 1 << 20
USER_AGENT = "sparecore-engine"


class DownloadError(RuntimeError):
    pass


def file_url(repo, revision, path):
    base = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    return f"{base}/{repo}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(path)}"


def _hash_prefix(path, length, tick=None):
    digest, left = hashlib.sha256(), length
    with open(path, "rb") as f:
        while left > 0:
            block = f.read(min(CHUNK * 8, left))
            if not block:
                break
            digest.update(block)
            left -= len(block)
            if tick:
                tick(length - left, length)
    return digest


SEGMENT = 32 << 20     # the pieces several connections fetch at once
PARALLEL_FROM = 64 << 20


class _NoRanges(Exception):
    """The server sends only whole files: the download goes on with one connection."""


def download(url, dest, size, sha256, *, progress=None, notify=None, opener=None, retries=5, timeout=60,
             backoff=(1, 2, 4, 8, 15), threads=None):
    """Fetch url to dest. progress(done, size, fresh): fresh is what this call received. The retry count starts
    again whenever bytes arrive, so a long download survives many short drops. A big file comes over several
    connections at once (SPARECORE_DL_THREADS, default 8; 1 = one connection), which is several times faster from
    Hugging Face; a server that will not send parts of a file gets one connection."""
    threads = threads or int(os.environ.get("SPARECORE_DL_THREADS") or 8)
    part = dest + ".part"
    single_started = os.path.exists(part) and not os.path.exists(part + ".map")   # an older one-connection .part
    if threads > 1 and size >= PARALLEL_FROM and opener is None and not single_started \
            and not (os.path.exists(dest) and os.path.getsize(dest) == size):
        try:
            return _download_parallel(url, dest, size, sha256, threads, progress, notify or (lambda t: None),
                                      retries, timeout, backoff)
        except _NoRanges:
            pass
    opener = opener or urllib.request.urlopen
    notify = notify or (lambda text: None)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        notify("the file is already here; checking it")
        if _hash_prefix(dest, size).hexdigest() == sha256:
            return "present"
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > size:
        os.remove(part)
        have = 0
    if have:
        notify(f"continuing from {have / 1e9:.1f} GB")
    digest = _hash_prefix(part, have) if have else hashlib.sha256()
    fresh = attempt = 0
    while have < size:
        before = have
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                       **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with opener(request, timeout=timeout) as response:
                status = getattr(response, "status", None) or response.getcode()
                if have and status == 206:
                    m = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+)", response.headers.get("Content-Range") or "")
                    if not m or int(m[1]) != have or int(m[3]) != size:
                        raise DownloadError("the server answered with the wrong part of the file")
                elif have:   # 200: the whole file again
                    have, digest = 0, hashlib.sha256()
                with open(part, "ab" if have else "wb") as out:
                    while have <= size:
                        block = response.read(CHUNK)
                        if not block:
                            break
                        out.write(block)
                        digest.update(block)
                        have += len(block)
                        fresh += len(block)
                        if progress:
                            progress(have, size, fresh)
            if have < size:
                raise ConnectionError(f"the connection closed at {have} of {size} bytes")
            continue
        except urllib.error.HTTPError as error:
            error.close()
            if error.code in (401, 403, 404):
                raise DownloadError(f"{url}: HTTP {error.code}") from None
            failure = f"HTTP {error.code}"
        except (OSError, http.client.HTTPException, ValueError) as error:
            if isinstance(error, OSError) and error.errno == 28:
                raise DownloadError("the disk is full; free some space and run the same command again") from None
            failure = str(getattr(error, "reason", None) or error)
        have = os.path.getsize(part) if os.path.exists(part) else 0
        digest = _hash_prefix(part, have) if have else hashlib.sha256()
        attempt = 0 if have > before else attempt + 1
        if attempt > retries:
            raise DownloadError(f"{failure}. Run the same command again to continue from {have / 1e9:.1f} GB")
        delay = backoff[min(attempt, len(backoff) - 1)]
        notify(f"{failure}; trying again in {delay} s")
        time.sleep(delay)
    if have != size or digest.hexdigest() != sha256:
        os.remove(part)
        raise DownloadError("the file does not match its checksum, so it was removed; run the same command again")
    os.replace(part, dest)
    return "downloaded"


def _download_parallel(url, dest, size, sha256, threads, progress, notify, retries, timeout, backoff):
    """The file in SEGMENT pieces, `threads` at a time, each written at its place in NAME.part; NAME.part.map lists
    the finished pieces, so a second run fetches only the rest. Checked against its SHA-256 at the end, as always."""
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    part, mapf = dest + ".part", dest + ".part.map"
    count = (size + SEGMENT - 1) // SEGMENT
    done = set()
    if os.path.exists(mapf) and os.path.exists(part):
        try:
            done = {int(i) for i in json.load(open(mapf, encoding="utf-8")) if 0 <= int(i) < count}
        except (OSError, ValueError, TypeError):
            done = set()
    if not done:
        # does the server send parts? (Hugging Face and its CDN do)
        probe = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})
        try:
            with urllib.request.urlopen(probe, timeout=timeout) as response:
                if (getattr(response, "status", None) or response.getcode()) != 206:
                    raise _NoRanges()
                url = response.geturl() or url   # the file's own address after redirects, asked once
        except urllib.error.HTTPError as error:
            error.close()
            if error.code in (401, 403, 404):
                raise DownloadError(f"{url}: HTTP {error.code}") from None
            raise _NoRanges() from None
        except (OSError, http.client.HTTPException):
            raise _NoRanges() from None
        with open(part, "wb"):
            pass
        notify(f"downloading with {threads} connections")
    else:
        notify(f"continuing: {len(done)} of {count} pieces are here")
    lock, todo = threading.Lock(), [i for i in range(count) if i not in done]
    have = [sum(min(SEGMENT, size - i * SEGMENT) for i in done)]
    fresh, failure = [0], []
    original = url

    def save_map():
        tmp = mapf + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(sorted(done), f)
        os.replace(tmp, mapf)

    def fetch(i, out):
        nonlocal url
        start, end = i * SEGMENT, min(size, (i + 1) * SEGMENT) - 1
        attempt, pos = 0, start
        while True:
            try:
                request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={pos}-{end}"})
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    m = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+)", response.headers.get("Content-Range") or "")
                    if (getattr(response, "status", None) or response.getcode()) != 206 or not m or int(m[1]) != pos:
                        raise DownloadError("the server answered with the wrong part of the file")
                    while pos <= end:
                        block = response.read(min(CHUNK, end + 1 - pos))
                        if not block:
                            break
                        out.seek(pos)
                        out.write(block)
                        pos += len(block)
                        with lock:
                            have[0] += len(block)
                            fresh[0] += len(block)
                            if progress:
                                progress(have[0], size, fresh[0])
                if pos > end:
                    return
                raise ConnectionError("the connection closed early")
            except urllib.error.HTTPError as error:
                error.close()
                if error.code in (401, 403, 404) and url != original:
                    url = original   # the CDN's address expired: ask the repository again
                elif error.code in (401, 403, 404):
                    raise DownloadError(f"{url}: HTTP {error.code}") from None
                reason = f"HTTP {error.code}"
            except DownloadError:
                raise
            except (OSError, http.client.HTTPException, ValueError) as error:
                if isinstance(error, OSError) and error.errno == 28:
                    raise DownloadError("the disk is full; free some space and run the same command again") from None
                reason = str(getattr(error, "reason", None) or error)
            attempt += 1
            if attempt > retries:
                raise DownloadError(f"{reason}. Run the same command again to continue")
            time.sleep(backoff[min(attempt, len(backoff) - 1)])

    def worker():
        with open(part, "r+b") as out:
            while not failure:
                with lock:
                    if not todo:
                        return
                    i = todo.pop(0)
                try:
                    fetch(i, out)
                except Exception as error:
                    failure.append(error)
                    return
                out.flush()
                with lock:
                    done.add(i)
                    save_map()

    pool = [threading.Thread(target=worker, daemon=True) for _ in range(min(threads, len(todo)) or 1)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    if failure:
        error = failure[0]
        raise error if isinstance(error, DownloadError) else DownloadError(str(error))
    if os.path.getsize(part) != size:
        raise DownloadError("the file came out the wrong size; run the same command again")
    notify("checking the file")
    if _hash_prefix(part, size).hexdigest() != sha256:
        os.remove(part)
        os.remove(mapf)
        raise DownloadError("the file does not match its checksum, so it was removed; run the same command again")
    os.replace(part, dest)
    os.remove(mapf)
    return "downloaded"
