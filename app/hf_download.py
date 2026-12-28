"""One file from Hugging Face, resumable and checked against its SHA-256. Standard library only.

Taken from Colibri's setup_download.py (https://github.com/JustVugg/colibri, Apache License 2.0, Copyright 2026
Vincenzo Fornaro) and cut down for SpareCore engine: one file whose size and hash are already known, no login token,
no repository listing. The rules are Colibri's: a file is written to NAME.part and renamed only when its size and hash
are right, so a name without .part is always a whole file, and a second run continues where the first stopped.
"""
import hashlib
import http.client
import os
import re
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


def download(url, dest, size, sha256, *, progress=None, notify=None, opener=None, retries=5, timeout=60,
             backoff=(1, 2, 4, 8, 15)):
    """Fetch url to dest. progress(done, size, fresh): fresh is what this call received. The retry count starts
    again whenever bytes arrive, so a long download survives many short drops."""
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
