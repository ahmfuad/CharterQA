"""P1.1 — Archive the raw HTML of every charter page referenced by the corpus.

Writes data/raw_html/<host>/<sha1(url)[:16]>.html and a manifest (JSONL) with
url, final_url, status, fetched_at, sha256, bytes, path, error.
Resumable: URLs already archived with status 200 are skipped.

Usage: python3 ingest/archive_html.py external/kaggle/ccc-dataset/services_master.jsonl data/raw_html
"""
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

UA = "Mozilla/5.0 (X11; Linux x86_64) citizen-charter-research-archiver/0.1"
TIMEOUT = 40
RETRIES = 3
WORKERS = 6
# Default CA bundle (certifi) + intermediates that some gov.bd servers omit from their chain
# (fetched from the leaf certificate's AIA "CA Issuers" URL). Verification stays ON.
CA_BUNDLE = Path(__file__).resolve().parents[1] / "data" / "certs" / "ca_bundle.pem"
VERIFY = str(CA_BUNDLE) if CA_BUNDLE.exists() else True


def load_urls(master: Path) -> list:
    urls = set()
    with open(master, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                u = (json.loads(line).get("source_url") or "").strip()
                if u.startswith("http"):
                    urls.add(u)
    return sorted(urls)


def fetch(url: str, out_dir: Path) -> dict:
    host = urlparse(url).netloc or "unknown"
    path = out_dir / host / (hashlib.sha1(url.encode()).hexdigest()[:16] + ".html")
    rec = {"url": url, "path": str(path), "fetched_at": None, "status": None, "final_url": None,
           "sha256": None, "bytes": 0, "error": None}
    for attempt in range(RETRIES):
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=TIMEOUT, allow_redirects=True, verify=VERIFY)
            rec.update(status=r.status_code, final_url=r.url,
                       fetched_at=dt.datetime.now(dt.timezone.utc).isoformat())
            if r.status_code == 200 and r.content:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(r.content)
                rec.update(sha256=hashlib.sha256(r.content).hexdigest(), bytes=len(r.content), error=None)
                return rec
            rec["error"] = f"http {r.status_code}"
        except Exception as e:  # network errors, TLS errors, timeouts
            rec.update(error=f"{type(e).__name__}: {str(e)[:200]}",
                       fetched_at=dt.datetime.now(dt.timezone.utc).isoformat())
        time.sleep(2 * (attempt + 1))
    return rec


def main():
    master, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.jsonl"
    done = set()
    if manifest.exists():
        for line in open(manifest, encoding="utf-8"):
            r = json.loads(line)
            if r.get("status") == 200:
                done.add(r["url"])
    urls = [u for u in load_urls(master) if u not in done]
    print(f"{len(done)} already archived, {len(urls)} to fetch", flush=True)
    ok = 0
    with open(manifest, "a", encoding="utf-8") as mf, cf.ThreadPoolExecutor(WORKERS) as ex:
        for i, rec in enumerate(ex.map(lambda u: fetch(u, out_dir), urls), 1):
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mf.flush()
            ok += rec["status"] == 200
            if i % 50 == 0 or i == len(urls):
                print(f"{i}/{len(urls)} fetched, {ok} ok", flush=True)


if __name__ == "__main__":
    main()
