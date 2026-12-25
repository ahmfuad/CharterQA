"""Demo server — citizen view (Pillars A + C) and maintainer view (Pillar B).

  local:   python3 -m ui.server                      ->  http://127.0.0.1:8050
  deploy:  gunicorn -w 1 --threads 8 -b 0.0.0.0:$PORT --timeout 120 ui.server:app   (see live/README.md)

Mode: CCQA_MODE=api (default when OPENROUTER_API_KEY is set) runs live/app.py — the evaluated full ranker with
hosted Qwen3.5-9B / BGE-M3 / bge-reranker-v2-m3 — and the fact-guarded rephrase; CCQA_MODE=lexical runs the frozen
CPU lexical pipeline with no API calls.

  GET /                       split screen: question + trace + answer (left), original charter with highlight (right)
  GET /api/ask?q=..&choice=   pipeline trace (AGENTS.md §3.3); `choice` answers a clarification (record id)
  GET /source/<record_id>     original saved page with the source row/cells highlighted (HTML sources)

Local research prototype: it serves `servable_candidate` records, not yet human-verified ones, and says so on screen.
Public deployment must restrict to verified records (invariant 4).
"""
import hmac
import json
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

from drift import review
from system.highlight import render, render_pdf_page
from system.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
app = Flask(__name__)
MODE = os.environ.get("CCQA_MODE") or ("api" if os.environ.get("OPENROUTER_API_KEY") else "lexical")
if MODE == "api":
    from live.app import build
    from live.compose import rephrase
    PIPE = build()
else:
    PIPE = Pipeline.load()
REPHRASE = MODE == "api" and os.environ.get("CCQA_REPHRASE", "1") == "1"
BY_ID = {r["id"]: r for r in PIPE.records}


FIELD_STATUS = review.field_status_map()

from ui import console                                  # office console (upload -> review -> publish)
console.PIPE = PIPE
console.refresh()
app.register_blueprint(console.bp)


# ------------------------------------------------------------------ bot protection (behind Cloudflare's challenge)
# /api/* needs (1) a signed session cookie that only a page load sets, (2) the header the page's own JS sends,
# (3) a non-automation user agent. CCQA_REQUIRE_SESSION=0 turns 1+2 off (local tests).
import hashlib
import re
import secrets

SESSION_SECRET = (os.environ.get("CCQA_SESSION_SECRET") or secrets.token_hex(32)).encode()
SESSION_TTL = 12 * 3600
REQUIRE_SESSION = os.environ.get("CCQA_REQUIRE_SESSION", "1") == "1"
BOT_UA = re.compile(r"curl|wget|python|httpx|aiohttp|go-http|java/|okhttp|libwww|scrapy|headless|phantom|selenium|"
                    r"puppeteer|playwright|bot\b|crawler|spider|httpclient|postman|insomnia", re.I)


def _sign(ts):
    return hmac.new(SESSION_SECRET, ts.encode(), hashlib.sha256).hexdigest()[:32]


def session_ok():
    c = request.cookies.get("ccqa_s", "")
    ts, _, sig = c.partition(".")
    return ts.isdigit() and hmac.compare_digest(_sign(ts), sig) and 0 <= time.time() - int(ts) < SESSION_TTL


def with_session(resp):
    if not session_ok():
        https = request.headers.get("X-Forwarded-Proto") == "https" or "https" in request.headers.get("CF-Visitor", "")
        ts = str(int(time.time()))
        resp.set_cookie("ccqa_s", f"{ts}.{_sign(ts)}", max_age=SESSION_TTL, httponly=True, samesite="Strict",
                        secure=https)
    return resp


@app.before_request
def guard():
    if not request.path.startswith("/api/"):
        return None
    if BOT_UA.search(request.headers.get("User-Agent", "")) or not request.headers.get("User-Agent"):
        return jsonify({"error": "automated clients are not allowed"}), 403
    if REQUIRE_SESSION and (not session_ok() or request.headers.get("X-CharterQA") != "1"):
        return jsonify({"error": "please use the web page (session expired? reload the page)"}), 403
    return None


@app.after_request
def no_index(resp):
    resp.headers["X-Robots-Tag"] = "noindex, nofollow, noarchive"
    if request.path.startswith(("/source", "/original", "/page")):
        # charter pages (crawled or uploaded) run in an opaque origin: no access to our cookies or API
        resp.headers["Content-Security-Policy"] = "sandbox allow-scripts allow-popups"
    return resp


@app.get("/robots.txt")
def robots():
    return Response("User-agent: *\nDisallow: /\n", mimetype="text/plain")


# ------------------------------------------------------------------ API budget protection (in-memory, one process)
PER_IP_PER_MIN = int(os.environ.get("CCQA_PER_IP_PER_MIN", "20"))
DAILY_CAP = int(os.environ.get("CCQA_DAILY_CAP", "3000"))        # questions per UTC day, all users
_hits, _day, _lock = defaultdict(deque), {"date": None, "n": 0}, threading.Lock()


def over_limit(ip):
    now = time.time()
    with _lock:
        d = time.strftime("%Y-%m-%d", time.gmtime(now))
        if _day["date"] != d:
            _day.update(date=d, n=0)
        h = _hits[ip]
        while h and now - h[0] > 60:
            h.popleft()
        if len(h) >= PER_IP_PER_MIN or _day["n"] >= DAILY_CAP:
            return True
        h.append(now); _day["n"] += 1
    return False


@app.get("/healthz")
def healthz():
    from live import api
    return jsonify({"ok": True, "mode": MODE, "records": len(PIPE.records), "rephrase": REPHRASE,
                    "keys": api.available() if MODE == "api" else None, "questions_today": _day["n"]})


LOG_DIR = Path(os.environ.get("CCQA_LOG_DIR", ROOT / "logs"))   # question + feedback logs (no IP, no personal data)
_LOG_LOCK = threading.Lock()


def log_event(name, row):
    """Append one JSON line; logging never breaks answering."""
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with _LOG_LOCK, open(LOG_DIR / f"{name}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **row}, ensure_ascii=False) + "\n")
    except OSError:
        pass


@app.post("/api/feedback")
def feedback():
    ip = request.headers.get("X-Real-IP") or (request.headers.get("X-Forwarded-For") or request.remote_addr or "?").split(",")[0].strip()
    if over_limit(ip):
        return jsonify({"error": "rate limit"}), 429
    j = request.get_json(silent=True) or {}
    lid = str(j.get("log_id") or "")[:40]
    if not lid or not isinstance(j.get("helpful"), bool):
        return jsonify({"error": "log_id and helpful (true/false) are required"}), 400
    log_event("feedback", {"log_id": lid, "helpful": j["helpful"], "note": str(j.get("note") or "")[:500]})
    return jsonify({"ok": True})


@app.get("/api/ask")
def ask():
    q = request.args.get("q", "").strip()[:500]
    if not q:
        return jsonify({"error": "empty query"}), 400
    # X-Real-IP is set by our nginx from the TCP peer (cannot be forged by the client); else the proxy's XFF
    ip = request.headers.get("X-Real-IP") or (request.headers.get("X-Forwarded-For") or request.remote_addr or "?").split(",")[0].strip()
    if over_limit(ip):
        return jsonify({"error": "অনেক বেশি প্রশ্ন — একটু পরে আবার চেষ্টা করুন। (rate limit)"}), 429
    t = PIPE.answer(q, user_choice=request.args.get("choice") or None, slot_value=request.args.get("slot") or None)
    t["mode"] = MODE
    t["log_id"] = secrets.token_hex(8)
    lang = request.args.get("lang") if request.args.get("lang") in ("bn", "en") else None
    if t.get("answer"):
        console.apply_published(t["answer"])            # approved + published charter updates
    if REPHRASE and t.get("answer"):
        t["answer"]["rephrase"] = rephrase(q, t["answer"], lang=lang)
    if t.get("answer"):                                # Pillar B propagation: mark facts changed in the latest version
        for f in t["answer"]["facts"]:
            st = FIELD_STATUS.get((t["answer"]["record_id"], f["used_field"]))
            if st:
                f["change"] = st
    a_ = t.get("answer") or {}
    log_event("questions", {"log_id": t["log_id"], "q": q, "lang": lang, "choice": request.args.get("choice"),
                            "slot": request.args.get("slot"), "decision": t["decision"],
                            "record_id": t.get("final_record_id"), "service": a_.get("service_name"),
                            "office": a_.get("office"), "latency_ms": t.get("latency_ms")})
    return jsonify(t)


# ------------------------------------------------------------------ maintainer (Pillar B)
@app.get("/console")
@app.get("/maintainer")
def maintainer():
    return with_session(Response((ROOT / "ui" / "maintainer.html").read_text(encoding="utf-8"), mimetype="text/html"))


@app.get("/about")
def about():
    return Response((ROOT / "ui" / "about.html").read_text(encoding="utf-8"), mimetype="text/html")


import mimetypes
mimetypes.add_type("image/webp", ".webp")       # python:3.12-slim has no mime.types entry for it


@app.get("/about/<name>")
def about_asset(name):
    return send_from_directory(ROOT / "ui" / "about", name, max_age=86400)   # paper figures of the about page


@app.get("/api/versions")
def versions():
    return jsonify([{"collection": c, "host": h, "versions": v} for c, h, v in review.versioned_offices()])


@app.get("/api/changes")
def changes():
    a = request.args
    ch, stats = review.changes_for(a["collection"], a["host"], a["old"], a["new"])
    return jsonify({"stats": stats, "changes": ch})


@app.get("/source/<path:rid>")
def source(rid):
    rec = BY_ID.get(rid)
    if not rec:
        return Response("record not found", 404)
    f = (rec.get("source_ref") or {}).get("file") or ""
    have = bool(f) and (ROOT / f).is_file()          # original files are not redistributed; fall back to fields
    if have and f.lower().endswith(".pdf") and rec["source_ref"].get("page"):
        ref = rec["source_ref"]
        if ref.get("resolution") == "ocr_transcript":   # scanned charter: highlight in our OCR transcription
            head = (f"OCR transcription (not the official document) · page {ref['page']} · "
                    f"<a href='/original/{rid}' target='_blank'>open original scan</a>")
        else:
            head = f"{f} · page {ref['page']} · version {ref.get('version')}"
        body = (f"<div style='font:13px sans-serif;padding:6px'>{head}</div>"
                f"<img style='width:100%' src='/page/{rid}'>")
        return Response(body, mimetype="text/html")
    if not have or not f.endswith((".html", ".htm")):    # manual entry or no local original: show its fields
        from html import escape
        rows = "".join(f"<tr><th>{escape(str(k))}</th><td>{escape(str(v))}</td></tr>"
                       for k, v in (rec.get("fields_resolved") or rec.get("fields") or {}).items() if v)
        url = (rec.get("source_ref") or {}).get("url") or rec.get("source_url") or ""
        body = ("<!doctype html><meta charset=utf-8><style>body{font:15px/1.6 'Hind Siliguri','Noto Sans Bengali',sans-serif;"
                "color:#13241c;margin:16px}table{border-collapse:collapse;width:100%}th,td{border:1px solid #cfdbd2;padding:8px 10px;"
                "text-align:left;vertical-align:top}th{background:#eef3ef;width:38%}tr{background:#fff6d6}p{color:#56685e;font-size:13px}</style>"
                f"<p>{escape(rec.get('office') or '')} · {escape(rec.get('service_name') or '')}<br>"
                f"Structured charter entry (no page to highlight){' · ' + escape(url) if url else ''}</p><table>{rows}</table>")
        return Response(body, mimetype="text/html")
    labels = [l for ls in (rec.get("canon_labels") or {}).values() for l in ls]
    html, info = render(rec, fields=labels)
    html += "<script>document.getElementById('ccqa-target')?.scrollIntoView({block:'center'})</script>"
    return Response(html, mimetype="text/html")


@app.get("/original/<path:rid>")
def original(rid):
    rec = BY_ID.get(rid)
    f = ((rec or {}).get("source_ref") or {}).get("original_file")
    if not f or not (ROOT / f).is_file():
        return Response("original not available", 404)
    return Response((ROOT / f).read_bytes(), mimetype="application/pdf")


@app.get("/page/<path:rid>")
def page(rid):
    rec = BY_ID.get(rid)
    png = render_pdf_page(rec) if rec else None
    return Response(png, mimetype="image/png") if png else Response("no page", 404)


@app.get("/")
def index():
    return with_session(Response((ROOT / "ui" / "index.html").read_text(encoding="utf-8"), mimetype="text/html"))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 8050)), debug=False, threaded=True)
