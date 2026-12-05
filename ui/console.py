"""Office console (Pillar B): individual reviewer sign-in -> upload a new charter version -> field-level diff against
the live version -> approve / reject each change -> publish approved changes to live answers -> audit history.

State (all append-only JSONL or per-upload folders; mount STATE on a persistent volume in production):
  uploads/<uid>/            original file, meta.json, records.json (parsed), changes.json (diff)
  drift/decisions.jsonl     reviewer decisions (drift/review.py; latest per change wins)
  drift/published.jsonl     published field values: what live answers now show, with reviewer, time, source version
Facts shown to citizens still come only from records (invariant 1): a published value is the new charter's cell, with
its own source_ref into the uploaded file. Nothing pending or rejected reaches citizens (invariant 4).
"""
import datetime as dt
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from pathlib import Path

from flask import Blueprint, Response, jsonify, request

from drift import review
from drift.diff import diff_versions

ROOT = Path(__file__).resolve().parents[1]
UPLOADS = ROOT / "uploads"
PUBLISHED = ROOT / "drift" / "published.jsonl"
MAX_BYTES = 15 * 1024 * 1024
ALLOWED = {".html", ".htm", ".pdf"}
SECRET = (os.environ.get("CCQA_SESSION_SECRET") or secrets.token_hex(32)).encode()
TTL = 8 * 3600
# Public sandbox account for paper reviewers ("id:key", shown on the sign-in page). Each sign-in is its own sandbox:
# its uploads, decisions and publications are visible only to that browser session and never reach citizens.
DEMO_ID, _, DEMO_KEY = os.environ.get("CCQA_DEMO_REVIEWER", "").partition(":")
SAMPLES = ROOT / "live" / "samples"
MAX_SANDBOX_UPLOADS = 5
bp = Blueprint("console", __name__)
PIPE = None                     # set by ui.server: the live pipeline (records, service map)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ accounts (invariant 9: individual, no signup)
def accounts():
    acc = dict(x.split(":", 1) for x in os.environ.get("CCQA_REVIEWERS", "").split(",") if ":" in x)
    if DEMO_ID and DEMO_KEY:
        acc[DEMO_ID] = DEMO_KEY
    return acc


def demo_files():
    """sha256 -> sample file; the only files the sandbox account may upload."""
    return {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in sorted(SAMPLES.glob("*.htm*"))} if SAMPLES.is_dir() else {}


def _sig(rid, ts):
    return hmac.new(SECRET, f"rev|{rid}|{ts}".encode(), hashlib.sha256).hexdigest()[:40]


def session():
    """(reviewer id, session token) from the signed cookie, or (None, None)."""
    parts = request.cookies.get("ccqa_rev", "").rsplit(".", 2)   # IDs may contain dots; ts and sig never do
    rid, ts, sig = parts if len(parts) == 3 else ("", "", "")
    if rid and ts.isdigit() and hmac.compare_digest(_sig(rid, ts), sig) and time.time() - int(ts[:10]) < TTL \
            and rid in accounts():
        return rid, ts
    return None, None


def reviewer():
    return session()[0]


def sandbox():
    """The sandbox token of a signed-in reviewer-account session, else None (real office accounts)."""
    rid, ts = session()
    return ts if rid and rid == DEMO_ID else None


def visible(meta):
    return meta.get("sandbox") == sandbox()


def need_reviewer():
    rid = reviewer()
    if not rid:
        return None, (jsonify({"error": "Sign in with your reviewer ID and key."}), 401)
    return rid, None


@bp.post("/api/console/login")
def login():
    j = request.get_json(force=True, silent=True) or {}
    rid, key = (j.get("reviewer") or "").strip(), j.get("key") or ""
    acc = accounts()
    time.sleep(0.4)                                   # blunt online guessing
    if not acc:
        return jsonify({"error": "No reviewer accounts are configured on this server."}), 503
    if rid not in acc or not hmac.compare_digest(acc[rid].encode(), key.encode()):
        return jsonify({"error": "Unknown reviewer ID or wrong key."}), 403
    ts = str(int(time.time()))
    if rid == DEMO_ID:                                # unique sandbox per sign-in
        ts += f"{secrets.randbelow(10 ** 6):06d}"
    r = jsonify({"reviewer": rid})
    https = request.headers.get("X-Forwarded-Proto") == "https"
    r.set_cookie("ccqa_rev", f"{rid}.{ts}.{_sig(rid, ts)}", max_age=TTL, httponly=True, samesite="Strict", secure=https)
    return r


@bp.post("/api/console/logout")
def logout():
    r = jsonify({"ok": True})
    r.delete_cookie("ccqa_rev")
    return r


@bp.get("/api/console/me")
def me():
    rid = reviewer()
    return jsonify({"reviewer": rid, "demo": bool(rid and rid == DEMO_ID), "accounts_configured": bool(accounts())})


def _demo_meta(p):
    host, _, rest = p.stem.partition("_")
    m = re.search(r"(\d{4}-\d{2}-\d{2})", rest)
    o = offices().get(host, {})
    return {"name": p.name, "host": host, "office": o.get("office", host), "version": m.group(1) if m else "",
            "size": p.stat().st_size}


@bp.get("/api/console/demo")
def demo_account():
    """Public: the shared reviewer account and its demo files (empty when not configured)."""
    if not (DEMO_ID and DEMO_KEY):
        return jsonify({})
    return jsonify({"id": DEMO_ID, "key": DEMO_KEY, "files": [_demo_meta(p) for p in demo_files().values()]})


@bp.get("/console/demo-file/<name>")
def demo_file(name):
    p = next((p for p in demo_files().values() if p.name == name), None)
    if not p:
        return Response("not found", 404)
    return Response(p.read_bytes(), mimetype="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{p.name}"'})


# ------------------------------------------------------------------ offices
_OFFICES = None


def offices():
    """host -> {host, office, services (current servable rows), version}"""
    global _OFFICES
    if _OFFICES is None:
        out = {}
        for r in PIPE.records:
            o = out.setdefault(r["host"], {"host": r["host"], "office": r.get("office") or r["host"], "services": 0,
                                           "version": r.get("version") or "original"})
            if r.get("kind") == "service" and (r.get("service_name") or "").strip():
                o["services"] += 1
        _OFFICES = out
    return _OFFICES


@bp.get("/api/console/offices")
def office_search():
    rid, err = need_reviewer()
    if err:
        return err
    q = (request.args.get("q") or "").strip().lower()
    rows = [o for o in offices().values() if o["services"] and (not q or q in o["host"].lower() or q in o["office"].lower())]

    def rank(o):                     # exact / prefix host first ("bari" -> bari.gov.bd, not rajbari.gov.bd)
        h = o["host"].lower().removeprefix("www.")
        return (0 if h.split(".")[0] == q else 1 if h.startswith(q) else 2 if q in o["office"].lower() else 3,
                -o["services"])
    rows.sort(key=rank if q else (lambda o: -o["services"]))
    return jsonify(rows[:30])


def live_records(host):
    return [r for r in PIPE.records if r["host"] == host and r.get("kind") == "service"
            and (r.get("service_name") or "").strip() and "junk_name" not in (r.get("flags") or [])]


# ------------------------------------------------------------------ uploads
def upload_dir(uid):
    if not re.fullmatch(r"u[0-9a-f]{12}", uid or ""):
        return None
    d = UPLOADS / uid
    return d if d.is_dir() else None


def load_upload(uid):
    d = upload_dir(uid)
    if not d:
        return None
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    changes = json.loads((d / "changes.json").read_text(encoding="utf-8"))
    dec = review.decisions()
    for c in changes:
        x = dec.get(c["change_id"])
        c["status"] = x["decision"] if x else "pending"
        c["decided_by"], c["decided_at"], c["note"] = (x["reviewer"], x["at"], x.get("note", "")) if x else (None, None, "")
    return meta, changes


def all_meta():
    for d in UPLOADS.glob("u*") if UPLOADS.exists() else []:
        try:
            yield json.loads((d / "meta.json").read_text(encoding="utf-8")) | {"_dir": d}
        except (OSError, ValueError):
            continue


def clean_sandbox():
    """Delete sandbox uploads whose session has expired."""
    import shutil
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=TTL)
    for m in all_meta():
        if m.get("sandbox") and dt.datetime.fromisoformat(m["uploaded_at"]) < cutoff:
            shutil.rmtree(m["_dir"], ignore_errors=True)


@bp.post("/api/console/upload")
def upload():
    rid, err = need_reviewer()
    if err:
        return err
    from ingest.build import from_doc
    from ingest.docs import html_to_doc, pdf_to_doc
    f = request.files.get("file")
    host = (request.form.get("host") or "").strip()
    version = (request.form.get("version") or "").strip()
    if not f or not f.filename:
        return jsonify({"error": "Choose the charter file (HTML or PDF)."}), 400
    if host not in offices():
        return jsonify({"error": "Choose the office this charter belongs to."}), 400
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", version):
        return jsonify({"error": "Enter the charter's version date as YYYY-MM-DD."}), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED:
        return jsonify({"error": "Only .html, .htm or .pdf charter files are accepted."}), 400
    data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        return jsonify({"error": "The file is larger than 15 MB."}), 400
    if ext == ".pdf" and not data.startswith(b"%PDF"):
        return jsonify({"error": "This file is not a valid PDF."}), 400
    sb = sandbox()
    if sb:
        if hashlib.sha256(data).hexdigest() not in demo_files():
            return jsonify({"error": "The reviewer account can upload only the demo file. Download it from the guide on the Overview page."}), 403
        clean_sandbox()
        if sum(1 for m in all_meta() if m.get("sandbox") == sb) >= MAX_SANDBOX_UPLOADS:
            return jsonify({"error": f"This reviewer session already has {MAX_SANDBOX_UPLOADS} uploads. Sign out and sign in again to start over."}), 429
    uid = "u" + secrets.token_hex(6)
    d = UPLOADS / uid
    d.mkdir(parents=True)
    path = d / f"charter{ext}"
    path.write_bytes(data)
    office = offices()[host]["office"]
    rel = str(path.relative_to(ROOT))
    try:
        doc = (pdf_to_doc if ext == ".pdf" else html_to_doc)(ROOT / rel, host, office,
                                                            request.form.get("source_url", "").strip(), "", version)
        doc["file"] = rel
        recs = [r for r in from_doc(doc, "upload") if r.get("kind") == "service"
                and (r.get("service_name") or "").strip() and "junk_name" not in (r.get("flags") or [])]
    except Exception as e:                                     # unreadable file: keep nothing
        for p in d.iterdir():
            p.unlink()
        d.rmdir()
        return jsonify({"error": f"Could not read this charter ({type(e).__name__})."}), 422
    if not recs:
        for p in d.iterdir():
            p.unlink()
        d.rmdir()
        return jsonify({"error": "No service table was found in this file."}), 422
    old = live_records(host)
    old_v = old[0].get("version") if old else "none"
    changes, stats = diff_versions(old, recs, host, old_v or "original", version)
    if sb:                                                     # decisions of one sandbox never leak into another
        for c in changes:
            c["change_id"] = f"{uid}:{c['change_id']}"
    meta = {"sandbox": sb, "uid": uid, "host": host, "office": office, "from_version": old_v or "original", "to_version": version,
            "filename": f.filename[:120], "source_url": request.form.get("source_url", "")[:300],
            "uploaded_by": rid, "uploaded_at": now(), "stats": dict(stats), "n_records": len(recs), "published": []}
    (d / "records.json").write_text(json.dumps(recs, ensure_ascii=False))
    (d / "changes.json").write_text(json.dumps(changes, ensure_ascii=False))
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return jsonify(meta)


@bp.get("/api/console/uploads")
def uploads():
    rid, err = need_reviewer()
    if err:
        return err
    out = []
    for d in sorted(UPLOADS.glob("u*"), key=lambda p: p.stat().st_mtime, reverse=True) if UPLOADS.exists() else []:
        x = load_upload(d.name)
        if x and visible(x[0]):
            meta, ch = x
            fc = [c for c in ch if c.get("field")]
            meta["counts"] = {s: sum(c["status"] == s for c in fc) for s in ("pending", "approved", "rejected")}
            meta["counts"]["services_added"] = sum(c["change_type"] == "service_added" for c in ch)
            meta["counts"]["services_removed"] = sum(c["change_type"] == "service_removed" for c in ch)
            out.append(meta)
    return jsonify(out)


@bp.get("/api/console/uploads/<uid>")
def upload_detail(uid):
    rid, err = need_reviewer()
    if err:
        return err
    x = load_upload(uid)
    if not x or not visible(x[0]):
        return jsonify({"error": "Upload not found."}), 404
    meta, changes = x
    return jsonify({"meta": meta, "changes": changes})


@bp.post("/api/console/decide")
def decide():
    rid, err = need_reviewer()
    if err:
        return err
    j = request.get_json(force=True, silent=True) or {}
    x = load_upload(j.get("uid", ""))
    if not x or not visible(x[0]):
        return jsonify({"error": "Upload not found."}), 404
    ids = j.get("change_ids") or [j.get("change_id")]
    known = {c["change_id"] for c in x[1] if c.get("field")}
    if j.get("decision") not in ("approved", "rejected") or not ids or not set(ids) <= known:
        return jsonify({"error": "Unknown change or decision."}), 400
    recs = [review.decide(c, j["decision"], rid, (j.get("note") or "")[:300]) for c in ids]
    return jsonify({"decided": recs})


# ------------------------------------------------------------------ publish -> live answers
def published():
    """Public: (record_id, field) -> latest published entry; sandbox: token -> {(record_id, field) -> entry}."""
    out, sbx = {}, {}
    if PUBLISHED.exists():
        for l in open(PUBLISHED, encoding="utf-8"):
            p = json.loads(l)
            (sbx.setdefault(p["sandbox"], {}) if p.get("sandbox") else out)[(p["record_id"], p["field"])] = p
    return out, sbx


PUB, SBX = {}, {}


def refresh():
    global PUB, SBX
    PUB, SBX = published()


@bp.post("/api/console/uploads/<uid>/publish")
def publish(uid):
    rid, err = need_reviewer()
    if err:
        return err
    x = load_upload(uid)
    if not x or not visible(x[0]):
        return jsonify({"error": "Upload not found."}), 404
    meta, changes = x
    done = set(meta.get("published") or [])
    new = [c for c in changes if c.get("field") and c["status"] == "approved" and c["change_id"] not in done
           and c["kind"] in ("updated", "added")]
    with open(PUBLISHED, "a", encoding="utf-8") as f:
        for c in new:
            f.write(json.dumps({"record_id": c["old"]["source_ref"]["record_id"], "field": c["field"],
                                "value": c["new"]["value"], "old_value": c["old"]["value"],
                                "new_record_id": c["new"]["source_ref"]["record_id"], "uid": uid,
                                "from_version": meta["from_version"], "to_version": meta["to_version"],
                                "change_id": c["change_id"], "approved_by": c["decided_by"],
                                "approved_at": c["decided_at"], "published_by": rid, "published_at": now(),
                                **({"sandbox": meta["sandbox"]} if meta.get("sandbox") else {})},
                               ensure_ascii=False) + "\n")
    meta["published"] = sorted(done | {c["change_id"] for c in new})
    meta.setdefault("publish_log", []).append({"by": rid, "at": now(), "n": len(new)})
    (UPLOADS / uid / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    refresh()
    return jsonify({"published": len(new), "total_published": len(meta["published"])})


def apply_published(answer):
    """Replace facts whose (record, field) has a published value; the fact then cites the uploaded charter."""
    mine = SBX.get(sandbox() or "", {})              # a reviewer-account session also sees its own publications
    for fct in answer.get("facts", []):
        key = (answer.get("record_id"), fct.get("used_field"))
        p = mine.get(key) or PUB.get(key)
        if p:
            fct.update(value=p["value"], stated=True, updated={k: p[k] for k in (
                "old_value", "from_version", "to_version", "approved_by", "approved_at", "uid")},
                source_link=f"/source-upload/{p['uid']}/{p['new_record_id']}")
    return answer


@bp.get("/source-upload/<uid>/<path:rec_id>")
def source_upload(uid, rec_id):
    d = upload_dir(uid)
    if not d:
        return Response("not found", 404)
    rec = next((r for r in json.loads((d / "records.json").read_text(encoding="utf-8")) if r["id"] == rec_id), None)
    if not rec:
        return Response("not found", 404)
    from system.highlight import render, render_pdf_page
    if rec["source_ref"]["file"].endswith(".pdf"):
        png = render_pdf_page(rec)
        return Response(png, mimetype="image/png") if png else Response("no page", 404)
    html, _ = render(rec)
    return Response(html + "<script>document.getElementById('ccqa-target')?.scrollIntoView({block:'center'})</script>",
                    mimetype="text/html")


# ------------------------------------------------------------------ history
@bp.get("/api/console/history")
def history():
    rid, err = need_reviewer()
    if err:
        return err
    ev = []
    names = {}
    if UPLOADS.exists():
        for d in UPLOADS.glob("u*"):
            x = load_upload(d.name)
            if not x or not visible(x[0]):
                continue
            meta, ch = x
            ev.append({"at": meta["uploaded_at"], "who": meta["uploaded_by"], "action": "uploaded",
                       "what": f"{meta['office']} · version {meta['to_version']} ({meta['filename']})", "uid": meta["uid"]})
            for p in meta.get("publish_log", []):
                ev.append({"at": p["at"], "who": p["by"], "action": "published",
                           "what": f"{p['n']} approved change(s) · {meta['office']} {meta['to_version']}", "uid": meta["uid"]})
            for c in ch:
                names[c["change_id"]] = (meta, c)
    for cid, dcs in review.decisions().items():
        if cid in names:
            meta, c = names[cid]
            ev.append({"at": dcs["at"], "who": dcs["reviewer"], "action": dcs["decision"],
                       "what": f"{c.get('service_name') or ''} · {meta['office']}", "field": c["field"],
                       "uid": meta["uid"], "note": dcs.get("note", "")})
    ev.sort(key=lambda e: e["at"], reverse=True)
    return jsonify(ev[:300])


@bp.get("/source-upload-file/<uid>")
def source_upload_file(uid):
    """The uploaded original, for the reviewer (sandboxed by ui.server's CSP for /source* paths)."""
    rid, err = need_reviewer()
    if err:
        return err
    d = upload_dir(uid)
    x = load_upload(uid) if d else None
    if not x or not visible(x[0]):
        return Response("not found", 404)
    f = next(iter(sorted(d.glob("charter.*"))), None)
    if not f:
        return Response("not found", 404)
    return Response(f.read_bytes(), mimetype="application/pdf" if f.suffix == ".pdf" else "text/html")
