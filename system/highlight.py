"""Pillar A, right panel — locate a record's exact source row/cells in the ORIGINAL saved charter page.

The original corpus was built by IUT_Olik/build_charter_json.py (copied to data/original_crawl/scripts/):
top-level <table>s of <body> (after decoding <rt-renderer encoded-content>), rows = <tr> with any non-empty cell,
then charter_flatten: data rows start after the detected header row. We replay exactly that, so the record id
"host::tTTrRR" maps to one <tr>. Highlighting is therefore by construction, and `locate()` also VERIFIES it:
the share of the record's field values found in the located row (attribution check, AGENTS.md §6.10).

    html, info = render(record)      # original page with the row/cells highlighted + scroll anchor
    info = locate(record)            # {"found": bool, "value_match": 0..1, "table": t, "row_dom": i, "cells": [...]}
"""
import base64
import re
from pathlib import Path

from bs4 import BeautifulSoup, Comment

from ingest.flatten import clean, find_header
from matcher.normalize import normalize

ROOT = Path(__file__).resolve().parents[1]
CSS = ("<style>.ccqa-row{outline:3px solid #e0a100;background:#fff6d6!important}"
       ".ccqa-cell{background:#ffe08a!important;outline:2px solid #c77700}</style>")


def _soup(path):
    soup = BeautifulSoup(Path(path).read_text(encoding="utf-8", errors="ignore"), "lxml")
    body = soup.body or soup
    for rt in body.find_all("rt-renderer"):            # same hydration as the original extractor
        enc = rt.get("encoded-content")
        if not enc or len(rt.get_text(strip=True)) > 100:
            continue
        try:
            dec = base64.b64decode(enc + "=" * (-len(enc) % 4)).decode("utf-8", errors="replace")
        except Exception:
            continue
        frag = BeautifulSoup(dec, "lxml")
        rt.clear()
        rt.append(frag.body or frag)
    for c in body.find_all(string=lambda s: isinstance(s, Comment)):
        c.extract()
    return soup, body


def _tables(body):
    out = []
    for t in body.find_all("table"):
        if t.find_parent("table"):
            continue
        trs = []
        for tr in t.find_all("tr"):
            cells = [clean(td.get_text(" ", strip=True)) for td in tr.find_all(["td", "th"])]
            if any(cells):
                trs.append((tr, cells))
        if trs:
            out.append(trs)
    return out


def _locate(soup, body, record):
    ref = record.get("source_ref") or {}
    t, r = ref.get("table"), ref.get("row")
    if t is None or r is None:
        return None, {"found": False, "reason": "no table/row in source_ref"}
    tables = _tables(body)
    if t >= len(tables):
        return None, {"found": False, "reason": "table index out of range"}
    trs = tables[t]
    hi, headers = find_header([c for _, c in trs])
    dom = (hi + 1 if hi is not None else 0) + r
    if dom >= len(trs):
        return None, {"found": False, "reason": "row index out of range"}
    tr, cells = trs[dom]
    vals = [normalize(v) for v in (record.get("fields") or {}).values() if normalize(v)]
    row_text = normalize(" ".join(cells))
    match = sum(v in row_text for v in vals) / len(vals) if vals else 0.0
    return tr, {"found": True, "table": t, "row_dom": dom, "value_match": round(match, 3),
                "headers": headers, "cells": cells}


def locate(record):
    f = (record.get("source_ref") or {}).get("file")
    if not f or not str(f).endswith((".html", ".htm")):
        return {"found": False, "reason": "not an HTML source"}
    soup, body = _soup(ROOT / f)
    return _locate(soup, body, record)[1]


def render(record, fields=None):
    """Original page with the record's row highlighted; cells whose header label is in `fields` (original labels)
    get a stronger highlight. Returns (html, info)."""
    f = (record.get("source_ref") or {}).get("file")
    soup, body = _soup(ROOT / f)
    tr, info = _locate(soup, body, record)
    if tr is not None:
        tr["class"] = (tr.get("class") or []) + ["ccqa-row"]
        tr["id"] = "ccqa-target"
        want = {normalize(l) for l in (fields or [])}
        tds = tr.find_all(["td", "th"])
        for j, h in enumerate(info.get("headers") or []):
            if j < len(tds) and normalize(h) in want:
                tds[j]["class"] = (tds[j].get("class") or []) + ["ccqa-cell"]
        for s in soup.find_all("script"):
            s.decompose()
        (soup.head or soup).append(BeautifulSoup(CSS, "html.parser"))
    return str(soup), info


def render_pdf_page(record, zoom=1.6):
    """PNG of the record's PDF page with its table row(s) outlined (PDF sources). Returns bytes or None."""
    import fitz
    ref = record.get("source_ref") or {}
    if not ref.get("file") or not ref.get("page"):
        return None
    doc = fitz.open(ROOT / ref["file"])
    page = doc[ref["page"] - 1]
    boxes = [ref.get("bbox")] + [x["bbox"] for x in ref.get("extra_rows", []) if x.get("page") == ref["page"]]
    for b in boxes:
        if b:
            page.draw_rect(fitz.Rect(*b), color=(0.85, 0.5, 0), width=2.5, fill=(1, 0.88, 0.45), fill_opacity=0.25)
    return page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png")
