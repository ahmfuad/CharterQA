"""Vendored from the original project (IUT_Olik/charter_flatten.py) so new sources are flattened exactly like the
existing corpus. Only the CLI was removed; flatten logic is unchanged."""
import argparse
import json
import os
import re
import unicodedata


# words that mark a header row of a service table
HEADER_HINTS = [
    "ক্রমিক", "ক্র.", "ক্রম", "নং",
    "সেবার নাম", "সেবা", "সেবার ধরন", "বিবরণ",
    "সময়", "সময়সীমা", "কর্মদিবস",
    "ফি", "মূল্য", "সেবামূল্য", "খরচ", "চার্জ",
    "কর্মকর্তা", "পদবী", "পদবি", "দায়িত্ব",
    "কাগজপত্র", "প্রয়োজনীয়", "পদ্ধতি", "প্রক্রিয়া",
    "ফোন", "মোবাইল", "ইমেইল", "ঠিকানা", "যোগাযোগ",
    "service", "time", "fee", "officer", "documents", "procedure",
]
# which header names a "service name" column
SERVICE_NAME_HINTS = ["সেবার নাম", "সেবার ধরন", "সেবা", "বিবরণ", "বিষয়",
                      "service name", "service", "নাম"]
# generic column names we do not want as service name
NOT_SERVICE = ["ক্রমিক", "নং", "ক্র"]

_ZW = re.compile("[​‌‍﻿]")
_BN2EN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def clean(s):
    s = unicodedata.normalize("NFC", s or "")
    s = _ZW.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_digits(s):
    return (s or "").translate(_BN2EN)


def header_score(row):
    joined = clean(" ".join(row)).lower()
    return sum(1 for h in HEADER_HINTS if h in joined)


def find_header(rows):
    """(header_index, header_cells) or (None, None). Look in first 3 rows."""
    best_i, best_s = None, 0
    for i, row in enumerate(rows[:3]):
        s = header_score(row)
        if s > best_s:
            best_i, best_s = i, s
    if best_i is None or best_s < 2:      # need >=2 hint words to trust it
        return None, None
    return best_i, [clean(c) for c in rows[best_i]]


def pick_service_name(headers, cells):
    # 1) a column whose header says "service name"
    for hint in SERVICE_NAME_HINTS:
        for j, h in enumerate(headers):
            if hint in h.lower() and j < len(cells) and cells[j]:
                if not any(n in h for n in NOT_SERVICE):
                    return cells[j]
    # 2) first non-numeric, non-empty cell
    for c in cells:
        c2 = norm_digits(clean(c)).rstrip(".)। ")
        if c2 and not c2.isdigit():
            return clean(c)
    return ""


def row_record(doc, ti, ri, headers, cells, context=""):
    cells = [clean(c) for c in cells]
    office = doc.get("office") or doc.get("host", "")

    if headers:
        fields = {}
        for j, c in enumerate(cells):
            if not c:
                continue
            key = headers[j] if j < len(headers) and headers[j] else f"col_{j}"
            if key in fields:                 # duplicate header names
                key = f"{key}_{j}"
            fields[key] = c
        service = pick_service_name(headers, cells)
        parts = [f"অফিস: {office}।"]
        if context:
            parts.append(f"অংশ: {context}।")
        if service:
            parts.append(f"সেবা: {service}।")
        for k, v in fields.items():
            if v != service or not service:
                parts.append(f"{k}: {v}।")
        kind = "service"
    else:
        fields = {f"col_{j}": c for j, c in enumerate(cells) if c}
        service = ""
        parts = [f"অফিস: {office}।"]
        if context:
            parts.append(f"অংশ: {context}।")
        parts.append(" | ".join(c for c in cells if c) + "।")
        kind = "table_row"

    text = " ".join(parts)
    return {
        "id": f"{doc.get('host','')}::t{ti:02d}r{ri:02d}",
        "kind": kind,
        "host": doc.get("host", ""),
        "office": office,
        "source_url": doc.get("source_url", ""),
        "last_updated": doc.get("last_updated", ""),
        "service_name": service,
        "fields": fields,
        "text": text,
        "text_digits_en": norm_digits(text),
    }


def prose_records(doc, max_chars=1200):
    """The non-table text, chunked by blank-ish boundaries, as records."""
    out = []
    text = doc.get("text") or ""
    lines = [l for l in text.split("\n") if clean(l)]
    buf, n = [], 0
    office = doc.get("office") or doc.get("host", "")
    for line in lines:
        buf.append(line)
        n += len(line)
        if n >= max_chars:
            out.append(buf)
            buf, n = [], 0
    if buf:
        out.append(buf)
    recs = []
    for i, chunk in enumerate(out):
        body = clean(" ".join(chunk))
        if len(body) < 80:                 # skip boilerplate crumbs
            continue
        recs.append({
            "id": f"{doc.get('host','')}::p{i:02d}",
            "kind": "prose",
            "host": doc.get("host", ""),
            "office": office,
            "source_url": doc.get("source_url", ""),
            "last_updated": doc.get("last_updated", ""),
            "service_name": "",
            "fields": {},
            "text": f"অফিস: {office}। {body}",
            "text_digits_en": norm_digits(f"অফিস: {office}। {body}"),
        })
    return recs


def flatten_doc(doc):
    """One charter document -> list of retrieval records."""
    recs = []
    for ti, rows in enumerate(doc.get("tables") or []):
        if not rows:
            continue
        hi, headers = find_header(rows)
        context = ""
        if hi:                              # rows above the header = caption
            context = clean(" ".join(" ".join(r) for r in rows[:hi]))[:200]
        data_rows = rows[hi + 1:] if hi is not None else rows
        for ri, cells in enumerate(data_rows):
            if not any(clean(c) for c in cells):
                continue
            # skip rows that merely repeat the header
            if headers and [clean(c) for c in cells] == headers:
                continue
            # skip column-numbering rows (১ ২ ৩ ৪ ...) common under headers
            vals = [norm_digits(clean(c)).rstrip(".)। ") for c in cells]
            if all(v.isdigit() for v in vals if v):
                continue
            recs.append(row_record(doc, ti, ri, headers, cells, context))
    recs.extend(prose_records(doc))
    return recs
