"""Record cleaning (PLAN.md P1.2–P1.5): flags, ditto resolution, continuation merge, canonical fields.

Original-corpus records are never deleted or re-identified (gold question ids depend on them): cleaning only ADDS
`flags`, `servable`, `canon` and resolves "ঐ" values into `fields_resolved`.
"""
import re
from collections import defaultdict

from ingest.label_map import map_label
from matcher.normalize import normalize

DITTO = {"ঐ", "ঐ।", "\"", "”", "“", "-do-", "do", "ঐ-", "ঐ ।", "একই", "উপরোক্ত"}
NOT_STATED = {"-", "--", "---", "—", "প্রযোজ্য নয়", "প্রযোজ্য নয়।", "নাই", "নেই", "n/a", "N/A", "প্রযোজ্য নহে"}
NUMBERING = re.compile(r"^[\(\[]?[০-৯0-9]{1,3}[\)\].।]?$")
CONTENT_FIELDS = ("fee", "processing_time", "required_documents", "documents_source", "service_place", "procedure",
                  "responsible_officer", "grievance_route", "eligibility", "legal_basis", "description")
ID_TABLE_ROW = re.compile(r"^(?P<prefix>.+::t(?P<t>\d+))r(?P<r>\d+)(?:#\d+)?$")


def table_key(rid):
    m = ID_TABLE_ROW.match(rid)
    return (m.group("prefix"), int(m.group("r"))) if m else (None, None)


def resolve_ditto(records):
    """'ঐ' (same as above) -> value of the same column in the previous row of the same table."""
    by_table = defaultdict(list)
    for r in records:
        tk, row = table_key(r["id"])
        if tk:
            by_table[tk].append((row, r))
    for rows in by_table.values():
        rows.sort(key=lambda x: x[0])
        prev = {}
        for _, r in rows:
            res = {}
            for k, v in (r.get("fields") or {}).items():
                v = str(v).strip()
                if v in DITTO and k in prev:
                    res[k] = prev[k]
                    r.setdefault("flags", []).append("ditto_resolved")
                else:
                    res[k] = v
            r["fields_resolved"] = res
            prev.update({k: v for k, v in res.items() if v not in DITTO})
    for r in records:
        r.setdefault("fields_resolved", {k: str(v).strip() for k, v in (r.get("fields") or {}).items()})


def merge_continuations(records):
    """PDF tables: a row with no serial and no service-name cell continues the previous record (same table).
    Only applied to newly built documents, never to the original corpus."""
    out = []
    for r in records:
        labels = {map_label(k) for k in (r.get("fields") or {})}
        prev = out[-1] if out else None
        same_table = prev is not None and table_key(prev["id"])[0] == table_key(r["id"])[0] is not None
        if (same_table and r["kind"] == "service" and "serial" not in labels and "service_name" not in labels):
            for k, v in r["fields"].items():
                prev["fields"][k] = (prev["fields"].get(k, "") + " " + v).strip()
            prev["text"] = prev["text"] + " " + " ".join(r["fields"].values())
            prev.setdefault("flags", []).append("merged_continuation")
            sr = r.get("source_ref") or {}
            if sr.get("bbox") and prev.get("source_ref") is not None:   # keep where the continuation row is
                prev["source_ref"].setdefault("extra_rows", []).append({"page": sr.get("page"), "bbox": sr["bbox"]})
            continue
        out.append(r)
    return out


def canonicalize(r):
    """canon[field] = resolved value (several labels mapping to one field are joined); labels kept for source_ref."""
    canon, labels = {}, {}
    for k, v in r["fields_resolved"].items():
        f = map_label(k)
        if f in ("serial", "unknown_column", "other", "service_name", "non_service_table"):
            continue
        if v in NOT_STATED:
            canon.setdefault(f, "")
            labels.setdefault(f, []).append(k)
            continue
        canon[f] = (canon.get(f, "") + " " + v).strip() if canon.get(f) else v
        labels.setdefault(f, []).append(k)
    r["canon"] = canon
    r["canon_labels"] = labels


VALUE_WORDS = {"বিনামূল্যে", "বিনামূল্য", "বিনা মূল্যে", "প্রযোজ্য নয়", "নাই", "সংশ্লিষ্ট শাখা", "ঐ"}
NAME_OK_FIELDS = {"service_name", "description", "other", "unknown_column", "serial"}


def flag(r):
    fl = set(r.get("flags", []))
    name = (r.get("service_name") or "").strip()
    labels = [map_label(k) for k in (r.get("fields") or {})]
    src = [map_label(k) for k, v in (r.get("fields") or {}).items() if str(v).strip() == name]
    if name and src and not (set(src) & NAME_OK_FIELDS):
        fl.add("name_from_non_name_column")             # e.g. a land-office or fee column taken as the name
    if normalize(name) in {normalize(w) for w in VALUE_WORDS}:
        fl.add("junk_name")
    if r["kind"] == "prose":
        fl.add("prose")
    if r["kind"] == "table_row":
        fl.add("no_header")
    if "non_service_table" in labels:
        fl.add("non_service_table")
    if not name:
        fl.add("no_service_name")
    elif NUMBERING.match(name) or len(normalize(name)) < 3:
        fl.add("junk_name")
    if r["kind"] == "service" and not any(r["canon"].get(f) for f in CONTENT_FIELDS):
        fl.add("no_content_fields")
    if r.get("source") == "ocr":
        fl.add("ocr")
    r["flags"] = sorted(fl)
    bad = {"prose", "no_header", "non_service_table", "no_service_name", "junk_name", "no_content_fields",
           "name_from_non_name_column"}
    r["servable_candidate"] = not (fl & bad)       # still needs human verification before serving (invariant 4)


def clean_records(records, merge=False):
    if merge:
        records = merge_continuations(records)
    resolve_ditto(records)
    for r in records:
        canonicalize(r)
        flag(r)
    return records
