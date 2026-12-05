"""Build the record store from config/sources.json  (PLAN.md Phase 1; AGENTS.md §3.1 backbone).

    python3 -m ingest.build            # full rebuild -> records/records.jsonl, records/build_report.json

Each output record:
  id, collection, host, office, service_name, kind, source, version, is_current, last_updated,
  fields (raw), fields_resolved ("ঐ" resolved), canon {fee, processing_time, required_documents, ...},
  canon_labels, source_ref {file, url, table, row, page, version}, flags, servable_candidate, text
Ids of the original corpus are kept exactly; new documents get "<host>@<version>::tNNrMM".
The build is deterministic: same inputs -> same file (sha256 recorded in the report).
"""
import csv
import glob
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ingest.clean import clean_records
from ingest.docs import html_to_doc, pdf_to_doc
from ingest.flatten import find_header, flatten_doc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "records"
CACHE = OUT / "cache"
# documents are cached by (file content, extraction code) so adding sources only processes the new files
CODE_FILES = ["ingest/docs.py", "ingest/bijoy.py", "ingest/flatten.py", "ingest/third_party/bijoy2unicode/util.py",
              "ingest/third_party/bijoy2unicode/converter.py"]
CODE_HASH = hashlib.sha1(b"".join((ROOT / f).read_bytes() for f in CODE_FILES)).hexdigest()[:10]


def cached_doc(path, builder, *args, **kw):
    key = hashlib.sha1(Path(path).read_bytes()).hexdigest()[:16] + "_" + CODE_HASH + "_" + \
        hashlib.sha1(json.dumps([str(a) for a in args] + sorted(kw.items()), ensure_ascii=False).encode()).hexdigest()[:8]
    f = CACHE / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    doc = builder(path, *args, **kw)
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return doc
BN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def from_doc(doc, collection):
    recs = flatten_doc(doc)
    v = doc.get("version") or hashlib.sha1(doc["file"].encode()).hexdigest()[:8]
    starts = [(h + 1 if h is not None else 0) for h in (find_header(t)[0] for t in doc.get("tables") or [])]
    for r in recs:
        tail = r["id"].split("::", 1)[1]
        r["id"] = f"{doc['host']}@{v}::{tail}"
        m = re.match(r"t(\d+)r(\d+)", tail)
        t = int(m.group(1)) if m else None
        ri = int(m.group(2)) if m else None
        meta = None
        if t is not None and doc.get("row_meta") and t < len(doc["row_meta"]):
            dom = starts[t] + ri
            meta = doc["row_meta"][t][dom] if dom < len(doc["row_meta"][t]) else None
        r.update(collection=collection, source="pdf" if doc["file"].lower().endswith(".pdf") else "html", version=v,
                 source_ref={"file": doc["file"], "url": doc.get("source_url", ""), "version": v, "table": t, "row": ri,
                             "page": meta[0] if meta else (doc["table_pages"][t] if (t is not None and doc.get("table_pages")) else None),
                             "bbox": meta[1:] if meta else None})
    return clean_records(recs, merge=True)


def load_collection(c):
    t = c["type"]
    if t == "records_jsonl":
        recs = read_jsonl(ROOT / c["path"])
        smap = {s["record_id"]: s for s in read_jsonl(ROOT / c["source_map"])} if c.get("source_map") else {}
        for r in recs:
            s = smap.get(r["id"], {})
            r.update(collection=c["name"], version=r.get("version", "original"),
                     source_ref={"file": s.get("file"), "url": r.get("source_url", ""), "version": "original",
                                 "table": s.get("table"), "row": s.get("row"), "page": s.get("page"),
                                 "bbox": s.get("bbox"), "original_file": s.get("original_file"),
                                 "resolution": s.get("resolution")})
            for note in c.get("value_notes", []):     # unit stated in a table caption (e.g. e-passport fee table)
                if r["id"].startswith(note["id_prefix"]):
                    r["unit"] = note["unit"]
        return clean_records(recs, merge=False)
    if t == "records_json_glob":
        recs = []
        for p in sorted(glob.glob(str(ROOT / c["glob"]))):
            for r in json.loads(Path(p).read_text(encoding="utf-8")):
                r.update(collection=c["name"], source=r.get("source", "ocr"), version=r.get("version", Path(p).stem),
                         source_ref={"file": str(Path(p).relative_to(ROOT)), "url": r.get("source_url", ""),
                                     "version": Path(p).stem, "table": None, "row": None, "page": r.get("page")})
                recs.append(r)
        return clean_records(recs, merge=False)
    if t == "html":
        doc = cached_doc(ROOT / c["path"], html_to_doc, c["host"], c["office"], c.get("source_url", ""),
                         version=c.get("version", ""))
        doc["file"] = c["path"]
        return from_doc(doc, c["name"])
    if t == "pdf_glob":
        recs = []
        for p in sorted(glob.glob(str(ROOT / c["glob"]))):
            m = re.search(c.get("version_regex", r"$^"), Path(p).name)
            doc = cached_doc(p, pdf_to_doc, c["host"], c["office"], c.get("source_url", ""),
                             version=m.group(1) if m else "")
            doc["file"] = str(Path(p).relative_to(ROOT))
            recs += from_doc(doc, c["name"])
        return recs
    if t == "pdf_auto":
        return load_pdf_auto(c)
    raise ValueError(f"unknown collection type {t}")


def load_pdf_auto(c):
    root = ROOT / c["root"]
    office_of = {}
    for r in read_jsonl(root / "data" / "charters_pdf.jsonl"):
        office_of.setdefault(r["host"], r.get("office") or "")
    titles = {r["corpus_path"]: r.get("link_text", "") for r in csv.DictReader(open(root / "manifest.csv", encoding="utf-8"))}
    rows = [r for r in csv.DictReader(open(ROOT / c["audit"], encoding="utf-8")) if r["class"] in c["classes"]]
    if c.get("only_hosts_without_records"):
        rows = [r for r in rows if int(r["master_records"] or 0) == 0]
    recs = []
    for r in rows:
        p = root / r["corpus_path"]
        title = titles.get(r["corpus_path"], "")
        years = re.findall(r"20[1-3]\d", (title + r["corpus_path"]).translate(BN))
        v = (max(years) if years else "0000") + "-" + hashlib.sha1(r["corpus_path"].encode()).hexdigest()[:6]
        doc = cached_doc(p, pdf_to_doc, r["host"], office_of.get(r["host"]) or r["host"], version=v)
        doc["file"] = str(p.relative_to(ROOT))
        recs += from_doc(doc, c["name"])
    return recs


def mark_current(records):
    """Latest version per (collection, host) is current; the original corpus is always current."""
    latest = {}
    for r in records:
        k = (r["collection"], r["host"])
        latest[k] = max(latest.get(k, ""), r.get("version") or "")
    for r in records:
        r["is_current"] = r["collection"] == "original_master" or r.get("version", "") == latest[(r["collection"], r["host"])]


def main():
    cfg = json.loads((ROOT / "config" / "sources.json").read_text(encoding="utf-8"))
    records, report = [], {"collections": {}}
    for c in cfg["collections"]:
        recs = load_collection(c)
        report["collections"][c["name"]] = {"records": len(recs), "kinds": Counter(r["kind"] for r in recs),
                                            "hosts": len({r["host"] for r in recs})}
        print(f"{c['name']:22s} {len(recs):6d} records from {len({r['host'] for r in recs})} hosts", flush=True)
        records += recs
    ids = Counter(r["id"] for r in records)
    dups = [i for i, n in ids.items() if n > 1]
    assert not dups, f"duplicate ids: {dups[:5]}"
    mark_current(records)
    OUT.mkdir(exist_ok=True)
    keep = ("id", "collection", "host", "office", "service_name", "kind", "source", "version", "is_current",
            "last_updated", "fields", "fields_resolved", "canon", "canon_labels", "source_ref", "flags",
            "servable_candidate", "text", "source_url", "unit")
    with open(OUT / "records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({k: r.get(k) for k in keep}, ensure_ascii=False) + "\n")
    cur = [r for r in records if r["is_current"]]
    report.update(
        total=len(records), current=len(cur), servable_candidates=sum(r["servable_candidate"] for r in cur),
        flags=Counter(f for r in cur for f in r["flags"]),
        canon_coverage={f: round(sum(bool(r["canon"].get(f)) for r in cur if r["servable_candidate"]) /
                                 max(1, sum(r["servable_candidate"] for r in cur)), 3)
                        for f in ("fee", "processing_time", "required_documents", "service_place",
                                  "responsible_officer", "grievance_route", "procedure")},
        sha256=hashlib.sha256((OUT / "records.jsonl").read_bytes()).hexdigest())
    (OUT / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "collections"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
