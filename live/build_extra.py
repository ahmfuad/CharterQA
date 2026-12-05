"""Live-only extra records (not part of the evaluated corpus): charters added after the evaluation freeze.

    python3 -m live.build_extra        # -> live/extra/records.jsonl, live/extra/service_map.json

Source: the Election Commission citizen charter (scanned PDF, no text layer). Its citizen-service rows were
transcribed by hand from the page images into data/added_charters/2026-12-04/ecs.gov.bd/transcription.jsonl
(one row per service, with page and row box), then turned into records by the corpus extractor (ingest.build.from_doc),
so the records have the same fields and source_ref format as every other PDF record.
"""
import hashlib
import json

from ingest.build import from_doc

from live.extra import EXTRA, ROOT

SRC = "data/added_charters/2026-12-04/ecs.gov.bd"
ADDED = "data/added_charters/2026-12-05/transcription.json"   # RDA (scan rows), DNCC, Shyamnagar sub-registry
PDF = f"{SRC}/ec_citizen_charter_2026-07.pdf"
URL = "https://asset.ecs.gov.bd/media/uploaded_files/notices/2026/07/3b504b25-6d15-4a22-8115-47b95f43da9a.pdf"
HEADER = ["ক্র: নং", "সেবার নাম", "সেবা প্রদানের পদ্ধতি", "প্রয়োজনীয় কাগজপত্র ও প্রাপ্তিস্থান",
          "সেবামূল্য এবং পরিশোধ পদ্ধতি (যদি থাকে)", "সেবা প্রদানের সময়সীমা", "দায়িত্বপ্রাপ্ত কর্মকর্তা (নাম, পদবী, ফোন ও মোবাইল)"]
OFFICES = {"ka": "উপজেলা/থানা নির্বাচন অফিস, বাংলাদেশ নির্বাচন কমিশন",
           "kha": "সিনিয়র জেলা/জেলা নির্বাচন অফিস, বাংলাদেশ নির্বাচন কমিশন",
           "ga": "আঞ্চলিক নির্বাচন অফিস, বাংলাদেশ নির্বাচন কমিশন",
           "nga": "নির্বাচন কমিশন সচিবালয়"}


def main():
    rows = [json.loads(l) for l in open(ROOT / SRC / "transcription.jsonl", encoding="utf-8")]
    secs = list(dict.fromkeys(r["sec"] for r in rows))
    tables, metas, extras = [], [], []
    for s in secs:
        rs = [r for r in rows if r["sec"] == s]
        tables.append([HEADER] + [r["cells"] for r in rs])
        sc = lambda r: r.get("scale", 2.2)
        metas.append([None] + [[r["page"]] + [round(v / sc(r), 1) for v in r["px"]] for r in rs])
        extras.append([[{"page": e[0], "bbox": [round(v / sc(r), 1) for v in e[1:]]} for e in r.get("extra", [])]
                       for r in rs])
    doc = {"host": "ecs.gov.bd", "office": OFFICES["ka"], "source_url": URL, "last_updated": "", "version": "2026-07",
           "file": PDF, "tables": tables, "text": "", "table_pages": [m[1][0] for m in metas], "row_meta": metas}
    recs = from_doc(doc, "ecs_charter_2026")
    smap = {}
    for r in recs:
        t, i = r["source_ref"]["table"], r["source_ref"]["row"]
        r["office"] = OFFICES[secs[t]]
        r["is_current"] = True
        if t is not None and i is not None and i < len(extras[t]):
            r["source_ref"]["extra_rows"] = extras[t][i]
        smap[r["id"]] = "ecs:" + hashlib.sha1((r.get("service_name") or r["id"]).encode()).hexdigest()[:12]
    n_ecs = len(recs)
    for d in json.loads((ROOT / ADDED).read_text(encoding="utf-8")):   # charters added 2026-12-05 (same extractor)
        for r in from_doc({**d, "last_updated": d.get("version", ""), "text": ""}, "added_2026-12-05"):
            r["is_current"] = True
            r["source_ref"]["url"] = d.get("page_url") or d["source_url"]
            recs.append(r)
            smap[r["id"]] = d["host"].split(".")[0] + ":" + hashlib.sha1((r.get("service_name") or r["id"]).encode()).hexdigest()[:12]
    EXTRA.mkdir(parents=True, exist_ok=True)
    with open(EXTRA / "records.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (EXTRA / "service_map.json").write_text(json.dumps(smap, ensure_ascii=False, indent=1))
    print(f"added 2026-12-05: {len(recs) - n_ecs} records")
    print(f"{len(rows)} transcribed rows -> {n_ecs} records "
          f"({sum(r.get('kind') == 'service' for r in recs)} services) -> {EXTRA}")


if __name__ == "__main__":
    main()
