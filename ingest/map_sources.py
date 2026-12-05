"""P1.1 — Map every corpus record to the ORIGINAL crawled file it was extracted from.

html   records: source_url -> charters_html.jsonl "file" -> data/original_crawl/html/<host>/<file>
ocr    records: (host, text) -> their block in the OCR transcription PDF (ingest/ocr_transcripts.py): page + bbox,
                plus the original scan matched by host and page count (resolution: ocr_transcript)
manual records: data/original_crawl/data/epassport_charter.json

Output: data/original_crawl/record_sources.jsonl
        {record_id, source, source_url, file, table, row, resolution}  (resolution: exact | ocr_transcript | manual | unresolved)
Usage: python3 -m ingest.map_sources
"""
import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRAWL = ROOT / "data" / "original_crawl"
CORPUS = ROOT / "external/kaggle/ccc-dataset/services_master.jsonl"


def main():
    by_basename = {}
    for d, _, fs in os.walk(CRAWL / "html"):
        for f in fs:
            by_basename[f] = str(Path(d, f).relative_to(ROOT))
    url2file = {}
    with open(CRAWL / "data" / "charters_html.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            url2file.setdefault(r["source_url"], os.path.basename(r["file"]))
    ocr_pdfs = defaultdict(list)                      # host -> pdf paths that produced ocr records
    with open(CRAWL / "pdf_status.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if "ocr:" in (row.get("master_sources") or ""):
                ocr_pdfs[row["host"]].append(str(Path("data/original_crawl") / row["corpus_path"]))

    ocr_blocks = defaultdict(list)                    # (host, text) -> transcript blocks, in file order
    with open(ROOT / "data/ocr_transcripts/index.jsonl", encoding="utf-8") as f:
        for line in f:
            b = json.loads(line)
            ocr_blocks[(b["host"], b["text"])].append(b)

    out, stats = [], Counter()
    with open(CORPUS, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            m = re.search(r"::t(\d+)r(\d+)$", r["id"])
            rec = {"record_id": r["id"], "source": r["source"], "source_url": r.get("source_url") or "",
                   "table": int(m.group(1)) if m else None, "row": int(m.group(2)) if m else None,
                   "file": None, "resolution": "unresolved"}
            if r["source"] == "html" and rec["source_url"] in url2file and url2file[rec["source_url"]] in by_basename:
                rec.update(file=by_basename[url2file[rec["source_url"]]], resolution="exact")
            elif r["source"] == "ocr":
                blocks = ocr_blocks.get((r["host"], r["text"]))
                if blocks:
                    b = blocks.pop(0) if len(blocks) > 1 else blocks[0]
                    rec.update(file=b["file"], page=b["page"], bbox=b["bbox"], original_file=b["original_pdf"],
                               original_match=b["original_match"], ocr_file=b["ocr_file"], resolution="ocr_transcript")
            elif r["source"] == "manual":
                rec.update(file="data/original_crawl/data/epassport_charter.json", resolution="manual")
            stats[(r["source"], rec["resolution"])] += 1
            out.append(rec)
    with open(CRAWL / "record_sources.jsonl", "w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    for k, v in sorted(stats.items()):
        print(k, v)


if __name__ == "__main__":
    main()
