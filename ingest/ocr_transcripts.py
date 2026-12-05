"""Render each OCR output file as a transcription PDF so OCR records get an exact, highlightable source.

Why: the 504 `source: ocr` records came from Gemini-OCR'd scans (data/original_crawl/ocr_output_test/).
The OCR output never recorded which PDF it came from, and the scans have no text layer, so a record could
only point to "one of the office's PDFs". Each OCR output file is now rendered as a PDF with one block per
record; a record's source_ref points to its block (page + bbox), and the original scan is linked next to it.

Original PDF per OCR file: an `ocr_done` PDF of the same host whose page count equals the file's `__pN`
suffix (the OCR batch names files NN__host__pN). One file is mislabelled: `11__powerdivision.gov.bd__p5`
contains B-R Powergen Ltd's charter (office name in the text) and matches the only OCR'd B-R Powergen PDF
(5 pages); see OVERRIDES. Record ids are left unchanged.

Output: data/ocr_transcripts/<NN__host>.pdf and data/ocr_transcripts/index.jsonl
        {ocr_file, idx, item_id, host, text, file, page (1-based), bbox, original_pdf, original_match}
Usage:  python3 -m ingest.ocr_transcripts
"""
import csv
import html
import json
import re
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
CRAWL = ROOT / "data/original_crawl"
OUT = ROOT / "data/ocr_transcripts"
FONTS = "/usr/share/fonts/truetype/noto"
OVERRIDES = {  # ocr file stem -> (original pdf, evidence)
    "11__powerdivision.gov.bd__p5": ("data/original_crawl/pdf/brpowergen.gov.bd/00efa4bef80c45d7bcba9077027e1db3__e0b2e036.pdf",
                                     "host mislabel: text names B-R Powergen Ltd; only OCR'd brpowergen PDF; 5 pages"),
}
CSS = f"""
@font-face {{font-family: bn; src: url(NotoSansBengali-Regular.ttf);}}
@font-face {{font-family: bn; font-weight: bold; src: url(NotoSansBengali-Bold.ttf);}}
* {{font-family: bn; font-size: 9.5pt; line-height: 1.35;}}
.hdr {{border: 1px solid #888; padding: 6px; margin-bottom: 10px; background-color: #f2f2f2;}}
.blk {{border-top: 1px solid #bbb; padding-top: 4px; margin-bottom: 6px;}}
.mk {{color: #555; font-size: 8pt;}}
.lab {{font-weight: bold;}}
"""


def original_for(stem, host, npages, status_rows):
    if stem in OVERRIDES:
        return OVERRIDES[stem][0], OVERRIDES[stem][1]
    cands = []
    for r in status_rows:
        if r["status"] == "ocr_done" and r["host"] == host:
            p = CRAWL / r["corpus_path"]
            if p.exists() and fitz.open(p).page_count == npages:
                cands.append(str(p.relative_to(ROOT)))
    if len(cands) == 1:
        return cands[0], f"same host, ocr_done, {npages} pages"
    return (cands or None), "unresolved"


def block_html(i, x):
    e = lambda s: html.escape(str(s or "")).replace("\n", "<br/>")
    parts = [f'<div class="blk" id="b{i}"><span class="mk">[B{i:03d}] {e(x["id"])}</span><br/>']
    if x.get("kind") == "service" and x.get("fields"):
        for k, v in x["fields"].items():
            parts.append(f'<span class="lab">{e(k)}:</span> {e(v)}<br/>')
    else:
        parts.append(e(x.get("text")))
    parts.append("</div>")
    return "".join(parts)


def render(items, header, path):
    """Lay out blocks one by one so a record never splits across pages unless it is longer than a page."""
    arch = fitz.Archive(FONTS)
    box = fitz.paper_rect("a4")
    full = box + (40, 40, -40, -40)
    writer = fitz.DocumentWriter(str(path))
    state = {"dev": writer.begin_page(box), "page": 1, "y": full.y0}
    pos = {}

    def new_page():
        writer.end_page()
        state.update(dev=writer.begin_page(box), page=state["page"] + 1, y=full.y0)

    for i, frag in [(None, header)] + list(enumerate(block_html(j, x) for j, x in enumerate(items))):
        story = fitz.Story(html=frag, user_css=CSS, archive=arch)
        while True:
            where = fitz.Rect(full.x0, state["y"], full.x1, full.y1)
            more, filled = story.place(where)
            filled = fitz.Rect(filled)
            if more and state["y"] > full.y0:          # does not fit in the rest of this page: start a new one
                story.reset()
                new_page()
                continue
            story.draw(state["dev"])
            if i is not None:
                pos.setdefault(i, []).append((state["page"], [round(v, 1) for v in (full.x0, filled.y0, full.x1, filled.y1)]))
            state["y"] = filled.y1 + 6
            if not more:
                break
            new_page()                                 # block longer than a page: continue on the next
    writer.end_page()
    writer.close()
    return pos


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    status_rows = list(csv.DictReader(open(CRAWL / "pdf_status.csv", encoding="utf-8")))
    index = []
    for f in sorted((CRAWL / "ocr_output_test").glob("[0-9]*__*__p*.json")):
        m = re.match(r"(\d+)__(.+)__p(\d+)$", f.stem)
        host, npages = m.group(2), int(m.group(3))
        items = json.loads(f.read_text(encoding="utf-8"))
        orig, why = original_for(f.stem, host, npages, status_rows)
        office = html.escape(items[0].get("office", "").split("\n")[0]) if items else ""
        header = (f'<div class="hdr"><b>OCR transcription, not the official document.</b><br/>'
                  f'Office: {office}<br/>Original scan: {html.escape(str(orig))} ({npages} pages)<br/>'
                  f'Text produced by OCR in the original crawl (batch file {html.escape(f.name)}); '
                  f'each block [Bnnn] is one record. Check facts against the original scan.</div>')
        dest = OUT / f"{f.stem.rsplit('__p', 1)[0]}.pdf"
        pos = render(items, header, dest)
        for i, x in enumerate(items):
            spans = pos.get(i, [])
            first = spans[0] if spans else (None, None)
            index.append({"ocr_file": str(f.relative_to(ROOT)), "idx": i, "item_id": x["id"], "host": x["host"],
                          "text": x["text"], "file": str(dest.relative_to(ROOT)), "page": first[0], "bbox": first[1],
                          "extra_rows": [{"page": p, "bbox": b} for p, b in spans[1:]],
                          "original_pdf": orig, "original_match": why})
        print(f"{f.name:42s} items={len(items):4d} pages_out={max((p for s in pos.values() for p, _ in s), default=0):3d} original={why}")
    with open(OUT / "index.jsonl", "w", encoding="utf-8") as fo:
        for r in index:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("blocks:", len(index), "without position:", sum(r["page"] is None for r in index))


if __name__ == "__main__":
    main()
