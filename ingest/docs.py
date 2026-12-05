"""Source adapters: turn one charter source (HTML page or PDF) into a *document* for ingest.flatten.flatten_doc.

document = {host, office, source_url, last_updated, version, file, tables: [[[cell, ...], ...], ...], text,
            table_pages: [page number of each table] (PDF only)}

PDF handling:
  * Text layer read with PyMuPDF; Bijoy/SutonnyMJ spans (incl. renamed embedded fonts) converted to Unicode.
  * Tables via page.find_tables(); each cell's text is rebuilt from its spans so Bijoy conversion applies per span.
  * A table continuing on the next page usually has no header row: it is merged into the previous table when the
    column count matches and no header is detected.
  * PDFs whose text layer is unusable (scans, broken ToUnicode maps) must go through OCR first; OCR output is
    ingested as records (see ingest/build.py, type "records_json").
"""
import re
from pathlib import Path

import fitz
from bs4 import BeautifulSoup

from ingest.bijoy import convert_span
from ingest.flatten import clean, find_header

# ---------------------------------------------------------------- HTML

def html_to_doc(path, host, office, source_url="", last_updated="", version=""):
    soup = BeautifulSoup(Path(path).read_text(encoding="utf-8", errors="ignore"), "html.parser")
    for t in soup(["script", "style", "noscript"]):
        t.decompose()
    tables = []
    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [clean(td.get_text(" ")) for td in tr.find_all(["td", "th"])]
            if any(cells):
                rows.append(cells)
        if rows:
            tables.append(rows)
    for table in soup.find_all("table"):
        table.decompose()
    text = "\n".join(clean(l) for l in soup.get_text("\n").split("\n") if clean(l))
    if not last_updated:
        m = re.search(r"হাল-?নাগাদ[^:：]*[:：]\s*([^\n]{6,60})", text)
        last_updated = m.group(1).strip() if m else ""
    return {"host": host, "office": office, "source_url": source_url, "last_updated": last_updated,
            "version": version, "file": str(path), "tables": tables, "text": text, "table_pages": []}


# ---------------------------------------------------------------- PDF

def _clip_text(page, rect) -> str:
    out = []
    for b in page.get_text("dict", clip=rect)["blocks"]:
        for line in b.get("lines", []):
            out.append("".join(convert_span(s["text"], s["font"]) for s in line["spans"]))
    return clean(" ".join(out))


def _page_text(page) -> str:
    lines = []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            lines.append("".join(convert_span(s["text"], s["font"]) for s in line["spans"]))
    return "\n".join(lines)


def pdf_to_doc(path, host, office, source_url="", last_updated="", version=""):
    doc = fitz.open(path)
    tables, table_pages, texts, row_meta = [], [], [], []      # row_meta[t][i] = [page, x0, y0, x1, y1]
    for pno, page in enumerate(doc, 1):
        texts.append(_page_text(page))
        try:
            found = page.find_tables()
        except Exception:
            continue
        for t in found.tables:
            rows, metas = [], []
            for row in t.rows:
                cells = [(_clip_text(page, fitz.Rect(c)) if c else "") for c in row.cells]
                if any(cells):
                    rows.append(cells)
                    metas.append([pno] + [round(x, 1) for x in row.bbox])
            if not rows:
                continue
            prev = tables[-1] if tables else None
            if (prev is not None and find_header(rows)[0] is None and find_header(prev)[0] is not None
                    and len(rows[0]) == len(prev[0])):
                prev.extend(rows)                       # continuation of the previous page's table
                row_meta[-1].extend(metas)
            else:
                tables.append(rows)
                table_pages.append(pno)
                row_meta.append(metas)
    return {"host": host, "office": office, "source_url": source_url, "last_updated": last_updated,
            "version": version, "file": str(path), "tables": tables, "text": "\n".join(texts),
            "table_pages": table_pages, "row_meta": row_meta}
