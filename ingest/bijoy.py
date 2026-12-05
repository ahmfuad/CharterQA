"""P1.14 — Extract Unicode Bangla from PDFs whose text layer uses Bijoy/SutonnyMJ legacy (ANSI) encoding.

Only spans set in a Bijoy-family font are converted; spans in Unicode or Latin fonts (Times, Calibri, ShonarBangla,
Nirmala, ...) are kept as they are, so URLs, e-mails and English acronyms survive.

Usage: python3 -m ingest.bijoy PDF [PDF ...]  -> writes <pdf>.unicode.txt next to each PDF (page markers included)
"""
import re
import sys
from pathlib import Path

import fitz

from ingest.third_party.bijoy2unicode.converter import Unicode

BIJOY_FONT = re.compile(r"sutonny|mj$|mj-|bijoy|tonnymj", re.I)
_conv = Unicode()

# Fixes on top of the vendored converter (validated on Dhaka WASA charters):
# 1. Reph: Bijoy writes "©" AFTER the syllable (consonant cluster + vowel signs) it sits on; Unicode needs "র্"
#    BEFORE the cluster. We protect "©" with a private-use marker, convert, then move the marker in front of the
#    preceding cluster.  e.g. Kg©KZv© -> কমর্কতার্ (library) -> কর্মকর্তা (fixed)
# 2. "æ" is the u-kar form used after ra-phala (Öæ = ্রু); the library maps it to ম্ন.
# 3. "ø" after শ/ল/ক/প/ম etc. is ল-phala in SutonnyMJ charters (mswkøó = সংশ্লিষ্ট, Dwjø = উল্ল); the library maps
#    it to স্ন (correct only word-initially, as in †ønØ = স্নেহ). Rewrite "ø" to the library's ল-phala glyph "¬"
#    when it follows a consonant glyph.
REPH = ""
CONS = "[ক-হড়-য়]়?"
CLUSTER = re.compile(f"((?:{CONS})(?:্{CONS})*[া-ৌৗ]*){REPH}")


def bijoy_to_unicode(text: str) -> str:
    text = text.replace("©", REPH).replace("æ", "y")
    text = re.sub(r"(?<=[A-Za-z`_])ø", "¬", text)
    out = _conv.convertBijoyToUnicode(text)
    out = CLUSTER.sub(lambda m: "র্" + m.group(1), out)
    return out.replace(REPH, "র্")                    # a marker with no preceding cluster: leave a plain reph


# Content-based detection for Bijoy text in embedded fonts renamed to "CIDFont+F1" etc.
# Markers are glyph positions Bijoy uses for Bangla signs; the lexicon holds very common Bijoy-encoded words.
BIJOY_MARK = re.compile(r"[‡†Ö¨¿ªÒÓ¯¤ÿ÷©Ñœ¦Ÿ¡¢£¥§®°±²³µ¶·¹º»¼½¾ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏ×ØÙÚÛÜÝÞßàáâãäåæçèéêëìíîïðñòóôõöùúûüýþ]")
BIJOY_WORDS = re.compile(r"evsjv|miKvi|†mev|Av‡e`b|KvMR|cÖ`vb|Kg©KZ©v|wefvM|gš¿Yvjq|Awa`ßi|mgq|UvKv|wd|bvM‡ik|Kvh©vjq")
LATIN_FONT = re.compile(r"times|arial|calibri|helvetica|tahoma|verdana|cambria|georgia|segoe|courier|garamond", re.I)


def looks_bijoy(text: str, font: str) -> bool:
    if BIJOY_FONT.search(font or ""):
        return True
    if re.search(r"[ঀ-৿]", text):                     # already Unicode Bangla
        return False
    marks, words = len(BIJOY_MARK.findall(text)), len(BIJOY_WORDS.findall(text))
    if LATIN_FONT.search(font or ""):                 # standard Latin font: only with strong evidence
        return words >= 2 or (words >= 1 and marks >= 2)
    return words >= 1 or marks >= max(2, len(text) // 25)


def convert_span(text: str, font: str) -> str:
    return bijoy_to_unicode(text) if looks_bijoy(text, font) else text


def pdf_pages(path) -> list:
    """List of page texts in reading order, with Bijoy spans converted to Unicode."""
    pages = []
    for page in fitz.open(path):
        lines = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                lines.append("".join(convert_span(s["text"], s["font"]) for s in line["spans"]))
        pages.append("\n".join(lines))
    return pages


def main():
    for p in sys.argv[1:]:
        pages = pdf_pages(p)
        out = Path(p).with_suffix(".unicode.txt")
        out.write_text("".join(f"\n\n=== page {i} ===\n{t}" for i, t in enumerate(pages, 1)), encoding="utf-8")
        bn = sum(len(re.findall(r"[ঀ-৿]", t)) for t in pages)
        print(f"{Path(p).name}: {len(pages)} pages, {bn} Bangla chars -> {out.name}")


if __name__ == "__main__":
    main()
