"""P1.4 — Map free-form charter field labels to canonical fields (AGENTS.md §3.1).

Ordered keyword rules over the label with whitespace/punctuation removed. Order matters:
  - grievance and officer rules run before fee, because officer labels contain "অফিসিয়াল" (which contains ফি);
  - fee runs before procedure, because "সেবামূল্য এবং পরিশোধ পদ্ধতি" contains পদ্ধতি;
  - "কাগজপত্র এবং/ও প্রাপ্তিস্থান" is documents (with source); "কাগজপত্র/আবেদন ফরম প্রাপ্তিস্থান" alone is documents_source.

Outputs: ingest/out/label_map.json ({label: field}), ingest/out/label_map_review.tsv (labels with >= 20 values,
for human checking), and a coverage report on stdout.
Usage: python3 -m ingest.label_map external/kaggle/ccc-dataset/services_master.jsonl
"""
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"

RULES = [  # (canonical field, regex over the compacted label)
    ("serial", r"^(ক্র|ক্রম|ক্রমিক|রমিক|মিকনং|নং|#|[০-৯0-9]+|sl|no)"),
    # signals of tables that are not service charters (vested property, fiscal-year statistics, download lists)
    ("non_service_table", r"অর্পিতসম্পত্তি|অর্থবছর|দাবীওআদায়|দাবীওআদায়|ইজারা|প্রকাশেরতারিখ|^তারিখ$|ডাউনলোড|সিটিজেনচার্টার|^বিষয়$|^বিষয়$"),
    ("unknown_column", r"^col\d+$"),
    ("grievance_route", r"উর্ধ্বতন|ঊর্ধ্বতন|উর্দ্ধতন|ঊর্ধতন|উর্ধতন|আপিল|আপীল|অভিযোগ|প্রতিকার|ব্যর্থ"),
    ("responsible_officer", r"দায়িত্বপ্রাপ্ত|দায়িত্বপ্রাপ্ত|দায়িত্ব|যোগাযোগ|কারসাথে|কারসঙ্গে|যারসাথে|কর্মকর্তা|কর্মচারী|মোবাইল|টেলিফোন|ইমেইল|ইমেইল"),
    ("fee", r"মূল্য|মূল্য|মুল্য|(?<!অ)ফি|চার্জ|টাকা|ব্যয়|ব্যয়|খরচ|পরিশোধ|পরিষোদ"),
    ("documents_source", r"(কাগজ|ফরম|ফর্ম)[^এও]*(প্রাপ্তি|স্থান)$"),
    ("required_documents", r"কাগজ|দলিল|ডকুমেন্ট"),
    ("processing_time", r"সময়|সময়|সময়সীসা|নিষ্পত্তির|মেয়াদ|মেয়াদ|দিন"),
    ("procedure", r"পদ্ধতি|পদ্বতি|পদ্ধিতি|পদ্ধতী|প্রক্রিয়া|প্রক্রিয়া|কিভাবে|কীভাবে|যেভাবে|নিয়ম|নিয়ম|করণীয়|করণীয়"),
    ("service_place", r"স্থান|অফিস|কার্যালয়|কার্যালয়"),
    ("eligibility", r"যোগ্যতা|গ্রহীতা|শর্ত"),
    ("legal_basis", r"আইন|বিধি|বিধিমালা|নীতিমালা"),
    ("service_name", r"সেবারনাম|সেবারধরন|সেবারধরণ|সেবাসমূহ|সেবাসমুহ|সেবারখাত|সার্ভিস|সেবারবিবরণ|সেবারবিবরন|^সেবা$|নাম"),
    ("description", r"বিবরণ|বিবরন|মন্তব্য|মমত্মব্য"),
]
COMPILED = [(f, re.compile(p)) for f, p in RULES]


def compact(label: str) -> str:
    s = unicodedata.normalize("NFC", label).lower()
    s = re.sub(r"\([^)]*\)", "", s) if len(s) > 12 else s          # drop "(যদি থাকে)", "(২)" etc.
    return re.sub(r"[\s\.\,\-–:;।/()'\"‘’_]+", "", s)


def map_label(label: str) -> str:
    c = compact(label)
    for field, rx in COMPILED:
        if rx.search(c):
            return field
    return "other"


def main():
    counts = Counter()
    for line in open(sys.argv[1], encoding="utf-8"):
        r = json.loads(line)
        for k, v in (r.get("fields") or {}).items():
            if str(v).strip():
                counts[k.strip()] += 1
    mapping = {lab: map_label(lab) for lab in counts}
    by_field = defaultdict(int)
    for lab, n in counts.items():
        by_field[mapping[lab]] += n
    total = sum(counts.values())
    OUT.mkdir(exist_ok=True)
    (OUT / "label_map.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=0))
    with open(OUT / "label_map_review.tsv", "w", encoding="utf-8") as f:
        f.write("count\tlabel\tmapped_field\tcorrect(y/n)\tfix\n")
        for lab, n in counts.most_common():
            if n >= 20:
                f.write(f"{n}\t{lab}\t{mapping[lab]}\t\t\n")
    print(f"{len(counts)} labels, {total} non-empty values")
    for fld, n in sorted(by_field.items(), key=lambda x: -x[1]):
        print(f"  {fld:20s} {n:7d}  {n / total:6.1%}")
    content = total - by_field["serial"] - by_field["unknown_column"] - by_field["other"]
    print(f"mapped to a content field: {content / total:.1%} | unknown_column: {by_field['unknown_column'] / total:.1%} | other: {by_field['other'] / total:.1%}")
    print("most frequent 'other' labels:", [(l, n) for l, n in counts.most_common() if mapping[l] == "other"][:25])


if __name__ == "__main__":
    main()
