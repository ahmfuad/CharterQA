"""Pillar B evaluation with counterfactual edits (AGENTS.md §6.11a).

Take a pool of real service records ("old" version), copy it, apply exactly one typed edit to some records
("new" version), run drift.diff on the pair, and score detection per edit type.
Edit types (expected detection):
  fee_number      change a number in the fee            -> must be detected
  time_number     change a number in processing time    -> must be detected
  doc_added       append a document to the list         -> must be detected
  doc_removed     drop one document from the list       -> must be detected
  officer_renamed replace the officer's name tokens     -> must be detected
  cosmetic_space  whitespace / punctuation only         -> must NOT be reported
  cosmetic_digits Bangla digits <-> ASCII digits        -> must NOT be reported
  (control)       untouched records                     -> must NOT be reported
Usage: python3 -m drift.counterfactual [--n 600] [--seed 5]   -> drift/out/counterfactual_report.json
"""
import argparse
import copy
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from drift.diff import diff_versions
from matcher.normalize import normalize

ROOT = Path(__file__).resolve().parents[1]
BN2EN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
EN2BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
DIGIT = re.compile(r"[0-9০-৯]+")
SPLIT = re.compile(r"(?:,|;|।|\n|\s(?=[০-৯0-9]+[.)]))")


def bump(text, rng):
    ms = list(DIGIT.finditer(text))
    if not ms:
        return None
    m = rng.choice(ms)
    val = int(m.group().translate(BN2EN))
    new = str(val + rng.choice([1, 2, 5, 10, 50, 100]))
    if re.search(r"[০-৯]", m.group()):
        new = new.translate(EN2BN)
    return text[:m.start()] + new + text[m.end():]


def drop_one(v, rng):
    parts = [p.strip() for p in SPLIT.split(v) if p.strip()]
    if len(parts) < 3:
        return None
    k = rng.randrange(len(parts))                      # pick the removed item ONCE
    return "; ".join(p for i, p in enumerate(parts) if i != k)


EDITS = {
    "fee_number": ("fee", lambda v, rng: bump(v, rng)),
    "time_number": ("processing_time", lambda v, rng: bump(v, rng)),
    "doc_added": ("required_documents", lambda v, rng: v + rng.choice(["; ট্রেড লাইসেন্সের সত্যায়িত কপি",
                                                                        "; পাসপোর্ট সাইজের ২ কপি ছবি",
                                                                        "; ইউটিলিটি বিলের কপি"])),
    "doc_removed": ("required_documents", lambda v, rng: drop_one(v, rng)),
    "officer_renamed": ("responsible_officer",
                        lambda v, rng: (re.sub(r"(জনাব|মোঃ|মো\.|জনাবা)\s*\S+(\s+\S+)?", r"\1 আব্দুল করিম", v, count=1)
                                        if re.search(r"জনাব|মোঃ|মো\.|জনাবা", v) else None)),
    "cosmetic_space": (None, lambda v, rng: re.sub(r"\s+", "  ", v).replace("।", " ।") + " "),
    "cosmetic_digits": (None, lambda v, rng: v.translate(BN2EN) if re.search(r"[০-৯]", v) else v.translate(EN2BN)),
}
DETECT = {"fee_number", "time_number", "doc_added", "doc_removed", "officer_renamed"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    pool = []
    for l in open(ROOT / "records" / "records.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["is_current"] and r.get("servable_candidate") and r["collection"] == "original_master":
            pool.append(r)
    names = Counter(normalize(r["service_name"]) for r in pool)
    pool = [r for r in pool if names[normalize(r["service_name"])] == 1]      # unique names: unambiguous alignment
    rng.shuffle(pool)
    pool = pool[: a.n]
    new, truth = [], {}
    types = list(EDITS) + ["control"]
    for r in pool:
        n = copy.deepcopy(r)
        t = rng.choice(types)
        applied = None
        if t != "control":
            field, fn = EDITS[t]
            fields = [field] if field else [f for f, v in n["canon"].items() if v]
            if fields and n["canon"].get(fields[0]):
                f = fields[0] if field else rng.choice(fields)
                out = fn(n["canon"][f], rng)
                if out and out != n["canon"][f]:
                    n["canon"][f] = out
                    applied = (t, f)
        truth[r["id"]] = applied or ("control", None)
        new.append(n)
    changes, stats = diff_versions(pool, new, "counterfactual", "orig", "edited")
    flagged = defaultdict(set)
    for c in changes:
        if c.get("field") and c["new"]:
            flagged[c["new"]["source_ref"]["record_id"]].add(c["field"])
    res = defaultdict(Counter)
    for rid, (t, f) in truth.items():
        hit = bool(flagged.get(rid))
        if t in DETECT:
            res[t]["tp" if f in flagged.get(rid, set()) else "fn"] += 1
            if flagged.get(rid, set()) - {f}:
                res[t]["fp_other_field"] += 1
        else:
            res[t]["false_alarm" if hit else "tn"] += 1
    report = {}
    for t, c in sorted(res.items()):
        if t in DETECT:
            n = c["tp"] + c["fn"]
            report[t] = {"n": n, "recall": round(c["tp"] / n, 3) if n else None, "spurious_other_field": c["fp_other_field"]}
        else:
            n = c["tn"] + c["false_alarm"]
            report[t] = {"n": n, "false_alarm_rate": round(c["false_alarm"] / n, 3) if n else None}
    tp = sum(res[t]["tp"] for t in DETECT)
    fp = sum(res[t]["false_alarm"] for t in res if t not in DETECT) + sum(res[t]["fp_other_field"] for t in DETECT)
    report["overall"] = {"precision": round(tp / max(1, tp + fp), 3),
                         "recall": round(tp / max(1, sum(res[t]["tp"] + res[t]["fn"] for t in DETECT)), 3)}
    (ROOT / "drift" / "out").mkdir(parents=True, exist_ok=True)
    (ROOT / "drift" / "out" / "counterfactual_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
