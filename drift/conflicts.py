"""Pillar B — cross-office conflict CANDIDATES (PLAN.md P5.4; AGENTS.md invariant 6: surfaced, never resolved).

For each canonical service with >= MIN_OFFICES current office instances, compare the numbers stated in a field
(fee, processing_time) across offices. Offices whose number set differs from the majority are conflict candidates.
Each candidate needs a human label: `local_variation` (legitimately different, e.g. city vs union rates),
`contradiction` (same rule, different numbers), or `extraction_error`.

Usage: python3 -m drift.conflicts  ->  drift/out/conflict_candidates.jsonl + summary on stdout
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from matcher.normalize import normalize

ROOT = Path(__file__).resolve().parents[1]
MIN_OFFICES = 5
NUM = re.compile(r"\d+(?:[.,]\d+)?")
FIELDS = ("fee", "processing_time")


def _num(n):
    n = n.replace(",", "")
    try:
        x = float(n)
        return str(int(x)) if x == int(x) else str(x)   # "03" == "3", "500.00" == "500"
    except ValueError:
        return n


def numset(v):
    return tuple(sorted(set(_num(n) for n in NUM.findall(normalize(v or "")))))


def main():
    smap = json.loads((ROOT / "records" / "service_map.json").read_text(encoding="utf-8"))
    svc_names = {json.loads(l)["service_id"]: json.loads(l)["name"]
                 for l in open(ROOT / "records" / "canonical_services.jsonl", encoding="utf-8")}
    by_svc = defaultdict(list)
    for l in open(ROOT / "records" / "records.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["is_current"] and r.get("servable_candidate") and r["id"] in smap:
            by_svc[smap[r["id"]]].append(r)
    out, stats = [], Counter()
    for svc, recs in by_svc.items():
        if len({r["host"] for r in recs}) < MIN_OFFICES:
            continue
        for f in FIELDS:
            vals = [(r, numset((r.get("canon") or {}).get(f))) for r in recs if (r.get("canon") or {}).get(f)]
            vals = [(r, n) for r, n in vals if n]
            if len(vals) < MIN_OFFICES:
                continue
            mode, mode_n = Counter(n for _, n in vals).most_common(1)[0]
            stats[f"services_checked_{f}"] += 1
            if mode_n / len(vals) < 0.5:
                stats[f"no_majority_{f}"] += 1           # no clear majority: probably legitimately varied
                continue
            for r, n in vals:
                if n != mode:
                    stats[f"candidates_{f}"] += 1
                    out.append({"service_id": svc, "service": svc_names.get(svc), "field": f, "host": r["host"],
                                "office": r.get("office"), "record_id": r["id"], "numbers": n, "majority_numbers": mode,
                                "majority_share": round(mode_n / len(vals), 2), "value": r["canon"][f][:300],
                                "label": None})
    (ROOT / "drift" / "out").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "drift" / "out" / "conflict_candidates.jsonl", "w", encoding="utf-8") as fh:
        for c in out:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(dict(stats))
    for c in out[:6]:
        print(f"  {c['service'][:30]} | {c['field']} | {c['office'][:20]}: {c['numbers'][:5]} vs majority {c['majority_numbers'][:5]}")


if __name__ == "__main__":
    main()
