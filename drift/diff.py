"""Pillar B — field-level semantic diff between two versions of one office's charter (AGENTS.md §1B, §3.4).

Alignment: services matched by normalized name (exact), then by char-n-gram cosine >= ALIGN_THETA (one-to-one,
greedy by similarity). Comparison per canonical field after normalization (NFC, digits -> ASCII, punctuation and
whitespace dropped):
  equal                      -> no change
  only cosmetic differences  -> no change (counted as "cosmetic", never shown to reviewers)
  numbers differ             -> updated, change_type="numeric"   (fees, days, phone numbers ...)
  words differ, same numbers -> updated, change_type="text"      (documents, offices, procedure wording)
Unmatched services -> added / removed.  Changes are proposals: status "pending" until a reviewer decides (invariant 6).

Usage: python3 -m drift.diff --collection dhaka_wasa --host dwasa.org.bd [--old V1 --new V2]   (default: all
       consecutive version pairs)  -> drift/out/<host>__<old>__<new>.json
"""
import argparse
import difflib
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from ingest.clean import CONTENT_FIELDS
from matcher.normalize import normalize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "drift" / "out"
ALIGN_THETA = 0.80
NUM = re.compile(r"\d+(?:[.,]\d+)*")


def norm_val(v):
    return normalize(v or "")


def numbers(v):
    return Counter(n.replace(",", "") for n in NUM.findall(norm_val(v)))


def compare(old, new):
    a, b = norm_val(old), norm_val(new)
    if a == b:
        return None
    if numbers(old) != numbers(new):
        return "numeric"
    # normalize() already equalizes punctuation and digit script; what is left besides spacing is a real word change
    if a.replace(" ", "") == b.replace(" ", ""):
        return "cosmetic"
    return "text"


def delta(old, new, ctx=4):
    """Changed spans with a little context, for the reviewer UI: [{"old": "...", "new": "..."}]."""
    a, b = (old or "").split(), (new or "").split()
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            out.append({"old": " ".join(a[max(0, i1 - ctx):i2 + ctx]), "new": " ".join(b[max(0, j1 - ctx):j2 + ctx]),
                        "old_changed": " ".join(a[i1:i2]), "new_changed": " ".join(b[j1:j2])})
    return out[:6]


def align(old_recs, new_recs):
    key = lambda r: norm_val(r.get("service_name"))
    pairs, used_o, used_n = [], set(), set()
    by_key_old = defaultdict(list)
    for i, r in enumerate(old_recs):
        by_key_old[key(r)].append(i)
    for j, r in enumerate(new_recs):                      # exact name matches first (in order)
        lst = by_key_old.get(key(r))
        while lst:
            i = lst.pop(0)
            if i not in used_o:
                pairs.append((i, j, 1.0)); used_o.add(i); used_n.add(j)
                break
    ro = [i for i in range(len(old_recs)) if i not in used_o]
    rn = [j for j in range(len(new_recs)) if j not in used_n]
    if ro and rn:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit([key(old_recs[i]) for i in ro] + [key(new_recs[j]) for j in rn])
        S = (vec.transform([key(old_recs[i]) for i in ro]) @ vec.transform([key(new_recs[j]) for j in rn]).T).toarray()
        cand = sorted(((S[a, b], a, b) for a in range(len(ro)) for b in range(len(rn)) if S[a, b] >= ALIGN_THETA), reverse=True)
        for s, a, b in cand:
            if ro[a] not in used_o and rn[b] not in used_n:
                pairs.append((ro[a], rn[b], float(s))); used_o.add(ro[a]); used_n.add(rn[b])
    return pairs, [i for i in range(len(old_recs)) if i not in used_o], [j for j in range(len(new_recs)) if j not in used_n]


def ref(r, field):
    s = dict(r.get("source_ref") or {})
    s.update(record_id=r["id"], field=field, labels=(r.get("canon_labels") or {}).get(field, []))
    return s


def diff_versions(old_recs, new_recs, host, v_old, v_new):
    pairs, removed, added = align(old_recs, new_recs)
    changes, stats = [], Counter()
    for i, j, sim in pairs:
        o, n = old_recs[i], new_recs[j]
        for f in CONTENT_FIELDS:
            ov, nv = (o.get("canon") or {}).get(f, ""), (n.get("canon") or {}).get(f, "")
            if not ov and not nv:
                continue
            kind = "added" if not ov else "removed" if not nv else "updated"
            ctype = compare(ov, nv) if kind == "updated" else "field_" + kind
            if ctype is None:
                stats["equal"] += 1
                continue
            if ctype == "cosmetic":
                stats["cosmetic"] += 1
                continue
            stats[ctype] += 1
            changes.append({"service_name": n.get("service_name"), "field": f, "kind": kind, "change_type": ctype,
                            "old": {"value": ov, "source_ref": ref(o, f)}, "new": {"value": nv, "source_ref": ref(n, f)},
                            "delta": delta(ov, nv),
                            "align_similarity": round(sim, 3)})
    for i in removed:
        changes.append({"service_name": old_recs[i].get("service_name"), "field": None, "kind": "removed",
                        "change_type": "service_removed", "old": {"record_id": old_recs[i]["id"]}, "new": None})
    for j in added:
        changes.append({"service_name": new_recs[j].get("service_name"), "field": None, "kind": "added",
                        "change_type": "service_added", "old": None, "new": {"record_id": new_recs[j]["id"]}})
    for c in changes:
        c.update(change_id="chg_" + hashlib.sha1(json.dumps(c, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12],
                 host=host, from_version=v_old, to_version=v_new, status="pending", decided_by=None, decided_at=None,
                 affected_questions=[])
    stats.update(services_old=len(old_recs), services_new=len(new_recs), aligned=len(pairs),
                 services_added=len(added), services_removed=len(removed))
    return changes, stats


def load_versions(collection, host):
    by_v = defaultdict(list)
    for l in open(ROOT / "records" / "records.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["collection"] == collection and r["host"] == host and r["kind"] == "service" \
                and "junk_name" not in r["flags"] and (r.get("service_name") or "").strip():
            by_v[r["version"]].append(r)
    return dict(sorted(by_v.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--old")
    ap.add_argument("--new")
    a = ap.parse_args()
    vs = load_versions(a.collection, a.host)
    keys = list(vs)
    pairs = [(a.old, a.new)] if a.old else list(zip(keys, keys[1:]))
    OUT.mkdir(parents=True, exist_ok=True)
    for vo, vn in pairs:
        changes, stats = diff_versions(vs[vo], vs[vn], a.host, vo, vn)
        (OUT / f"{a.host}__{vo}__{vn}.json").write_text(json.dumps({"stats": stats, "changes": changes},
                                                                   ensure_ascii=False, indent=1))
        print(f"{vo} -> {vn}: {dict(stats)}")


if __name__ == "__main__":
    main()
