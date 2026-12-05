"""P1.6 — Canonical services: group office-level records into canonical services (D1: service + office instance).

Method (CPU, deterministic): normalized service names -> char 3–5-gram TF-IDF -> leader clustering in descending
frequency order (a name joins the most similar existing leader if cosine >= THETA, else becomes a new leader).
Leader clustering avoids the chaining of connected-component clustering.

Outputs: records/canonical_services.jsonl  {service_id, name, n_records, n_hosts, variants: [[name, count], ...]}
         records/service_map.json          {record_id: service_id}
Usage:   python3 -m ingest.canonical [--theta 0.72]
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from matcher.normalize import normalize

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "records"
# tokens that vary by office/place but do not change the service
STOP = re.compile(r"\b(সেবা|প্রদান|সংক্রান্ত|বিষয়ক|নাগরিক)\b")


# words that change WHICH service it is; two names differing by one of these are never merged
# (generic head nouns such as সনদ / নিবন্ধন / লাইসেন্স are deliberately NOT listed: "জন্ম নিবন্ধন" = "জন্ম নিবন্ধন সনদ")
MODIFIERS = {normalize(w) for w in """সংশোধন নবায়ন নকল প্রতিলিপি ডুপ্লিকেট দ্বিনকল অকৃষি কৃষি ছুটি ভাতা বাতিল হস্তান্তর
 স্থানান্তর বিচ্ছিন্ন পুনঃসংযোগ আপিল ইজারা বন্দোবস্ত বিক্রয় আবাসিক বাণিজ্যিক শিল্প পয়ঃ জন্ম মৃত্যু বিবাহ তালাক
 বয়স্ক বিধবা প্রতিবন্ধী মাতৃত্বকালীন""".split()}


def blocked(a: str, b: str) -> bool:
    return bool((set(a.split()) ^ set(b.split())) & MODIFIERS)


def name_key(name: str) -> str:
    return re.sub(r"\s+", " ", STOP.sub(" ", normalize(name))).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", type=float, default=0.72)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(REC / "records.jsonl", encoding="utf-8")]
    use = [r for r in recs if r["kind"] == "service" and (r.get("service_name") or "").strip() and r["is_current"]
           and not ({"junk_name", "non_service_table", "name_from_non_name_column"} & set(r["flags"]))]
    key_of = {r["id"]: name_key(r["service_name"]) for r in use}
    freq = Counter(k for k in key_of.values() if k)
    keys = sorted(freq, key=lambda k: (-freq[k], k))
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True).fit_transform(keys)
    leaders, leader_idx, leader_rows, assign = [], [], None, {}
    for i, k in enumerate(keys):
        v = X[i]
        if leaders:
            sims = (leader_rows @ v.T).toarray().ravel()
            hit = None
            for j in np.argsort(-sims)[:5]:
                if sims[j] < a.theta:
                    break
                if not blocked(k, leaders[j]):
                    hit = leaders[j]
                    break
            if hit is not None:
                assign[k] = hit
                continue
        leaders.append(k)
        leader_idx.append(i)
        assign[k] = k
        leader_rows = X[leader_idx]
    sid = {l: "svc_" + hashlib.sha1(l.encode()).hexdigest()[:10] for l in leaders}
    members = defaultdict(Counter)
    hosts = defaultdict(set)
    rec_map = {}
    disp = {}
    for r in use:
        k = key_of[r["id"]]
        if not k:
            continue
        s = sid[assign[k]]
        rec_map[r["id"]] = s
        members[s][r["service_name"].strip()] += 1
        hosts[s].add(r["host"])
        disp.setdefault(s, r["service_name"].strip()) if k == assign[k] else None
    with open(REC / "canonical_services.jsonl", "w", encoding="utf-8") as f:
        for s in sorted(members, key=lambda s: -sum(members[s].values())):
            f.write(json.dumps({"service_id": s, "name": members[s].most_common(1)[0][0],
                                "n_records": sum(members[s].values()), "n_hosts": len(hosts[s]),
                                "variants": members[s].most_common(15)}, ensure_ascii=False) + "\n")
    for r in recs:                                      # older versions inherit the service of the same name
        if r["id"] not in rec_map and not r["is_current"] and (r.get("service_name") or "").strip():
            k = name_key(r["service_name"])
            if k in assign:
                rec_map[r["id"]] = sid[assign[k]]
    (REC / "service_map.json").write_text(json.dumps(rec_map, ensure_ascii=False))
    sizes = sorted((sum(c.values()) for c in members.values()), reverse=True)
    print(f"theta={a.theta}: {len(use)} service records, {len(keys)} distinct names -> {len(members)} canonical services")
    print(f"  services with >=10 records: {sum(s >= 10 for s in sizes)} | singletons: {sum(s == 1 for s in sizes)}")


if __name__ == "__main__":
    main()
