"""Record index for retrieval (Pillar C): deduplication, record cards, romanized cards, office gazetteer.

Everything here is built from the record store only (no question text, invariant 8).

* Deduplication. Portals were crawled under both `www.host` and `host`, and many charters repeat identical rows.
  Records with the same canonical host (www. stripped), the same normalized service name and the same fields /
  passage are one service instance; the index keeps one representative per group and `rep[id]` maps every record
  id to it. Scoring a prediction against the gold record's representative is therefore the only fair scoring:
  two identical rows are indistinguishable by any system.
* Cards. A record is seen through several views:
    name   office + service name (derived from the first content column when the row has no name column,
           or the passage head for prose records)
    full   office + name + all field values / the passage
    rom    phonetic_key(romanized office + host slug + name)  — matched against Latin-script (Banglish) queries
* Office gazetteer. One document per canonical host (office names + romanized host slug), so a query that names
  an office ("দোড়া ইউনিয়নে", "Dora union-e", "pourashava", ...) can be linked to it (metadata filter / boost).
"""
import json
import re
from collections import Counter, defaultdict

from matcher.normalize import normalize
from matcher.translit import phonetic_key, romanize

SERIAL = re.compile(r"^[\s0-9০-৯.()।,-]*$")
# portal boilerplate at the head of prose passages: "অফিস: X। কনটেন্টটি শেষ হাল-নাগাদ করা হয়েছে: <date> সিটিজেন চার্টার কন্টেন্ট: পাতা"
BOILER = re.compile(r"^অফিস:[^।]*।\s*|কনটেন্টটি শেষ হাল-নাগাদ করা হয়েছে:.*?(AM|PM)\s*|সিটিজেন চার্টার কন্টেন্ট:\s*(পাতা)?\s*")


def passage(r: dict) -> str:
    return BOILER.sub(" ", r.get("text") or "").strip()


def canon_host(h: str) -> str:
    return (h or "").lower().removeprefix("www.")


def host_slug(h: str) -> str:
    """Romanized office name hidden in the host: '6nodubalhatiup.naogaon.gov.bd' -> 'dubalhati naogaon'."""
    labels = canon_host(h).split(".")
    labels = [l for l in labels if l not in ("gov", "bd", "org", "com", "net", "edu", "info", "www")]
    out = []
    for i, l in enumerate(labels):
        l = re.sub(r"^\d+(no)?", "", l)
        if i == 0 and len(labels) > 1 and l.endswith("up"):   # union portal: '<name>up.<district>'
            l = l[:-2]
        out.append(l)
    return " ".join(x for x in out if x)


def derived_name(r: dict) -> str:
    name = (r.get("service_name") or "").strip()
    if name:
        return name
    if r.get("kind") == "prose":
        return passage(r)[:160]
    for v in (r.get("fields") or {}).values():
        v = str(v or "").strip()
        if len(v) >= 3 and not SERIAL.match(v):
            return v[:160]
    return ""


def content_key(r: dict) -> tuple:
    body = json.dumps(r.get("fields") or {}, ensure_ascii=False, sort_keys=True) if r.get("fields") \
        else normalize(r.get("text") or "")
    return canon_host(r["host"]), normalize(r.get("service_name") or ""), body


class RecordIndex:
    def __init__(self, records: list):
        groups, self.rep = {}, {}
        self.recs = []
        for r in records:
            k = content_key(r)
            if k not in groups:
                groups[k] = len(self.recs)
                self.recs.append(r)
            self.rep[r["id"]] = self.recs[groups[k]]["id"]
        self.pos = {r["id"]: i for i, r in enumerate(self.recs)}
        self.host = [canon_host(r["host"]) for r in self.recs]
        self.name = [derived_name(r) for r in self.recs]
        self.office = [r.get("office") or "" for r in self.recs]
        # office gazetteer: one doc per canonical host
        names = defaultdict(Counter)
        for r, h in zip(self.recs, self.host):
            if r.get("office"):
                names[h][r["office"]] += 1
        self.hosts = sorted(set(self.host))
        self.host_pos = {h: i for i, h in enumerate(self.hosts)}
        self.office_bn = [" ".join(n for n, _ in names[h].most_common(3)) for h in self.hosts]
        self.office_rom = [phonetic_key(host_slug(h) + " " + " ".join(n for n, _ in names[h].most_common(2)))
                           for h in self.hosts]
        self.rec_host = [self.host_pos[h] for h in self.host]

    def card(self, i: int, view: str) -> str:
        r = self.recs[i]
        if view == "name":
            return f"{self.office[i]} {self.name[i]}"
        if view == "service":
            return self.name[i]
        if view == "full":
            body = " ".join(str(v) for v in (r.get("fields") or {}).values()) if r.get("fields") else passage(r)
            return f"{self.office[i]} {self.name[i]} {body}"
        if view == "rom":
            return phonetic_key(f"{host_slug(r['host'])} {self.office[i]} {self.name[i]}")
        if view == "rom_service":
            return phonetic_key(self.name[i])
        if view == "dense":   # what a neural encoder / cross-encoder sees
            r_ = self.recs[i]
            canon = r_.get("canon") or {}
            from system.compose import LABEL_BN
            extra = " | ".join(f"{LABEL_BN.get(k, k)}: {str(v)[:120]}" for k, v in canon.items()
                               if k not in ("service_name", "serial", "non_service_table", "unknown_column") and v)
            if not extra and r_.get("kind") == "prose":
                extra = passage(r_)[:600]
            return f"অফিস: {self.office[i]} | সেবা: {self.name[i]} | {extra}"[:1000]
        raise ValueError(view)

    def cards(self, view: str) -> list:
        return [self.card(i, view) for i in range(len(self.recs))]


__all__ = ["RecordIndex", "canon_host", "host_slug", "derived_name", "phonetic_key", "romanize"]
