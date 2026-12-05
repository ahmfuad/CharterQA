"""Pillar B review state: reviewer decisions on change records and their propagation to answers.

decisions log: drift/decisions.jsonl  {change_id, decision: approved|rejected, reviewer, at, note}  (append-only;
the latest decision per change wins). Reviewer ids are individual (invariant 9) — no shared accounts.
Propagation: for the current version of an office, every (record, field) touched by a change from the previous
version gets a status: approved / rejected / pending. The citizen answer shows this next to the fact.
"""
import datetime as dt
import json
import re
from pathlib import Path

from drift.diff import diff_versions, load_versions

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "drift" / "decisions.jsonl"


def decisions():
    out = {}
    if LOG.exists():
        for l in open(LOG, encoding="utf-8"):
            d = json.loads(l)
            out[d["change_id"]] = d
    return out


def decide(change_id, decision, reviewer, note=""):
    assert decision in ("approved", "rejected") and reviewer and reviewer != "shared"
    rec = {"change_id": change_id, "decision": decision, "reviewer": reviewer, "note": note,
           "at": dt.datetime.now(dt.timezone.utc).isoformat()}
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def versioned_offices():
    """[(collection, host, [versions])] for offices with >= 2 versions in the record store."""
    seen = {}
    for l in open(ROOT / "records" / "records.jsonl", encoding="utf-8"):
        r = json.loads(l)
        # only dated versions form a version history (several undated PDFs of one office are different documents)
        if r["collection"] != "original_master" and re.fullmatch(r"\d{4}-\d{2}-\d{2}", r.get("version") or "") \
                and r["kind"] == "service":
            seen.setdefault((r["collection"], r["host"]), set()).add(r["version"])
    return [(c, h, sorted(v)) for (c, h), v in sorted(seen.items()) if len(v) >= 2]


def changes_for(collection, host, old, new):
    vs = load_versions(collection, host)
    if old not in vs or new not in vs:
        return [], {"aligned": 0, "services_added": 0, "services_removed": 0}
    changes, stats = diff_versions(vs[old], vs[new], host, old, new)
    dec = decisions()
    for c in changes:
        d = dec.get(c["change_id"])
        c["status"] = d["decision"] if d else "pending"
        c["decided_by"], c["decided_at"] = (d["reviewer"], d["at"]) if d else (None, None)
    return changes, stats


def field_status_map():
    """{(record_id, field): status} for current versions vs their previous version (answers show this)."""
    out = {}
    for coll, host, vs in versioned_offices():
        changes, _ = changes_for(coll, host, vs[-2], vs[-1])
        for c in changes:
            if c.get("field") and c.get("new"):
                out[(c["new"]["source_ref"]["record_id"], c["field"])] = {
                    "status": c["status"], "change_id": c["change_id"], "from_version": vs[-2],
                    "old_value": c["old"]["value"] if c.get("old") else None}
    return out
