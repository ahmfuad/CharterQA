"""Live-only alias candidates (not part of the evaluated system): everyday names for ~18 high-demand services from
aliases/core_aliases_draft.json (drafted before any citizen question was seen; NOT yet human-verified, task T12).
When a question contains an alias, the records of that service join the options of the LLM selection step; aliases
never change a fact, they only help find the service."""
import json
import re
from functools import lru_cache
from pathlib import Path

from matcher.normalize import normalize

ROOT = Path(__file__).resolve().parents[1]
GROUPS = json.loads((ROOT / "aliases/core_aliases_draft.json").read_text(encoding="utf-8"))["groups"]


@lru_cache(maxsize=4)
def _group_positions(ix_id, ix):
    out = []
    for g in GROUPS:
        pos = [i for i, r in enumerate(ix.recs)
               if len((r.get("service_name") or "").strip()) < 60 and re.search(g["match"], r.get("service_name") or "")
               and not (g.get("exclude") and re.search(g["exclude"], r.get("service_name") or ""))]
        out.append(([normalize(a).lower() for a in g["aliases"]], pos))
    return out


def alias_positions(ix, query, per_group=12):
    q = normalize(query).lower()
    hits = []
    for aliases, pos in _group_positions(id(ix), ix):
        if any(a and a in q for a in aliases):
            hits += pos[:per_group]
    return hits
