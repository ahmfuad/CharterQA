"""Live-only service-first routing (not part of the evaluated system).

One LLM call maps the citizen's question to one service of live/services_catalog.json (or none). The portal then
answers only from that service's charter rows: the office the citizen named, else it asks which office (when the
service exists at several), preferring a row that states the asked fact. "None" leaves the normal path unchanged.
"""
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from live import api

ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((ROOT / "live/services_catalog.json").read_text(encoding="utf-8"))["services"]
MODEL = "qwen/qwen3.5-35b-a3b"

SYS = ("You route questions for a Bangladesh government help desk. Read the citizen's question (it may be in Bangla, "
       "Banglish or English, casual or regional, and may only describe a situation) and decide whether the citizen "
       "needs exactly ONE of the services in the numbered list. Reply with that number only. Reply 0 if the question "
       "is about any other service, a more specific or different certificate, licence, permit, office procedure or "
       "scheme, or anything not clearly one of the listed services. When unsure, reply 0.")
LIST = "\n".join(f"{i + 1}. {s['name']}: {s['desc']}" for i, s in enumerate(CATALOG))


def _n(x):
    return unicodedata.normalize("NFC", x or "")


def matches(s, r):
    name = _n((r.get("service_name") or "").strip())
    if not name or len(name) > 120 or not re.search(_n(s["inc"]), name):
        return False
    if s.get("exc") and re.search(_n(s["exc"]), name):
        return False
    return not s.get("host") or bool(re.search(s["host"], r.get("host", ""), re.I))


@lru_cache(maxsize=2)
def positions(ix_id, ix):
    """service id -> positions in ix.recs of its servable rows."""
    return {s["id"]: [i for i, r in enumerate(ix.recs) if r.get("servable_candidate") and matches(s, r)] for s in CATALOG}


@lru_cache(maxsize=4096)
def route(question):
    """The catalog service the question asks about, or None (no fit, or the call failed)."""
    try:
        a = api.chat([{"role": "system", "content": SYS},
                      {"role": "user", "content": f"Services:\n{LIST}\n\nCitizen's question: {question}"}],
                     max_tokens=4, model=MODEL)
        k = int(re.search(r"\d+", a).group())
    except Exception:
        return None
    return CATALOG[k - 1] if 1 <= k <= len(CATALOG) else None
