"""Live-only extra records (live/extra/, built by live/build_extra.py), appended to the evaluated record index at
start-up. The frozen corpus, models and test results are unchanged; the extras only exist in the live portal."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRA = ROOT / "live" / "extra"


def records():
    p = EXTRA / "records.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def service_map():
    p = EXTRA / "service_map.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def patch_index():
    """Make load_index() (used by the frozen LexicalRanker) append the extra records after the corpus."""
    import eval.run_retrieval as rr
    import system.ranker as sr
    from matcher.index import RecordIndex
    base = rr.load_index
    if getattr(base, "_with_extra", False):
        return

    def load_index():
        ix = base()
        extra = [r for r in records() if r.get("is_current")]
        return RecordIndex(ix.recs + extra) if extra else ix
    load_index._with_extra = True
    rr.load_index = sr.load_index = load_index
