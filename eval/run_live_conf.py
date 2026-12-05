"""Confidence signals of the live portal on DEV (for a safe-decline rule; never tuned on test).

For every dev question: the first-turn trace's signals (ranker top-1 score and margin, match check, LLM selection,
place routing, scope) and the outcome under the simulated user of eval/run_live_test.py (answer_correct).
Usage: python3 -m eval.run_live_conf --split dev|test [--workers 8]  -> eval/results/live-conf-<split>/rows.jsonl
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

from eval.data import ROOT, load_split, read_jsonl
from eval.run_system import contains, step
from matcher.index import canon_host


def signals(t):
    s = {x["name"]: x for x in t["steps"]}
    c = (s.get("match") or {}).get("candidates") or []
    sc = [x.get("score") for x in c if x.get("score") is not None]
    return {"decision": t["decision"], "top1": sc[0] if sc else None,
            "margin": (sc[0] - sc[1]) if len(sc) > 1 else None,
            "match_check": (s.get("match_check") or {}).get("match"),
            "llm_select": "llm_select" in s, "llm_picked": bool((s.get("llm_select") or {}).get("picked")),
            "place_route": "place_route" in s, "abstain_override": "abstain_override" in s,
            "service_route": (s.get("service_route") or {}).get("service"),
            "route_action": (s.get("service_route") or {}).get("action"),
            "kind": (t.get("answer") or {}).get("kind"),
            "passage": any(f.get("used_field") == "passage" for f in (t.get("answer") or {}).get("facts", []))}


def run_one(pipe, by_id, rep, q):
    g = rep.get(q["gold_record_id"], q["gold_record_id"])
    t = pipe.answer(q["text"])
    sig = signals(t)
    if t["decision"].startswith("clarify"):
        c = next(x for x in reversed(t["steps"]) if x["name"] == "clarify")
        opts = [o["record_id"] for o in c.get("options", [])]
        if g in opts:
            t = pipe.answer(q["text"], user_choice=g)
        elif c.get("open_slot") and by_id.get(g):
            t = pipe.answer(q["text"], slot_value=by_id[g].get("office") or "")
        else:
            t = None
    final = t.get("final_record_id") if t and t["decision"] == "answer" else None
    vals = " ".join((f["value"] or "") for f in ((t or {}).get("answer") or {}).get("facts", []))
    grec, frec = by_id.get(g, {}), by_id.get(final) if final else None
    right_office = bool(frec) and canon_host(frec.get("host", "")) == canon_host(grec.get("host", ""))
    return {"q_id": q["q_id"], "subset": q.get("subset", "name_given"), **sig,
            "answered": final is not None, "answer_correct": right_office and contains(vals, q["gold_answer"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sample", type=int, default=0, help="fixed random sample of the questions (seed 0)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.environ.pop("CCQA_RERANK_API_KEY", None)
    from live.app import build
    from eval.run_retrieval import load_index
    pipe = build()
    by_id = {r["id"]: r for r in pipe.records}
    rep = load_index().rep
    if a.split == "dev":
        qs = load_split("dev") + read_jsonl(ROOT / "questions/dev_namefree_final.jsonl")
    else:
        qs = load_split("test", final=True) + read_jsonl(ROOT / "questions/test_namefree_final.jsonl")
    if a.sample:
        import random
        qs = random.Random(0).sample(qs, a.sample)
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda q: run_one(pipe, by_id, rep, q), qs))
    out = ROOT / f"eval/results/live-conf-{a.split}{'-' + a.tag if a.tag else ''}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(a.split, len(rows), "answer_correct", sum(r["answer_correct"] for r in rows) / len(rows))


if __name__ == "__main__":
    main()
