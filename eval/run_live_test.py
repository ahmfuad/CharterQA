"""The deployed live portal (live/app.py: hosted-API rewrite + BGE-M3 ranker without cross-encoder, abbreviation
expansion, scope check, match check + LLM re-selection, extra records) on the sealed TEST sets, end to end.

Same simulated user and scoring as eval/run_system.py (the evaluated system): when the portal asks back, the user picks
the gold option if listed, else types the gold office; an answer is correct when its shown facts contain the
reference answer and come from the gold office. Abstentions (scope check, rejected match) count as misses.
Questions whose run hit an API failure (lower ranker tier, unavailable check, rewrite error) are re-run sequentially;
any still degraded are reported. Nothing is tuned. Latency is wall time per question (first turn), with
--workers questions in flight. Usage: python3 -m eval.run_live_test [--workers 8]
-> eval/results/live-test/{per_question.jsonl,summary.json}
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from eval.data import ROOT, load_split, read_jsonl
from eval.metrics import summarize
from eval.run_system import contains, step
from matcher.index import canon_host

OUT = ROOT / "eval/results/live-test"


def degraded(t):
    s = {x["name"]: x for x in t["steps"]}
    m = s.get("match", {})
    return (m.get("tier") not in (None, EXPECTED_TIER) or s.get("scope_check", {}).get("in_scope", True) is None
            or ("match" in s.get("match_check", {}) and s["match_check"]["match"] is None
                and (s["match_check"].get("service_name") or "").strip())     # nameless records are skipped by design
            or bool(s.get("rewrite_formal", {}).get("error")))


def run_one(pipe, by_id, rep, q):
    g = rep.get(q["gold_record_id"], q["gold_record_id"])
    t0 = time.time()
    t = pipe.answer(q["text"])
    lat = time.time() - t0
    dec, final, bad = t["decision"], t.get("final_record_id"), degraded(t)
    tier = step(t, "match").get("tier") if any(x["name"] == "match" for x in t["steps"]) else None
    if dec.startswith("clarify"):
        c = step(t, "clarify")
        opts = [o["record_id"] for o in c.get("options", [])]
        if g in opts:
            t = pipe.answer(q["text"], user_choice=g)
        elif c.get("open_slot") and by_id.get(g):
            t = pipe.answer(q["text"], slot_value=by_id[g].get("office") or "")
        else:
            t = None
        final = t.get("final_record_id") if t and t["decision"] == "answer" else None
    ans = (t or {}).get("answer") or {}
    vals = " ".join((f["value"] or "") for f in ans.get("facts", []))
    grec, frec = by_id.get(g, {}), by_id.get(final) if final else None
    right_office = bool(frec) and canon_host(frec.get("host", "")) == canon_host(grec.get("host", ""))
    names = [x["name"] for x in (t or {"steps": []})["steps"]]
    return {"q_id": q["q_id"], "register": q["register"], "subset": q.get("subset", "name_given"), "decision": dec,
            "final_record_id": final, "final_correct": final == g, "office_correct": right_office,
            "answer_correct": right_office and contains(vals, q["gold_answer"]), "answer_text": vals,
            "latency_s": round(lat, 3), "tier": tier, "degraded": bad, "llm_select": "llm_select" in names,
            "scope_declined": dec == "abstain" and any(x["name"] == "scope_check" and x.get("in_scope") is False
                                                       for x in (t or {"steps": []})["steps"])}


def main():
    global EXPECTED_TIER
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="eval/results/live-test", help="results dir (keep the paper's run untouched)")
    a = ap.parse_args()
    global OUT
    OUT = ROOT / a.out
    os.environ.pop("CCQA_RERANK_API_KEY", None)           # deployed configuration: no hosted cross-encoder
    from live.app import build
    from eval.run_retrieval import load_index
    pipe = build()
    by_id = {r["id"]: r for r in pipe.records}
    rep = load_index().rep
    probe = pipe.answer("জন্ম নিবন্ধন করতে কত টাকা লাগে?")    # not a test question: learn the healthy tier name
    EXPECTED_TIER = step(probe, "match").get("tier")
    print("healthy tier:", EXPECTED_TIER, flush=True)
    sets = {"name_given": load_split("test", final=True), "name_free": read_jsonl(ROOT / "questions/test_namefree_final.jsonl")}
    OUT.mkdir(parents=True, exist_ok=True)
    summary, allrows = {}, []
    for name, qs in sets.items():
        with ThreadPoolExecutor(a.workers) as ex:
            rows = list(ex.map(lambda q: run_one(pipe, by_id, rep, q), qs))
        redo = [i for i, r in enumerate(rows) if r["degraded"]]
        print(name, "degraded on first pass:", len(redo), flush=True)
        for i in redo:                                      # sequential retry after the circuit breakers reset
            time.sleep(2)
            rows[i] = run_one(pipe, by_id, rep, qs[i])
        arr = lambda k, sub=None: np.array([float(r[k]) for r in rows if sub is None or r["subset"] == sub])
        s = summarize({"answer_correct": arr("answer_correct"), "final_correct": arr("final_correct")})
        if name == "name_free":
            s["strict_answer_correct"] = summarize({"x": arr("answer_correct", "name_free")})["x"]
        lat = [r["latency_s"] for r in rows]
        s.update(n=len(rows), still_degraded=sum(r["degraded"] for r in rows),
                 decisions={d: sum(r["decision"] == d for r in rows) for d in sorted({r["decision"] for r in rows})},
                 abstained=sum(r["decision"] == "abstain" for r in rows), scope_declined=sum(r["scope_declined"] for r in rows),
                 llm_select_used=sum(r["llm_select"] for r in rows),
                 latency_s={"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95))}, workers=a.workers)
        summary[name] = s
        allrows += rows
        print(name, json.dumps({k: (v["mean"] if isinstance(v, dict) and "mean" in v else v) for k, v in s.items()}), flush=True)
    (OUT / "per_question.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in allrows))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
