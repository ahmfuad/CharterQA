"""The deployed live portal on the 50 questions written by 5 citizens, scored against hand-made gold sets
(eval/citizen50_gold.py, questions/human/citizen_50_gold.json). Nothing is tuned.

--state before : the portal as deployed (extra records of live/extra_before_2026-12-05/)
--state after  : plus the charters added on 2026-12-05 for questions the corpus did not cover (live/extra/)

Simulated user (one follow-up at most, as in eval/run_live_test.py): when the portal lists options, the user picks an
option from the gold set (the one at the place they named, if any); when it asks for the office without options, the
user types the place named in the question, and if the question names none the outcome is `asked_location`.
Outcomes: `correct` (final record in the gold set and, when the question asks for a field, a shown fact from that
field), `right_service_other_field`, `asked_location` (right service, office still unknown), `wrong_service`,
`no_gold_option`, `abstain`. Answers from prose passages without a service name are judged by hand (gold `manual`,
keyed by record id); a passage not yet judged counts as `wrong_service`. A question is covered when a servable record of its gold set is in the index; for an
uncovered question, abstaining is the correct outcome.

Usage: python3 -m eval.score_citizen50 --state before|after   -> eval/results/citizen50-<state>/{scored.jsonl,summary.json}
"""
import argparse
import json
import os
import time
from collections import Counter

from eval.citizen50_gold import load, ok
from eval.data import ROOT, read_jsonl


def run(pipe, q, g):
    t = pipe.answer(q["text"])
    first = t["decision"]
    turns = [{"decision": first, "final": t.get("final_record_id")}]
    if first.startswith("clarify"):
        c = next(s for s in reversed(t["steps"]) if s["name"] == "clarify")   # the question the user sees
        opts = [o for o in c.get("options", []) if o.get("record_id") in pipe._by_id and ok(g, pipe._by_id[o["record_id"]])]
        if g.get("loc"):
            opts.sort(key=lambda o: g["loc"] not in (o.get("service_name") or ""))
        if opts:
            t = pipe.answer(q["text"], user_choice=opts[0]["record_id"])
        elif c.get("open_slot") and g.get("place"):
            t = pipe.answer(q["text"], slot_value=g["place"])
        elif c.get("open_slot"):
            return first, "asked_location", t, turns
        else:
            return first, "no_gold_option", t, turns
        turns.append({"decision": t["decision"], "final": t.get("final_record_id")})
    if t["decision"] != "answer":
        return first, ("asked_location" if t["decision"].startswith("clarify") else "abstain"), t, turns
    rec = pipe._by_id.get(t.get("final_record_id"))
    if t.get("final_record_id") in g.get("manual", {}):    # unnamed prose passage, judged by reading it
        return first, g["manual"][t["final_record_id"]][0], t, turns
    if not rec or not ok(g, rec):
        return first, "wrong_service", t, turns
    used = {f.get("used_field") for f in (t.get("answer") or {}).get("facts", [])}
    want = set(g["fields"]) | ({"fee_variant", "fee_variants"} if "fee" in g["fields"] else set())  # variant fee tables
    return first, ("correct" if not g["fields"] or used & want else "right_service_other_field"), t, turns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", choices=["before", "after", "noextra"], required=True)
    ap.add_argument("--out", default=None, help="results dir (default eval/results/<set>-<state>)")
    ap.add_argument("--set", default="citizen_50", help="citizen_50 (dev-like) or citizen_50b (held-out, 10 writers)")
    a = ap.parse_args()
    os.environ.pop("CCQA_RERANK_API_KEY", None)           # deployed configuration: no hosted cross-encoder
    import live.extra
    if a.state == "before":
        live.extra.EXTRA = ROOT / "live" / "extra_before_2026-12-05"
    elif a.state == "noextra":                               # no charters added after the evaluation freeze
        live.extra.EXTRA = ROOT / "live" / "extra_none"
    from live.app import build
    pipe = build()
    pipe._by_id = {r["id"]: r for r in pipe.records}
    gold = load(a.set)
    qs = read_jsonl(ROOT / f"questions/human/{a.set}.jsonl")
    rows = []
    for q in qs:
        g = gold[q["q_id"]]
        covered = any(ok(g, r) and r.get("servable_candidate") for r in pipe.records)
        field_covered = any(ok(g, r) and r.get("servable_candidate")
                            and (not g["fields"] or any((r.get("canon") or {}).get(f) for f in g["fields"]))
                            for r in pipe.records)
        t0 = time.time()
        first, outcome, t, turns = run(pipe, q, g)
        lat = round(time.time() - t0, 3)
        rec = pipe._by_id.get(t.get("final_record_id")) or {}
        rows.append({"q_id": q["q_id"], "script_group": q["script_group"], "concept": g["concept"], "covered": covered,
                     "field_covered": field_covered,
                     "first_turn": first, "outcome": outcome, "turns": turns, "latency_s": lat,
                     "final_record_id": t.get("final_record_id"), "final_service": rec.get("service_name"),
                     "final_office": rec.get("office"),
                     "facts": [{"field": f.get("used_field"), "value": f.get("value") or ""}
                               for f in (t.get("answer") or {}).get("facts", [])]})
        print(q["q_id"], covered, first, "->", outcome, (rec.get("service_name") or "")[:50], flush=True)
    cov = [r for r in rows if r["covered"]]
    unc = [r for r in rows if not r["covered"]]
    count = lambda rs: dict(Counter(r["outcome"] for r in rs))
    summary = {
        "state": a.state, "n": len(rows), "covered": len(cov), "uncovered": len(unc),
        "outcomes_all": count(rows), "outcomes_covered": count(cov), "outcomes_uncovered": count(unc),
        "correct_covered": sum(r["outcome"] == "correct" for r in cov),
        "correct_or_asked_location_covered": sum(r["outcome"] in ("correct", "asked_location") for r in cov),
        "uncovered_abstained": sum(r["outcome"] == "abstain" for r in unc),
        "field_covered": sum(r["field_covered"] for r in rows),
        "correct_field_covered": sum(r["field_covered"] and r["outcome"] == "correct" for r in rows),
        "correct_overall": sum(r["outcome"] == "correct" for r in cov) + sum(r["outcome"] == "abstain" for r in unc),
        "by_kind": {k: {"n": sum(q.get("kind") == k for q in qs),
                        "correct": sum(q.get("kind") == k and r["outcome"] == "correct" for q, r in zip(qs, rows))}
                    for k in ("names_service", "situation_only")},
        "by_script_group": {s: {"n": sum(r["script_group"] == s for r in rows),
                                "correct": sum(r["script_group"] == s and r["outcome"] == "correct" for r in rows)}
                            for s in ("bangla", "banglish", "english")},
        "added_charters": a.state == "after",
    }
    d = ROOT / (a.out or (f"eval/results/citizen50-{a.state}" if a.set == "citizen_50" else f"eval/results/{a.set}-{a.state}"))
    d.mkdir(parents=True, exist_ok=True)
    (d / "scored.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (d / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
