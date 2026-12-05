"""One scoring rule for every system on the human-written held-out set (questions/human/citizen_50b.jsonl).

The gold of a question is a service (questions/human/citizen_50b_gold.json, eval/citizen50_gold.py) and the fact it
asks for; most questions name no office, so any office's charter row of that service is a valid source. References =
the asked field of every servable charter row of the gold service (for e-passport fee tables, each listed fee).
  correct      the output contains one reference (normalized string containment, as on the generated test sets)
  R.8          >= 80% of one reference's tokens appear in the output
  abstained    RAG: "not found / do not know"; portal: declined
  unsupported  the output states a number found neither in the question nor in the text the system was given
               (closed-book: in no row of the gold service). Portal: 0 by construction (facts are copied cells).
The portal is scored on what it shows after at most one follow-up by the simulated user of eval/score_citizen50.py.
Usage: python3 -m eval.score_human_set -> eval/results/human-set/table.json
"""
import json

from eval.citizen50_gold import load, ok
from eval.data import ROOT, read_jsonl
from eval.run_rag_api import fields, passage
from eval.run_system import contains
from eval.score_rag import ABSTAIN, nums, recall
from matcher.normalize import normalize

B = ROOT / "eval/results/human-baselines"
PORTAL = ROOT / "eval/results/citizen_50b-after/scored.jsonl"
OUT = ROOT / "eval/results/human-set"


def refs(g, recs):
    out = []
    for r in recs:
        if not ok(g, r):
            continue
        canon = r.get("canon") or {}
        for f in g["fields"]:
            if canon.get(f):
                out.append(str(canon[f]))
            elif f == "fee" and r.get("unit"):                # variant fee table (e-passport): each listed fee
                out += [f"{k}: {v}" for k, v in (r.get("fields_resolved") or {}).items() if v]
    return out


def score(text, R):
    return {"correct": any(contains(text, x) for x in R), "r8": any(recall(text, x) >= 0.8 for x in R)}


def main():
    G = load("citizen_50b")
    qs = read_jsonl(ROOT / "questions/human/citizen_50b.jsonl")
    recs = []
    for f in ("records/records.jsonl", "live/extra/records.jsonl"):
        recs += [r for r in map(json.loads, open(ROOT / f, encoding="utf-8")) if r.get("is_current") and r.get("servable_candidate")]
    by_id = {r["id"]: r for r in recs}
    R = {q["q_id"]: refs(G[q["q_id"]], recs) for q in qs}
    gold_text = {q["q_id"]: " ".join(passage(r) for r in recs if ok(G[q["q_id"]], r)) for q in qs}
    top3 = json.loads((B / "top3.json").read_text())
    kind = {q["q_id"]: q["kind"] for q in qs}
    table, per_q = {}, {}

    def summarize(name, rows):
        n = len(rows)
        s = {"n": n}
        for k in ("correct", "r8", "unsupported", "abstained"):
            s[k] = round(100 * sum(r[k] for r in rows.values()) / n, 1)
        for kd in ("names_service", "situation_only"):
            sub = [r for q, r in rows.items() if kind[q] == kd]
            s[f"correct_{kd}"] = round(100 * sum(r["correct"] for r in sub) / len(sub), 1)
        table[name] = s
        per_q[name] = {q: bool(r["correct"]) for q, r in rows.items()}

    for p in sorted(B.glob("*__E*.json")):
        model, row = p.stem.rsplit("__", 1)
        out = json.loads(p.read_text())
        rows = {}
        for q in qs:
            a = out.get(q["q_id"], "")
            ctx = gold_text[q["q_id"]] if row == "E1" else " ".join(
                (passage if row == "E2" else fields)(by_id[i]) for i in top3[q["q_id"]] if i in by_id)
            allowed = nums(ctx) | nums(q["text"])
            rows[q["q_id"]] = {**score(a, R[q["q_id"]]), "abstained": bool(ABSTAIN.search(normalize(a))),
                               "unsupported": bool(nums(a) - allowed)}
        summarize(f"{model}__{row}", rows)

    rows = {}
    for r in map(json.loads, open(PORTAL, encoding="utf-8")):
        text = " ".join(f.get("value") or "" for f in r["facts"])
        rows[r["q_id"]] = {**score(text, R[r["q_id"]]), "abstained": r["outcome"] == "abstain", "unsupported": False}
    summarize("portal", rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "table.json").write_text(json.dumps(table, ensure_ascii=False, indent=1))
    (OUT / "per_question.json").write_text(json.dumps(per_q, indent=1))
    print(json.dumps(table, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
