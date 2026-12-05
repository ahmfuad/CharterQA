"""Score the TEST RAG baselines (eval/run_rag_api.py) and our system on the same questions (AGENTS.md §6.4).

Metrics as for the dev table (eval/score_rag.py; automatic, no LLM judge, §6.15):
  correct        the normalized reference answer occurs in the output (RAG) / in the shown facts from the gold
                 office (ours: `answer_correct` of the frozen test run)
  recall>=0.8    >= 80% of the reference answer's tokens occur in the output (RAG only)
  abstained      the model said the information was not found / does not know
  unsupported    the output states >= 1 number found neither in the context the model was given nor in the question
                 (E1 closed-book: compared with the gold record). Ours: 0 by construction (template from record fields).
Ours is reported twice: full system (clarification answered by a simulated user who picks the gold option or types
the gold office) and without interaction (always answers from the top-1 record), the fair comparison to RAG.
Usage: python3 -m eval.score_rag_test -> eval/results/rag-test/table.json
"""
import json
import re

import numpy as np

from eval.data import ROOT, load_split, read_jsonl
from eval.metrics import summarize
from eval.run_rag_api import RANKINGS, fields, passage
from eval.score_rag import ABSTAIN, nums, recall
from matcher.normalize import normalize

D = ROOT / "eval" / "results" / "rag-test"
OURS = {"name_given": {"full": "system-test-FINAL_fixed", "no_interaction": "system-test-noslot-FINAL_nointeract"},
        "name_free": {"full": "system-test_namefree_final-FINAL",
                      "no_interaction": "system-test_namefree_final-noslot-FINAL_nointeract"}}


def main():
    tests = {"name_given": load_split("test", final=True),
             "name_free": read_jsonl(ROOT / "questions" / "test_namefree_final.jsonl")}
    ranks = {k: json.loads(p.read_text()) for k, p in RANKINGS.items()}
    need = {q["gold_record_id"] for qs in tests.values() for q in qs} | {
        i for k, qs in tests.items() for q in qs for i in ranks[k][q["q_id"]]["ids"][:3]}
    recs = {}
    for l in open(ROOT / "records" / "records.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["id"] in need:
            recs[r["id"]] = r
    ctx = {"E1": lambda k, q: recs[q["gold_record_id"]].get("text", "") + " " + json.dumps(recs[q["gold_record_id"]].get("fields"), ensure_ascii=False),
           "E4": lambda k, q: passage(recs[q["gold_record_id"]]),
           "E2": lambda k, q: " ".join(passage(recs[i]) for i in ranks[k][q["q_id"]]["ids"][:3]),
           "E5": lambda k, q: " ".join(fields(recs[i]) for i in ranks[k][q["q_id"]]["ids"][:3]),
           "E6": lambda k, q: fields(recs[q["gold_record_id"]]),           # oracle record as fields
           "E4L": lambda k, q: passage(recs[q["gold_record_id"]])}         # E4 with a 600-token cap
    table = {}
    for f in sorted(D.glob("*__E*.json")):
        model, row = f.stem.rsplit("__", 1)
        ans = json.loads(f.read_text())
        for k, qs in tests.items():
            qq = [q for q in qs if q["q_id"] in ans]
            if not qq:
                continue
            a = lambda q: ans[q["q_id"]]
            per = {"correct": np.array([float(bool(normalize(q["gold_answer"])) and normalize(q["gold_answer"]) in normalize(a(q))) for q in qq]),
                   "recall>=0.8": np.array([float(recall(a(q), q["gold_answer"]) >= 0.8) for q in qq]),
                   "abstained": np.array([float(bool(ABSTAIN.search(a(q)))) for q in qq]),
                   "unsupported": np.array([float(bool(nums(a(q)) - nums(ctx[row](k, q) + " " + q["text"]))) for q in qq])}
            s = summarize(per); s["n"] = len(qq); s["n_missing"] = len(qs) - len(qq)
            if k == "name_free":
                for sub in ("name_free", "name_mentioned"):
                    m = np.array([q["subset"] == sub for q in qq])
                    s[f"correct:{sub}"] = float(per["correct"][m].mean())
            table.setdefault(k, {}).setdefault(row, {})[model.replace("__", "/")] = s
    for k, runs in OURS.items():
        qs = {q["q_id"]: q for q in tests[k]}
        for name, run in runs.items():
            rows = [r for r in read_jsonl(ROOT / "eval" / "results" / run / "per_question.jsonl") if r["q_id"] in qs]
            per = {"correct": np.array([float(r["answer_correct"]) for r in rows]), "unsupported": np.zeros(len(rows))}
            s = summarize(per); s["n"] = len(rows)
            if k == "name_free":
                for sub in ("name_free", "name_mentioned"):
                    s[f"correct:{sub}"] = float(np.mean([float(r["answer_correct"]) for r in rows if qs[r["q_id"]]["subset"] == sub]))
            table[k].setdefault("ours", {})[name] = s
    (D / "table.json").write_text(json.dumps(table, indent=1))
    for k, rows in table.items():
        print(f"\n== {k}")
        for row, ms in rows.items():
            for m, s in ms.items():
                c = s["correct"]
                print(f"  {row:5s} {m:34s} n={s['n']:4d} correct {c['mean']:.3f} [{c['ci95'][0]:.3f},{c['ci95'][1]:.3f}]"
                      f"  rec>=.8 {s.get('recall>=0.8', {}).get('mean', float('nan')):.3f}"
                      f"  abst {s.get('abstained', {}).get('mean', float('nan')):.3f}  unsupp {s['unsupported']['mean']:.3f}"
                      + (f"  nf {s['correct:name_free']:.3f} nm {s['correct:name_mentioned']:.3f}" if "correct:name_free" in s else ""))


if __name__ == "__main__":
    main()
