"""R.8 (token recall >= 0.8 of the reference answer, the RAG metric in eval/score_rag.py) for CharterQA on test.

Input: the exact re-run of the frozen test system with the shown answer text saved
  python3 -m eval.run_system --split test --final --rankings eval/results/ranker_ltr_final-test/rankings.json --tag RERUN-text
  python3 -m eval.run_system --split test_namefree_final --final \
      --rankings eval/results/ranker_ltr_final_namefree-test_namefree/rankings.json --tag RERUN-text
The script first checks that every per-question result equals the frozen run (system-test-FINAL_fixed,
system-test_namefree_final-FINAL); nothing is tuned. Output: eval/results/rag-test/ours_recall08.json
Usage: python3 -m eval.score_ours_recall
"""
import json

import numpy as np

from eval.data import ROOT, load_split, read_jsonl
from eval.metrics import summarize
from eval.score_rag import nums, recall
from matcher.normalize import normalize

R = ROOT / "eval/results"
RUNS = {"name_given": ("system-test-FINAL_fixed", "system-test-RERUN-text"),
        "name_free": ("system-test_namefree_final-FINAL", "system-test_namefree_final-RERUN-text")}
SAME = ["decision", "top1_correct", "final_correct", "answer_correct", "answer_contains_gold", "office_correct",
        "clarified", "unnecessary_clarify", "answer_chars"]


def main():
    tests = {"name_given": load_split("test", final=True), "name_free": read_jsonl(ROOT / "questions/test_namefree_final.jsonl")}
    out = {}
    for k, (frozen, rerun) in RUNS.items():
        a = {r["q_id"]: r for r in read_jsonl(R / frozen / "per_question.jsonl")}
        b = {r["q_id"]: r for r in read_jsonl(R / rerun / "per_question.jsonl")}
        assert set(a) == set(b) and all(a[q][f] == b[q][f] for q in a for f in SAME), f"{k}: re-run differs from frozen run"
        qq = [q for q in tests[k] if q["q_id"] in b]
        txt = lambda q: b[q["q_id"]]["answer_text"]
        g = lambda q: normalize(q["gold_answer"])
        s = summarize({"recall>=0.8": np.array([float(recall(txt(q), q["gold_answer"]) >= 0.8) for q in qq]),
                       # the RAG "correct" rule (reference in the text, office not required), for comparison
                       "correct_rag_definition": np.array([float(bool(g(q)) and g(q) in normalize(txt(q))) for q in qq])})
        # unsupported numbers, measured: a shown number found neither in the source charter table of the answering
        # record nor in the question (ditto cells "ঐ" are filled from the row above, so the row alone is too narrow)
        ans = [q for q in qq if txt(q)]
        tab = lambda rid: rid.rsplit("r", 1)[0]
        need = {tab(b[q["q_id"]]["final_record_id"]) for q in ans}
        ctx = {}
        for line in open(ROOT / "records/records.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if tab(r["id"]) in need:
                ctx[tab(r["id"])] = ctx.get(tab(r["id"]), "") + " " + (r.get("text") or "") + " " + json.dumps(r.get("fields"), ensure_ascii=False)
        s["unsupported_measured"] = summarize({"x": np.array([float(bool(nums(txt(q)) - nums(ctx[tab(b[q["q_id"]]["final_record_id"])] + " " + q["text"])))
                                                               for q in ans])})["x"]
        s["n"] = len(qq); s["n_answered"] = len(ans)
        out[k] = s
        print(k, s["n"], {m: round(v["mean"], 3) for m, v in s.items() if isinstance(v, dict)})
    (R / "rag-test/ours_recall08.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
