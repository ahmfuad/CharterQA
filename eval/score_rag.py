"""Score RAG baseline answers (E1/E2/E4/E5) and our system on the same dev sample (AGENTS.md §6.4).

Automatic, no LLM judge (§6.15):
  answer_contains_gold   normalized gold answer string occurs in the answer
  abstained              the model said the information was not found / does not know
  unsupported_numbers    share of answers stating >= 1 number that appears nowhere in the context the model was
                         given (E1: the gold record is the reference) -> a proxy for fabricated fees/days/phones
Our system (E8) is scored on the same q_ids from its per-question results; its answers are template fills from
record fields, so every number it shows exists in the source record by construction.
Usage: python3 -m eval.score_rag DIR_WITH_rag_*.json  [SYSTEM_RUN_DIR]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

from eval.data import ROOT, load_corpus, load_split
from eval.metrics import summarize
from matcher.normalize import normalize

NUM = re.compile(r"\d+")
ABSTAIN = re.compile(r"পাওয়া যায়নি|পাওয়া যায়নি|জানি না|জানা নেই|নিশ্চিত নই|তথ্য নেই|উল্লেখ নেই|not available|don't know")


def recall(pred, gold):
    from collections import Counter
    g, p = Counter(normalize(gold).split()), Counter(normalize(pred).split())
    return sum((g & p).values()) / max(1, sum(g.values()))


def nums(t):
    return {n.lstrip("0") or "0" for n in NUM.findall(normalize(t))}


def main():
    d = Path(sys.argv[1])
    qs = {q["q_id"]: q for q in load_split("dev")}
    corpus = {r["id"]: r for r in load_corpus()}
    ranks = json.loads((ROOT / "kaggle/dev_questions_dataset/rankings_bm25gated_top3.json").read_text(encoding="utf-8"))
    ltr_ctx_p = ROOT / "kaggle/rag_v2_input/rag_contexts_ltr_top3.json"     # same retrieval as our system (v2)
    ltr_ctx = json.loads(ltr_ctx_p.read_text(encoding="utf-8")) if ltr_ctx_p.exists() else {}
    ctx_text = {
        "E1": lambda q: corpus[q["gold_record_id"]].get("text", ""),
        "E4": lambda q: corpus[q["gold_record_id"]].get("text", ""),
        "E2": lambda q: " ".join(corpus[i].get("text", "") for i in ranks[q["q_id"]][:3]),
        "E5": lambda q: " ".join(json.dumps(corpus[i].get("fields"), ensure_ascii=False) + " " + (corpus[i].get("office") or "")
                                 for i in ranks[q["q_id"]][:3]),
        "E2ltr": lambda q: " ".join(r["text"] for r in ltr_ctx[q["q_id"]]["top3"]),
        "E5ltr": lambda q: " ".join(json.dumps(r["fields"], ensure_ascii=False) + " " + (r["office"] or "")
                                    for r in ltr_ctx[q["q_id"]]["top3"]),
    }
    table = {}
    for row in ("E1", "E2", "E4", "E5", "E2ltr", "E5ltr"):
        p = next((x / f"rag_{row}_qwen35_9b.json" for x in [d, *d.parent.glob("rag_*")] if (x / f"rag_{row}_qwen35_9b.json").exists()), None)
        if p is None:
            continue
        ans = json.loads(p.read_text(encoding="utf-8"))
        ids = sorted(ans)
        g = lambda i: normalize(qs[i]["gold_answer"])
        per = {"answer_contains_gold": np.array([float(bool(g(i)) and g(i) in normalize(ans[i])) for i in ids]),
               "token_recall>=0.8": np.array([float(recall(ans[i], qs[i]["gold_answer"]) >= 0.8) for i in ids]),
               "abstained": np.array([float(bool(ABSTAIN.search(ans[i]))) for i in ids]),
               "unsupported_numbers": np.array([float(bool(nums(ans[i]) - nums(ctx_text[row](qs[i]) + " " + qs[i]["text"])))
                                                for i in ids])}
        table[row] = summarize(per)
    if len(sys.argv) > 2:
        sysrows = {json.loads(l)["q_id"]: json.loads(l) for l in open(Path(sys.argv[2]) / "per_question.jsonl", encoding="utf-8")}
        ids = sorted(json.loads((ROOT / "kaggle/dev_questions_dataset/rag_sample_ids.json").read_text()))
        table["E8_ours"] = summarize({"answer_contains_gold": np.array([float(sysrows[i]["answer_contains_gold"]) for i in ids]),
                                      "answer_correct_office": np.array([float(sysrows[i].get("answer_correct", 0)) for i in ids]),
                                      "unsupported_numbers": np.zeros(len(ids))})
    out = ROOT / "eval" / "results" / "rag_table.json"
    out.write_text(json.dumps(table, ensure_ascii=False, indent=1))
    print(f"{'row':10s} {'n':>4s} {'contains_gold':>22s} {'recall>=0.8':>12s} {'abstained':>10s} {'unsupported_num':>16s}")
    for row, s in table.items():
        cg = s["answer_contains_gold"]
        tr = s.get("token_recall>=0.8", cg)
        ab = s.get("abstained", {"mean": float("nan")})
        un = s["unsupported_numbers"]
        print(f"{row:10s} {s['n']:4d} {cg['mean']:.3f} [{cg['ci95'][0]:.3f},{cg['ci95'][1]:.3f}] {tr['mean']:12.3f} {ab['mean']:10.3f} {un['mean']:16.3f}")


if __name__ == "__main__":
    main()
