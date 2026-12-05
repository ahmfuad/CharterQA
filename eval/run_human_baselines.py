"""Baselines on the human-written held-out set (questions/human/citizen_50b.jsonl), same prompts and decoding as the
generated-set baselines (eval/run_rag_api.py: greedy, max 200 tokens, thinking off).

  E1 closed-book   question only
  E2 passage RAG   charter text of the top-3 records
  E5 records-RAG   top-3 records as labelled fields

Retrieval: the deployed portal's ranker (the frozen ranker's top-3 lists need GPU cross-encoder features that do not
exist for these questions), i.e. the retrieval the portal itself starts from. Questions are sealed
(questions/human/SEALED_citizen_50b.sha256); nothing here is tuned.
Usage: python3 -m eval.run_human_baselines --models qwen/qwen3.5-9b openai/gpt-6-luna
       -> eval/results/human-baselines/<model>__<row>.json, top3.json
"""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

from eval.data import ROOT, read_jsonl
from eval.run_rag_api import call, messages

OUT = ROOT / "eval" / "results" / "human-baselines"
QS = ROOT / "questions/human/citizen_50b.jsonl"
SEAL = ROOT / "questions/human/SEALED_citizen_50b.sha256"


def check_seal():
    want = {l.split()[1]: l.split()[0] for l in SEAL.read_text().splitlines() if l.strip()}
    for f, h in want.items():
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f"{f} changed after sealing"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--rows", nargs="+", default=["E1", "E2", "E5"])
    ap.add_argument("--budget", type=float, default=2.0)
    a = ap.parse_args()
    check_seal()
    qs = read_jsonl(QS)
    OUT.mkdir(parents=True, exist_ok=True)
    tp = OUT / "top3.json"
    if tp.exists():
        top3 = json.loads(tp.read_text())
    else:                                                   # deployed ranker, no cross-encoder (as the portal)
        os.environ.pop("CCQA_RERANK_API_KEY", None)
        from live.app import build
        pipe = build()
        ix = pipe.retriever.ix
        top3 = {}
        for q in qs:
            tops, _ = pipe.retriever.search([q["text"]], k=3)
            top3[q["q_id"]] = [ix.recs[int(i)]["id"] for i in tops[0][:3]]
        tp.write_text(json.dumps(top3, ensure_ascii=False, indent=1))
    need = {i for v in top3.values() for i in v}
    recs = {}
    for f in ("records/records.jsonl", "live/extra/records.jsonl"):
        for l in open(ROOT / f, encoding="utf-8"):
            r = json.loads(l)
            if r["id"] in need:
                recs[r["id"]] = r
    for model in a.models:
        for row in a.rows:
            p = OUT / f"{model.replace('/', '__')}__{row}.json"
            done = json.loads(p.read_text()) if p.exists() else {}
            jobs = [q for q in qs if q["q_id"] not in done]

            def work(q):
                try:
                    qq = {**q, "gold_record_id": top3[q["q_id"]][0]}   # unused by E1/E2/E5; messages() builds all rows
                    return q["q_id"], call(model, messages(row, qq, recs, top3[q["q_id"]]), a.budget)[0]
                except Exception as e:
                    return q["q_id"], "[ERROR] " + str(e)[:120]

            with ThreadPoolExecutor(8) as ex:
                for qid, ans in ex.map(work, jobs):
                    if not ans.startswith("[ERROR]"):
                        done[qid] = ans
            p.write_text(json.dumps(done, ensure_ascii=False, indent=1))
            print(model, row, len(done), flush=True)


if __name__ == "__main__":
    main()
