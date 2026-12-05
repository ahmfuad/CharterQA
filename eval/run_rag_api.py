"""RAG baselines on the TEST sets with small open-weight generators via OpenRouter (AGENTS.md §6.4 rows E1, E2, E4,
E5; generator comparison in the style of hoBIT, EMNLP'26 demos). Same prompts and decoding as the evaluated dev
runs (kaggle/rag_dev, kaggle/rag_v2: greedy, max 200 new tokens, thinking off); retrieval for E2/E5 = the frozen
system's own test rankings (top-3), so the RAG rows are not handicapped by weaker retrieval (invariant 12).

  E1 closed-book   question only                 E4 oracle document  the gold record's text
  E2 passage RAG   top-3 record texts            E5 records-RAG      top-3 records as labelled fields (JSON)

Spend is read from OpenRouter's usage accounting; the run stops when it passes --budget (USD). Resumable.
Usage: python3 -m eval.run_rag_api --models qwen/qwen3.5-9b google/gemma-3-12b-it meta-llama/llama-3.1-8b-instruct
"""
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from eval.data import ROOT, load_split, read_jsonl
from eval.run_ablation import check_seals

SYS_CB = ("You answer Bangladeshi citizens' questions about government services. Answer in Bangla, briefly and "
          "specifically (fee, time, documents, office or contact as asked). If you do not know, say so.")
SYS_RAG = ("You answer Bangladeshi citizens' questions about government services using ONLY the given sources from "
           "official citizen charters. Answer in Bangla, briefly and specifically. Copy amounts, durations, document "
           "names, offices and contacts exactly as written. If the sources do not contain the answer, reply exactly: "
           "প্রদত্ত তথ্যে এর বিবরণ পাওয়া যায়নি।")
RANKINGS = {"name_given": ROOT / "eval/results/ranker_final-test/rankings.json",
            "name_free": ROOT / "eval/results/ranker_final_namefree-test_namefree/rankings.json"}
OUT = ROOT / "eval" / "results" / "rag-test"
_spent, _lock = [0.0], threading.Lock()
_rate = {"rpm": 0, "next": 0.0, "lock": threading.Lock()}


def _throttle():
    """Space request starts to stay under --rpm (OpenRouter limits new accounts per model)."""
    if not _rate["rpm"]:
        return
    with _rate["lock"]:
        wait = _rate["next"] - time.time()
        _rate["next"] = max(time.time(), _rate["next"]) + 60.0 / _rate["rpm"]
    if wait > 0:
        time.sleep(wait)


def passage(r):
    return (r.get("text") or "")[:1500]


def fields(r):
    f = {k: v for k, v in (r.get("fields") or {}).items() if v}
    return json.dumps({"office": r.get("office"), "service": r.get("service_name"), **f}, ensure_ascii=False)[:1500]


def messages(row, q, recs, top3):
    if row == "E1":
        return [{"role": "system", "content": SYS_CB}, {"role": "user", "content": q["text"]}]
    ctx = {"E2": [passage(recs[i]) for i in top3], "E5": [fields(recs[i]) for i in top3],
           "E4": [passage(recs[q["gold_record_id"]])],
           "E6": [fields(recs[q["gold_record_id"]])],              # oracle record as labelled fields (review request)
           "E4L": [passage(recs[q["gold_record_id"]])]}[row]       # E4 with a 600-token cap (truncation check)
    src = "\n\n".join(f"[উৎস {k}]\n{c}" for k, c in enumerate(ctx, 1))
    return [{"role": "system", "content": SYS_RAG},
            {"role": "user", "content": f"তথ্যসূত্র:\n{src}\n\nপ্রশ্ন: {q['text']}\n\nউত্তর:"}]


def call(model, msgs, budget, max_tokens=200):
    if _spent[0] > budget:
        raise RuntimeError("budget reached")
    body = {"model": model, "messages": msgs, "temperature": 0, "max_tokens": max_tokens, "usage": {"include": True}}
    if model.startswith(("qwen/qwen3", "openai/")):        # thinking off (as evaluated); billed reasoning = 0
        body["reasoning"] = {"enabled": False}
    for attempt in range(8):
        _throttle()
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", timeout=90, json=body,
                              headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
            if r.status_code == 200:
                j = r.json()
                with _lock:
                    _spent[0] += float((j.get("usage") or {}).get("cost") or 0)
                return (j["choices"][0]["message"].get("content") or "").strip(), j.get("model"), j.get("provider")
            if r.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            if r.status_code == 429:
                time.sleep(15 * (attempt + 1)); continue
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError("retries exhausted")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--rows", nargs="+", default=["E1", "E2", "E4", "E5"])
    ap.add_argument("--budget", type=float, default=8.0)
    ap.add_argument("--rpm", type=int, default=0, help="max requests per minute (0 = unlimited)")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    _rate["rpm"] = a.rpm
    check_seals()
    tests = {"name_given": load_split("test", final=True),
             "name_free": read_jsonl(ROOT / "questions" / "test_namefree_final.jsonl")}
    need = {q["gold_record_id"] for qs in tests.values() for q in qs}
    ranks = {k: json.loads(p.read_text()) for k, p in RANKINGS.items()}
    for k, qs in tests.items():
        need |= {i for q in qs for i in ranks[k][q["q_id"]]["ids"][:3]}
    recs = {}
    for l in open(ROOT / "records" / "records.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["id"] in need:
            recs[r["id"]] = r
    OUT.mkdir(parents=True, exist_ok=True)
    log = {"date": time.strftime("%Y-%m-%d"), "models": {}, "budget_usd": a.budget}
    for model in a.models:
        for row in a.rows:
            p = OUT / f"{model.replace('/', '__')}__{row}.json"
            done = json.loads(p.read_text()) if p.exists() else {}
            jobs = [(k, q) for k, qs in tests.items() for q in qs if q["q_id"] not in done]

            def work(job):
                k, q = job
                try:
                    return q["q_id"], call(model, messages(row, q, recs, ranks[k][q["q_id"]]["ids"][:3]), a.budget,
                                          600 if row == "E4L" else 200)
                except Exception as e:
                    return q["q_id"], ("[ERROR] " + str(e)[:120], None, None)

            served = set()
            with ThreadPoolExecutor(a.workers) as ex:
                for qid, (ans, mid, prov) in ex.map(work, jobs):
                    if not ans.startswith("[ERROR]"):
                        done[qid] = ans; served.add(f"{mid}@{prov}")
            p.write_text(json.dumps(done, ensure_ascii=False))
            log["models"].setdefault(model, {})[row] = {"n": len(done), "served_by": sorted(served)}
            print(f"{model} {row}: {len(done)} answers  spent so far ${_spent[0]:.3f}", flush=True)
            if _spent[0] > a.budget:
                print("BUDGET REACHED, stopping"); break
    log["spent_usd_this_run"] = round(_spent[0], 4)
    (OUT / f"run_log_{int(time.time())}.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
