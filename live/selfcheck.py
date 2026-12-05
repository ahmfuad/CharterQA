"""Does the live (API) system compute what was evaluated?  Dev questions only (invariant 8).

  python3 -m live.selfcheck                 # offline: prompt identity + replay of the Kaggle dev features through the
                                            #          live code path (APIs mocked with the evaluated numbers)
  python3 -m live.selfcheck --live 100      # fidelity: real API calls on 100 dev questions vs the evaluated features
                                            #           (needs OPENROUTER_API_KEY, SILICONFLOW_API_KEY)
Writes eval/results/live_fidelity-dev/summary.json (live mode).
"""
import argparse
import ast
import json
import random
import time
from pathlib import Path

import numpy as np

from eval.data import ROOT, load_split
from eval.run_ranker import neural_matrix
from eval.run_retrieval import query_forms
from live import api
from live.ranker import APIRanker
from live.rewrite import REWRITE_SHOTS, REWRITE_SYS

KIN = ROOT / "kaggle" / "rerank_input"
KOUT = ROOT / "eval" / "kaggle_out"


def check_prompt():
    tree = ast.parse((ROOT / "kaggle" / "rewrite_test" / "run.py").read_text(encoding="utf-8"))
    lit = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
           for t in n.targets if isinstance(t, ast.Name) and t.id in ("REWRITE_SYS", "REWRITE_SHOTS")}
    assert lit["REWRITE_SYS"] == REWRITE_SYS and [tuple(x) for x in lit["REWRITE_SHOTS"]] == REWRITE_SHOTS
    print("rewrite prompt identical to the evaluated one: ok")


def load(split="dev"):
    qs = [json.loads(l) for l in open(KIN / f"queries_{split}.jsonl", encoding="utf-8")]
    N = json.loads((KOUT / "rerank_v2" / f"neural_{split}.json").read_text())
    ref = {f: np.load(KOUT / "cpu_dense" / f"q_st_{split}_{f}.npy").astype(np.float32) for f in ("bn", "raw")}
    return qs, N, ref


def reference_top1(rk, q, n):
    """Top-1 of the live model on the evaluated (Kaggle) features."""
    f = query_forms(q["raw"], q["bn"] if q["latin"] else None)
    (p, X), = rk.fs.run([f], extra=[n["pool"]])
    return int(p[np.argmax(rk.full.predict(np.hstack([X, neural_matrix(n, p)])))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", type=int, default=0, help="number of dev questions to send to the APIs")
    ap.add_argument("--replay", type=int, default=200)
    a = ap.parse_args()
    check_prompt()
    qs, N, ref = load()
    gold = {q["q_id"]: q["gold_record_id"] for q in load_split("dev")}
    rewrite = {q["raw"]: q["bn"] for q in qs if q["latin"]}
    rk = APIRanker.load(rewriter=lambda t: rewrite.get(t))
    gold_pos = lambda qid: rk.ix.pos[rk.ix.rep[gold[qid]]]
    rng = random.Random(13)

    if not a.live:                                       # offline replay with the evaluated numbers
        sample = rng.sample(range(len(qs)), a.replay)
        emb = {}
        for i in sample:
            emb[qs[i]["bn"]], emb[qs[i]["raw"]] = ref["bn"][i], ref["raw"][i]
        ce = {}
        for i in sample:
            q, n = qs[i], N[qs[i]["q_id"]]
            for j, b, r in zip(n["pool"], n["ce_bn"], n["ce_raw"]):
                ce[(q["bn"], rk.cards[j])], ce[(q["raw"], rk.cards[j])] = b, r
        api.embed = lambda texts: np.stack([emb[t] for t in texts])
        api.rerank = lambda query, docs: [ce.get((query, d), 0.0) for d in docs]   # absent = outside the evaluated pool
        same_pool = agree = 0
        for i in sample:
            q, n = qs[i], N[qs[i]["q_id"]]
            tier, pool, _ = rk.neural(query_forms(q["raw"], q["bn"] if q["latin"] else None))
            assert tier == "full"
            same_pool += set(pool.tolist()) == set(n["pool"])
            top, _ = rk.search([q["raw"]], k=1)
            agree += int(top[0][0]) == reference_top1(rk, q, n)
            assert rk.last_info[0]["ranker"].startswith("full"), rk.last_info
        print(f"replay on {len(sample)} dev questions: identical candidate pool {same_pool}/{len(sample)}, "
              f"same top-1 as on the evaluated features {agree}/{len(sample)}")
        return

    from live.rewrite import _rewrite
    sample = rng.sample(range(len(qs)), a.live)
    rows, lat = [], []
    for i in sample:
        q, n = qs[i], N[qs[i]["q_id"]]
        t0 = time.time()
        rw = _rewrite(q["raw"]) if q["latin"] else None
        live_rk = APIRanker(rk.ix, rk.model, lambda t, rw=rw: rw, rk.abstain, rk.fs)
        live_rk.full, live_rk.D, live_rk.cards = rk.full, rk.D, rk.cards
        top, _ = live_rk.search([q["raw"]], k=1)
        lat.append(time.time() - t0)
        e = api.embed([q["bn"]])[0]                       # embedding fidelity on the evaluated `bn` text
        docs = [rk.cards[j] for j in n["pool"][:20]]
        ce = np.array(api.rerank(q["bn"], docs))
        rows.append({"q_id": q["q_id"], "latin": q["latin"], "rewrite_identical": (rw == q["bn"]) if q["latin"] else None,
                     "emb_cos": float(e @ ref["bn"][i]), "ce_abs_diff": float(np.abs(ce - np.array(n["ce_bn"][:20])).mean()),
                     "ranker": live_rk.last_info[0]["ranker"],
                     "top1_live": int(top[0][0]), "top1_eval": reference_top1(rk, q, n), "gold": gold_pos(q["q_id"])})
        print(f"{len(rows)}/{len(sample)}  {lat[-1]:.1f}s  cos {rows[-1]['emb_cos']:.4f}  "
              f"ce|d| {rows[-1]['ce_abs_diff']:.4f}  same top-1 {rows[-1]['top1_live'] == rows[-1]['top1_eval']}", flush=True)
    m = lambda k: float(np.mean([r[k] for r in rows if r[k] is not None]))
    lw = [r for r in rows if r["latin"]]
    s = {"n": len(rows), "split": "dev (name-given)", "date": time.strftime("%Y-%m-%d"),
         "models": {"llm": api.LLM, "embedder": api.EMBEDDER, "reranker": api.RERANKER},
         "embedding_cosine_vs_eval_mean": m("emb_cos"), "embedding_cosine_min": min(r["emb_cos"] for r in rows),
         "reranker_abs_diff_mean": m("ce_abs_diff"),
         "rewrite_identical_rate": float(np.mean([r["rewrite_identical"] for r in lw])) if lw else None, "n_latin": len(lw),
         "same_top1_as_evaluated": float(np.mean([r["top1_live"] == r["top1_eval"] for r in rows])),
         "hit1_live": float(np.mean([r["top1_live"] == r["gold"] for r in rows])),
         "hit1_evaluated_features": float(np.mean([r["top1_eval"] == r["gold"] for r in rows])),
         "fallbacks": sum(not r["ranker"].startswith("full") for r in rows),
         "latency_s_p50": float(np.percentile(lat, 50)), "latency_s_p95": float(np.percentile(lat, 95)),
         "note": "hit@1 here is in-sample for the live ranker (trained on all dev); use it only to compare live vs "
                 "evaluated features, not as a result."}
    out = ROOT / "eval" / "results" / "live_fidelity-dev"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    (out / "per_question.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
