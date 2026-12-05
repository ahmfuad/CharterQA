"""Standard retrieval baselines vs the CharterQA ranker on the sealed TEST sets (hoBIT-style retrieval table).

Every system ranks the same deduplicated record index (eval.run_retrieval.load_index) for the same query form the
evaluated system uses (Latin-script questions: the evaluated Qwen3.5-9B rewrite; else the raw text). Nothing is
trained or tuned here.
  BM25 (words, full record)        FirstStage "full_w" view over the whole corpus
  BM25 (char n-grams, office+name) FirstStage "name_c" view over the whole corpus
  Dense (BGE-M3)                   cosine to the precomputed card embeddings (eval/kaggle_out/cpu_dense, the evaluated
                                   cards); query embedded with the same BGE-M3 checkpoint through the hosted API
  Hybrid (BM25 + dense, RRF k=60)  as in hoBIT
  Cross-encoder (our candidates)   evaluated bge-reranker-v2-m3 scores over the evaluated candidate pool
  CharterQA ranker                 the frozen test rankings of the evaluated LambdaRank model
Metrics: MRR, R@1/5/10/50 of the gold record (95% bootstrap CIs). Usage: python3 -m eval.run_retrieval_baselines
"""
import json
import pickle

import numpy as np

from eval.data import ROOT, load_split, read_jsonl
from eval.metrics import summarize
from eval.run_ablation import check_seals
from eval.run_retrieval import CACHE, FirstStage, load_index

K = (1, 5, 10, 50)
CARDS = ROOT / "eval/kaggle_out/cpu_dense/cards_bgem3_fp16.npy"


def metrics(ranks, mask=None):
    """ranks: 1-based rank of the gold record per question (None = not ranked)."""
    r = [x for x, m in zip(ranks, mask if mask is not None else [True] * len(ranks)) if m]
    per = {"mrr": np.array([1 / x if x else 0.0 for x in r])}
    for k in K:
        per[f"R@{k}"] = np.array([float(bool(x) and x <= k) for x in r])
    s = summarize(per)
    s["n"] = len(r)
    return s


def rank_of(order, g):
    hit = np.where(order == g)[0]
    return int(hit[0]) + 1 if len(hit) else None


def main():
    check_seals()
    from live import api                                    # hosted BGE-M3 (same checkpoint as the cards)
    ix = load_index()
    fs = FirstStage(ix)
    D = np.load(CARDS).astype(np.float32)
    assert D.shape[0] == len(ix.recs)
    sets = {"name_given": (load_split("test", final=True), "test", "ranker_final-test",
                           ROOT / "eval/kaggle_out/rerank_test/neural_test.json"),
            "name_free": (read_jsonl(ROOT / "questions/test_namefree_final.jsonl"), "test_namefree",
                          "ranker_final_namefree-test_namefree", ROOT / "eval/kaggle_out/rerank_test/neural_test_namefree.json")}
    report = {}
    for name, (tq, pool_name, rk_dir, neural) in sets.items():
        Dte = pickle.load(open(CACHE / f"pool_{pool_name}.pkl", "rb"))
        forms = dict(zip(Dte["q_ids"], Dte["forms"]))
        N = json.loads(neural.read_text())
        R = json.loads((ROOT / "eval/results" / rk_dir / "rankings.json").read_text())
        qids = [q["q_id"] for q in tq]
        gold = [ix.pos[ix.rep[q["gold_record_id"]]] for q in tq]
        F = [forms[q] for q in qids]
        Q = api.embed([f["bn"] for f in F])                  # one BGE-M3 vector per question (cached per text)
        ranks = {k: [] for k in ("BM25 (words, full record)", "BM25 (char n-grams, office + name)", "Dense (BGE-M3)",
                                 "Hybrid (BM25 + dense, RRF)", "Cross-encoder (our candidates)", "CharterQA ranker")}
        for i, (q, f, g) in enumerate(zip(qids, F, gold)):
            sw = fs._scores(fs.models["full_w"], [f["bn"]])[0]
            sc = fs._scores(fs.models["name_c"], [f["bn"]])[0]
            sd = D @ Q[i]
            ow, oc, od = np.argsort(-sw, kind="stable"), np.argsort(-sc, kind="stable"), np.argsort(-sd, kind="stable")
            ranks["BM25 (words, full record)"].append(rank_of(ow, g) if sw[g] > 0 else None)
            ranks["BM25 (char n-grams, office + name)"].append(rank_of(oc, g) if sc[g] > 0 else None)
            ranks["Dense (BGE-M3)"].append(rank_of(od, g))
            rrf = np.zeros(len(sd))
            for o in (ow[:1000], od[:1000]):
                rrf[o] += 1.0 / (60 + np.arange(1, len(o) + 1))
            ranks["Hybrid (BM25 + dense, RRF)"].append(rank_of(np.argsort(-rrf, kind="stable"), g) if rrf[g] > 0 else None)
            n = N[q]
            pool = np.array(n["pool"])
            ce = np.maximum(n["ce_bn"], n["ce_raw"])
            ranks["Cross-encoder (our candidates)"].append(rank_of(pool[np.argsort(-ce, kind="stable")], g))
            ranked = np.array([ix.pos[ix.rep[x]] for x in R[q]["ids"]])
            ranks["CharterQA ranker"].append(rank_of(ranked, g))
        masks = {"all": None}
        if name == "name_free":
            masks["strict"] = [q["subset"] == "name_free" for q in tq]
        report[name] = {sysname: {m: metrics(r, v) for m, v in masks.items()} for sysname, r in ranks.items()}
        for sysname, v in report[name].items():
            a = v["all"]
            print(f"{name:10s} {sysname:36s} MRR {a['mrr']['mean']:.3f}  " +
                  "  ".join(f"R@{k} {a[f'R@{k}']['mean']:.3f}" for k in K), flush=True)
    out = ROOT / "eval/results/retrieval-baselines-test"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
