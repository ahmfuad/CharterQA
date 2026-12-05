"""Ranker comparison on a dev split (Pillar C, AGENTS.md §6.5/§6.6), all on the same candidate pools.

Rows:  bge_reranker      pool sorted by the bge-reranker-v2-m3 cross-encoder (Banglish: max of rewrite / raw query)
       bge_m3_dense      pool sorted by BGE-M3 cosine
       ltr_lexical       LambdaRank over lexical + romanized + office-link features
       ltr_full          LambdaRank over lexical + office + dense + cross-encoder features
LTR rows are out-of-fold (5-fold CV grouped by gold office); single-signal rows need no training.
Scoring at the deduplicated record level (matcher/index.py). Saves per-config rankings (q_id -> ids, scores) for
eval/run_system.py --rankings, and a final model trained on the whole split to models/.

Usage: python3 -m eval.run_ranker --split dev [--neural eval/kaggle_out/rerank_v2/neural_dev.json]
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from eval.data import ROOT, load_split
from eval.metrics import summarize
from eval.run_retrieval import CACHE, FEATS, FirstStage, load_index
from matcher import ltr

NEURAL_FEATS = ["dense_bn", "dense_raw", "ce_bn", "ce_raw", "ce_max", "ce_gap", "ce_rank", "dense_gap", "dense_rank"]
MODELS = ROOT / "models"


def neural_matrix(n, pool):
    """Per-candidate neural features aligned to `pool` (lexical pool order) from the Kaggle output entry `n`."""
    pos = {j: k for k, j in enumerate(n["pool"])}
    take = lambda key: np.array([n[key][pos[j]] for j in pool], dtype=np.float32)
    db, dr, cb, cr = take("dense_bn"), take("dense_raw"), take("ce_bn"), take("ce_raw")
    cm = np.maximum(cb, cr)
    rank = lambda v: np.argsort(np.argsort(-v)).astype(np.float32)
    return np.stack([db, dr, cb, cr, cm, cm - cm.max(), 1 / (1 + rank(cm)), db - db.max(), 1 / (1 + rank(db))], 1)


def build(split, neural_path, ix, tag=""):
    D = pickle.load(open(CACHE / f"pool_{split}{'_' + tag if tag else ''}.pkl", "rb"))
    qids, forms = D["q_ids"], D["forms"]
    if not neural_path:
        return qids, D["pools"], FEATS
    N = json.loads(Path(neural_path).read_text())
    pools = FirstStage(ix).run(forms, extra=[N[q]["pool"] for q in qids])   # lexical features for the merged pool
    res = []
    for q, (p, X) in zip(qids, pools):
        scored = set(N[q]["pool"])
        m = np.array([j in scored for j in p])                              # all True: same deterministic pool
        res.append((p[m], np.hstack([X[m], neural_matrix(N[q], p[m])])))
    return qids, res, FEATS + NEURAL_FEATS


def metrics(ranked, gold, regs):
    r1 = np.array([float(r[0][0] == g) for r, g in zip(ranked, gold)])
    r3 = np.array([float(g in r[0][:3]) for r, g in zip(ranked, gold)])
    rr = np.array([1 / (1 + list(r[0]).index(g)) if g in r[0] else 0.0 for r, g in zip(ranked, gold)])
    s = {"overall": summarize({"hit@1": r1, "hit@3": r3, "mrr": rr})}
    s["by_register"] = {g: summarize({"hit@1": r1[regs == g], "hit@3": r3[regs == g]}) for g in sorted(set(regs))}
    return s


def single_signal(pools, col):
    out = []
    for p, x in pools:
        o = np.argsort(-x[:, col], kind="stable")
        out.append((p[o], x[o, col]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--neural", default=None)
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--tag", default="", help="pool variant (eval/run_retrieval.py --tag)")
    a = ap.parse_args()
    ix = load_index()
    qs = {q["q_id"]: q for q in load_split(a.split)}
    qids, pools, feats = build(a.split, a.neural, ix, a.tag)
    gold = [ix.pos[ix.rep[qs[q]["gold_record_id"]]] for q in qids]
    groups = [ix.host[g] for g in gold]
    regs = np.array([qs[q]["register"] for q in qids])
    print(f"{a.split}: n={len(qids)}  pool {np.mean([len(p) for p, _ in pools]):.0f}  "
          f"pool recall {np.mean([g in p for (p, _), g in zip(pools, gold)]):.3f}")
    configs = {}
    if "ce_max" in feats:
        configs["bge_reranker"] = single_signal(pools, feats.index("ce_max"))
        configs["bge_m3_dense"] = single_signal(pools, feats.index("dense_bn"))
    lex = [(p, x[:, :len(FEATS)]) for p, x in pools]
    configs["ltr_lexical"] = ltr.cross_val(lex, gold, groups)
    if "ce_max" in feats:
        configs["ltr_full"] = ltr.cross_val(pools, gold, groups)
    report = {}
    tag = f"{a.split}" + (f"-{a.tag}" if a.tag else "")
    for name, ranked in configs.items():
        s = metrics(ranked, gold, regs)
        report[name] = s
        o = s["overall"]
        print(f"  {name:14s} hit@1 {o['hit@1']['mean']:.3f} [{o['hit@1']['ci95'][0]:.3f},{o['hit@1']['ci95'][1]:.3f}]"
              f"  hit@3 {o['hit@3']['mean']:.3f}  mrr {o['mrr']['mean']:.3f}  |  "
              + "  ".join(f"{g} {v['hit@1']['mean']:.3f}" for g, v in s["by_register"].items()))
        out = ROOT / "eval" / "results" / f"ranker_{name}-{tag}"
        out.mkdir(parents=True, exist_ok=True)
        rk = {q: {"ids": [ix.recs[j]["id"] for j in r[0][:50]], "scores": [round(float(v), 5) for v in r[1][:50]]}
              for q, r in zip(qids, ranked)}
        (out / "rankings.json").write_text(json.dumps(rk, ensure_ascii=False))
        (out / "summary.json").write_text(json.dumps({"config": name, "features": feats if "ltr" in name else None,
                                                       "cv": "5-fold GroupKFold by gold office" if "ltr" in name else None,
                                                       **s}, ensure_ascii=False, indent=1))
    if a.save_model:
        MODELS.mkdir(exist_ok=True)
        sfx = (f"_{a.tag}" if a.tag else "") + ("" if a.split == "dev" else "_" + a.split.removeprefix("dev_"))
        ltr.train(lex, gold).save_model(str(MODELS / f"ranker_lexical{sfx}.txt"))
        if "ce_max" in feats:
            ltr.train(pools, gold).save_model(str(MODELS / f"ranker_full{sfx}.txt"))
        (MODELS / "ranker_features.json").write_text(json.dumps({"lexical": FEATS, "full": feats}, indent=1))
        print("models saved to", MODELS)


if __name__ == "__main__":
    main()
