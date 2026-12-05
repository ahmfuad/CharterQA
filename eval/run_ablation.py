"""Component ablation of the Pillar C ranker on the sealed TEST sets (AGENTS.md §6.6 views 1 and 2).

Every row is a LambdaRank model trained on DEV ONLY with the frozen hyper-parameters (matcher/ltr.py), exactly as the
frozen system was (name-given: trained on dev 1,311; name-free: trained on dev_namefree 894), then applied once to
test. Candidate pools are held fixed (the evaluated pool: lexical U dense top-50), so rows differ only in the
signals the ranker sees. No API calls; neural scores are the evaluated Kaggle ones.

  rewrite      input: Latin-script questions use the Qwen3.5-9B rewrite (else the raw text, for lexical, dense
               and cross-encoder features alike)
  name / svc / full   Bangla lexical views (office+service name, service name, full record text)
  romanized    phonetic-key views of office+name and name (Banglish / English spellings)
  office       office linking (gazetteer score of the question against every office)
  dense        BGE-M3 cosine (rewrite and raw)          cross-encoder  bge-reranker-v2-m3 (rewrite and raw)

Usage: python3 -m eval.run_ablation        -> eval/results/ablation-test/{summary.json, table.md}
"""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

from eval.data import ROOT, load_split, read_jsonl
from eval.metrics import summarize
from eval.run_ranker import neural_matrix
from eval.run_retrieval import CACHE, FEATS, FirstStage, load_index, query_forms
from matcher import ltr

KOUT = ROOT / "eval" / "kaggle_out"
L = len(FEATS)
G = {"name": [0, 1], "full": [2, 3], "romanized": [4, 5, 8, 9], "svc": [6, 7], "office": [10, 11, 12, 13],
     "dense": [L + 0, L + 1, L + 7, L + 8], "cross_encoder": [L + 2, L + 3, L + 4, L + 5, L + 6]}
ALL = sorted(c for v in G.values() for c in v)
LADDER = [("Bangla lexical (name, service, full text)", ["name", "svc", "full"]), ("+ romanized views", ["romanized"]),
          ("+ office linking", ["office"]), ("+ BGE-M3 dense", ["dense"]), ("+ bge-reranker cross-encoder", ["cross_encoder"])]
LOO = ["romanized", "office", "dense", "cross_encoder", "name", "svc", "full"]
SEALS = {"questions/test.jsonl": "questions/SEALED.sha256",
         "questions/test_namefree_final.jsonl": "questions/SEALED_namefree_final.sha256"}


def check_seals():
    for f, s in SEALS.items():
        want = (ROOT / s).read_text().split()[0]
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == want, f"{f} does not match its seal"


def pools(qids, forms, N, fs, rewrite=True):
    """(pool, X[23]) per question on the evaluated candidate pool; rewrite=False swaps every rewrite-derived signal
    for the raw-text one (Latin-script questions only)."""
    if not rewrite:
        forms = [query_forms(f["raw"]) for f in forms]
    res = fs.run(forms, extra=[N[q]["pool"] for q in qids])
    out = []
    for q, (p, X) in zip(qids, res):
        n = N[q]
        if not rewrite:
            n = {**n, "dense_bn": n["dense_raw"], "ce_bn": n["ce_raw"]}
        keep = np.isin(p, n["pool"])
        out.append((p[keep], np.hstack([X[keep], neural_matrix(n, p[keep])])))
    return out


def scores(ranked, gold, mask=None):
    r = [(x, g) for x, g, m in zip(ranked, gold, mask if mask is not None else [True] * len(gold)) if m]
    if not r:
        return None
    h1 = np.array([float(x[0][0] == g) for x, g in r])
    h3 = np.array([float(g in x[0][:3]) for x, g in r])
    rr = np.array([1 / (1 + list(x[0]).index(g)) if g in x[0] else 0.0 for x, g in r])
    s = summarize({"hit@1": h1, "hit@3": h3, "mrr": rr})
    s["n"] = len(r)
    return s


def main():
    check_seals()
    ix = load_index()
    fs = FirstStage(ix)
    targets = {
        "name_given": dict(train="dev", neural_train=KOUT / "rerank_v2" / "neural_dev.json",
                           test=load_split("test", final=True), neural_test=KOUT / "rerank_test" / "neural_test.json",
                           pool_test="test"),
        "name_free": dict(train="dev_namefree", neural_train=KOUT / "rerank_v2" / "neural_dev_namefree.json",
                          test=read_jsonl(ROOT / "questions" / "test_namefree_final.jsonl"),
                          neural_test=KOUT / "rerank_test" / "neural_test_namefree.json", pool_test="test_namefree")}
    report = {}
    for tname, t in targets.items():
        dq = {q["q_id"]: q for q in load_split(t["train"])}
        Dtr = pickle.load(open(CACHE / f"pool_{t['train']}.pkl", "rb"))
        Ntr = json.loads(Path(t["neural_train"]).read_text())
        Dte = pickle.load(open(CACHE / f"pool_{t['pool_test']}.pkl", "rb"))
        fte = dict(zip(Dte["q_ids"], Dte["forms"]))
        tq = t["test"]
        tqids = [q["q_id"] for q in tq]
        Nte = json.loads(Path(t["neural_test"]).read_text())
        gtr = [ix.pos[ix.rep[dq[q]["gold_record_id"]]] for q in Dtr["q_ids"]]
        gte = [ix.pos[ix.rep[q["gold_record_id"]]] for q in tq]
        groups = [ix.host[g] for g in gtr]
        P = {rw: (pools(Dtr["q_ids"], Dtr["forms"], Ntr, fs, rw), pools(tqids, [fte[q] for q in tqids], Nte, fs, rw))
             for rw in (True, False)}
        masks = {"all": None}
        if tname == "name_free":
            masks.update({s: [q["subset"] == s for q in tq] for s in ("name_free", "name_mentioned")})
            masks["location_missing"] = ["location_missing" in q["tags"] for q in tq]
        for reg in sorted({q["register"] for q in tq}):
            masks[f"register:{reg}"] = [q["register"] == reg for q in tq]
        masks["latin_script"] = [fte[q]["latin"] for q in tqids]

        def run(cols, rw=True):
            tr, te = P[rw]
            m = ltr.train([(p, x[:, cols]) for p, x in tr], gtr)
            ranked = ltr.rank(m, [(p, x[:, cols]) for p, x in te])
            return {k: scores(ranked, gte, v) for k, v in masks.items()}

        rows = {"full system": run(ALL)}
        rows["- rewrite (raw text for Latin-script questions)"] = run(ALL, rw=False)
        for g in LOO:
            rows[f"- {g}"] = run([c for c in ALL if c not in G[g]])
        ladder, cols = {}, []
        for name, gs in LADDER:
            cols = cols + [c for g in gs for c in G[g]]
            ladder[name] = run(sorted(cols))
        ladder["+ bge-reranker cross-encoder"] = rows["full system"]       # identical model (same columns)
        rows["- rewrite (raw text for Latin-script questions)"]["note"] = "candidate pool held fixed"
        report[tname] = {"n_test": len(tq), "n_train": len(gtr), "pool_recall": float(np.mean([g in p for (p, _), g in zip(P[True][1], gte)])),
                         "leave_one_out": rows, "ladder": ladder}
        print(tname, "done", flush=True)
    out = ROOT / "eval" / "results" / "ablation-test"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=1))
    md = []
    for tname, r in report.items():
        md.append(f"\n## {tname} test (n={r['n_test']}; ranker trained on {r['n_train']} dev questions; pool recall {r['pool_recall']:.3f})\n")
        cols = [k for k in r["leave_one_out"]["full system"] if r["leave_one_out"]["full system"][k]]
        md.append("| row | " + " | ".join(f"{c} hit@1" for c in cols) + " |")
        md.append("|---" * (len(cols) + 1) + "|")
        for part in ("ladder", "leave_one_out"):
            for name, s in r[part].items():
                md.append(f"| {part}: {name} | " + " | ".join(
                    f"{s[c]['hit@1']['mean']:.3f}" if s.get(c) else "-" for c in cols) + " |")
    (out / "table.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
