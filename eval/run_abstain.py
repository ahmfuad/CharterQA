"""Abstention (AGENTS.md §6.8) with out-of-scope questions constructed from dev — no new data, no LLM.

  oos_office   the gold office is removed from the index: the question names an office the corpus does not cover
  oos_service  every instance of the gold canonical service is removed: the service is not covered anywhere
Folds are grouped by gold office. In each fold the ranker (lexical LTR) is trained on in-scope training questions;
held-out in-scope and out-of-scope questions are scored; an abstain classifier (gradient boosting on the ranker's top-1 score,
top-1/top-2 gap, raw lexical / office-link maxima and query-coverage of the top-1 record) is trained on the training fold's in-scope +
out-of-scope questions. Reported: AUROC, and out-of-scope recall at the threshold keeping >= COVERAGE of in-scope
questions answered (chosen out-of-fold). Usage: python3 -m eval.run_abstain [--rewrites FILE] [--tag norw]
"""
import argparse
import json
import pickle
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from eval.data import ROOT, load_split
from eval.run_retrieval import CACHE, FirstStage, load_index
from matcher import ltr

COVERAGE = 0.97


def _grams(w, n=3):
    w = f"_{w}_"
    return {w[i:i + n] for i in range(max(len(w) - n + 1, 1))}


def coverage(ix, j, form):
    """What part of the question does the top-1 record NOT explain? Content words of the query (question words
    removed) whose char-3-grams are mostly absent from the record's office + name card (Bangla), and the same on
    the romanized card for Latin-script queries. An uncovered place / service name is the out-of-scope signal."""
    from matcher.normalize import words
    from matcher.translit import phonetic_key
    from system.reader import QWORDS
    card = set().union(*[_grams(w) for w in words(ix.card(j, "full"))[:400]] or [set()])
    rom = set().union(*[_grams(w) for w in ix.card(j, "rom").split()] or [set()])
    qw = [w for w in words(form["bn"]) if w not in QWORDS and len(w) > 2]
    kw = [w for w in phonetic_key(form["raw"]).split() if len(w) > 2]
    miss = lambda ws, c: [w for w in ws if len(_grams(w) & c) / len(_grams(w)) < 0.5]
    mb, mr = miss(qw, card), miss(kw, rom)
    return [len(mb), len(mb) / max(len(qw), 1), len(mr), len(mr) / max(len(kw), 1), float(form["latin"])]


def feats(model, pools, qstats, forms=None, ix=None):
    out = []
    for k, ((p, x), st) in enumerate(zip(pools, qstats)):
        sc = model.predict(x)
        o = np.argsort(-sc)
        s = sc[o]
        row = [s[0], s[0] - (s[1] if len(s) > 1 else s[0] - 5), *np.log1p(st)]
        if forms is not None:
            row += coverage(ix, p[o[0]], forms[k])
        out.append(row)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    ix = load_index()
    qs = {q["q_id"]: q for q in load_split("dev")}
    D = pickle.load(open(CACHE / f"pool_dev{'_' + a.tag if a.tag else ''}.pkl", "rb"))
    qids, forms = D["q_ids"], D["forms"]
    smap = json.loads((ROOT / "records" / "service_map.json").read_text(encoding="utf-8"))
    gold = [ix.pos[ix.rep[qs[q]["gold_record_id"]]] for q in qids]
    ghost = [ix.rec_host[g] for g in gold]
    by_host, by_svc = defaultdict(list), defaultdict(list)
    for j, r in enumerate(ix.recs):
        by_host[ix.rec_host[j]].append(j)
        by_svc[smap.get(r["id"], "rec:" + r["id"])].append(j)
    gsvc = [smap.get(ix.recs[g]["id"], "rec:" + ix.recs[g]["id"]) for g in gold]
    fs = FirstStage(ix)
    sets = {"in": fs.run(forms)}
    st = {"in": fs.qstats}
    sets["oos_office"] = fs.run(forms, exclude=[set(by_host[h]) for h in ghost]); st["oos_office"] = fs.qstats
    sets["oos_service"] = fs.run(forms, exclude=[set(by_svc[s]) for s in gsvc]); st["oos_service"] = fs.qstats
    groups = [ix.host[g] for g in gold]
    n = len(qids)
    F = {k: np.zeros((n, 2 + len(st["in"][0]) + 5)) for k in sets}
    P = {k: np.zeros(n) for k in sets}
    for tr, te in GroupKFold(n_splits=5).split(np.zeros(n), groups=groups):
        m = ltr.train([sets["in"][i] for i in tr], [gold[i] for i in tr])
        ftr = {k: feats(m, [sets[k][i] for i in tr], [st[k][i] for i in tr], [forms[i] for i in tr], ix) for k in sets}
        for k in sets:
            F[k][te] = feats(m, [sets[k][i] for i in te], [st[k][i] for i in te], [forms[i] for i in te], ix)
        X = np.vstack([ftr["in"], ftr["oos_office"], ftr["oos_service"]])
        y = np.r_[np.ones(len(tr)), np.zeros(2 * len(tr))]
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced").fit(X, y)
        for k in sets:
            P[k][te] = clf.predict_proba(F[k][te])[:, 1]
    thr = np.quantile(P["in"], 1 - COVERAGE)
    rep = {"coverage_target": COVERAGE, "threshold_oof": float(thr)}
    for k in ("oos_office", "oos_service"):
        y = np.r_[np.ones(n), np.zeros(n)]
        rep[k] = {"auroc": round(roc_auc_score(y, np.r_[P["in"], P[k]]), 4),
                  "auroc_top1_score_only": round(roc_auc_score(y, np.r_[F["in"][:, 0], F[k][:, 0]]), 4),
                  "oos_recall_at_threshold": round(float(np.mean(P[k] < thr)), 4),
                  "in_scope_answered": round(float(np.mean(P["in"] >= thr)), 4)}
        print(k, rep[k])
    rep["operating_points"] = []                      # coverage of in-scope vs out-of-scope recall (OOF)
    for cov in (0.99, 0.98, 0.97, 0.95, 0.90, 0.85):
        t = np.quantile(P["in"], 1 - cov)
        rep["operating_points"].append({"in_scope_answered": cov, "oos_office_abstained": round(float(np.mean(P["oos_office"] < t)), 3),
                                        "oos_service_abstained": round(float(np.mean(P["oos_service"] < t)), 3)})
    print(rep["operating_points"])
    out = ROOT / "eval" / "results" / f"abstain-dev{'-' + a.tag if a.tag else ''}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(rep, indent=1))
    json.dump({q: float(p) for q, p in zip(qids, P["in"])}, open(out / "p_in_scope_oof.json", "w"))
    if a.save:
        m = ltr.train(sets["in"], gold)
        from sklearn.ensemble import HistGradientBoostingClassifier
        X = np.vstack([feats(m, sets[k], st[k], forms, ix) for k in ("in", "oos_office", "oos_service")])
        y = np.r_[np.ones(n), np.zeros(2 * n)]
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced").fit(X, y)
        thr_all = float(np.quantile(clf.predict_proba(X[:n])[:, 1], 1 - COVERAGE))
        pickle.dump({"clf": clf, "threshold": float(thr), "threshold_insample": thr_all, "ranker": m.model_to_string()},
                    open(ROOT / "models" / f"abstain{'_' + a.tag if a.tag else ''}.pkl", "wb"))
        print("saved abstain model; OOF threshold", round(float(thr), 4))


if __name__ == "__main__":
    main()
