"""Live Pillar C ranker (CPU): lexical first stage + office linking + learned ranker (eval/run_ranker.py).

    r = LexicalRanker.load()                # deduplicated record index + LambdaRank model
    top, scores = r.search(["Dora union-e namjari korte ki lage?"], k=20)   # positions in r.ix.recs

The model file is chosen by whether an LLM rewriter is plugged in: the ranker trained on rewritten Banglish
(`ranker_lexical.txt`) or on raw text (`ranker_lexical_norw.txt`, the local demo default — no LLM needed).
"""
from pathlib import Path

import numpy as np

from eval.run_retrieval import FirstStage, load_index, query_forms

ROOT = Path(__file__).resolve().parents[1]


class LexicalRanker:
    score_type = "ltr"

    def __init__(self, ix, model, rewriter=None, abstain=None):
        self.ix, self.model, self.rewriter, self.abstain = ix, model, rewriter, abstain
        self.fs = FirstStage(ix)
        self.last_p_in_scope = None

    @classmethod
    def load(cls, rewriter=None):
        import pickle
        import lightgbm as lgb
        sfx = "" if rewriter else "_norw"
        ab = ROOT / "models" / f"abstain{sfx}.pkl"
        return cls(load_index(), lgb.Booster(model_file=str(ROOT / "models" / f"ranker_lexical{sfx}.txt")), rewriter,
                   pickle.load(open(ab, "rb")) if ab.exists() else None)

    def search(self, queries, k=20, rewrites=None):
        forms = [query_forms(q, (rewrites or {}).get(q) or (self.rewriter(q) if self.rewriter else None)) for q in queries]
        tops, scs = [], []
        res = self.fs.run(forms)
        if self.abstain:                                   # P(in scope) from eval/run_abstain.py's classifier
            from eval.run_abstain import feats
            import lightgbm as lgb
            if "ranker" in self.abstain and "_rk" not in self.abstain:      # the ranker the classifier was trained with
                self.abstain["_rk"] = lgb.Booster(model_str=self.abstain["ranker"])
            F = feats(self.abstain.get("_rk", self.model), res, self.fs.qstats, forms, self.ix)
            self.last_p_in_scope = self.abstain["clf"].predict_proba(F)[:, 1].tolist()
        for pool, X in res:
            s = self.model.predict(X)
            o = np.argsort(-s)[:k]
            top, sc = pool[o].tolist(), s[o].tolist()
            top += [top[-1]] * (k - len(top)); sc += [-1e9] * (k - len(sc))
            tops.append(top); scs.append(sc)
        return np.array(tops), np.array(scs, dtype=float)
