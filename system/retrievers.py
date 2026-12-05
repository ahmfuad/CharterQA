"""Retrievers for system/pipeline.py beyond local BM25.

PrecomputedRetriever: rankings computed elsewhere (e.g. the Kaggle GPU dense + reranker + RRF runs) keyed by q_id;
the question text is mapped back to its q_id. Used for evaluation of the full system with the best first stage.
"""
import json
from pathlib import Path

import numpy as np


class PrecomputedRetriever:
    def __init__(self, rankings_path, questions, records, transform="auto"):
        self.rank = json.loads(Path(rankings_path).read_text(encoding="utf-8"))
        # reranker logits can be negative: map them to (0, 1) so relative-margin clarification is meaningful
        sample = [s for v in list(self.rank.values())[:50] for s in v["scores"][:5]]
        top = max(abs(x) for x in sample) if sample else 0
        # score scale: reranker logits (|x| > 1) -> sigmoid; probabilities (top-1 often > 0.1); RRF sums (~1/(60+r))
        self.score_type = "logit" if top > 1 else "prob" if top > 0.1 else "rrf"
        if "ranker_ltr" in str(rankings_path):           # learned-ranker scores (eval/run_ranker.py): use as is
            self.score_type = "ltr"
        self.sigmoid = transform == "sigmoid" or (transform == "auto" and self.score_type == "logit")
        self.qid_of = {q["text"]: q["q_id"] for q in questions}
        self.pos = {r["id"]: i for i, r in enumerate(records)}

    def search(self, queries, k=20):
        tops, scs = [], []
        for text in queries:
            r = self.rank.get(self.qid_of.get(text, ""), {"ids": [], "scores": []})
            sc = [1 / (1 + np.exp(-x)) for x in r["scores"]] if self.sigmoid else r["scores"]
            pairs = [(self.pos[i], s) for i, s in zip(r["ids"], sc) if i in self.pos][:k]
            pairs += [(0, -1e9)] * (k - len(pairs))
            tops.append([p for p, _ in pairs]); scs.append([s for _, s in pairs])
        return np.array(tops), np.array(scs, dtype=float)
