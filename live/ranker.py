"""Live Pillar C ranker: the evaluated full ranker (lexical + office link + BGE-M3 dense + bge-reranker-v2-m3
features, LambdaRank), with the neural features computed through hosted APIs (live/api.py) instead of a GPU.

Feature computation replays kaggle/rerank_v2/run.py exactly:
  pool      = lexical pool (eval/run_retrieval.py FirstStage) U dense top-50 over all cards (BGE-M3 of the `bn` form)
  dense_bn  = cos(BGE-M3(bn), card);   dense_raw likewise with the raw Latin query (Latin-script queries only)
  ce_bn     = bge-reranker-v2-m3(bn, card);   ce_raw likewise (Latin-script only); else *_raw = *_bn
  rounding  as on Kaggle (dense 5 decimals, cross-encoder 4)
Card embeddings: eval/kaggle_out/cpu_dense/cards_bgem3_fp16.npy (same 33,564 cards, same order; checked at load).

Models (live/models/, trained on name-given + name-free dev: a live system cannot know which kind of question it
gets), one per tier, chosen per request by which APIs answer. Dev out-of-fold hit@1, name-given / name-free:
  full           lexical + office + BGE-M3 + bge-reranker   0.915 / 0.426   (split-specific paper models: 0.923 / 0.453)
  lexical_dense  reranker unavailable                       0.906 / 0.367
  lexical        embedding API unavailable                  0.898 / 0.233
"""
import json
import threading
import time
from pathlib import Path

import numpy as np

from eval.run_ranker import neural_matrix
from eval.run_retrieval import FirstStage, load_index, query_forms
from live import api
from system.ranker import LexicalRanker

ROOT = Path(__file__).resolve().parents[1]
DENSE_K = 50
CARDS = ROOT / "eval" / "kaggle_out" / "cpu_dense" / "cards_bgem3_fp16.npy"
MODELS = {t: ROOT / "live" / "models" / f"ranker_{t}_live.txt" for t in ("full", "lexical_dense", "lexical")}
TIER_NAME = {"full": "full (lexical + BGE-M3 + bge-reranker-v2-m3)", "lexical_dense": "lexical + BGE-M3",
             "lexical": "lexical (embedding API unavailable)"}
DENSE_COLS = [0, 1, 7, 8]       # dense_bn, dense_raw, dense_gap, dense_rank in eval.run_ranker.neural_matrix
_TL = threading.local()         # per-request results (the server runs several threads on one ranker)
CPU = threading.Lock()          # FirstStage keeps per-call state (qstats); only these ~0.1 s CPU steps are serialised


def extra_cards(cards):
    """BGE-M3 vectors of the extra records' cards: cached in live/extra/cards_bgem3.npy, else embedded via the API."""
    import hashlib
    path = ROOT / "live" / "extra" / "cards_bgem3.npy"
    key = hashlib.sha1("\n".join(cards).encode()).hexdigest()
    meta = path.with_suffix(".key")
    if path.exists() and meta.exists() and meta.read_text().strip() == key:
        return np.load(path).astype(np.float32)
    E = np.vstack([api.embed(cards[i:i + 16]) for i in range(0, len(cards), 16)]).astype(np.float32)
    try:
        np.save(path, E.astype(np.float16)); meta.write_text(key)
    except OSError:
        pass
    return E


class APIRanker(LexicalRanker):
    """search() as LexicalRanker (positions in ix.recs, scores, last_p_in_scope) plus self.last_info per query.
    last_* are thread-local, so concurrent requests never read each other's results."""
    last_p_in_scope = property(lambda s: getattr(_TL, "p_in", None), lambda s, v: setattr(_TL, "p_in", v))
    last_info = property(lambda s: getattr(_TL, "info", []), lambda s, v: setattr(_TL, "info", v))
    _why = property(lambda s: getattr(_TL, "why", None), lambda s, v: setattr(_TL, "why", v))

    def __init__(self, ix, model, rewriter=None, abstain=None, fs=None):
        self.ix, self.model, self.rewriter, self.abstain = ix, model, rewriter, abstain
        self.fs = fs or FirstStage(ix)
        self.last_p_in_scope, self.last_info = None, []

    @classmethod
    def load(cls, rewriter=None, ix=None, fs=None):
        """Reuses an already built index / first stage (the base pipeline's) to halve start-up time and memory."""
        import pickle
        import lightgbm as lgb
        ix = ix or load_index()
        rk = cls(ix, lgb.Booster(model_file=str(ROOT / "models" / "ranker_lexical.txt")), rewriter,   # frozen fallback
                 pickle.load(open(ROOT / "models" / "abstain.pkl", "rb")), fs)
        # abstention: frozen classifier; threshold re-set by the same rule over name-given + name-free dev
        # (the frozen one was calibrated on name-given only and refused 50% of name-free dev questions)
        rk.abstain = {**rk.abstain, "threshold": json.loads((ROOT / "live" / "models" / "abstain_live.json")
                                                             .read_text())["threshold"]}
        rk.models = {t: lgb.Booster(model_file=str(p)) for t, p in MODELS.items()}
        rk.full = rk.models["full"]
        rk.D = np.load(CARDS).astype(np.float32)
        rk.cards = [rk.ix.card(i, "dense") for i in range(len(rk.ix.recs))]
        if len(rk.ix.recs) > rk.D.shape[0]:              # live-only extra records (live/extra.py) come after the corpus
            rk.D = np.vstack([rk.D, extra_cards(rk.cards[rk.D.shape[0]:])])
        assert rk.D.shape[0] == len(rk.ix.recs), "card embeddings do not match the record index"
        return rk

    def neural(self, f):
        """Kaggle-identical neural features for one query -> (tier, pool, X). Tier drops when an API is down:
        no embedding -> raises (lexical tier); no reranker -> lexical + dense features only."""
        latin = f["latin"]
        Q = api.embed([f["bn"], f["raw"]] if latin else [f["bn"]])
        qb, qr = Q[0], Q[-1]
        dense_top = np.argpartition(-(self.D @ qb), DENSE_K)[:DENSE_K]
        with CPU:
            (pool, X), = self.fs.run([f], extra=[dense_top])
        n = {"pool": pool.tolist(), "dense_bn": np.round(self.D[pool] @ qb, 5).tolist()}
        n["dense_raw"] = np.round(self.D[pool] @ qr, 5).tolist() if latin else n["dense_bn"]
        docs = [self.cards[j] for j in pool]
        try:
            n["ce_bn"] = np.round(api.rerank(f["bn"], docs), 4).tolist()
            n["ce_raw"] = np.round(api.rerank(f["raw"], docs), 4).tolist() if latin else n["ce_bn"]
        except Exception as e:
            self._why = str(e)[:200]
            n["ce_bn"] = n["ce_raw"] = [0.0] * len(pool)
            return "lexical_dense", pool, np.hstack([X, neural_matrix(n, pool)[:, DENSE_COLS]])
        return "full", pool, np.hstack([X, neural_matrix(n, pool)])

    def search(self, queries, k=20, rewrites=None):
        rewrites = {q: (rewrites or {}).get(q) or (self.rewriter(q) if self.rewriter else None) for q in queries}
        with CPU:                                         # API calls (rewrite above, neural below) stay outside
            super().search(queries, k=k, rewrites=rewrites)   # frozen lexical ranker: sets last_p_in_scope (abstention)
        tops, scs, infos = [], [], []
        for qi, q in enumerate(queries):
            t0 = time.time()
            f = query_forms(q, rewrites[q])
            self._why = None
            try:
                tier, pool, X = self.neural(f)
            except Exception as e:                        # no embedding API -> lexical tier on the lexical pool
                self._why = str(e)[:200]
                with CPU:
                    (pool, X), = self.fs.run([f])
                tier = "lexical"
            s = self.models[tier].predict(X)
            o = np.argsort(-s)[:k]
            top, sc = pool[o].tolist(), s[o].tolist()
            top += [top[-1]] * (k - len(top)); sc += [-1e9] * (k - len(sc))
            info = {"ranker": TIER_NAME[tier], "tier": tier, "pool": int(len(pool))}
            if self._why:
                info["degraded"] = self._why
            info["neural_ms"] = round((time.time() - t0) * 1000)
            tops.append(top); scs.append(sc); infos.append(info)
        self.last_info = infos
        return np.array(tops), np.array(scs, dtype=float)
