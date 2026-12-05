"""First stage + candidate pool + lexical features over the deduplicated record store (Pillar C, §6.5/§6.6).

For every question: score all unique records with several lexical views, link the question to offices with the
office gazetteer, and build a candidate pool = union of each view's global top-K and the top records inside the
top linked offices (office-scoped retrieval). Per (question, candidate) lexical features are saved, so the
neural stages (dense, cross-encoder, run on Kaggle) and the learned ranker only see the pool.

Scoring: a prediction is correct if it is the gold record's deduplication representative (matcher/index.py).
Usage: python3 -m eval.run_retrieval --split dev [--rewrites FILE]
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from eval.data import ROOT, load_split, read_jsonl
from matcher.bm25 import BM25
from matcher.index import RecordIndex
from matcher.translit import phonetic_key
from system.rewrite import needs_rewrite

CACHE = ROOT / "eval" / "cache"
VIEWS = {  # name: (tokenizer, card view, query form)
    "name_c": ("char", "name", "bn"),
    "full_w": ("word", "full", "bn"),
    "rom_c": ("char", "rom", "key"),
    "svc_c": ("char", "service", "bn"),
    "romsvc_c": ("char", "rom_service", "key"),
}
FEATS = [f"{v}_{s}" for v in VIEWS for s in ("norm", "rrf")] + ["off_bn", "off_rom", "off_top1", "in_office_rank_rrf"]


def load_index():
    recs = [r for r in read_jsonl(ROOT / "records" / "records.jsonl") if r["is_current"]]
    return RecordIndex(recs)


def query_forms(text, rewrite=None):
    latin = needs_rewrite(text)
    bn = (rewrite if latin else None) or text
    return {"raw": text, "bn": bn, "key": phonetic_key(text), "latin": latin}


class FirstStage:
    """Lexical first stage. Used offline (eval) and online (system/pipeline.py)."""

    def __init__(self, ix: RecordIndex):
        self.ix = ix
        self.models = {n: BM25(tokenizer=t).fit(ix.cards(v)) for n, (t, v, _) in VIEWS.items()}
        self.off_bn = BM25(tokenizer="char").fit(ix.office_bn)
        self.off_rom = BM25(tokenizer="char").fit(ix.office_rom)
        self.rec_host = np.array(ix.rec_host)

    @staticmethod
    def _scores(m, queries):
        q = m.vec.transform(queries)
        q.data[:] = 1.0
        return (q @ m.W).toarray()

    def run(self, forms, k_global=30, k_office=30, n_offices=3, batch=128, extra=None, exclude=None):
        """-> list of (pool record indices, feature matrix) per query. `extra[q]`: candidates to add (e.g. dense top-k).
        `exclude[q]`: record indices removed from the index for that query (out-of-scope simulation).
        Query-level statistics (raw maxima, used by the abstain classifier) are left in self.qstats."""
        out, self.qstats = [], []
        for b0 in range(0, len(forms), batch):
            fb = forms[b0:b0 + batch]
            S = {n: self._scores(m, [f[VIEWS[n][2]] for f in fb]) for n, m in self.models.items()}
            Ob = self._scores(self.off_bn, [f["bn"] for f in fb])
            Or = self._scores(self.off_rom, [f["key"] for f in fb])
            for i in range(len(fb)):
                if exclude is not None and len(exclude[b0 + i]):
                    ex = np.fromiter(exclude[b0 + i], dtype=int)
                    for n in S:
                        S[n][i][ex] = 0.0
                    hosts_left = np.bincount(np.delete(self.rec_host, ex), minlength=len(Ob[i]))
                    Ob[i][hosts_left == 0] = 0.0
                    Or[i][hosts_left == 0] = 0.0
                self.qstats.append([S[n][i].max() for n in S] + [Ob[i].max(), Or[i].max()])
                norm = {n: S[n][i] / max(S[n][i].max(), 1e-9) for n in S}
                ob = Ob[i] / max(Ob[i].max(), 1e-9)
                orr = Or[i] / max(Or[i].max(), 1e-9)
                off = ob + orr
                top_off = np.argsort(-off)[:n_offices]
                pool, ranks = set(), {}
                for n in S:
                    top = np.argpartition(-S[n][i], k_global)[:k_global]
                    top = top[np.argsort(-S[n][i][top])]
                    pool.update(top.tolist())
                    full_rank = np.argsort(-S[n][i])[:200]
                    ranks[n] = {j: r for r, j in enumerate(full_rank)}
                in_off = np.where(np.isin(self.rec_host, top_off))[0]
                comb = norm["name_c"] + norm["rom_c"] + 0.5 * norm["full_w"]
                in_off = in_off[np.argsort(-comb[in_off])][:k_office]
                pool.update(in_off.tolist())
                if extra is not None:
                    pool.update(int(j) for j in extra[b0 + i])
                io_rank = {j: r for r, j in enumerate(in_off)}
                pool = np.array(sorted(pool))
                X = np.zeros((len(pool), len(FEATS)), dtype=np.float32)
                c = 0
                for n in S:
                    X[:, c] = norm[n][pool]
                    X[:, c + 1] = [1 / (60 + ranks[n].get(j, 1000)) for j in pool]
                    c += 2
                h = self.rec_host[pool]
                X[:, c] = ob[h]; X[:, c + 1] = orr[h]; X[:, c + 2] = (h == top_off[0])
                X[:, c + 3] = [1 / (60 + io_rank.get(j, 1000)) for j in pool]
                out.append((pool, X))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--rewrites", default=str(ROOT / "kaggle/dev_questions_dataset/rewrite_gated_latin.json"))
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--tag", default="", help="suffix of the cached pool file, e.g. 'norw' for --rewrites ''")
    a = ap.parse_args()
    qs = load_split(a.split, final=a.final)
    rewrites = json.loads(Path(a.rewrites).read_text(encoding="utf-8")) if a.rewrites and Path(a.rewrites).exists() else {}
    ix = load_index()
    print(f"index: {len(ix.recs)} unique records ({len(ix.rep)} store records), {len(ix.hosts)} offices")
    forms = [query_forms(q["text"], rewrites.get(q["q_id"])) for q in qs]
    fs = FirstStage(ix)
    res = fs.run(forms)
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"pool_{a.split}{'_' + a.tag if a.tag else ''}.pkl"
    with open(out, "wb") as f:
        pickle.dump({"q_ids": [q["q_id"] for q in qs], "forms": forms, "pools": res, "feats": FEATS}, f)
    if "gold_record_id" in qs[0] and not a.final:
        gold = [ix.pos[ix.rep[q["gold_record_id"]]] for q in qs]
        rec = np.mean([g in set(p.tolist()) for g, (p, _) in zip(gold, res)])
        print(f"pool size mean {np.mean([len(p) for p, _ in res]):.0f}  pool recall {rec:.3f}")
    print("saved", out)


if __name__ == "__main__":
    main()
