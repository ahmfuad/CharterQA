"""M1/M2 — BM25 over records (AGENTS.md §6.5). Sparse-matrix implementation, CPU only."""
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from matcher.normalize import char_ngrams, words

TOKENIZERS = {"word": words, "char": char_ngrams}


class BM25:
    def __init__(self, tokenizer: str = "word", k1: float = 1.2, b: float = 0.75):
        self.analyzer = TOKENIZERS[tokenizer]
        self.k1, self.b = k1, b

    def fit(self, docs: list):
        self.vec = CountVectorizer(analyzer=self.analyzer, dtype=np.float32)
        tf = self.vec.fit_transform(docs).tocsr()                       # docs x terms
        n_docs = tf.shape[0]
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = dl.mean()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        # BM25 term weight per (doc, term), computed on the non-zeros only
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        denom = tf.data + self.k1 * (1 - self.b + self.b * dl[rows] / avgdl)
        data = idf[tf.indices] * tf.data * (self.k1 + 1) / denom
        self.W = sparse.csr_matrix((data, tf.indices, tf.indptr), shape=tf.shape).T.tocsr()  # terms x docs
        return self

    def search(self, queries: list, k: int = 20):
        q = self.vec.transform(queries)
        q.data[:] = 1.0                                                # binary query terms
        scores = (q @ self.W).toarray()                                # queries x docs
        idx = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
        part = np.take_along_axis(scores, idx, axis=1)
        order = np.argsort(-part, axis=1)
        return np.take_along_axis(idx, order, axis=1), np.take_along_axis(part, order, axis=1)
