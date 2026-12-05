"""Learned ranker over the candidate pool (LambdaRank, LightGBM) — the "combine all signals" stage of Pillar C.

Features per (question, candidate): lexical view scores/ranks, office-link scores, and (when available) dense and
cross-encoder scores computed on Kaggle. Trained on DEV ONLY (invariant 8). Reported dev numbers are
out-of-fold: 5-fold cross-validation grouped by the gold record's office, so no office is seen in training and
evaluation of the same fold (stricter than grouping by question; dev and test share no gold records).
"""
import numpy as np

PARAMS = dict(objective="lambdarank", metric="ndcg", eval_at=[1], learning_rate=0.05, num_leaves=15,
              min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambdarank_truncation_level=20,
              verbose=-1, seed=13)
ROUNDS = 300


def stack(pools, gold=None):
    X = np.vstack([x for _, x in pools])
    group = [len(p) for p, _ in pools]
    y = None if gold is None else np.concatenate([(p == g).astype(int) for (p, _), g in zip(pools, gold)])
    return X, y, group


def train(pools, gold, rounds=ROUNDS, params=None):
    import lightgbm as lgb
    X, y, group = stack(pools, gold)
    return lgb.train({**PARAMS, **(params or {})}, lgb.Dataset(X, y, group=group), num_boost_round=rounds)


def rank(model, pools):
    """-> list of (record indices sorted by score, scores)"""
    out = []
    for p, x in pools:
        s = model.predict(x)
        o = np.argsort(-s)
        out.append((p[o], s[o]))
    return out


def cross_val(pools, gold, groups, k=5, rounds=ROUNDS, params=None, seed=13):
    """Out-of-fold rankings with folds grouped by `groups` (e.g., gold office)."""
    from sklearn.model_selection import GroupKFold
    res = [None] * len(pools)
    for tr, te in GroupKFold(n_splits=k).split(np.zeros(len(pools)), groups=groups):
        m = train([pools[i] for i in tr], [gold[i] for i in tr], rounds, params)
        for i, r in zip(te, rank(m, [pools[i] for i in te])):
            res[i] = r
    return res
