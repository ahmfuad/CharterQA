"""Matching metrics with paired-bootstrap confidence intervals (AGENTS.md §6.0)."""
import numpy as np

KS = (1, 3, 5, 10, 20)
N_BOOT = 1000
SEED = 13


def rank_metrics(ranks: list) -> dict:
    """ranks: 1-based rank of the gold item per question, or None if not retrieved in the top-k."""
    r = np.array([np.inf if x is None else x for x in ranks], dtype=float)
    out = {f"hit@{k}": (r <= k).astype(float) for k in KS}
    out["mrr@20"] = np.where(r <= 20, 1.0 / r, 0.0)
    return out


def summarize(per_q: dict) -> dict:
    """Mean and 95% bootstrap CI for every per-question metric array."""
    rng = np.random.default_rng(SEED)
    n = len(next(iter(per_q.values())))
    boots = rng.integers(0, n, size=(N_BOOT, n))
    res = {}
    for name, arr in per_q.items():
        arr = np.asarray(arr, dtype=float)
        bs = arr[boots].mean(axis=1)
        res[name] = {"mean": round(float(arr.mean()), 4),
                     "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}
    res["n"] = n
    return res
