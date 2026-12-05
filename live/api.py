"""Hosted-model clients for the live portal (no GPU, no local neural model). All keys come from the environment.

    LLM        Qwen3.5-9B (rewrite + rephrase)   OpenRouter `qwen/qwen3.5-9b` (default) or SiliconFlow `Qwen/Qwen3.5-9B`
    embedder   BGE-M3 (query side; card side precomputed)          OpenRouter `baai/bge-m3`
    reranker   bge-reranker-v2-m3 (not on OpenRouter)              any /rerank endpoint; default Novita AI

These are the models the system was evaluated with (same checkpoints; run locally on Kaggle then). Every call has a
timeout and one retry. A provider that fails is skipped for a while (circuit breaker), so the ranker drops to the
next tier (full -> lexical+dense -> lexical) without slowing every request; it is retried automatically later.
"""
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import requests

E = os.environ.get
SF_BASE = E("SILICONFLOW_BASE", "https://api.siliconflow.com/v1")
OR_BASE = E("OPENROUTER_BASE", "https://openrouter.ai/api/v1")
LLM_PROVIDER = E("CCQA_LLM_PROVIDER", "openrouter")                  # openrouter | siliconflow
LLM = E("CCQA_LLM", "Qwen/Qwen3.5-9B" if LLM_PROVIDER == "siliconflow" else "qwen/qwen3.5-9b")
EMBEDDER = E("CCQA_EMBEDDER", "baai/bge-m3")                         # OpenRouter
RERANK_BASE = E("CCQA_RERANK_BASE", "https://api.novita.ai/openai/v1")  # bge-reranker-v2-m3 is not on OpenRouter
RERANK_KEY = E("CCQA_RERANK_KEY_ENV", "CCQA_RERANK_API_KEY")          # name of the env var that holds its key
RERANKER = E("CCQA_RERANKER", "baai/bge-reranker-v2-m3")
TIMEOUT = float(E("CCQA_API_TIMEOUT", "20"))
RERANK_BATCH = 64
_POOL = ThreadPoolExecutor(8)
_S = requests.Session()
_down, _down_lock = {}, threading.Lock()


class APIError(RuntimeError):
    pass


def _key(name):
    k = os.environ.get(name)
    if not k:
        raise APIError(f"{name} is not set")
    return k


def is_down(service):
    return _down.get(service, 0) > time.time()


def _post(service, url, key_env, payload, timeout=TIMEOUT):
    if is_down(service):
        raise APIError(f"{service} unavailable (recent failure; retried automatically)")
    hdr = {"Authorization": f"Bearer {_key(key_env)}", "Content-Type": "application/json"}
    if "openrouter" in url:
        hdr.update({"HTTP-Referer": E("CCQA_PUBLIC_URL", "https://localhost"), "X-Title": "CharterQA"})
    status = None
    for _ in (0, 1):                             # one retry on 429 / 5xx / network errors
        try:
            r = _S.post(url, json=payload, headers=hdr, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            status, err = r.status_code, f"HTTP {r.status_code}: {r.text[:160]}"
            if r.status_code not in (429, 500, 502, 503, 504):
                break
        except requests.RequestException as e:
            err = str(e)[:160]
    with _down_lock:                             # config/billing errors: back off 5 min; transient: 1 min
        _down[service] = time.time() + (300 if status and status < 500 and status != 429 else 60)
    raise APIError(err)


def available():
    return {"llm": f"{LLM_PROVIDER}:{LLM}" if E("SILICONFLOW_API_KEY" if LLM_PROVIDER == "siliconflow" else "OPENROUTER_API_KEY") else None,
            "embed": bool(E("OPENROUTER_API_KEY")), "rerank": bool(E(RERANK_KEY)),
            "down": {k: round(v - time.time()) for k, v in _down.items() if v > time.time()}}


# ------------------------------------------------------------------ LLM (rewrite, rephrase)
THINK = re.compile(r"<think>.*?</think>", re.S)


# ------------------------------------------------------------------ optional disk cache (evaluation only)
# CCQA_API_CACHE=<file.sqlite>: identical calls (temperature 0) are answered from disk, so re-running an evaluation
# pays only for calls whose input changed. Never set on the live server.
_CACHE_PATH = os.environ.get("CCQA_API_CACHE")
_CACHE_LOCK = threading.Lock()
_DB = None


def _cache(kind, key, compute):
    global _DB
    if not _CACHE_PATH:
        return compute()
    import hashlib
    import json as _j
    import sqlite3
    h = hashlib.sha256(f"{kind}\x00{key}".encode()).hexdigest()
    with _CACHE_LOCK:
        if _DB is None:
            _DB = sqlite3.connect(_CACHE_PATH, check_same_thread=False)
            _DB.execute("CREATE TABLE IF NOT EXISTS c (h TEXT PRIMARY KEY, v TEXT)")
        row = _DB.execute("SELECT v FROM c WHERE h=?", (h,)).fetchone()
    if row:
        return _j.loads(row[0])
    v = compute()
    with _CACHE_LOCK:
        _DB.execute("INSERT OR REPLACE INTO c VALUES (?, ?)", (h, _j.dumps(v)))
        _DB.commit()
    return v


def chat(messages, max_tokens=200, model=None):
    import json as _j
    return _cache("chat", _j.dumps([messages, max_tokens, model or LLM, LLM_PROVIDER], ensure_ascii=False),
                  lambda: _chat(messages, max_tokens, model))


def _chat(messages, max_tokens=200, model=None):
    p = {"model": model or LLM, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if LLM_PROVIDER == "siliconflow":
        j = _post("llm", f"{SF_BASE}/chat/completions", "SILICONFLOW_API_KEY", {**p, "enable_thinking": False})
    else:
        j = _post("llm" if model is None else "llm_select", f"{OR_BASE}/chat/completions", "OPENROUTER_API_KEY",
                  {**p, "reasoning": {"enabled": False},          # bf16 pin keeps the evaluated 9B model; others any provider
                   **({"provider": {"quantizations": ["bf16"], "allow_fallbacks": True}} if model is None else {})})
    text = (j.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    return THINK.sub("", text).strip()        # evaluated with enable_thinking=False


# ------------------------------------------------------------------ embeddings
@lru_cache(maxsize=4096)
def _embed_one(text):
    def compute():
        j = _post("embed", f"{OR_BASE}/embeddings", "OPENROUTER_API_KEY", {"model": EMBEDDER, "input": [text]})
        return j["data"][0]["embedding"]
    v = np.asarray(_cache("embed", f"{EMBEDDER}\x00{text}", compute), dtype=np.float32)
    return v / max(np.linalg.norm(v), 1e-9)


def embed(texts):
    """L2-normalised BGE-M3 dense vectors (CLS), one row per text."""
    return np.stack(list(_POOL.map(_embed_one, texts)))


# ------------------------------------------------------------------ cross-encoder
def _rerank_batch(query, docs):
    j = _post("rerank", f"{RERANK_BASE}/rerank", RERANK_KEY, {
        "model": RERANKER, "query": query, "documents": docs, "top_n": len(docs), "return_documents": False})
    out = [None] * len(docs)
    for r in j["results"]:
        out[r["index"]] = float(r["relevance_score"])
    if any(v is None for v in out):
        raise APIError("rerank response is missing documents")
    return out


def rerank(query, docs):
    """bge-reranker-v2-m3 relevance (sigmoid of the logit, the scale the ranker was trained on), in `docs` order."""
    parts = [docs[i:i + RERANK_BATCH] for i in range(0, len(docs), RERANK_BATCH)]
    out = [s for part in _POOL.map(lambda d: _rerank_batch(query, d), parts) for s in part]
    if any(s < 0 or s > 1 for s in out):          # host returned raw logits: map to the trained (sigmoid) scale
        out = [1 / (1 + np.exp(-s)) for s in out]
    return out
