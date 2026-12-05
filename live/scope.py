"""Live scope check: is the message about a Bangladeshi public service at all? Qwen3.5-9B, yes/no.

Why: the frozen out-of-scope classifier was calibrated on name-given questions; on name-free questions its scores do
not separate in-scope from off-topic (dev: P(in scope) 0.0008 vs 0.0007 for "capital of France"). The live portal
therefore adds this LLM check (AGENTS.md §6.8 "LLM scope check" variant). It is NOT part of the evaluated system;
the paper reports no abstention numbers for it. If the API fails, the question is treated as in scope.
"""
from functools import lru_cache

from live import api

SYS = ("You are a filter for a Bangladesh citizen-charter help desk. Decide whether the user's message asks about a "
       "public service, government or public office, certificate, licence, registration, permit, fee, allowance, "
       "document, complaint, or procedure in Bangladesh (in any language, including Banglish and English). "
       "Answer exactly 'yes' or 'no'.")


@lru_cache(maxsize=4096)
def in_scope(text):
    """True / False, or None when the check is unavailable."""
    try:
        a = api.chat([{"role": "system", "content": SYS}, {"role": "user", "content": text}], max_tokens=3).lower()
    except Exception:
        return None
    return False if a.startswith("no") else True if a.startswith("yes") else None
