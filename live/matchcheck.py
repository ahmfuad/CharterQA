"""Live-only match check (not part of the evaluated system): before answering, Qwen3.5-9B confirms that the matched
service is what the citizen asks about. If it says no, the portal says the question is not covered instead of
answering from an unrelated record. The office is not checked (office clarification handles it).
If the API fails, the match is kept (None), so the check can only remove answers, never add them.
"""
from functools import lru_cache

from live import api

SYS = ("You check search results for a Bangladesh citizen-charter help desk. The citizen asked a question; the search "
       "found one government service. Answer 'yes' if this service is what the citizen is asking about (the same "
       "service, even if it is worded differently, or is offered by a different office than the one named). Answer 'no' "
       "if it is a different service. Answer exactly 'yes' or 'no'.")


@lru_cache(maxsize=8192)
def matches(question, service, office=""):
    """True / False, or None when the check is unavailable or the service has no name."""
    if not (service or "").strip():
        return None
    msg = f"Citizen's question: {question}\nFound service: {service.strip()[:300]}\nOffice: {(office or '').strip()[:120]}"
    try:
        a = api.chat([{"role": "system", "content": SYS}, {"role": "user", "content": msg}], max_tokens=3).lower()
    except Exception:
        return None
    return False if a.startswith("no") else True if a.startswith("yes") else None
