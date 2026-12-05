"""Gated query rewrite (AGENTS.md §6.6/§6.7).

Dev finding (eval/results/*q_rewrite*): rewriting to formal Bangla fixes 64.6% / breaks 0.6% of Banglish routings
but breaks more than it fixes for Bangla-script questions (casual net -3.1, colloquial net -5.3 points). So the
pipeline rewrites ONLY when the query is mostly Latin script. The gate uses the script, never the register label.

Rewriters are pluggable: CachedRewriter (precomputed LLM outputs, used in evaluation) or any callable str -> str
(e.g. a transliteration model or an LLM endpoint for the live demo).
"""
import json
import re
from pathlib import Path

LATIN, BANGLA = re.compile(r"[A-Za-z]"), re.compile(r"[ঀ-৿]")


def latin_share(text: str) -> float:
    l, b = len(LATIN.findall(text)), len(BANGLA.findall(text))
    return l / max(1, l + b)


def needs_rewrite(text: str, threshold: float = 0.5) -> bool:
    return latin_share(text) > threshold


class CachedRewriter:
    """Looks up precomputed rewrites by exact question text (or q_id)."""

    def __init__(self, path, questions=None):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.by_text = {}
        for q in questions or []:
            if q["q_id"] in data:
                self.by_text[q["text"]] = data[q["q_id"]]
        self.by_text.update({k: v for k, v in data.items() if not k.startswith(("v6qa_", "nf_"))})

    def __call__(self, text):
        return self.by_text.get(text)
