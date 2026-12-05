"""Live gated rewrite: the evaluated Qwen3.5-9B rewrite (kaggle/rewrite_test/run.py: same prompt, shots, greedy
decoding, thinking off), served by OpenRouter. live/selfcheck.py verifies the prompt is byte-identical to the
evaluated one. Returns None when the API is unavailable: the query is then matched as typed (the romanized index
still handles Banglish)."""
import threading
from functools import lru_cache

from live import api
from system.rewrite import needs_rewrite

REWRITE_SYS = (
    "You rewrite questions that Bangladeshi citizens ask about government services into clear, formal standard Bangla "
    "(the register used in official citizen charters), in Bangla script. Rules: keep every office name, place name, "
    "service, condition and number; convert Banglish (Bangla in Latin letters) and English into Bangla script; fix "
    "spelling; do not answer the question; do not add information. Output only the rewritten question."
)
REWRITE_SHOTS = [  # hand-written, not from any split
    ("amar baba mara gechen, jomir namjari korte ki ki lagbe? upazila land office e jabo?",
     "আমার পিতা মৃত্যুবরণ করেছেন; জমির নামজারি করতে কী কী কাগজপত্র প্রয়োজন? এজন্য কি উপজেলা ভূমি অফিসে যেতে হবে?"),
    ("ভাই ট্রেড লাইসেন্স রিনিউ করতে কত টাকা লাগে পৌরসভায়?",
     "পৌরসভায় ট্রেড লাইসেন্স নবায়ন করতে কত টাকা ফি প্রদান করতে হয়?"),
]


@lru_cache(maxsize=2048)
def _rewrite(text):
    msgs = [{"role": "system", "content": REWRITE_SYS}]
    for u, a in REWRITE_SHOTS:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": text})
    return api.chat(msgs, max_tokens=160) or None


class LLMRewriter:
    """Gated like the evaluated system: only mostly-Latin-script questions are sent to the LLM."""
    _tl = threading.local()
    last_error = property(lambda s: getattr(s._tl, "err", None), lambda s, v: setattr(s._tl, "err", v))

    def __call__(self, text):
        self.last_error = None
        if not needs_rewrite(text):
            return None
        try:
            return _rewrite(text)
        except Exception as e:                       # API down / no key: degrade, never fail the request
            self.last_error = str(e)[:200]
            return None
