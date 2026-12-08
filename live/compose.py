"""Live answer rephrase (AGENTS.md §6.9 row C3): the hosted LLM rewrites the template answer in the citizen's own
language; `system.compose.fact_guard` must pass (invariant 11), else no rephrase is shown and the template answer
stands alone. Facts, values and sources always come from the record (invariant 1); the rephrase is display only.

Guard scope: every number in the rephrase must occur in the record facts (or the office / service name), and
every number of a fee or time fact must occur in the rephrase (no partial fees). Document
and office names are asked to be copied verbatim but are not machine-checked; the sourced facts are always shown
next to the rephrase.
"""
from live import api
from system.compose import BN, NOT_STATED, NUM, fact_guard
from system.rewrite import latin_share

SYS = ("You help Bangladeshi citizens understand government service information. Using ONLY the facts given, write "
       "a short, friendly answer (2-4 sentences) to the citizen's question. Write in {lang}. Copy every amount, "
       "duration, number, document name and office name exactly as written in the facts. Do not add any fact, number, "
       "advice or assumption that is not in the facts. If a fact is marked \"" + NOT_STATED + "\", say that the "
       "charter does not state it. Output only the answer.")


def dropped_amount(text, facts):
    """True if the rephrase leaves out any amount of a fee or time fact: a partial fee (e.g. 170 of 1,170 taka)
    misleads as much as a wrong one."""
    have = text.translate(BN)
    return any(n.translate(BN).rstrip(".,/-") not in have for f in facts if f.get("field") in ("fee", "processing_time")
               for n in NUM.findall(f.get("value") or ""))


def rephrase(question, answer, max_chars=600, lang=None):
    """-> {"text": str|None, "guard": "passed"|"failed"|"error", ...}. lang: "en" / "bn" from the interface, else
    guessed from the question (English-looking Latin script -> English)."""
    if lang in ("en", "bn"):
        lang = "English" if lang == "en" else "simple Bangla (Bangla script)"
    else:
        lang = "English" if latin_share(question) > 0.5 and not any(w in question.lower() for w in
                                                                     ("ki ", "koto", "kivabe", "lagbe", "korte")) \
            else "simple Bangla (Bangla script)"
    facts = "\n".join(f"- {f['label_bn']}: {(f['value'] or NOT_STATED)[:max_chars]}" for f in answer["facts"])
    user = (f"Service: {answer.get('service_name') or ''}\nOffice: {answer.get('office') or ''}\nFacts:\n{facts}\n\n"
            f"Citizen's question: {question}")
    try:
        text = api.chat([{"role": "system", "content": SYS.format(lang=lang)}, {"role": "user", "content": user}],
                        max_tokens=300)
    except Exception as e:
        return {"text": None, "guard": "error", "error": str(e)[:200]}
    allowed = answer["facts"] + [{"value": answer.get("office")}, {"value": answer.get("service_name")},
                                 {"value": answer.get("last_updated")}]
    if not text or not fact_guard(text, allowed) or dropped_amount(text, answer["facts"]):
        return {"text": None, "guard": "failed", "rejected": text}
    return {"text": text, "guard": "passed", "model": api.LLM, "language": lang}
