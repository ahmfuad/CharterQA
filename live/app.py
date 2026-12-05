"""Live pipeline = the frozen evaluated pipeline (system/pipeline.py) with the API-backed full ranker and rewrite.

    from live.app import build
    pipe = build()            # needs OPENROUTER_API_KEY and SILICONFLOW_API_KEY; degrades to lexical without them
    trace = pipe.answer("nid card harai gese, ki korbo?")

The rewrite is done inside the ranker (it needs both the raw Latin query and its rewrite, as in evaluation), so the
pipeline itself gets no rewriter; its trace step is filled in afterwards.
"""
import os
import re
from concurrent.futures import ThreadPoolExecutor

from live import api, extra
from live.abbrev import expand
from live.matchcheck import matches
from live.ranker import APIRanker
from live.scope import in_scope
from live.rewrite import LLMRewriter
from system.pipeline import Pipeline
from system.rewrite import needs_rewrite


_POOL = ThreadPoolExecutor(8)
SELECT_FINAL = ("You help a Bangladesh citizen-charter help desk. Given a citizen's question and a numbered list of "
                "candidate government services, reply with only the number of the service that best answers the question.")
SELECT_MODEL = os.environ.get("CCQA_SELECT_MODEL", "qwen/qwen3.5-35b-a3b")   # long option lists: 9B is unreliable
SELECT_SYS = ("You help a Bangladesh citizen-charter help desk. Given a citizen's question and a numbered list of "
              "government services, reply with only the number of the service that answers the question. If none of "
              "them is the service the citizen asks about, reply 0. Citizens use everyday words: making, getting or "
              "doing an ID card, certificate or licence usually means applying for or registering it.")


class LivePipeline(Pipeline):
    def answer(self, query, rewritten=None, user_choice=None, slot_value=None):
        first = user_choice is None and not slot_value      # follow-ups to a clarification are in scope by definition
        raw = query
        query, abbr = expand(query)                         # live-only: "nid" -> "jatiyo porichoy potro (nid)"
        scope = _POOL.submit(in_scope, query) if first else None   # runs while the ranker works
        t = super().answer(query, user_choice=user_choice, slot_value=slot_value)
        t["raw_query"] = raw
        if abbr:
            t["steps"].insert(0, {"name": "abbreviations", "expanded": query, "found": [list(x) for x in abbr],
                                  "note": "live-only abbreviation list (not part of the evaluated system)"})
        if scope is not None:
            ok = scope.result()
            t["steps"].insert(2, {"name": "scope_check", "in_scope": ok, "model": api.LLM,
                                  "note": "live-only LLM check (not part of the evaluated system)"})
            if ok is False and t["decision"] != "abstain":
                t.update(decision="abstain", answer=None, final_record_id=None, final_service_id=None)
        if first:
            self._match_check(query, t)
        rw = self.retriever.rewriter
        for s in t["steps"]:
            if s["name"] == "rewrite_formal" and needs_rewrite(query):
                out = rw(query)
                s.update(output=out, enabled=bool(out), model="qwen/qwen3.5-9b (OpenRouter)")
                if rw.last_error:
                    s["error"] = rw.last_error
            if s["name"] == "match" and getattr(self.retriever, "last_info", None):
                s.update(self.retriever.last_info[0])
        return t

    def _match_check(self, query, t):
        """Live-only: Qwen confirms the matched service is what was asked; otherwise answer 'not covered'."""
        rejected, keep_clarify = False, False
        if t["decision"] == "answer" and t.get("answer"):
            a = t["answer"]
            ok = matches(query, a.get("service_name") or "", a.get("office") or "")
            t["steps"].append({"name": "match_check", "match": ok, "service_name": a.get("service_name"), "model": api.LLM,
                               "note": "live-only LLM check (not part of the evaluated system)"})
            rejected = ok is False
        elif t["decision"] == "clarify_service":
            c = next((s for s in t["steps"] if s["name"] == "clarify"), None)
            if c and c.get("options"):
                named = [o for o in c["options"] if (o.get("service_name") or "").strip()]
                oks = list(_POOL.map(lambda o: matches(query, o["service_name"], o.get("office") or ""), named))
                kept = [o for o, ok in zip(named, oks) if ok is not False]
                t["steps"].append({"name": "match_check", "kept": len(kept), "of": len(c["options"]), "model": api.LLM,
                                   "note": "live-only LLM check (not part of the evaluated system)"})
                if len(kept) >= 2:
                    c["options"] = kept
                else:                                      # at most one plausible option: choose from a wider list
                    rejected, keep_clarify = True, bool(kept)
        if rejected:                                       # second chance: LLM picks from a wider candidate list
            rid = self._llm_select(query, t)
            if rid:
                self._answer_record(query, t, rid)
            elif not keep_clarify:                         # else: keep the original clarification question
                t.update(decision="abstain", answer=None, final_record_id=None, final_service_id=None)

    def _answer_record(self, query, t, rid):
        from system.pipeline import compose
        rec = self.records[self.retriever.ix.pos[rid]]
        asks = next((s.get("asks_for") for s in t["steps"] if s["name"] == "intent"), None) or []
        ans = compose(rec, asks, question=query, reader_model=self.cfg.get("reader_model", "auto"))
        ans["servable"] = bool(rec.get("servable_candidate"))
        t.update(decision="answer", answer=ans, final_record_id=rid, final_service_id=self.service_map.get(rid))

    def _llm_select(self, query, t):
        """Live-only two-stage selection (AGENTS.md M9): Qwen picks the service that answers the question from the
        ranker's top 10 plus the live-only extra records (all of them; they are few), or none."""
        import numpy as np
        rk, ix = self.retriever, self.retriever.ix
        try:
            tops, _ = rk.search([query], k=10)
            pos = list(tops[0])
            n0 = rk.D.shape[0] - len(extra.records())
            if n0 < rk.D.shape[0]:                        # the live-only extras are few (tens): offer all of them,
                rw = next((s.get("output") for s in t["steps"] if s["name"] == "rewrite_formal" and s.get("output")), None)
                q = api.embed([rw or query])[0]          # most similar first
                pos += [int(n0 + i) for i in np.argsort(-(rk.D[n0:] @ q))]
        except Exception:
            return None
        seen, opts = set(), []
        for i in pos:
            r = ix.recs[i]
            name = (r.get("service_name") or "").strip()
            if name and (name, r.get("office")) not in seen:
                seen.add((name, r.get("office"))); opts.append(r)
        if not opts:
            return None
        def pick_one(group, final=False):                  # -> record or None
            lines = "\n".join(f"{k + 1}. {r['service_name'].strip()[:160]} — {(r.get('office') or '')[:80]}"
                              for k, r in enumerate(group))
            try:
                a = api.chat([{"role": "system", "content": SELECT_FINAL if final else SELECT_SYS},
                              {"role": "user", "content": f"Citizen's question: {query}\n\nServices:\n{lines}"}],
                             max_tokens=4, model=SELECT_MODEL)
                k = int(re.search(r"\d+", a).group())
            except Exception:
                k = 0
            if final and not 1 <= k <= len(group):
                return group[0]
            return group[k - 1] if 1 <= k <= len(group) else None
        # long lists confuse the model: best of each group of 12 in parallel, then the best of the winners
        groups = [opts[i:i + 12] for i in range(0, len(opts), 12)]
        got = list(_POOL.map(pick_one, groups + groups))   # each group asked twice: providers vary at temperature 0
        winners = list(dict.fromkeys(w["id"] for w in got if w))
        winners = [next(r for r in opts if r["id"] == i) for i in winners]
        best = winners[0] if len(winners) == 1 else (pick_one(winners, final=True) if winners else None)
        k = opts.index(best) + 1 if best else 0
        pick = best["id"] if best else None
        t["steps"].append({"name": "llm_select", "picked": opts[k - 1].get("service_name") if pick else None,
                           "options": len(opts), "model": SELECT_MODEL,
                           "note": "live-only LLM selection (not part of the evaluated system)"})
        return pick


def build():
    extra.patch_index()                                  # live-only extra records (live/extra/)
    base = Pipeline.load()
    base.service_map.update(extra.service_map())                               # frozen config, lexical fallback, slot re-query BM25
    rk = APIRanker.load(rewriter=LLMRewriter(), ix=base.retriever.ix, fs=base.retriever.fs)
    assert [r["id"] for r in rk.ix.recs] == [r["id"] for r in base.records]
    p = LivePipeline(base.records, base.service_map, rk, base.cfg)
    p.bm25 = base.bm25
    return p
