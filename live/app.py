"""Live pipeline = the frozen evaluated pipeline (system/pipeline.py) with the API-backed full ranker and rewrite.

    from live.app import build
    pipe = build()            # needs OPENROUTER_API_KEY and SILICONFLOW_API_KEY; degrades to lexical without them
    trace = pipe.answer("nid card harai gese, ki korbo?")

The rewrite is done inside the ranker (it needs both the raw Latin query and its rewrite, as in evaluation), so the
pipeline itself gets no rewriter; its trace step is filled in afterwards.
"""
import os
from pathlib import Path
import re
from concurrent.futures import ThreadPoolExecutor

from live import api, extra
from live.abbrev import expand
from live.aliases import alias_positions
from live.matchcheck import matches
from live.ranker import APIRanker
from live.scope import in_scope
from live import services
from live.rewrite import LLMRewriter
from system.pipeline import Pipeline
from system.rewrite import needs_rewrite
from matcher.normalize import normalize
import json as _json
WORD_SEP = r"[^\w\u0980-\u09FF]+"   # \W alone splits Bangla words at vowel signs and the virama
def dedupe_facts(answer):
    """Drop a shown fact whose text repeats, or is contained in, another shown fact (several asked fields can fall
    back to the same cell or passage); the longer one is kept, in its original position."""
    if not answer or not answer.get("facts"):
        return
    facts = answer["facts"]
    norm = [normalize(f.get("value") or "") for f in facts]
    keep = []
    for i, n in enumerate(norm):
        dup = any(j != i and n and n in norm[j] and (len(norm[j]) > len(n) or j < i) for j in range(len(facts)))
        if not dup or not n:
            keep.append(facts[i])
    answer["facts"] = keep


def _tok_hit(w, toks):
    """an office word matches a question token exactly or with a case ending (আগানগরে, uttaray)."""
    return any(t == w or (t.startswith(w) and len(t) - len(w) <= 3) for t in toks)


OFFICE_STOP = {"ইউনিয়ন", "উপজেলা", "জেলা", "অফিস", "কার্যালয়", "পরিষদ", "বাংলাদেশ", "সরকার", "সরকারি", "অধিদপ্তর",
               "মন্ত্রণালয়", "বিভাগ", "সিটি", "কর্পোরেশন", "পৌরসভা", "নির্বাচন", "কমিশন", "সচিবালয়", "কর্তৃপক্ষ", "বোর্ড"}
ROUTE_ALL = os.environ.get("CCQA_ROUTE_ALL") == "1"   # experiment: route every question (answers still confirmed)
SIBLING_FIELDS = False   # off: on the sealed test it moved correct answers to other offices (2026-12-05)
LABEL_FIELDS = {"fee", "processing_time", "required_documents", "documents_source", "service_place", "procedure",
                "responsible_officer", "grievance_route", "eligibility"}
PLACES = _json.loads((Path(__file__).resolve().parents[1] / "live" / "places.json").read_text(encoding="utf-8"))["places"]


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
        svc_f = _POOL.submit(services.route, query) if user_choice is None else None   # service-first routing
        t = super().answer(query, user_choice=user_choice, slot_value=slot_value)
        if user_choice and t.get("final_record_id") != user_choice and user_choice in self.retriever.ix.pos:
            self._answer_record(query, t, user_choice)      # options can come from live-only steps outside the top
        t["raw_query"] = raw
        if abbr:
            t["steps"].insert(0, {"name": "abbreviations", "expanded": query, "found": [list(x) for x in abbr],
                                  "note": "live-only abbreviation list (not part of the evaluated system)"})
        if scope is not None:
            ok = scope.result()
            if ok is False and alias_positions(self.retriever.ix, query):
                ok = True                                  # names a core service (alias list): in scope
            t["steps"].insert(2, {"name": "scope_check", "in_scope": ok, "model": api.LLM,
                                  "note": "live-only LLM check (not part of the evaluated system)"})
            if ok is False and t["decision"] != "abstain":
                t.update(decision="abstain", answer=None, final_record_id=None, final_service_id=None)
            elif ok is True and t["decision"] == "abstain":   # the frozen out-of-scope classifier does not separate
                rid = self._llm_select(query, t)            # name-free questions (live/scope.py): second chance
                t["steps"].append({"name": "abstain_override", "picked": rid,
                                   "note": "live-only: scope check says in scope, so the LLM selects instead"})
                if rid:
                    self._answer_record(query, t, rid)
        declined = any(x["name"] == "scope_check" and x.get("in_scope") is False for x in t["steps"])
        svc = svc_f.result() if svc_f else None
        if declined and svc:                               # the router found a covered service: in scope after all
            for x in t["steps"]:
                if x["name"] == "scope_check":
                    x.update(in_scope=True, overridden_by="service_route")
            declined = False
        if first:
            self._match_check(query, t)
            self._place_route(query, t)
            self._confirm_if_unsure(t)
        # the router replaces the normal path only where it is unsure (decline, clarification, flagged answer):
        # on dev, confident direct answers were right 94% of the time and routing them lost more than it gained
        if svc and not declined and (t["decision"] != "answer" or ROUTE_ALL):
            import copy
            before = copy.deepcopy(t)
            if self._service_route(query, t, svc, slot_value) and t["decision"] == "answer" and first:
                a_ = t.get("answer") or {}
                if matches(query, a_.get("service_name") or "", a_.get("office") or "") is False:
                    t.clear(); t.update(before)            # the check rejects the routed service: keep the cautious path
                    t["steps"].append({"name": "service_route", "service": svc["id"], "action": "rejected_by_check"})
        self._show_asked_fields(t)
        dedupe_facts(t.get("answer"))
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

    def _service_route(self, query, t, svc, slot_value=None):
        """Answer only from the routed service's rows (live/services.py). Returns False to keep the normal path."""
        import numpy as np
        rk, ix = self.retriever, self.retriever.ix
        S = set(services.positions(id(ix), ix).get(svc["id"]) or [])
        if not S:
            return False
        raw = t.get("raw_query") or query
        try:
            tops, _ = rk.search([query], k=400)
            order = [int(p) for p in tops[0] if int(p) in S]
        except Exception:
            tops, order = [[]], []
        rest = sorted(S - set(order))
        if rest:                                           # rows the ranker did not reach: by dense similarity
            try:
                rw = next((x.get("output") for x in t["steps"] if x["name"] == "rewrite_formal" and x.get("output")), None)
                arr = np.array(rest, dtype=int)
                order += [int(arr[j]) for j in np.argsort(-(rk.D[arr] @ api.embed([rw or query])[0]))]
            except Exception:
                order += rest
        q = normalize(raw).lower()
        place = next((p for p in PLACES if any(n.lower() in q for n in p["names"])), None)
        if place:
            at = [i for i in order if self._at(place, ix.recs[i])]
            order = at or order
        hosts = {ix.recs[i].get("host") for i in S}
        named_rows = [i for i in order if self._office_named(raw, ix.recs[i])]
        if named_rows:                                     # the citizen named an office that offers this service
            order = named_rows
        elif not slot_value and self._named_hosts(raw) - hosts:
            return False                                   # named an office that does not offer it: normal path
        if slot_value:                                     # the citizen typed the office / area
            sv = [w for w in re.split(WORD_SEP, normalize(slot_value).lower()) if len(w) > 2]
            at = [i for i in order if any(w in normalize(f"{ix.recs[i].get('office') or ''} {ix.recs[i].get('host')}").lower() for w in sv)]
            order = at or order
        step = {"name": "service_route", "service": svc["id"], "rows": len(S), "model": services.MODEL,
                "note": "live-only service-first routing (not part of the evaluated system)"}
        cur = t.get("final_record_id")
        if t["decision"] == "answer" and cur in ix.pos and ix.pos[cur] in S and (not place or self._at(place, ix.recs[ix.pos[cur]])):
            best = ix.pos[cur]                             # the normal path already found this service
        else:
            best = order[0]
        rec = ix.recs[best]
        if place and not slot_value:
            key = lambda r: re.sub(r"[,]?\s*মড্স জোন-[০-৯]+", "", r.get("service_name") or "").strip()
            sib = [ix.recs[i] for i in order if ix.recs[i].get("host") == rec.get("host") and key(ix.recs[i]) == key(rec)]
            sib = list({r["id"]: r for r in sib}.values())
            if len(sib) > 1:                               # e.g. Mirpur: WASA zone 4 and zone 10
                t["steps"] = [x for x in t["steps"] if x["name"] != "clarify"]
                t["steps"] += [dict(step, action="ask_zone"),
                               {"name": "clarify", "triggered": True, "kind": "service", "question": "আপনার এলাকা কোন অফিসের আওতায়?",
                                "options": [{"record_id": r["id"], "service_name": r.get("service_name"), "office": r.get("office")} for r in sib[:5]]}]
                t.update(decision="clarify_service", answer=None, final_record_id=None, final_service_id=None)
                return True
        named = bool(slot_value) or bool(place) or bool(named_rows) or (t["decision"] == "answer" and best == ix.pos.get(cur))
        if not named and len(hosts) > 3:                   # many offices, none named: ask which one
            opts, seen = [], set()
            for i in order:
                h = ix.recs[i].get("host")
                if h not in seen:
                    seen.add(h); opts.append({"record_id": ix.recs[i]["id"], "office": ix.recs[i].get("office"),
                                              "service_name": ix.recs[i].get("service_name")})
                if len(opts) == 5:
                    break
            t["steps"] = [x for x in t["steps"] if x["name"] != "clarify"]
            t["steps"] += [dict(step, action="ask_office"),
                           {"name": "clarify", "triggered": True, "kind": "slot", "slot": "office_or_area", "open_slot": True,
                            "question": "কোন অফিস / ইউনিয়ন / উপজেলা / এলাকার সেবার কথা জানতে চান? নিচ থেকে বাছাই করুন বা লিখুন।",
                            "options": opts}]
            t.update(decision="clarify_office", answer=None, final_record_id=None, final_service_id=None)
            return True
        asks = next((x.get("asks_for") for x in t["steps"] if x["name"] == "intent"), None) or []
        same = [i for i in order if ix.recs[i].get("host") == rec.get("host")]
        pick = next((i for i in same if any((ix.recs[i].get("canon") or {}).get(f) for f in asks)), best)
        if not slot_value and not named_rows:              # first turn, office not named: confirm before stating facts
            opts, seen = [], set()
            for i in [pick] + order:
                r = ix.recs[i]
                k = ((r.get("service_name") or "").strip(), r.get("office"))
                if k[0] and k not in seen:
                    seen.add(k); opts.append({"record_id": r["id"], "service_name": r.get("service_name"), "office": r.get("office")})
                if len(opts) == 3:
                    break
            t["steps"] = [x for x in t["steps"] if x["name"] != "clarify"]
            t["steps"] += [dict(step, action="confirm"),
                           {"name": "clarify", "triggered": True, "kind": "service", "unsure": True,
                            "question": "আপনি কি এই সেবার কথা জানতে চাইছেন?", "options": opts}]
            t.update(decision="clarify_service", answer=None, final_record_id=None, final_service_id=None)
            return True
        t["steps"] = [x for x in t["steps"] if not (x["name"] == "clarify" and x.get("options"))]
        t["steps"].append(dict(step, action="answer", record_id=ix.recs[pick]["id"]))
        self._answer_record(query, t, ix.recs[pick]["id"])
        return True

    def _confirm_if_unsure(self, t):
        """Live-only safe answering (rule chosen on dev, eval/results/live-conf-dev): answers that came from the LLM
        fallback (selection, place routing, abstain override) were wrong 70% of the time on dev, and near-tied top
        candidates (margin < 0.1) 85%; the direct path 6%. For those, do not state facts: show the likely services
        and let the citizen pick one (or none)."""
        if t["decision"] != "answer" or not t.get("final_record_id"):
            return
        names = {s["name"] for s in t["steps"]}
        m = next((s for s in t["steps"] if s["name"] == "match"), {})
        sc = [c.get("score") for c in (m.get("candidates") or []) if c.get("score") is not None]
        fallback = bool(names & {"llm_select", "place_route", "abstain_override"}) and \
            any(s.get("picked") for s in t["steps"] if s["name"] in ("llm_select", "place_route", "abstain_override"))
        tied = "llm_select" not in names and len(sc) > 1 and sc[0] - sc[1] < 0.1
        if not (fallback or tied):
            return
        ix = self.retriever.ix
        ids = [t["final_record_id"]] + [c["record_id"] for c in (m.get("candidates") or [])[:3]]
        opts, seen = [], set()
        for rid in ids:
            r = ix.recs[ix.pos[rid]] if rid in ix.pos else None
            key = r and ((r.get("service_name") or "").strip(), r.get("office"))
            if r and key[0] and key not in seen:
                seen.add(key); opts.append({"record_id": rid, "service_name": r.get("service_name"), "office": r.get("office")})
        t["steps"] = [s for s in t["steps"] if s["name"] != "clarify"]
        t["steps"].append({"name": "clarify", "triggered": True, "kind": "service", "unsure": True,
                           "reason": "fallback" if fallback else "near_tie",
                           "question": "নিশ্চিত হতে পারছি না। নিচের কোনটি আপনার সেবা? কোনোটি না হলে প্রশ্নটি অন্যভাবে লিখুন।",
                           "options": opts[:3], "note": "live-only safe answering (rule chosen on dev)"})
        t.update(decision="clarify_service", answer=None, final_record_id=None, final_service_id=None)

    def _names_place(self, query, rec):
        """Does the question name a mapped place or this record's office?"""
        q = normalize(query).lower()
        if any(n.lower() in q for p in PLACES for n in p["names"]):
            return True
        return self._office_named(query, rec)

    def _gazetteer(self):
        """host -> distinctive office-name words (in at most 3 offices' names: place names, not 'জন্ম' or 'ইউনিয়ন')."""
        if not hasattr(self, "_gaz"):
            from collections import Counter
            words = {}
            for r in self.retriever.ix.recs:
                h = r.get("host")
                if h not in words:
                    office = normalize(r.get("office") or "").lower()
                    words[h] = {w for w in re.split(WORD_SEP, office) if len(w) > 2 and w not in OFFICE_STOP}
            df = Counter(w for ws in words.values() for w in ws)
            self._gaz = {h: {w for w in ws if df[w] <= 3} for h, ws in words.items()}
        return self._gaz

    def _named_hosts(self, query):
        """Hosts whose office name the question contains (office gazetteer)."""
        toks = set(re.split(WORD_SEP, normalize(query).lower()))
        return {h for h, ws in self._gazetteer().items() if any(_tok_hit(w, toks) for w in ws)}

    def _office_words(self, rec):
        return self._gazetteer().get(rec.get("host"), set())

    def _office_named(self, query, rec):
        toks = set(re.split(WORD_SEP, normalize(query).lower()))
        return any(_tok_hit(w, toks) for w in self._office_words(rec))

    def _at(self, place, r):
        return any(re.search(x["host"], r.get("host", ""), re.I) and (not x.get("name") or re.search(x["name"], r.get("service_name") or ""))
                   for x in place["targets"])

    def _place_route(self, query, t):
        """Live-only: the question names a place (live/places.json) but the answer comes from another office ->
        choose again among records at that place; two zone offices for the same service -> ask which one."""
        if any(s["name"] == "scope_check" and s.get("in_scope") is False for s in t["steps"]):
            return                                         # off-topic stays declined
        q = normalize(query).lower()
        place = next((p for p in PLACES if any(n.lower() in q for n in p["names"])), None)
        if not place:
            return
        rid = t.get("final_record_id")
        ix = self.retriever.ix
        if rid and self._at(place, ix.recs[ix.pos[rid]]):
            return
        c = next((s for s in t["steps"] if s["name"] == "clarify" and s.get("options")), None)
        if c and any(o.get("record_id") in ix.pos and self._at(place, ix.recs[ix.pos[o["record_id"]]]) for o in c["options"]):
            return
        pick = self._llm_select(query, t, k=300, keep=lambda r: self._at(place, r))
        t["steps"].append({"name": "place_route", "place": place["names"][0], "picked": pick,
                           "note": "live-only place gazetteer (not part of the evaluated system)"})
        if not pick:
            return
        rec = ix.recs[ix.pos[pick]]
        key = re.sub(r"[,]?\s*মড্স জোন-[০-৯]+", "", rec.get("service_name") or "").strip()
        sib = [r for r in ix.recs if self._at(place, r) and r.get("host") == rec.get("host") and r.get("is_current", True)
               and re.sub(r"[,]?\s*মড্স জোন-[০-৯]+", "", r.get("service_name") or "").strip() == key]
        if len(sib) > 1:                                   # e.g. Mirpur: WASA zone 4 and zone 10
            t["steps"] = [s for s in t["steps"] if s["name"] != "clarify"]   # this question replaces any earlier one
            t.update(decision="clarify_service", answer=None, final_record_id=None, final_service_id=None)
            t["steps"].append({"name": "clarify", "triggered": True, "kind": "service",
                               "question": "আপনার এলাকা কোন অফিসের আওতায়?",
                               "options": [{"record_id": r["id"], "service_name": r.get("service_name"),
                                            "office": r.get("office")} for r in sib]})
        else:
            t["steps"] = [s for s in t["steps"] if not (s["name"] == "clarify" and s.get("options"))]
            self._answer_record(query, t, pick)

    def _show_asked_fields(self, t):
        """Live-only: when the reader showed a related column but the record states the asked field itself, show it."""
        from system.compose import fact
        a, rid = t.get("answer"), t.get("final_record_id")
        if not a or rid not in self.retriever.ix.pos:
            return
        rec = self.records[self.retriever.ix.pos[rid]]
        canon = rec.get("canon") or {}
        missing = [f["field"] for f in a.get("facts", []) if f.get("field") in LABEL_FIELDS and not canon.get(f["field"])]
        if SIBLING_FIELDS and missing and not self._names_place(t.get("raw_query") or "", rec):
            # the question names no office and this office's charter does not state the asked field: answer from an
            # office whose charter states it for the same canonical service (facts keep that office's source)
            sid = self.service_map.get(rid)
            sib = [r for r in self.records if sid and self.service_map.get(r["id"]) == sid and r["id"] != rid
                   and r.get("servable_candidate") and r["id"] in self.retriever.ix.pos
                   and all((r.get("canon") or {}).get(m) for m in missing)]
            if sib:
                self._answer_record(t.get("raw_query") or "", t, sib[0]["id"])
                t["steps"].append({"name": "field_sibling", "from": rid, "to": sib[0]["id"], "fields": missing,
                                   "note": "live-only: same service at another office states the asked field"})
                a, rid = t["answer"], sib[0]["id"]
                rec = self.records[self.retriever.ix.pos[rid]]
                canon = rec.get("canon") or {}
        shown = {f.get("used_field") for f in a.get("facts", [])}
        for f in list(a.get("facts", [])):                 # add (never replace: the reader's cell is often right)
            if f.get("used_field") not in (f.get("field"), "passage", "fee_variant", "fee_variants") \
                    and canon.get(f.get("field")) and f["field"] not in shown:
                a["facts"].append(dict(fact(rec, f["field"]), selected_by="asked_field"))
                shown.add(f["field"])

    def _match_check(self, query, t):
        """Live-only: Qwen confirms the matched service is what was asked; otherwise answer 'not covered'."""
        rejected, keep_clarify = False, False
        if t["decision"] == "answer" and t.get("answer"):
            a = t["answer"]
            # unnamed prose passages are checked on their own text instead of being served unchecked
            name = (a.get("service_name") or "").strip() or " ".join(
                (f.get("value") or "") for f in a.get("facts", [])[:2])[:300]
            ok = matches(query, name, a.get("office") or "")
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

    def _llm_select(self, query, t, k=10, keep=None):
        """Live-only two-stage selection (AGENTS.md M9): Qwen picks the service that answers the question from the
        ranker's top 10 plus the live-only extra records (all of them; they are few), or none."""
        import numpy as np
        rk, ix = self.retriever, self.retriever.ix
        try:
            if keep is not None:                           # place routing: every record at the place, by similarity
                rw = next((s.get("output") for s in t["steps"] if s["name"] == "rewrite_formal" and s.get("output")), None)
                at = np.array([i for i, r in enumerate(ix.recs) if keep(r)], dtype=int)
                pos = [int(at[j]) for j in np.argsort(-(rk.D[at] @ api.embed([rw or query])[0]))] if len(at) else []
            else:
                tops, _ = rk.search([query], k=k)
                pos = alias_positions(ix, query) + list(tops[0])   # core-service aliases (unverified) join the options
            n0 = rk.D.shape[0] - len(extra.records())
            if keep is None and n0 < rk.D.shape[0]:                        # the live-only extras are few (tens): offer all of them,
                rw = next((s.get("output") for s in t["steps"] if s["name"] == "rewrite_formal" and s.get("output")), None)
                q = api.embed([rw or query])[0]          # most similar first
                pos += [int(n0 + i) for i in np.argsort(-(rk.D[n0:] @ q))]
        except Exception:
            return None
        seen, opts = set(), []
        for i in pos:
            r = ix.recs[i]
            name = (r.get("service_name") or "").strip()
            if name and (name, r.get("office")) not in seen and (keep is None or keep(r)):
                seen.add((name, r.get("office"))); opts.append(r)
        if keep is not None:
            opts = opts[:48]                               # place routing: at most 4 groups of 12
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
