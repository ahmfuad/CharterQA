"""End-to-end citizen pipeline (Pillars C -> A), CPU, pluggable retriever.  Produces the AGENTS.md §3.3 trace.

    from system.pipeline import Pipeline
    p = Pipeline.load()                       # BM25 (char n-grams, office + service name) over the record store
    trace = p.answer("ভাই, রায়পুর ইউনিয়নে মৃত্যু নিবন্ধন করতে কত টাকা লাগে?")

Decision steps (thresholds live in config/system.json, tuned on dev only — invariant 8):
  abstain        top-1 score < abstain_threshold                      -> "not covered"
  clarify_office top candidates share the top-1 canonical service at several offices and the query names none
                 of them                                              -> "which office?" (D1 location slot)
  clarify_service top-1 and top-2 are different services with relative margin < clarify_margin
  answer         compose from the top-1 record's fields (Pillar A), with source_refs
"""
import json
import time
from pathlib import Path

from eval.data import index_text
from matcher.normalize import normalize, words
from system.compose import compose
from system.intent import detect
from system.rewrite import latin_share, needs_rewrite

ROOT = Path(__file__).resolve().parents[1]
GENERIC_OFFICE_WORDS = set(normalize(
    "ইউনিয়ন ইউনিয়ন পরিষদ উপজেলা জেলা অফিস কার্যালয় সদর পৌরসভা প্রশাসকের প্রশাসক বাংলাদেশ সরকার অধিদপ্তর "
    "বিভাগ মন্ত্রণালয় দপ্তর নং ভূমি কমিশনারের কমিশনার").split())


def load_config():
    p = ROOT / "config" / "system.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


class Pipeline:
    def __init__(self, records, service_map, retriever, cfg, rewriter=None):
        self.records, self.service_map, self.retriever, self.cfg = records, service_map, retriever, cfg
        self.rewriter = rewriter                         # callable str -> str|None (gated: Latin-script queries only)

    @classmethod
    def load(cls, retriever="ltr", current_only=True):
        """retriever: "ltr" (default — deduplicated index, romanized + office-linked lexical first stage, learned
        ranker; system/ranker.py) or "bm25" (the earlier baseline: char BM25 over office + service name)."""
        cfg = {"abstain_threshold": None, "clarify_margin": 0.05, "office_slot": True, "top_k": 20, **load_config()}
        smap_p = ROOT / "records" / "service_map.json"
        smap = json.loads(smap_p.read_text(encoding="utf-8")) if smap_p.exists() else {}
        from matcher.bm25 import BM25
        if retriever == "ltr":
            from system.ranker import LexicalRanker
            rk = LexicalRanker.load()
            recs = rk.ix.recs
            cfg["margin_mode"] = "absolute"
            cfg["clarify_margin"] = cfg.get("clarify_margin_ltr", cfg["clarify_margin"])
            p = cls(recs, smap, rk, cfg)
        elif retriever == "bm25":
            recs = [json.loads(l) for l in open(ROOT / "records" / "records.jsonl", encoding="utf-8")]
            recs = [r for r in recs if (r["is_current"] or not current_only)]
            p = cls(recs, smap, None, cfg)
            p.retriever = BM25(tokenizer="char").fit([index_text(x, "name_office") for x in recs])
        else:
            raise ValueError(retriever)
        p.bm25 = BM25(tokenizer="char").fit([index_text(x, "name_office") for x in recs])   # slot re-query fallback
        return p

    # ---------------------------------------------------------------- helpers
    def service_of(self, i):
        return self.service_map.get(self.records[i]["id"], "rec:" + self.records[i]["id"])

    def disambiguated(self, query, top1, options):
        """True if the query names something that distinguishes the top-1 record from the other office/area
        instances of the same service (office name, host, zone/area words in the service name)."""
        multi_office = len({self.records[i]["host"] for i in options}) > 1
        if multi_office and self.office_named(query, top1):   # naming the office only helps across offices
            return True
        toks = lambda i: set(words((self.records[i].get("office") or "") + " " + (self.records[i].get("service_name") or "")))
        common = set.intersection(*[toks(i) for i in options])
        distinct = toks(top1) - common - GENERIC_OFFICE_WORDS
        if not distinct:      # top-1 is the plain instance; the others add modifiers ("অটো", "ভ্যান") the query lacks
            return True
        return bool(distinct & set(words(query)))

    def office_named(self, query, i):
        q = set(words(query))
        office_tokens = set(words(self.records[i].get("office") or "")) - GENERIC_OFFICE_WORDS
        host_tok = self.records[i]["host"].split(".")[0].replace("up", "")
        return bool(office_tokens & q) or (len(host_tok) > 3 and host_tok in normalize(query).replace(" ", ""))

    # ---------------------------------------------------------------- main
    def office_match(self, i, slot_value):
        """Number of the citizen's slot words (office / area / zone) found in the record's office or service name."""
        toks = set(words(slot_value)) - GENERIC_OFFICE_WORDS
        rec = self.records[i]
        return len(toks & (set(words(rec.get("office") or "")) | set(words(rec.get("service_name") or ""))))

    def answer(self, query, rewritten=None, user_choice=None, slot_value=None):
        t0 = time.time()
        steps = [{"name": "normalize", "output": normalize(query)}]
        if rewritten is None and self.rewriter is not None and needs_rewrite(query):
            rewritten = self.rewriter(query)
        q = rewritten or query
        steps.append({"name": "rewrite_formal", "output": rewritten, "enabled": bool(rewritten),
                      "gate": {"latin_share": round(latin_share(query), 3), "threshold": 0.5}})
        top, sc = self.retriever.search([q], k=100 if slot_value else self.cfg["top_k"])
        top, sc = top[0].tolist(), sc[0].tolist()
        if slot_value:                                    # citizen typed the office / area: keep matching candidates
            def best(pairs):                              # keep the candidates matching the MOST slot words
                m = [(i, s_, self.office_match(i, slot_value)) for i, s_ in pairs]
                hi = max((x[2] for x in m), default=0)
                return [(i, s_) for i, s_, c in m if hi and c == hi]
            keep = best(zip(top, sc))
            if not keep:                                  # none in the first-stage list: lexical re-query with the slot
                t2, s2 = self.bm25.search([q + " " + slot_value], k=100)
                keep = best(zip(t2[0].tolist(), s2[0].tolist()))
            if keep:
                top, sc = [i for i, _ in keep], [s_ for _, s_ in keep]
            steps.append({"name": "slot_fill", "slot": "office_or_area", "value": slot_value, "kept": len(keep)})
        cands = [{"record_id": self.records[i]["id"], "service_id": self.service_of(i), "score": round(s, 4),
                  "office": self.records[i].get("office"), "service_name": self.records[i].get("service_name")}
                 for i, s in zip(top[:5], sc[:5])]
        steps.append({"name": "match", "candidates": cands})
        asks = detect(query)
        steps.append({"name": "intent", "asks_for": asks})

        thr = self.cfg.get("abstain_threshold")
        p_in = getattr(self.retriever, "last_p_in_scope", None)
        p_in = p_in[0] if p_in else None
        if p_in is not None and getattr(self.retriever, "abstain", None):
            thr = self.retriever.abstain["threshold"]          # tuned out-of-fold on dev (eval/run_abstain.py)
            hit = p_in < thr and not slot_value and user_choice is None
            steps.append({"name": "abstain", "triggered": hit, "p_in_scope": round(p_in, 4), "threshold": round(thr, 4)})
            if hit:
                return self._trace(query, steps, None, t0, decision="abstain")
        elif thr is not None and sc[0] < thr:
            steps.append({"name": "abstain", "triggered": True, "top1_score": sc[0], "threshold": thr})
            return self._trace(query, steps, None, t0, decision="abstain")
        else:
            steps.append({"name": "abstain", "triggered": False, "top1_score": sc[0], "threshold": thr})

        chosen = top[0]
        if user_choice is not None or slot_value:           # answer to a clarification question
            if user_choice is not None:
                chosen = next((i for i in top if self.records[i]["id"] == user_choice), chosen)
        else:
            s1 = self.service_of(top[0])
            same_service = []
            for i in top[:10]:
                if self.service_of(i) == s1 and self.records[i]["id"] not in {self.records[j]["id"] for j in same_service}:
                    same_service.append(i)
            if self.cfg["office_slot"] and len(same_service) > 1 and not s1.startswith("rec:") \
                    and not self.disambiguated(query, top[0], same_service):
                opts = [{"record_id": self.records[i]["id"], "office": self.records[i].get("office"),
                         "service_name": self.records[i].get("service_name")} for i in same_service]
                steps.append({"name": "clarify", "triggered": True, "kind": "slot", "slot": "office_or_area",
                              "open_slot": True,       # the citizen may pick an option OR type the office / area
                              "question": "কোন অফিস / ইউনিয়ন / উপজেলা / এলাকার সেবার কথা জানতে চান? নিচ থেকে বাছাই করুন বা লিখুন।",
                              "options": opts})
                return self._trace(query, steps, None, t0, decision="clarify_office")
            absolute = self.cfg.get("margin_mode") == "absolute"
            if len(top) > 1 and self.service_of(top[1]) != s1 and (sc[0] > 0 or absolute):
                margin = (sc[0] - sc[1]) if absolute else (sc[0] - sc[1]) / sc[0]
                if margin < self.cfg["clarify_margin"]:
                    opts = [{"record_id": self.records[i]["id"], "service_name": self.records[i].get("service_name"),
                             "office": self.records[i].get("office")} for i in top[:3]]
                    steps.append({"name": "clarify", "triggered": True, "kind": "service", "margin": round(margin, 4),
                                  "question": "আপনি কোন সেবার কথা জানতে চাইছেন?", "options": opts})
                    return self._trace(query, steps, None, t0, decision="clarify_service")
            steps.append({"name": "clarify", "triggered": False})
        rec = self.records[chosen]
        ans = compose(rec, asks, question=query, reader_model=self.cfg.get("reader_model", "auto"))
        ans["servable"] = bool(rec.get("servable_candidate"))
        return self._trace(query, steps, ans, t0, decision="answer", final=rec["id"])

    def _trace(self, query, steps, answer, t0, decision, final=None):
        return {"raw_query": query, "steps": steps, "decision": decision, "final_record_id": final,
                "final_service_id": self.service_map.get(final) if final else None, "answer": answer,
                "latency_ms": round((time.time() - t0) * 1000, 1)}
