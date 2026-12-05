"""End-to-end evaluation of system/pipeline.py on a split (AGENTS.md §6.4 row E6/E8, §6.8, §6.9 C1).

Simulated user (§6.8): when the system asks a clarification, the user picks the gold record if it is among the
options; otherwise the interaction fails. No LLM judge: answers are checked by normalized string containment of
the gold answer in the composed fact values.

Metrics: decision mix · final record acc (after clarification) · unnecessary clarification (top-1 already gold)
         · intent acc (gold field in detected fields) · answer_contains_gold (system field) · field_mapping_ok
           (gold answer inside canon[gold field] of the gold record — isolates label mapping from routing)
Usage: python3 -m eval.run_system --split dev [--no-office-slot] [--margin 0.05] [--tag x]
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from eval.data import ROOT, load_split
from eval.metrics import summarize
from matcher.normalize import normalize
from system.compose import field_value
from system.pipeline import Pipeline


def step(trace, name):
    return next(x for x in trace["steps"] if x["name"] == name)


def contains(hay, needle):
    n = normalize(needle)
    return bool(n) and n in normalize(hay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--no-office-slot", action="store_true")
    ap.add_argument("--margin", type=float, default=None)
    ap.add_argument("--query-file", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--abstain-oof", default=None, help="eval/results/abstain-dev*/ dir: abstain where OOF P(in scope) < thr")
    ap.add_argument("--reader", default="auto", choices=["auto", "oof", "rules"],
                    help="cell reader: oof = fold model that never saw the question's office (honest dev numbers)")
    ap.add_argument("--rankings", default=None, help="precomputed first-stage rankings (q_id -> ids) instead of BM25")
    a = ap.parse_args()
    qs = load_split(a.split, final=a.final)
    p = Pipeline.load()
    if a.split.endswith("namefree") or a.split.endswith("_store"):
        pass                                           # pipeline always indexes the record store
    if a.rankings:
        from system.retrievers import PrecomputedRetriever
        p.retriever = PrecomputedRetriever(a.rankings, qs, p.records)
        if p.retriever.score_type == "ltr":            # learned-ranker scores: absolute margin
            p.cfg["margin_mode"] = "absolute"
            p.cfg["clarify_margin"] = p.cfg.get("clarify_margin_ltr", 0.0)
        elif a.margin is None:                         # score scale differs: use the margin tuned for RRF rankings
            key = "clarify_margin_precomputed_rrf" if p.retriever.score_type == "rrf" else "clarify_margin_precomputed_rerank"
            p.cfg["clarify_margin"] = p.cfg.get(key, p.cfg["clarify_margin"])
    if a.query_file:                                   # gated rewriter from cached LLM rewrites (pipeline applies the gate)
        from system.rewrite import CachedRewriter
        p.rewriter = CachedRewriter(a.query_file, qs)
    if a.no_office_slot:
        p.cfg["office_slot"] = False
    if a.margin is not None:
        p.cfg["clarify_margin"] = a.margin
    by_id = {r["id"]: r for r in p.records}
    from eval.run_retrieval import load_index
    from matcher.index import canon_host
    REP = load_index().rep            # identical copies of a record are one instance (matcher/index.py)
    rows = []
    folds = None
    if a.reader == "oof":
        import lightgbm as lgb
        md = ROOT / "models"
        fold_of = {kind: json.loads((md / f"{stem}_folds.json").read_text(encoding="utf-8"))
                   for kind, stem in (("table", "reader"), ("prose", "reader_prose"))}
        folds = {kind: [lgb.Booster(model_file=str(md / f"{stem}_fold{k}.txt")) for k in range(5)]
                 for kind, stem in (("table", "reader"), ("prose", "reader_prose"))}
    elif a.reader == "rules":
        p.cfg["reader_model"] = None
    p_in, thr = {}, None
    if a.abstain_oof:
        p_in = json.loads((Path(a.abstain_oof) / "p_in_scope_oof.json").read_text())
        thr = json.loads((Path(a.abstain_oof) / "summary.json").read_text())["threshold_oof"]
    for q in qs:
        q = {**q, "gold_record_id": REP.get(q["gold_record_id"], q["gold_record_id"])}
        if folds is not None:              # office not in any training fold -> fold 0 model (that office is unseen there too)
            g_off = canon_host(by_id.get(q["gold_record_id"], {}).get("host", ""))
            p.cfg["reader_model"] = {kind: folds[kind][fold_of[kind].get(g_off, 0)] for kind in folds}
        t = p.answer(q["text"])
        if thr is not None and p_in.get(q["q_id"], 1.0) < thr:        # in-scope question wrongly abstained (cost)
            t = {**t, "decision": "abstain", "final_record_id": None, "answer": None}
        top1 = step(t, "match")["candidates"][0]["record_id"]
        dec = t["decision"]
        final = t["final_record_id"]
        if dec.startswith("clarify"):
            opts = [o["record_id"] for o in step(t, "clarify")["options"]]
            if q["gold_record_id"] in opts:                # simulated user picks the listed gold option
                t = p.answer(q["text"], user_choice=q["gold_record_id"])
                final = t["final_record_id"]
            elif step(t, "clarify").get("open_slot") and by_id.get(q["gold_record_id"]):
                # simulated user types their office / area (the gold record's office name)
                t = p.answer(q["text"], slot_value=by_id[q["gold_record_id"]].get("office") or "")
                final = t["final_record_id"] if t["decision"] == "answer" else None
            else:
                final = None
        gold_field = q["asks_for"][0]
        detected = step(t, "intent")["asks_for"]
        ans = t.get("answer") or {}
        vals = " ".join((f["value"] or "") for f in ans.get("facts", []))
        grec = by_id.get(q["gold_record_id"], {})
        frec = by_id.get(final) if final else None
        right_office = bool(frec) and canon_host(frec["host"]) == canon_host(grec.get("host", ""))
        rows.append({
            "q_id": q["q_id"], "register": q["register"], "decision": dec,
            "top1_correct": top1 == q["gold_record_id"], "final_correct": final == q["gold_record_id"],
            "unnecessary_clarify": dec.startswith("clarify") and top1 == q["gold_record_id"],
            "intent_ok": gold_field in detected,
            "answer_contains_gold": (final == q["gold_record_id"] and contains(vals, q["gold_answer"])) if q.get("gold_answer")
                                    else (final == q["gold_record_id"] and bool(field_value(grec, gold_field)[0])),
            # answer-level (RAG metric): the shown facts contain the gold answer AND come from the gold office's charter
            "answer_correct": right_office and (contains(vals, q["gold_answer"]) if q.get("gold_answer") else
                                                bool(field_value(frec, gold_field)[0])),
            "office_correct": right_office,
            "answer_chars": len(vals) if dec == "answer" or final else 0,
            "field_mapping_ok": (bool(grec) and contains(field_value(grec, gold_field)[0], q["gold_answer"])) if q.get("gold_answer")
                                else bool(grec) and bool(field_value(grec, gold_field)[0]),
            "location_missing": "location_missing" in q.get("tags", []),
            "clarified": dec.startswith("clarify"),
            "latency_ms": t["latency_ms"],
            "answer_text": vals,               # the shown fact values (for token-recall scoring)
            "final_record_id": final,
        })
    arr = lambda sub, k: np.array([float(r[k]) for r in sub])
    keys = ["top1_correct", "final_correct", "unnecessary_clarify", "intent_ok", "answer_contains_gold", "answer_correct",
            "office_correct", "field_mapping_ok"]
    summ = {"overall": summarize({k: arr(rows, k) for k in keys}),
            "by_location": {str(lm): summarize({k: arr([r for r in rows if r["location_missing"] == lm], k) for k in keys + ["clarified"]})
                            for lm in (True, False) if any(r["location_missing"] == lm for r in rows)},
            "decisions": Counter(r["decision"] for r in rows),
            "by_register": {g: summarize({k: arr([r for r in rows if r["register"] == g], k) for k in keys})
                            for g in sorted({r["register"] for r in rows})},
            "answer_chars": {"median": float(np.median([r["answer_chars"] for r in rows if r["answer_chars"]] or [0])),
                             "p90": float(np.percentile([r["answer_chars"] for r in rows if r["answer_chars"]] or [0], 90)),
                             "gold_median": float(np.median([len(q.get("gold_answer") or "") for q in qs]))},
            "config": {k: v for k, v in p.cfg.items() if k != "reader_model"}, "reader": a.reader, "latency_ms_p50": float(np.median([r["latency_ms"] for r in rows]))}
    run_id = f"system-{a.split}" + ("-noslot" if a.no_office_slot else "") + (f"-{a.tag}" if a.tag else "")
    out = ROOT / "eval" / "results" / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    with open(out / "per_question.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(run_id, "decisions:", dict(summ["decisions"]), "| p50 latency", summ["latency_ms_p50"], "ms | answer chars",
          summ["answer_chars"])
    for k in keys:
        o = summ["overall"][k]
        print(f"  {k:22s} {o['mean']:.3f} [{o['ci95'][0]:.3f}, {o['ci95'][1]:.3f}]")
    print("  final_correct by register:", {g: v["final_correct"]["mean"] for g, v in summ["by_register"].items()})
    for lm, v in summ["by_location"].items():
        print(f"  location_missing={lm}: n={v['n']} clarified {v['clarified']['mean']:.3f} top1 {v['top1_correct']['mean']:.3f} final {v['final_correct']['mean']:.3f}")


if __name__ == "__main__":
    main()
