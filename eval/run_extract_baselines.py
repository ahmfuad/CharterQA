"""End-to-end "retriever + field filling" baselines on the sealed TEST sets (reviewer question: does the gain come from
the ranker or only from copying record fields?).

Each retriever of eval/run_retrieval_baselines.py ranks the same deduplicated record index for the same query form;
its ranking is passed to the frozen pipeline (eval/run_system.py) with no clarification and no office slot
(--no-office-slot --margin -1), i.e. the answer is filled from the top-1 record exactly as for CharterQA's
no-interaction row. Oracle record: the gold record is ranked first. Nothing is trained or tuned.
Usage: python3 -m eval.run_extract_baselines   -> eval/results/extract-baselines-test/summary.json
"""
import json
import pickle
import subprocess
import sys

import numpy as np

from eval.data import ROOT, load_split, read_jsonl
from eval.run_ablation import check_seals
from eval.run_retrieval import CACHE, FirstStage, load_index
from eval.run_retrieval_baselines import CARDS

R = ROOT / "eval/results"
K = 20


def main():
    check_seals()
    from live import api                                    # hosted BGE-M3 (same checkpoint as the cards; cached)
    ix = load_index()
    fs = FirstStage(ix)
    D = np.load(CARDS).astype(np.float32)
    rid = [r["id"] for r in ix.recs]
    sets = {"name_given": ("test", load_split("test", final=True), "test", "ranker_final-test",
                           ROOT / "eval/kaggle_out/rerank_test/neural_test.json"),
            "name_free": ("test_namefree_final", read_jsonl(ROOT / "questions/test_namefree_final.jsonl"), "test_namefree",
                          "ranker_final_namefree-test_namefree", ROOT / "eval/kaggle_out/rerank_test/neural_test_namefree.json")}
    report = {}
    for name, (split, tq, pool_name, rk_dir, neural) in sets.items():
        Dte = pickle.load(open(CACHE / f"pool_{pool_name}.pkl", "rb"))
        forms = dict(zip(Dte["q_ids"], Dte["forms"]))
        N = json.loads(neural.read_text())
        ours = json.loads((R / rk_dir / "rankings.json").read_text())
        Q = api.embed([forms[q["q_id"]]["bn"] for q in tq])
        out = {k: {} for k in ("bm25_words", "bm25_char", "dense", "hybrid", "cross_encoder", "oracle_record")}
        for i, q in enumerate(tq):
            f = forms[q["q_id"]]
            sw = fs._scores(fs.models["full_w"], [f["bn"]])[0]
            sc = fs._scores(fs.models["name_c"], [f["bn"]])[0]
            sd = D @ Q[i]
            for key, s in (("bm25_words", sw), ("bm25_char", sc), ("dense", sd)):
                o = np.argsort(-s, kind="stable")[:K]
                out[key][q["q_id"]] = {"ids": [rid[j] for j in o], "scores": [float(s[j]) for j in o]}
            rrf = np.zeros(len(sd))
            for o in (np.argsort(-sw, kind="stable")[:1000], np.argsort(-sd, kind="stable")[:1000]):
                rrf[o] += 1.0 / (60 + np.arange(1, len(o) + 1))
            o = np.argsort(-rrf, kind="stable")[:K]
            out["hybrid"][q["q_id"]] = {"ids": [rid[j] for j in o], "scores": [float(rrf[j]) for j in o]}
            n = N[q["q_id"]]
            ce = np.maximum(n["ce_bn"], n["ce_raw"])
            o = np.argsort(-ce, kind="stable")[:K]
            out["cross_encoder"][q["q_id"]] = {"ids": [rid[n["pool"][j]] for j in o], "scores": [float(ce[j]) for j in o]}
            g = rid[ix.pos[ix.rep[q["gold_record_id"]]]]
            rest = [x for x in ours[q["q_id"]]["ids"] if x != g][:K - 1]
            out["oracle_record"][q["q_id"]] = {"ids": [g] + rest, "scores": [1.0] + [0.5] * len(rest)}
        report[name] = {}
        for key, rk in out.items():
            d = R / f"extract_{key}-{split}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "rankings.json").write_text(json.dumps(rk))
            tag = f"EXTRACT_{key}"
            subprocess.run([sys.executable, "-m", "eval.run_system", "--split", split, "--final", "--no-office-slot",
                            "--margin", "-1", "--rankings", str(d / "rankings.json"), "--tag", tag],
                           check=True, capture_output=True)
            s = json.loads((R / f"system-{split}-noslot-{tag}" / "summary.json").read_text())
            assert set(s["decisions"]) == {"answer"}, (key, s["decisions"])
            report[name][key] = {m: s["overall"][m] for m in ("top1_correct", "answer_correct")}
            print(name, key, {m: round(v["mean"], 3) for m, v in report[name][key].items()}, flush=True)
    (R / "extract-baselines-test").mkdir(exist_ok=True)
    (R / "extract-baselines-test" / "summary.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
