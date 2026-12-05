"""Select-then-copy baseline on the sealed TEST sets (reviewer W3): an LLM picks one record from the same top-10
candidates the learned ranker sees (frozen test rankings), and the same frozen pipeline fills the answer from it
(eval/run_system.py, no clarification, no office slot), exactly as the "Cor." column of the retrieval table.
LLM: Qwen3.5-9B through the hosted API, temperature 0, thinking off; one call per question.
Usage: CCQA_API_CACHE=eval/cache/api_cache.sqlite python3 -m eval.run_select_copy
       -> eval/results/select-copy-test/summary.json
"""
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from eval.data import ROOT, load_split, read_jsonl
from eval.run_ablation import check_seals

R = ROOT / "eval/results"
K = 10
SYS = ("You help a Bangladesh government help desk. Given a citizen's question and a numbered list of government "
       "services (each with its office), reply with the number of the one service whose charter row answers the "
       "question. Reply with the number only.")


def main():
    check_seals()
    from live import api
    recs = {}
    for l in open(ROOT / "records/records.jsonl", encoding="utf-8"):
        r = json.loads(l)
        recs[r["id"]] = r
    sets = {"name_given": ("test", load_split("test", final=True), "ranker_final-test"),
            "name_free": ("test_namefree_final", read_jsonl(ROOT / "questions/test_namefree_final.jsonl"),
                          "ranker_final_namefree-test_namefree")}
    report = {}
    for name, (split, qs, rk_dir) in sets.items():
        ours = json.loads((R / rk_dir / "rankings.json").read_text())

        def pick(q):
            ids = ours[q["q_id"]]["ids"][:K]
            lines = "\n".join(f"{i + 1}. {(recs[x].get('service_name') or '').strip()[:160] or (recs[x].get('text') or '')[:160]}"
                              f" — {(recs[x].get('office') or '')[:80]}" for i, x in enumerate(ids))
            try:
                a = api.chat([{"role": "system", "content": SYS},
                              {"role": "user", "content": f"Question: {q['text']}\n\nServices:\n{lines}"}], max_tokens=4)
                k = int(re.search(r"\d+", a).group())
            except Exception:
                k = 1
            k = k if 1 <= k <= len(ids) else 1
            return q["q_id"], [ids[k - 1]] + [x for x in ids if x != ids[k - 1]]

        with ThreadPoolExecutor(8) as ex:
            rk = {qid: {"ids": ids, "scores": [1.0] + [0.5] * (len(ids) - 1)} for qid, ids in ex.map(pick, qs)}
        d = R / f"select_copy-{split}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "rankings.json").write_text(json.dumps(rk))
        tag = "SELECT_COPY"
        subprocess.run([sys.executable, "-m", "eval.run_system", "--split", split, "--final", "--no-office-slot",
                        "--margin", "-1", "--rankings", str(d / "rankings.json"), "--tag", tag],
                       check=True, capture_output=True)
        s = json.loads((R / f"system-{split}-noslot-{tag}" / "summary.json").read_text())
        report[name] = {m: s["overall"][m] for m in ("top1_correct", "answer_correct")}
        print(name, {m: round(v["mean"], 3) for m, v in report[name].items()}, flush=True)
    (R / "select-copy-test").mkdir(exist_ok=True)
    (R / "select-copy-test" / "summary.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
