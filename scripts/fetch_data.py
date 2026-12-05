"""Download the runtime data that is too large for git, and check it byte for byte.

records/  is rebuilt from the public CharterBase dataset (Hugging Face, CC BY 4.0); the release stores
          `fields` as label/value pairs and canonical-service `variants` as objects, so both are converted back.
eval/kaggle_out/cpu_dense/cards_bgem3_fp16.npy  BGE-M3 card embeddings, from the GitHub release.

Usage: python3 -m scripts.fetch_data
"""
import gzip
import hashlib
import io
import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co/datasets/ahmfuad01/CharterBase/resolve/6feca99/corpus/"  # pinned CharterBase v1
GH = "https://github.com/ahmfuad/CharterQA/releases/download/v1.0/cards_bgem3_fp16.npy"
SHA = {
    "records/records.jsonl": "e9141791a97d0a66846d58d8eed469de527c5f2795e5800d10e37399d4098202",
    "records/canonical_services.jsonl": "cb0a69537aa393a628a6a2febf11150d8dc6690c6e1ce3c8c65cde0fbf357fdd",
    "records/service_map.json": "a154262853b9ce79bb745b82eb997eb48bd326ee7155814cc9b689ddb4012a83",
    "eval/kaggle_out/cpu_dense/cards_bgem3_fp16.npy": "c9aa3da91b6da474c63fbd5812dcb2ae56cd2c68250f36c4f25f56c1c80f0d05",
}


def get(url):
    r = requests.get(url, timeout=600)
    r.raise_for_status()
    return r.content


def lines(raw):
    return [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]


def dump(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def unpair(p):
    return {x["label"]: x["value"] for x in p} if isinstance(p, list) else p


def main():
    recs = lines(gzip.GzipFile(fileobj=io.BytesIO(get(HF + "records.jsonl.gz"))).read())
    # the release stores cell values as strings; these records had numbers (kept in git, a few KB)
    over = json.loads((ROOT / "records/fields_overrides.json").read_text(encoding="utf-8"))
    for r in recs:
        r.pop("charter_id", None)
        r["fields"], r["fields_resolved"] = unpair(r.get("fields")), unpair(r.get("fields_resolved"))
        r.update(over.get(r["id"], {}))
    svc = lines(get(HF + "canonical_services.jsonl"))
    for s in svc:
        s["variants"] = [[v["name"], v["count"]] for v in s.get("variants") or []]
    out = {"records/records.jsonl": dump(recs), "records/canonical_services.jsonl": dump(svc),
           "records/service_map.json": get(HF + "service_map.json"),
           "eval/kaggle_out/cpu_dense/cards_bgem3_fp16.npy": get(GH)}
    for rel, data in out.items():
        got = hashlib.sha256(data).hexdigest()
        if got != SHA[rel]:  # never write data the frozen models were not built for
            raise SystemExit(f"checksum mismatch for {rel}: {got}")
        (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / rel).write_bytes(data)
        print("ok", rel)


if __name__ == "__main__":
    main()
