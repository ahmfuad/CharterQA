"""Shared loaders for the corpus and question splits."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "external/kaggle/ccc-dataset/services_master.jsonl"
QUESTIONS = ROOT / "questions"


def read_jsonl(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


STORE = ROOT / "records/records.jsonl"


def load_corpus(kind: str = "frozen") -> list:
    """frozen = original corpus (fixed for the name-given dev/test comparisons);
    store = current records of the record store (needed for name-free questions generated from new sources)."""
    if kind == "store":
        return [r for r in read_jsonl(STORE) if r["is_current"]]
    return read_jsonl(CORPUS)


def load_split(split: str, final: bool = False) -> list:
    """Invariant 8: the test split is sealed. It may only be loaded for a final, logged run."""
    if split.startswith("test") and not final:
        raise PermissionError("test split is sealed; pass final=True only for the frozen final run (PLAN.md P6.5)")
    return read_jsonl(QUESTIONS / f"{split}.jsonl")


def index_text(rec: dict, view: str) -> str:
    """What a record looks like to a matcher (AGENTS.md §6.6 factor "Index text")."""
    office = rec.get("office") or ""
    name = rec.get("service_name") or ""
    if view == "name":
        return name
    if view == "name_office":
        return f"{office} {name}"
    if view == "full":
        return rec.get("text") or f"{office} {name} " + " ".join(str(v) for v in (rec.get("fields") or {}).values())
    raise ValueError(view)
