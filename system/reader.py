"""Pillar A reader: pick the ONE record cell that answers the asked field (extractive, attributed by construction).

Label mapping alone misses answers in headerless tables (`col_3` holding "১০০-৫০০ টাকা"), answers stated in another
column ("court fee" inside the procedure cell), and records whose asked column is empty. The reader scores every
content cell of the chosen record for the asked field and returns the best one with its own label and source_ref.
It never writes text: the answer is a verbatim cell (invariant 1), one cell per asked field (no dumping).

Scorer: LambdaRank over cell features (label->field mapping, field-specific content cues, question overlap after
removing office / service-name words, length, position), trained on DEV ONLY, evaluated out-of-fold.
Fallback when no model is available: the rule order of system/compose.py (label mapping + FALLBACK chain).
"""
import re
from pathlib import Path

import numpy as np

from ingest.label_map import map_label
from matcher.normalize import normalize, words

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "reader.txt"
FIELDS = ["fee", "processing_time", "required_documents", "documents_source", "service_place", "procedure",
          "responsible_officer", "grievance_route", "eligibility", "legal_basis", "description"]
SKIP = {"serial", "service_name", "non_service_table"}
CUES = {  # generic domain cues per field (not derived from questions)
    "fee": r"টাকা|ফি|মূল্য|৳|বিনামূল্যে|বিনা মূল্যে|ফ্রি|চার্জ|স্ট্যাম্প|ভ্যাট|tk|taka|fee|free",
    "processing_time": r"দিন|কার্যদিবস|কর্মদিবস|ঘন্টা|ঘণ্টা|মাস|সপ্তাহ|বছর|তাৎক্ষণিক|তাৎক্ষনিক|তাত্ক্ষণিক|সময়|day|hour|month",
    "required_documents": r"কাগজ|ফটোকপি|সনদ|ছবি|ফরম|সত্যায়িত|কপি|দলিল|পরিচয়পত্র|প্রত্যয়ন|আবেদনপত্র|certificate|copy|photo",
    "documents_source": r"ফরম|ওয়েবসাইট|প্রাপ্তিস্থান|অফিস|শাখা|website|www|http",
    "service_place": r"অফিস|কার্যালয়|শাখা|পরিষদ|ওয়েবসাইট|অনলাইন|কক্ষ|ভবন|বরাবর|office|online|www",
    "procedure": r"আবেদন|প্রদান|পদ্ধতি|যাচাই|জমা|অনলাইন|প্রক্রিয়া|গ্রহণ|অনুমোদন|apply|online",
    "responsible_officer": r"কর্মকর্তা|ফোন|মোবাইল|ইমেইল|ই-মেইল|পদবি|পদবী|চেয়ারম্যান|সচিব|পরিচালক|অফিসার|01\d{9}|\d{2,}-\d{4,}|@",
    "grievance_route": r"অভিযোগ|প্রতিকার|আপিল|আপীল|জিআরএস|grs",
    "eligibility": r"যোগ্যতা|বাসিন্দা|নাগরিক|শর্ত|বয়স|প্রযোজ্য",
    "legal_basis": r"আইন|বিধি|বিধিমালা|অধ্যাদেশ|পরিপত্র|প্রজ্ঞাপন|নীতিমালা",
    "description": r"",
}
CUE_RX = {f: re.compile(p) for f, p in CUES.items() if p}
QWORDS = set(normalize("কত কি কী কিভাবে কীভাবে কার কাছে কোথায় লাগবে লাগে হবে দিতে নিতে চাই জানতে সেবা সেবাটা "
                       "এই ওই একটু বলবেন ভাই আমি আমার জন্য করতে করব হয় আছে কোন কে টা টি নিয়ে ব্যাপারে "
                       "ki koto kivabe kothay lagbe hobe dite nite chai jante sheba bhai ami amar jonno korte "
                       "what how where who is the a to of for do i my").split())
NFEAT = 15


SENT = re.compile(r"(?<=[।?!\n])\s+|\s+(?=(?:[০-৯0-9]{1,2}|[কখগঘ])[\.\)।:] )")
MAX_WIN = 3


def windows(record):
    """Prose records: windows of 1..MAX_WIN consecutive sentences of the passage (boilerplate removed)."""
    from matcher.index import passage
    sents = [x.strip() for x in SENT.split(passage(record)) if x and x.strip()]
    out = []
    for i in range(len(sents)):
        for n in range(1, MAX_WIN + 1):
            if i + n <= len(sents):
                out.append(("passage", " ".join(sents[i:i + n]), "passage"))
    return out


def cells(record):
    """[(label, value, mapped_field)] content cells of a table record (serial / name cells removed);
    sentence windows for prose records."""
    if record.get("kind") == "prose":
        return windows(record)
    fr = record.get("fields_resolved") or record.get("fields") or {}
    name = normalize(record.get("service_name") or "")
    out = []
    for k, v in fr.items():
        v = str(v if v is not None else "").strip()
        if not v:
            continue
        m = map_label(k) if not re.fullmatch(r"col_\d+|\d+|[০-৯]+", k) else "unknown_column"
        if m in SKIP or (name and normalize(v) == name):
            continue
        if re.fullmatch(r"[\s0-9০-৯.()।,/-]*", v):   # bare serial / number cell with an unmapped label
            if m in ("unknown_column", "description"):
                continue
        out.append((k, v, m))
    return out


def _content_tokens(question, record):
    drop = set(words(record.get("service_name") or "")) | set(words(record.get("office") or "")) | QWORDS
    return [w for w in words(question) if w not in drop and len(w) > 1]


def _grams(s, n=3):
    s = normalize(s).replace(" ", "_")
    return {s[i:i + n] for i in range(max(len(s) - n + 1, 1))}


def features(record, field, question, cs=None):
    cs = cells(record) if cs is None else cs
    qt = _content_tokens(question, record)
    qg = set().union(*[_grams(w) for w in qt]) if qt else set()
    from system.compose import FALLBACK, field_value
    rel = set(FALLBACK.get(field, []))
    rule = normalize(field_value(record, field)[0])           # the label-rule choice, as a stacking feature
    X = np.zeros((len(cs), NFEAT), dtype=np.float32)
    for i, (k, v, m) in enumerate(cs):
        vn = normalize(v)
        cue = len(CUE_RX[field].findall(vn)) if field in CUE_RX else 0
        other = max((len(rx.findall(vn)) for f, rx in CUE_RX.items() if f != field), default=0)
        vg = _grams(v)
        X[i] = [m == field, m not in (field, "unknown_column", "description") and m in FIELDS, m == "unknown_column",
                m in rel, min(cue, 5) / 5, min(other, 5) / 5, bool(cue),
                len(qg & vg) / max(len(qg), 1), sum(w in vn for w in qt) / max(len(qt), 1),
                np.log1p(len(v)), i / max(len(cs) - 1, 1), len(cs), FIELDS.index(field) if field in FIELDS else -1,
                m == "description", bool(rule) and vn == rule]
    return X


PROSE_MODEL_PATH = ROOT / "models" / "reader_prose.txt"
_models = {}


def _load(prose=False):
    p = PROSE_MODEL_PATH if prose else MODEL_PATH
    if p not in _models:
        import lightgbm as lgb
        _models[p] = lgb.Booster(model_file=str(p)) if p.exists() else None
    return _models[p]


def select(record, field, question, model="auto"):
    """-> (label, value, mapped_field) of the best cell (table) or sentence window (prose), or None.
    `model`: "auto" | a Booster | {"table": Booster, "prose": Booster}."""
    cs = cells(record)
    if not cs:
        return None
    prose = record.get("kind") == "prose"
    if isinstance(model, dict):
        m = model.get("prose" if prose else "table")
    else:
        m = _load(prose) if model == "auto" else model
    if m is None:
        return None
    s = m.predict(features(record, field, question, cs))
    return cs[int(np.argmax(s))]
