"""Gold sets for the 50 citizen questions (questions/human/citizen_50_gold.json).

A record answers question q when its service name matches q's `inc` regex (and not `exc`), its host/office matches
`host` when the question names a place or agency, and its name matches `name_loc` (e.g. the Mirpur WASA zones).
"""
import json
import re
import unicodedata

from eval.data import ROOT


def load(name="citizen_50"):
    return json.loads((ROOT / f"questions/human/{name}_gold.json").read_text(encoding="utf-8"))


def _n(x):
    return unicodedata.normalize("NFC", x or "")       # "য়" is stored both as one code point and as য + nukta


def ok(g, r):
    name = _n((r.get("service_name") or "").strip())
    if not name or not re.search(_n(g["inc"]), name) or (g.get("exc") and re.search(_n(g["exc"]), name)):
        return False
    if g.get("host") and not re.search(g["host"], f"{r.get('host', '')} {r.get('office') or ''}", re.I):
        return False
    return not g.get("name_loc") or bool(re.search(_n(g["name_loc"]), name))
