"""Live-only abbreviation expansion, applied to the citizen's question before matching (not part of the evaluated
system). Romanized abbreviations become romanized full names (the rewrite model then renders them in Bangla);
Bangla-script abbreviations become the Bangla full name. The abbreviation itself is kept, so nothing is lost.

Why: the rewrite model does not know many agency abbreviations ("nid" was rewritten as an invented word), and the
charters use the full names, so lexical and dense matching miss them.
"""
import re

# romanized abbreviation (case-insensitive, whole word) -> romanized full name
LATIN = {
    "nid": "jatiyo porichoy potro",
    "nid card": "jatiyo porichoy potro",
    "voter id": "jatiyo porichoy potro",
    "voter card": "jatiyo porichoy potro",
    "smart card": "smart jatiyo porichoy potro",
    "brta": "bangladesh sorok poribohon kortripokkho",
    "tin number": "korodata shonaktokoron nombor",
    "tin no": "korodata shonaktokoron nombor",
    "tin certificate": "korodata shonaktokoron nombor sonod",
    "e-tin": "korodata shonaktokoron nombor",
    "etin": "korodata shonaktokoron nombor",
    "bin number": "byabsa shonaktokoron nombor",
    "bin certificate": "byabsa shonaktokoron nombor sonod",
    "nbr": "jatiyo rajoshwo board",
    "uno": "upojela nirbahi officer",
    "ac land": "shohokari commissioner bhumi",
    "dc office": "jela proshashoker karjaloy",
    "bscic": "bangladesh khudro o kutir shilpo korporation",
    "bmet": "jonoshokti kormoshongsthan o proshikkhon buro",
    "breb": "bangladesh polli bidyutayon board",
    "bpdb": "bangladesh bidyut unnoyon board",
    "bteb": "bangladesh karigori shikkha board",
    "pcc": "police clearance certificate",
}
# Bangla-script abbreviation -> Bangla full name
BANGLA = {
    "এনআইডি": "জাতীয় পরিচয়পত্র",
    "ভোটার আইডি": "জাতীয় পরিচয়পত্র",
    "ভোটার কার্ড": "জাতীয় পরিচয়পত্র",
    "স্মার্ট কার্ড": "স্মার্ট জাতীয় পরিচয়পত্র",
    "বিআরটিএ": "বাংলাদেশ সড়ক পরিবহন কর্তৃপক্ষ",
    "টিআইএন": "করদাতা শনাক্তকরণ নম্বর",
    "ই-টিআইএন": "করদাতা শনাক্তকরণ নম্বর",
    "এনবিআর": "জাতীয় রাজস্ব বোর্ড",
    "ইউএনও": "উপজেলা নির্বাহী অফিসার",
    "এসি ল্যান্ড": "সহকারী কমিশনার (ভূমি)",
    "ডিসি অফিস": "জেলা প্রশাসকের কার্যালয়",
    "বিসিক": "বাংলাদেশ ক্ষুদ্র ও কুটির শিল্প কর্পোরেশন",
    "বিএমইটি": "জনশক্তি, কর্মসংস্থান ও প্রশিক্ষণ ব্যুরো",
    "পিসিসি": "পুলিশ ক্লিয়ারেন্স সার্টিফিকেট",
}
_LAT = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(re.escape(k) for k in sorted(LATIN, key=len, reverse=True))
                  + r")(?![A-Za-z0-9])", re.I)
_BN = re.compile(r"(?<![ঀ-৿])(" + "|".join(re.escape(k) for k in sorted(BANGLA, key=len, reverse=True))
                 + r")(?![ঀ-৿])")


def expand(text):
    """-> (expanded text, [(abbreviation, full name)]). Unchanged text and [] when nothing matches."""
    hits = []

    def lat(m):
        full = LATIN[m.group(1).lower()]
        hits.append((m.group(1), full))
        return f"{full} ({m.group(1)})"

    def bn(m):
        full = BANGLA[m.group(1)]
        hits.append((m.group(1), full))
        return f"{full} ({m.group(1)})"
    out = _BN.sub(bn, _LAT.sub(lat, text))
    return out, hits


if __name__ == "__main__":                                   # self-check
    assert expand("nid banate koto taka lage?")[0] == "jatiyo porichoy potro (nid) banate koto taka lage?"
    assert expand("NID card harai gese")[0] == "jatiyo porichoy potro (NID card) harai gese"
    assert expand("এনআইডি সংশোধন")[0] == "জাতীয় পরিচয়পত্র (এনআইডি) সংশোধন"
    assert expand("bari te jabo")[1] == [] and expand("tinkona")[1] == [] and expand("binimoy")[1] == []
    assert expand("tin din lage")[1] == [] and expand("e-tin korte chai")[1]
    assert expand("passport fee koto?") == ("passport fee koto?", [])
    print("abbrev ok")
