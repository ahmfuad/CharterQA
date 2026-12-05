"""Bangla -> Latin romanization for index-side transliteration (AGENTS.md §6.6, factor "Normalization").

Banglish queries are matched against a romanized copy of every record card, so a Latin-script question never has
to pass through an (error-prone) LLM rewrite to be routed. The scheme follows common Banglish spelling
(ভ -> bh, শ/ষ -> sh, inherent vowel -> o, word-final inherent vowel dropped); `phonetic_key` then folds the spelling
variants citizens actually use (sh/s, ph/f, w/v/bh, z/j, doubled letters, ee/i, oo/u) on BOTH sides.
Deterministic, no model, no data from questions.
"""
import re
import unicodedata

CONS = {
    "ক": "k", "খ": "kh", "গ": "g", "ঘ": "gh", "ঙ": "ng", "চ": "ch", "ছ": "ch", "জ": "j", "ঝ": "jh", "ঞ": "n",
    "ট": "t", "ঠ": "th", "ড": "d", "ঢ": "dh", "ণ": "n", "ত": "t", "থ": "th", "দ": "d", "ধ": "dh", "ন": "n",
    "প": "p", "ফ": "f", "ব": "b", "ভ": "bh", "ম": "m", "য": "j", "র": "r", "ল": "l", "শ": "sh", "ষ": "sh",
    "স": "s", "হ": "h", "\u09dc": "r", "\u09dd": "rh", "\u09df": "y", "ৎ": "t",
}
VOW = {"অ": "o", "আ": "a", "ই": "i", "ঈ": "i", "উ": "u", "ঊ": "u", "ঋ": "ri", "এ": "e", "ঐ": "oi", "ও": "o", "ঔ": "ou"}
KAR = {"া": "a", "ি": "i", "ী": "i", "ু": "u", "ূ": "u", "ৃ": "ri", "ে": "e", "ৈ": "oi", "ো": "o", "ৌ": "ou"}
SIGN = {"ং": "ng", "ঃ": "h", "ঁ": "n", "\u09bc": ""}
HASANTA = "্"
DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
# phola forms: consonant + hasanta + য/ব after a consonant are mostly silent gemination in speech (ব্যবস্থা -> bebostha)
PHOLA = {"য": "", "ব": ""}


RRA, RHA, YYA = "\u09dc", "\u09dd", "\u09df"


def _nfc(s):
    # U+09DC/09DD/09DF are composition exclusions: NFC decomposes them into base + nukta; recompose explicitly
    s = unicodedata.normalize("NFC", s)
    return s.replace("\u09a1\u09bc", RRA).replace("\u09a2\u09bc", RHA).replace("\u09af\u09bc", YYA)


def romanize_word(w: str) -> str:
    out, i, n = [], 0, len(w)
    while i < n:
        c = w[i]
        if c in CONS:
            nxt = w[i + 1] if i + 1 < n else ""
            if nxt == HASANTA:                          # conjunct / phola: no inherent vowel
                after = w[i + 2] if i + 2 < n else ""
                out.append(CONS[c])
                if after in PHOLA and out[:-1]:         # phola after a consonant: drop it
                    i += 3
                    continue
                i += 2
                continue
            out.append(CONS[c])
            if nxt in KAR:
                out.append(KAR[nxt]); i += 2; continue
            if nxt in SIGN and nxt != "\u09bc":
                # inherent vowel before anusvara / visarga / chandrabindu
                out.append("o"); i += 1; continue
            # inherent vowel: kept between consonants, dropped word-finally (and after a final ৎ)
            if nxt and (nxt in CONS or nxt in VOW) and c != "ৎ":
                out.append("o")
            i += 1
            continue
        if c in VOW:
            out.append(VOW[c])
        elif c in KAR:
            out.append(KAR[c])
        elif c in SIGN:
            out.append(SIGN[c])
        elif c == HASANTA:
            pass
        else:
            out.append(c)
        i += 1
    return "".join(out)


BANGLA_WORD = re.compile(r"[ঀ-৿]+")


def romanize(text: str) -> str:
    """Romanize the Bangla runs of `text`; Latin text and digits pass through. Lowercased."""
    s = _nfc(str(text or "")).translate(DIGITS)
    return BANGLA_WORD.sub(lambda m: romanize_word(m.group(0)), s).lower()


_FOLD = [(r"[^a-z0-9]+", " "), (r"ph", "f"), (r"[wv]", "bh"), (r"z", "j"), (r"q", "k"), (r"x", "ks"),
         (r"sh|s", "s"), (r"ee|ii", "i"), (r"oo|uu", "u"), (r"ou|ow", "o"), (r"th", "t"), (r"dh", "d"),
         (r"kh", "k"), (r"gh", "g"), (r"bh", "b"), (r"jh", "j"), (r"ch", "c"), (r"y", "i"), (r"[ao]", ""),
         (r"(.)\1+", r"\1")]


def phonetic_key(text: str) -> str:
    """Coarse spelling-variant fold applied to romanized cards and Latin queries alike. a/o are dropped: they carry
    the inherent-vowel ambiguity ('namojari' ~ 'namjari', 'odhidoptor' ~ 'adhidaptar'); aspirates fold to stops."""
    s = romanize(text)
    for pat, rep in _FOLD:
        s = re.sub(pat, rep, s)
    return " ".join(s.split())
