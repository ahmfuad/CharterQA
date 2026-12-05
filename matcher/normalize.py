"""Text normalization shared by matchers (AGENTS.md §6.6, factor "Normalization")."""
import re
import unicodedata

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍﻿"), None)
# keep Bangla block, Latin letters and digits; everything else becomes a space
NON_WORD = re.compile(r"[^ঀ-৿a-z0-9]+")


def normalize(text: str) -> str:
    """NFC, drop zero-width chars, Bangla digits -> ASCII, lowercase, punctuation -> space."""
    s = unicodedata.normalize("NFC", str(text or "")).translate(ZERO_WIDTH).translate(BN_DIGITS).lower()
    # NFC leaves ya-with-nukta decomposed (U+09AF U+09BC); map it to the single code point U+09DF
    s = s.replace("য়", "য়")
    return NON_WORD.sub(" ", s).strip()


def words(text: str) -> list:
    return normalize(text).split()


def char_ngrams(text: str, n_min: int = 2, n_max: int = 4) -> list:
    """Character n-grams inside word boundaries (robust to spelling variation and typos)."""
    grams = []
    for w in words(text):
        w = f" {w} "
        for n in range(n_min, n_max + 1):
            grams.extend(w[i:i + n] for i in range(max(len(w) - n + 1, 1)))
    return grams
