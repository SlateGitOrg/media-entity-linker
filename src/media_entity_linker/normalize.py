"""Name normalisation, tokenisation and string similarity.

Similarity is implemented here (Jaro-Winkler and token-set) so the package needs no
fuzzy-matching dependency.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Legal-form tokens and the canonical spelling each one maps to.
CANONICAL_SUFFIX: dict[str, str] = {
    "ltd": "ltd",
    "limited": "ltd",
    "pvt": "pvt",
    "private": "pvt",
    "pty": "pty",
    "pte": "pte",
    "gmbh": "gmbh",
    "sa": "sa",
    "inc": "inc",
    "incorporated": "inc",
    "llc": "llc",
    "plc": "plc",
    "ag": "ag",
    "nv": "nv",
    "corp": "corp",
    "corporation": "corp",
    "co": "co",
}

ABBREVIATIONS: dict[str, str] = {
    "hldgs": "holdings",
    "hldg": "holdings",
    "grp": "group",
    "intl": "international",
    "mfg": "manufacturing",
    "svcs": "services",
    "sys": "systems",
    "bros": "brothers",
    "assoc": "associates",
}

# Dotted acronyms ("S.A."), the ampersand, then words with an optional possessive.
_TOKEN_RE = re.compile(r"(?:[^\W\d_]\.){2,}|&|[^\W_]+(?:['’][^\W_]+)*")


@dataclass(frozen=True, slots=True)
class Token:
    """A word of the source text with its character offsets and normalised form."""

    text: str
    start: int
    end: int
    norm: str

    @property
    def capitalised(self) -> bool:
        return self.text[:1].isupper()


def fold_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_token(raw: str) -> str:
    token = fold_accents(raw).lower().replace(".", "")
    if token.endswith(("'s", "’s")):
        token = token[:-2]
    token = token.replace("'", "").replace("’", "")
    if token == "&":
        return "and"
    return ABBREVIATIONS.get(token, token)


def tokenize(text: str) -> list[Token]:
    """Split text into tokens with offsets; hyphenated words become separate tokens."""
    return [
        Token(m.group(0), m.start(), m.end(), normalize_token(m.group(0)))
        for m in _TOKEN_RE.finditer(text)
    ]


def is_legal_suffix(norm: str) -> bool:
    return norm in CANONICAL_SUFFIX


def split_legal_suffix(name: str) -> tuple[str, str]:
    """Return (core key, canonical legal suffix) for a company name.

    The core key is lower-cased, accent-folded and abbreviation-expanded, with trailing
    legal-form tokens removed. At least one core token is always kept.
    """
    norms = [t.norm for t in tokenize(name)]
    cut = len(norms)
    while cut > 1 and is_legal_suffix(norms[cut - 1]):
        cut -= 1
    suffix = " ".join(CANONICAL_SUFFIX[n] for n in norms[cut:])
    return " ".join(norms[:cut]), suffix


def normalize_name(name: str) -> str:
    """The key under which two spellings of one company name compare equal."""
    return split_legal_suffix(name)[0]


def jaro(a: str, b: str) -> float:
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    window = max(max(la, lb) // 2 - 1, 0)
    a_hit = [False] * la
    b_hit = [False] * lb
    matches = 0
    for i, ca in enumerate(a):
        for j in range(max(0, i - window), min(lb, i + window + 1)):
            if not b_hit[j] and b[j] == ca:
                a_hit[i] = b_hit[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    transposed = 0
    j = 0
    for i in range(la):
        if a_hit[i]:
            while not b_hit[j]:
                j += 1
            if a[i] != b[j]:
                transposed += 1
            j += 1
    m = float(matches)
    return (m / la + m / lb + (m - transposed / 2) / m) / 3


def jaro_winkler(a: str, b: str, scale: float = 0.1) -> float:
    base = jaro(a, b)
    if base <= 0.7:
        return base
    prefix = 0
    for ca, cb in zip(a[:4], b[:4], strict=False):
        if ca != cb:
            break
        prefix += 1
    return base + prefix * scale * (1.0 - base)


def token_set_similarity(a: str, b: str) -> float:
    """Jaccard similarity of the token sets: insensitive to word order and repeats."""
    sa, sb = set(a.split()), set(b.split())
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def name_similarity(a: str, b: str) -> float:
    """Similarity of two normalised keys: the better of Jaro-Winkler and token-set."""
    return max(jaro_winkler(a, b), token_set_similarity(a, b))
