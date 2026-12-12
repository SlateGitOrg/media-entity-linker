"""Company mention detection.

Two detectors run over the same token stream:

* longest match over a trie of normalised alias keys from the client book;
* a capitalised-span rule: a run of capitalised words ending in a legal form
  ("Brevik Logistics Ltd") catches organisations that are not in the book.

Where they overlap the alias match wins if it reaches the end of the span (the extra
words are then a stray capitalised neighbour); otherwise the longer span wins, so
"Meridian Shipping Ltd" is not cut down to the client alias "Meridian".
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .kb import KnowledgeBase
from .normalize import Token, is_legal_suffix, tokenize

# Capitalised words that start sentences and are never the first word of a company name.
SENTENCE_STOPWORDS = frozenset(
    "the a an in on at after as shares analysts regulators prosecutors officials authorities "
    "meanwhile however earlier later yesterday today rival".split()
)
MAX_SPAN_TOKENS = 6
MAX_SUFFIX_TOKENS = 2


@dataclass(frozen=True, slots=True)
class Mention:
    start: int
    end: int
    surface: str
    key: str  # normalised name without the legal form
    source: str  # "alias" or "span"
    first_token: int
    last_token: int  # exclusive
    acronym_like: bool = False


class AliasTrie:
    """Trie over token tuples; the terminal node records whether only acronyms end there."""

    def __init__(self) -> None:
        self._root: dict = {}

    def add(self, tokens: tuple[str, ...], acronym: bool) -> None:
        node = self._root
        for tok in tokens:
            node = node.setdefault(tok, {})
        node["$"] = node.get("$", True) and acronym

    def longest(self, norms: list[str], tokens: list[Token], i: int) -> int:
        """Length in tokens of the longest alias starting at i (0 if none)."""
        node = self._root
        best = 0
        j = i
        while j < len(norms) and norms[j] in node:
            node = node[norms[j]]
            j += 1
            if "$" in node:
                acronym_only = node["$"]
                if not acronym_only or (j - i == 1 and _all_caps(tokens[i].text)):
                    best = j - i
        return best


def _all_caps(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 2 and all(c.isupper() for c in letters)


def build_trie(kb: KnowledgeBase) -> AliasTrie:
    trie = AliasTrie()
    for key, owners in kb.alias_index.items():
        acronym = all(kind == "acronym" for _, kind in owners)
        trie.add(tuple(key.split()), acronym)
    return trie


def _extend_suffix(tokens: list[Token], end: int) -> int:
    taken = 0
    while end < len(tokens) and taken < MAX_SUFFIX_TOKENS:
        tok = tokens[end]
        if tok.capitalised and is_legal_suffix(tok.norm):
            end += 1
            taken += 1
        else:
            break
    return end


def _alias_spans(tokens: list[Token], trie: AliasTrie) -> list[tuple[int, int]]:
    norms = [t.norm for t in tokens]
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(tokens):
        length = trie.longest(norms, tokens, i)
        if length:
            end = _extend_suffix(tokens, i + length)
            spans.append((i, end))
            i = end
        else:
            i += 1
    return spans


def _boundary_between(text: str, a: Token, b: Token) -> bool:
    return any(ch in ".!?;:" for ch in text[a.end : b.start])


def _suffix_spans(text: str, tokens: list[Token]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if not (tok.capitalised and is_legal_suffix(tok.norm)):
            i += 1
            continue
        suffix_end = i + 1
        while (
            suffix_end < n
            and tokens[suffix_end].capitalised
            and is_legal_suffix(tokens[suffix_end].norm)
        ):
            suffix_end += 1
        start = i
        while (
            start > 0
            and i - start < MAX_SPAN_TOKENS
            and tokens[start - 1].capitalised
            and not is_legal_suffix(tokens[start - 1].norm)
            and not _boundary_between(text, tokens[start - 1], tokens[start])
        ):
            start -= 1
        while start < i and tokens[start].norm in SENTENCE_STOPWORDS:
            start += 1
        if start < i:
            spans.append((start, suffix_end))
        i = suffix_end
    return spans


def detect_mentions(text: str, trie: AliasTrie, tokens: list[Token] | None = None) -> list[Mention]:
    tokens = tokenize(text) if tokens is None else tokens
    aliases = _alias_spans(tokens, trie)
    rules = _suffix_spans(text, tokens)
    chosen: list[tuple[int, int, str]] = [(s, e, "alias") for s, e in aliases]
    for rs, re_ in rules:
        overlapping = [a for a in chosen if a[0] < re_ and rs < a[1] and a[2] == "alias"]
        if any(a[1] == re_ for a in overlapping):
            continue  # the alias match already reaches the end of the span
        chosen = [a for a in chosen if a not in overlapping]
        chosen.append((rs, re_, "span"))
    chosen.sort()
    return [_make_mention(text, tokens, s, e, source) for s, e, source in chosen]


def _make_mention(text: str, tokens: list[Token], s: int, e: int, source: str) -> Mention:
    core_end = e
    while core_end - 1 > s and is_legal_suffix(tokens[core_end - 1].norm):
        core_end -= 1
    start, end = tokens[s].start, tokens[e - 1].end
    key = " ".join(t.norm for t in tokens[s:core_end])
    acronym_like = core_end - s == 1 and _all_caps(tokens[s].text)
    return Mention(start, end, text[start:end], key, source, s, e, acronym_like)


def mention_spans(mentions: Iterable[Mention]) -> list[tuple[int, int]]:
    return [(m.start, m.end) for m in mentions]
