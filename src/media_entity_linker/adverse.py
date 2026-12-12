"""Sentence-level adverse categories with exoneration patterns and entity attachment.

A category attaches to an entity only when the entity is mentioned in the trigger
sentence, or when the sentence refers to "the company" and the entity is the last one
mentioned in the sentence before. An exoneration phrase ("cleared of", "acquitted",
"charges dropped") anywhere in a sentence cancels every category found in that sentence,
including one that is not exonerated ("cleared of fraud but sanctioned for bribery" yields
no alert). "was cleared" without "of" is not an exoneration phrase.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

CATEGORIES = ("fraud", "bribery", "sanctions", "money_laundering", "litigation")

TRIGGERS: dict[str, re.Pattern[str]] = {
    "fraud": re.compile(r"\b(?:fraud\w*|embezzl\w*|accounting irregularit\w+)", re.I),
    "bribery": re.compile(r"\b(?:brib\w+|kickbacks?|corruption)\b", re.I),
    "sanctions": re.compile(r"\b(?:sanctions?|sanctioned|blacklist\w*)\b", re.I),
    "money_laundering": re.compile(r"\b(?:money[- ]laundering|launder\w*)", re.I),
    "litigation": re.compile(r"\b(?:lawsuits?|sued|class action|litigation)\b", re.I),
}
EXONERATION = re.compile(
    r"\b(?:cleared of|acquitted|exonerated|charges (?:were )?dropped|dropped (?:all )?charges)\b",
    re.I,
)
ANAPHORA = re.compile(r"\b(?:the company|the firm|the group)\b", re.I)

# Titles and numbering never end a sentence.
_TITLES = frozenset({"mr", "mrs", "ms", "dr", "st", "no"})
# A legal form ends a sentence when a new sentence plausibly follows ("sold to Brevik Inc.
# Meridian was charged"), but not when the next word continues the name ("Acme Co. Ltd.").
_LEGAL_FORMS = frozenset({"ltd", "inc", "pvt", "co", "corp", "plc", "s.a", "llc", "gmbh"})
_NEXT_WORD = re.compile(r"[\w.]+")
_BOUNDARY = re.compile(r"[.!?]+[\"')\]]*\s+(?=[A-Z\"'(\[])")


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Trigger:
    category: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Attribution:
    """A category attached to one linked client mention."""

    company_id: str
    category: str
    sentence: int
    mention_start: int
    mention_end: int
    trigger_start: int
    trigger_end: int
    via_anaphora: bool


def _is_abbreviation(last_word: str, rest: str) -> bool:
    """True when the period after ``last_word`` does not end the sentence."""
    if last_word in _TITLES:
        return True
    if last_word not in _LEGAL_FORMS:
        return False
    nxt = _NEXT_WORD.match(rest)
    return bool(nxt) and nxt.group(0).lower().rstrip(".") in _LEGAL_FORMS


def split_sentences(text: str) -> list[Span]:
    """Sentence spans.

    A period after a title or number ("Dr.", "No.") never ends a sentence. A period after a
    legal form ("Ltd.", "Inc.") ends one when a capitalised word follows, except when that
    word is another legal form ("Acme Co. Ltd."). Known limit: a legal form followed by a
    capitalised word that continues the name ("Acme Inc. Holdings") is split wrongly.
    """
    spans: list[Span] = []
    start = 0
    for m in _BOUNDARY.finditer(text):
        before = text[start : m.start() + 1].split()
        last_word = before[-1].lower().rstrip(".") if before else ""
        if m.group(0).startswith(".") and _is_abbreviation(last_word, text[m.end() :]):
            continue
        spans.append(Span(start, m.start() + len(m.group(0).rstrip())))
        start = m.end()
    if text[start:].strip():
        spans.append(Span(start, len(text.rstrip())))
    return spans


def sentence_triggers(sentence: str, offset: int = 0) -> list[Trigger]:
    """Adverse triggers in a sentence, empty when the sentence exonerates."""
    if EXONERATION.search(sentence):
        return []
    found: list[Trigger] = []
    for category in CATEGORIES:
        m = TRIGGERS[category].search(sentence)
        if m:
            found.append(Trigger(category, offset + m.start(), offset + m.end()))
    return found


def attach_categories(text: str, links: Sequence[tuple[int, int, str | None]]) -> list[Attribution]:
    """Attach adverse categories to linked clients.

    ``links`` holds (start, end, company id or None) for each mention, sorted by offset.
    """
    sentences = split_sentences(text)
    per_sentence: list[list[tuple[int, int, str | None]]] = [[] for _ in sentences]
    for link in links:
        for i, span in enumerate(sentences):
            if span.start <= link[0] < span.end:
                per_sentence[i].append(link)
                break
    out: list[Attribution] = []
    for i, span in enumerate(sentences):
        triggers = sentence_triggers(text[span.start : span.end], span.start)
        if not triggers:
            continue
        targets = per_sentence[i]
        via_anaphora = False
        if not targets and ANAPHORA.search(text[span.start : span.end]) and i > 0:
            previous = per_sentence[i - 1]
            targets = previous[-1:]
            via_anaphora = True
        for start, end, company_id in targets:
            if company_id is None:
                continue
            for trig in triggers:
                out.append(
                    Attribution(
                        company_id, trig.category, i, start, end, trig.start, trig.end, via_anaphora
                    )
                )
    return out
