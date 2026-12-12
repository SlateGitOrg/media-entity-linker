"""Candidate generation: exact alias, acronym and fuzzy matches, top 10 per mention."""

from __future__ import annotations

from dataclasses import dataclass

from .kb import KnowledgeBase
from .mentions import Mention
from .normalize import name_similarity

KIND_RANK = {"exact": 0, "acronym": 1, "fuzzy": 2}
FUZZY_THRESHOLD = 0.9
TOP_K = 10
_LENGTH_SLACK = 4


@dataclass(frozen=True, slots=True)
class Candidate:
    company_id: str
    kind: str  # "exact", "acronym" or "fuzzy"
    similarity: float  # similarity of the mention key to the matched alias key
    alias_key: str


class CandidateGenerator:
    def __init__(
        self, kb: KnowledgeBase, fuzzy_threshold: float = FUZZY_THRESHOLD, top_k: int = TOP_K
    ):
        self.kb = kb
        self.fuzzy_threshold = fuzzy_threshold
        self.top_k = top_k
        # Fuzzy comparison is blocked on first letter and length to keep it cheap.
        self._blocks: dict[str, list[str]] = {}
        for key in sorted(kb.alias_index):
            self._blocks.setdefault(key[:1], []).append(key)
        self._cache: dict[tuple[str, bool], list[Candidate]] = {}

    def generate(self, mention: Mention) -> list[Candidate]:
        cache_key = (mention.key, mention.acronym_like)
        if cache_key not in self._cache:
            self._cache[cache_key] = self._generate(mention.key, mention.acronym_like)
        return list(self._cache[cache_key])

    def _generate(self, key: str, acronym_like: bool) -> list[Candidate]:
        best: dict[str, Candidate] = {}

        def offer(candidate: Candidate) -> None:
            current = best.get(candidate.company_id)
            if current is None or _order(candidate) < _order(current):
                best[candidate.company_id] = candidate

        for company_id, kind in self.kb.alias_index.get(key, []):
            if kind == "acronym" and not acronym_like:
                continue
            offer(Candidate(company_id, "acronym" if kind == "acronym" else "exact", 1.0, key))
        for alias_key in self._blocks.get(key[:1], []):
            if alias_key == key or abs(len(alias_key) - len(key)) > _LENGTH_SLACK:
                continue
            similarity = name_similarity(key, alias_key)
            if similarity < self.fuzzy_threshold:
                continue
            for company_id, kind in self.kb.alias_index[alias_key]:
                if kind != "acronym":
                    offer(Candidate(company_id, "fuzzy", similarity, alias_key))
        return sorted(best.values(), key=_order)[: self.top_k]


def _order(c: Candidate) -> tuple[int, float, str]:
    return (KIND_RANK[c.kind], -c.similarity, c.company_id)
