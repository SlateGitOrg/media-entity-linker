"""Per-client alerts with category and evidence spans (offsets into the article)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .adverse import Attribution, split_sentences


@dataclass(frozen=True, slots=True)
class Evidence:
    kind: str  # "sentence", "mention" or "trigger"
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class Alert:
    company_id: str
    article_id: str
    category: str
    evidence: tuple[Evidence, ...]

    def sort_key(self) -> tuple[str, str, int, str]:
        first = self.evidence[0].start if self.evidence else -1
        return (self.company_id, self.article_id, first, self.category)

    def to_dict(self) -> dict:
        return {
            "company_id": self.company_id,
            "article_id": self.article_id,
            "category": self.category,
            "evidence": [
                {"kind": e.kind, "start": e.start, "end": e.end, "text": e.text}
                for e in self.evidence
            ],
        }


def build_alerts(article_id: str, text: str, attributions: Sequence[Attribution]) -> list[Alert]:
    """One alert per (client, category) in an article, evidence from every supporting sentence."""
    sentences = split_sentences(text)
    grouped: dict[tuple[str, str], list[Attribution]] = {}
    for attr in attributions:
        grouped.setdefault((attr.company_id, attr.category), []).append(attr)
    alerts: list[Alert] = []
    for (company_id, category), items in grouped.items():
        spans: dict[tuple[int, int], str] = {}
        for attr in items:
            sent = sentences[attr.sentence]
            spans[(sent.start, sent.end)] = "sentence"
            spans[(attr.mention_start, attr.mention_end)] = "mention"
            spans[(attr.trigger_start, attr.trigger_end)] = "trigger"
        evidence = tuple(
            Evidence(kind, s, e, text[s:e])
            for (s, e), kind in sorted(spans.items(), key=lambda kv: (kv[0][0], -kv[0][1]))
        )
        alerts.append(Alert(company_id, article_id, category, evidence))
    return sorted(alerts, key=Alert.sort_key)
