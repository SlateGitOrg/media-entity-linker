"""The NIL decision: a probability threshold calibrated to a false-attribution budget."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .dataset import Split

if TYPE_CHECKING:
    from .pipeline import Linker

DEFAULT_FAR = 0.02


def is_nil(top_probability: float | None, tau: float) -> bool:
    """NIL when there is no candidate or the top probability is below tau."""
    return top_probability is None or top_probability < tau


def false_attribution_rate(
    top_probabilities: Sequence[float | None], is_client: Sequence[bool], tau: float
) -> float:
    """Share of non-client mentions that get linked to a client at threshold tau."""
    non_client = [p for p, client in zip(top_probabilities, is_client, strict=True) if not client]
    if not non_client:
        return 0.0
    return sum(1 for p in non_client if not is_nil(p, tau)) / len(non_client)


def choose_tau(
    top_probabilities: Sequence[float | None], is_client: Sequence[bool], budget: float
) -> float:
    """The smallest observed probability that keeps the false-attribution rate within budget."""
    observed = sorted({p for p in top_probabilities if p is not None})
    for tau in observed:
        if false_attribution_rate(top_probabilities, is_client, tau) <= budget:
            return tau
    return (observed[-1] + 1.0) / 2.0 if observed else 1.0


@dataclass(frozen=True, slots=True)
class Calibration:
    tau: float
    budget: float
    dev_false_attribution_rate: float
    dev_in_kb_accuracy: float
    dev_non_client_mentions: int

    def to_dict(self) -> dict:
        return {
            "budget": self.budget,
            "dev_false_attribution_rate": self.dev_false_attribution_rate,
            "dev_in_kb_accuracy": self.dev_in_kb_accuracy,
            "dev_non_client_mentions": self.dev_non_client_mentions,
        }


def calibrate(linker: Linker, train: Split, dev: Split, far: float = DEFAULT_FAR) -> Calibration:
    """Fit the ranker on the train split and choose tau on the dev split.

    The signature takes only the two splits it may read; the test split never reaches it.
    """
    linker.fit(train)
    probs: list[float | None] = []
    clients: list[bool] = []
    gold_entities: list[str | None] = []
    chosen: list[tuple[str | None, float | None]] = []
    for article in dev.articles:
        analysis = linker.analyse(article.text)
        for gold in article.mentions:
            i = analysis.index_of(gold.start, gold.end)
            top = None if i is None else linker.top_probability(analysis, i)
            probs.append(top)
            clients.append(gold.entity is not None)
            gold_entities.append(gold.entity)
            chosen.append((None if i is None else linker.model_choice(analysis, i, 0.0), top))
    tau = choose_tau(probs, clients, far)
    linker.tau = tau
    in_kb = [(g, c, p) for g, (c, p) in zip(gold_entities, chosen, strict=True) if g is not None]
    correct = sum(1 for g, c, p in in_kb if c == g and not is_nil(p, tau))
    return Calibration(
        tau=tau,
        budget=far,
        dev_false_attribution_rate=false_attribution_rate(probs, clients, tau),
        dev_in_kb_accuracy=correct / len(in_kb) if in_kb else 0.0,
        dev_non_client_mentions=sum(1 for c in clients if not c),
    )
