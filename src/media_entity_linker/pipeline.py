"""The linking pipeline: detect, generate candidates, rank, decide NIL, attach adverse media."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .adverse import attach_categories
from .alerts import Alert, build_alerts
from .candidates import Candidate, CandidateGenerator
from .dataset import Article, Split
from .kb import KnowledgeBase, LinkLog
from .mentions import Mention, build_trie, detect_mentions
from .normalize import Token, tokenize
from .rank import FeatureExtractor, Ranker, derive_industry_terms

DEFAULT_TAU = 0.5  # used only when a model file holds no calibrated tau
CACHE_SIZE = 4096  # analyses kept per Linker, least recently used dropped first


@dataclass(frozen=True)
class Analysis:
    """Everything the pipeline derives from article text before a model is applied."""

    text: str
    tokens: list[Token]
    mentions: list[Mention]
    candidates: list[list[Candidate]]
    features: list[np.ndarray]

    def index_of(self, start: int, end: int) -> int | None:
        """Index of the detected mention with exactly this span."""
        for i, m in enumerate(self.mentions):
            if m.start == start and m.end == end:
                return i
        return None


@dataclass(frozen=True, slots=True)
class Link:
    mention: Mention
    company_id: str | None  # None means NIL: the mention is nobody in the client book
    probability: float | None  # top candidate probability (None without candidates)


class Linker:
    def __init__(
        self,
        kb: KnowledgeBase,
        link_log: LinkLog,
        ranker: Ranker | None = None,
        tau: float = DEFAULT_TAU,
    ):
        self.kb = kb
        self.link_log = link_log
        self.ranker = ranker or Ranker()
        self.tau = tau
        self._trie = build_trie(kb)
        self._generator = CandidateGenerator(kb)
        self._extractor = FeatureExtractor(kb, link_log, derive_industry_terms(kb))
        self._cache: OrderedDict[str, Analysis] = OrderedDict()

    def analyse(self, text: str) -> Analysis:
        cached = self._cache.get(text)
        if cached is not None:
            self._cache.move_to_end(text)
            return cached
        tokens = tokenize(text)
        mentions = detect_mentions(text, self._trie, tokens)
        candidates = [self._generator.generate(m) for m in mentions]
        features = self._extractor.article_features(tokens, mentions, candidates)
        analysis = Analysis(text, tokens, mentions, candidates, features)
        self._cache[text] = analysis
        if len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)
        return analysis

    # -- training ----------------------------------------------------------------------

    def training_matrix(self, split: Split) -> tuple[np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for article in split.articles:
            analysis = self.analyse(article.text)
            for gold in article.mentions:
                i = analysis.index_of(gold.start, gold.end)
                if i is None or not analysis.candidates[i]:
                    continue
                xs.append(analysis.features[i])
                ys.append(
                    np.array([c.company_id == gold.entity for c in analysis.candidates[i]], float)
                )
        return np.vstack(xs), np.concatenate(ys)

    def fit(self, split: Split) -> Ranker:
        x, y = self.training_matrix(split)
        self.ranker = Ranker().fit(x, y)
        return self.ranker

    # -- decisions ---------------------------------------------------------------------

    def probabilities(self, analysis: Analysis, i: int) -> np.ndarray:
        return self.ranker.predict(analysis.features[i])

    def top_probability(self, analysis: Analysis, i: int) -> float | None:
        if not analysis.candidates[i]:
            return None
        return float(self.probabilities(analysis, i).max())

    def prior_choice(self, analysis: Analysis, i: int) -> str | None:
        """Prior-only baseline: the candidate with the highest alias prior, never NIL."""
        cands = analysis.candidates[i]
        if not cands:
            return None
        priors = analysis.features[i][:, 0]
        return cands[int(np.argmax(priors))].company_id  # argmax keeps candidate order on ties

    def model_choice(self, analysis: Analysis, i: int, tau: float | None = None) -> str | None:
        cands = analysis.candidates[i]
        if not cands:
            return None
        probs = self.probabilities(analysis, i)
        best = int(np.argmax(probs))
        threshold = self.tau if tau is None else tau
        return cands[best].company_id if probs[best] >= threshold else None

    def link(self, text: str, tau: float | None = None) -> list[Link]:
        analysis = self.analyse(text)
        return [
            Link(m, self.model_choice(analysis, i, tau), self.top_probability(analysis, i))
            for i, m in enumerate(analysis.mentions)
        ]

    def screen(self, article_id: str, text: str, tau: float | None = None) -> list[Alert]:
        links = self.link(text, tau)
        attributions = attach_categories(
            text, [(link.mention.start, link.mention.end, link.company_id) for link in links]
        )
        return build_alerts(article_id, text, attributions)


def screen_articles(linker: Linker, articles: list[Article]) -> list[Alert]:
    alerts: list[Alert] = []
    for article in sorted(articles, key=lambda a: a.id):
        alerts.extend(linker.screen(article.id, article.text))
    return sorted(alerts, key=Alert.sort_key)
