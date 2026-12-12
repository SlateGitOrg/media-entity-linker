"""Ranking features per (mention, candidate) and a logistic-regression ranker."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .candidates import Candidate
from .kb import Company, KnowledgeBase, LinkLog
from .mentions import Mention
from .normalize import Token, name_similarity, tokenize

FEATURE_NAMES = (
    "log_prior",
    "context_cosine",
    "country_match",
    "industry_overlap",
    "executive_comention",
    "name_similarity",
    "coherence",
)
FUZZY_FLOOR = 0.9
FEATURE_SCALE = 4.0
WINDOW = 50  # tokens either side of the mention
INDUSTRY_SATURATION = 3  # industry terms needed for the overlap feature to reach 1


class FeatureExtractor:
    """Computes the feature matrix for the candidates of every mention in an article."""

    def __init__(self, kb: KnowledgeBase, link_log: LinkLog, industry_terms: dict[str, set[str]]):
        self.kb = kb
        self.link_log = link_log
        self.industry_terms = industry_terms
        self._vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        profiles = self._vectorizer.fit_transform([c.profile_text() for c in kb.companies])
        self._profiles = profiles.tocsr()
        self._row = {c.id: i for i, c in enumerate(kb.companies)}
        self._name_keys = {c.id: [k for k, _ in c.name_forms()] for c in kb.companies}
        self._exec_keys = {
            c.id: [normalize_name_plain(e) for e in c.executives] for c in kb.companies
        }
        self._country_key = {c.id: normalize_name_plain(c.country) for c in kb.companies}

    def article_features(
        self,
        tokens: Sequence[Token],
        mentions: Sequence[Mention],
        candidates: Sequence[Sequence[Candidate]],
    ) -> list[np.ndarray]:
        norms = [t.norm for t in tokens]
        padded = " " + " ".join(norms) + " "
        anchors = [
            (m.key, cs[0].company_id)
            for m, cs in zip(mentions, candidates, strict=True)
            if len(cs) == 1 and cs[0].kind in ("exact", "acronym")
        ]
        out: list[np.ndarray] = []
        for mention, cands in zip(mentions, candidates, strict=True):
            # A mention never anchors itself, nor does a repeat of the same alias:
            # coherence is evidence from *other* entities in the article.
            others = [cid for key, cid in anchors if key != mention.key]
            out.append(self._mention_features(norms, padded, mention, cands, others))
        return out

    def _mention_features(
        self,
        norms: list[str],
        padded: str,
        mention: Mention,
        cands: Sequence[Candidate],
        anchors: list[str],
    ) -> np.ndarray:
        if not cands:
            return np.zeros((0, len(FEATURE_NAMES)))
        lo = max(0, mention.first_token - WINDOW)
        hi = min(len(norms), mention.last_token + WINDOW)
        window = norms[lo : mention.first_token] + norms[mention.last_token : hi]
        window_vec = self._vectorizer.transform([" ".join(window)])
        sims = (self._profiles @ window_vec.T).toarray().ravel()
        window_set = set(window)
        rows = np.zeros((len(cands), len(FEATURE_NAMES)))
        for i, cand in enumerate(cands):
            company = self.kb.by_id[cand.company_id]
            rows[i] = (
                self.link_log.log_prior(mention.key, cand.company_id, len(cands)),
                float(sims[self._row[cand.company_id]]),
                1.0 if f" {self._country_key[cand.company_id]} " in padded else 0.0,
                self._industry_overlap(company, window_set),
                1.0 if any(f" {e} " in padded for e in self._exec_keys[cand.company_id]) else 0.0,
                self._name_similarity(mention.key, cand.company_id),
                self._coherence(company, anchors),
            )
        return rows

    def _name_similarity(self, key: str, company_id: str) -> float:
        """Best similarity to any of the company's names, rescaled so 0.9 maps to 0 and 1 to 1.

        Candidates start at the 0.9 fuzzy threshold; without the rescale the feature would
        span a tenth of its range and the regularised ranker could hardly use it.
        """
        best = max(name_similarity(key, k) for k in self._name_keys[company_id])
        return max(0.0, (best - FUZZY_FLOOR) / (1.0 - FUZZY_FLOOR))

    def _industry_overlap(self, company: Company, window_set: set[str]) -> float:
        terms = self.industry_terms.get(company.industry, set())
        return min(len(terms & window_set), INDUSTRY_SATURATION) / INDUSTRY_SATURATION

    def _coherence(self, company: Company, anchors: list[str]) -> float:
        """Mean relatedness to the unambiguous companies elsewhere in the article."""
        if not anchors:
            return 0.0
        total = 0.0
        for anchor_id in anchors:
            other = self.kb.by_id[anchor_id]
            if other.id == company.id:
                total += 1.0
            else:
                total += 0.5 * (other.country == company.country)
                total += 0.5 * (other.industry == company.industry)
        return total / len(anchors)


def normalize_name_plain(text: str) -> str:
    """Lower-cased, accent-folded token string (no legal-suffix stripping)."""
    return " ".join(t.norm for t in tokenize(text))


def derive_industry_terms(kb: KnowledgeBase) -> dict[str, set[str]]:
    """Industry vocabulary seen in the book: the union of its companies' profile keywords."""
    terms: dict[str, set[str]] = {}
    for company in kb.companies:
        terms.setdefault(company.industry, set()).update(company.keywords)
    return terms


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


class Ranker:
    """Pointwise logistic regression over candidate features."""

    def __init__(self, coef: np.ndarray | None = None, intercept: float = 0.0):
        self.coef = coef
        self.intercept = intercept

    @property
    def fitted(self) -> bool:
        return self.coef is not None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> Ranker:
        """Fit on features scaled by FEATURE_SCALE.

        Training on scaled features with scikit-learn's default L2 penalty is the same as
        a penalty 1/FEATURE_SCALE**2 times as strong on the raw features. The weights are
        mapped back, so prediction takes raw features.
        """
        model = LogisticRegression(max_iter=5000, solver="lbfgs")
        model.fit(features * FEATURE_SCALE, labels)
        self.coef = model.coef_[0] * FEATURE_SCALE
        self.intercept = float(model.intercept_[0])
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.coef is None:
            raise RuntimeError("ranker is not fitted")
        if features.shape[0] == 0:
            return np.zeros(0)
        return sigmoid(features @ self.coef + self.intercept)

    def weights(self) -> dict[str, float]:
        if self.coef is None:
            return {}
        return {name: float(w) for name, w in zip(FEATURE_NAMES, self.coef, strict=True)}


def save_model(path: str | Path, ranker: Ranker, tau: float | None, meta: dict) -> None:
    payload = {
        "features": list(FEATURE_NAMES),
        "coef": [float(x) for x in (ranker.coef if ranker.coef is not None else [])],
        "intercept": ranker.intercept,
        "tau": tau,
        "calibration": meta,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")


def load_model(path: str | Path) -> tuple[Ranker, float | None, dict]:
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    if payload["features"] != list(FEATURE_NAMES):
        raise ValueError("model was trained with a different feature set")
    coef = np.array(payload["coef"], dtype=float) if payload["coef"] else None
    tau = payload["tau"]
    return (
        Ranker(coef, payload["intercept"]),
        (None if tau is None else float(tau)),
        payload["calibration"],
    )
