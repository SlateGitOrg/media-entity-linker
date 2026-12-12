import math

import numpy as np
from helpers import company, tiny_kb, tiny_log

from media_entity_linker.candidates import CandidateGenerator
from media_entity_linker.kb import KnowledgeBase
from media_entity_linker.mentions import build_trie, detect_mentions
from media_entity_linker.normalize import tokenize
from media_entity_linker.rank import (
    FEATURE_NAMES,
    FeatureExtractor,
    Ranker,
    derive_industry_terms,
    load_model,
    save_model,
)


def features_of(text, kb=None, log=None):
    kb = kb or tiny_kb()
    tokens = tokenize(text)
    mentions = detect_mentions(text, build_trie(kb), tokens)
    cands = [CandidateGenerator(kb).generate(m) for m in mentions]
    extractor = FeatureExtractor(kb, log or tiny_log(), derive_industry_terms(kb))
    return mentions, cands, extractor.article_features(tokens, mentions, cands)


def column(rows, name):
    return rows[:, FEATURE_NAMES.index(name)].tolist()


def test_feature_values_for_an_ambiguous_alias_with_context():
    text = (
        "Meridian said its fleet of vessels and freight ports in the United Kingdom was busy. "
        "Chief executive Anna Brandt told reporters the outlook was stable."
    )
    _, cands, feats = features_of(text)
    assert [c.company_id for c in cands[0]] == ["C1", "C2"]
    rows = feats[0]
    assert column(rows, "log_prior") == [math.log(80.5 / 101), math.log(20.5 / 101)]
    assert column(rows, "country_match") == [1.0, 0.0]
    assert column(rows, "executive_comention") == [1.0, 0.0]
    assert column(rows, "industry_overlap") == [1.0, 0.0]
    assert column(rows, "name_similarity") == [1.0, 1.0]
    cosine = column(rows, "context_cosine")
    assert cosine[0] > 0.3 and cosine[1] == 0.0


def test_features_without_context_are_zero_beyond_prior_and_name():
    _, _, feats = features_of("Meridian beat forecasts.")
    rows = feats[0]
    for name in ("context_cosine", "country_match", "industry_overlap", "executive_comention"):
        assert column(rows, name) == [0.0, 0.0]


def test_coherence_rewards_candidates_related_to_unambiguous_neighbours():
    kb = KnowledgeBase(
        [
            *tiny_kb().companies,
            company(
                id="D1",
                legal_name="Orvak Ltd",
                aliases=("Orvak",),
                country="United Kingdom",
                industry="shipping",
            ),
        ]
    )
    _, _, feats = features_of("Meridian and Orvak signed a deal.", kb)
    assert column(feats[0], "coherence") == [1.0, 0.0]


def test_a_mention_does_not_anchor_its_own_coherence():
    kb = KnowledgeBase(
        [
            *tiny_kb().companies,
            company(
                id="D1",
                legal_name="Orvak Ltd",
                aliases=("Orvak",),
                country="Spain",
                industry="retail",
            ),
        ]
    )
    _, cands, feats = features_of("Orvak beat forecasts.", kb)
    assert [c.company_id for c in cands[0]] == ["D1"]
    assert column(feats[0], "coherence") == [0.0]
    # A repeat of the same alias is not independent evidence either.
    _, _, feats = features_of("Orvak beat forecasts. Orvak shares rose.", kb)
    assert column(feats[0], "coherence") == [0.0]


def test_window_is_limited_to_fifty_tokens():
    filler = " ".join(["word"] * 60)
    near = "Meridian reported vessels freight ports results."
    far = f"Meridian reported results. {filler} vessels freight ports."
    assert column(features_of(near)[2][0], "industry_overlap") == [1.0, 0.0]
    assert column(features_of(far)[2][0], "industry_overlap") == [0.0, 0.0]


def test_ranker_learns_a_separable_rule_and_round_trips(tmp_path):
    rng = np.random.default_rng(3)
    x = rng.random((200, len(FEATURE_NAMES)))
    y = (x[:, 1] + x[:, 2] > 1.0).astype(float)
    ranker = Ranker().fit(x, y)
    assert ((ranker.predict(x) > 0.5) == (y > 0.5)).mean() > 0.9
    save_model(tmp_path / "m.json", ranker, 0.7, {"budget": 0.02})
    loaded, tau, meta = load_model(tmp_path / "m.json")
    assert tau == 0.7 and meta == {"budget": 0.02}
    assert np.allclose(loaded.predict(x), ranker.predict(x))


def test_unfitted_ranker_refuses_to_predict():
    import pytest

    with pytest.raises(RuntimeError):
        Ranker().predict(np.zeros((1, len(FEATURE_NAMES))))
