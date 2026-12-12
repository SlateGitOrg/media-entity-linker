from helpers import company, tiny_kb

from media_entity_linker.candidates import CandidateGenerator
from media_entity_linker.kb import KnowledgeBase
from media_entity_linker.mentions import build_trie, detect_mentions


def detect(text, kb=None):
    return detect_mentions(text, build_trie(kb or tiny_kb()))


def test_longest_alias_match_takes_the_legal_form_with_it():
    text = "Meridian Freight Holdings Ltd said profits rose."
    (m,) = detect(text)
    assert m.surface == "Meridian Freight Holdings Ltd"
    assert m.key == "meridian freight holdings"
    assert text[m.start : m.end] == m.surface and m.source == "alias"


def test_short_alias_and_abbreviated_alias_are_found():
    text = "Meridian beat forecasts while Apex Hldgs slipped."
    assert [(m.surface, m.key) for m in detect(text)] == [
        ("Meridian", "meridian"),
        ("Apex Hldgs", "apex holdings"),
    ]


def test_unknown_organisation_found_by_capitalised_span_rule():
    text = "Shares of Brevik Logistics Ltd fell on Monday."
    (m,) = detect(text)
    assert (m.surface, m.source, m.key) == ("Brevik Logistics Ltd", "span", "brevik logistics")


def test_span_rule_beats_an_alias_prefix_it_extends():
    text = "Meridian Shipping Ltd was named in the filing."
    (m,) = detect(text)
    assert m.surface == "Meridian Shipping Ltd" and m.key == "meridian shipping"


def test_span_does_not_cross_a_sentence_boundary_or_take_stopwords():
    (m,) = detect("Sales were Strong. Corvane Inc said so.")
    assert m.surface == "Corvane Inc"
    (m,) = detect("Rival Corvane Inc declined to comment.")
    assert m.surface == "Corvane Inc"


def test_acronym_only_matches_in_capitals():
    assert [m.surface for m in detect("MFH said profits rose.")] == ["MFH"]
    assert detect("The mfh filing was late.") == []


def test_possessive_and_punctuation_do_not_break_a_match():
    (m,) = detect("Analysts doubt Apex's outlook.")
    assert m.key == "apex" and m.surface == "Apex's"


def test_no_mentions_in_plain_text():
    assert detect("Shares were little changed in early trading.") == []


def test_acronym_mention_yields_an_acronym_candidate():
    gen = CandidateGenerator(tiny_kb())
    (m,) = detect("MFH said profits rose.")
    assert [(c.company_id, c.kind) for c in gen.generate(m)] == [("C1", "acronym")]


def test_candidates_exact_fuzzy_and_cap():
    kb = tiny_kb()
    gen = CandidateGenerator(kb)
    (m,) = detect("Meridian beat forecasts.")
    assert [(c.company_id, c.kind) for c in gen.generate(m)] == [
        ("C1", "exact"),
        ("C2", "exact"),
    ]
    (m,) = detect("Shares of Meridain Freight Holdings Ltd fell.")
    cands = gen.generate(m)
    assert cands[0].company_id == "C1" and cands[0].kind == "fuzzy" and cands[0].similarity >= 0.9
    (m,) = detect("Shares of Qwerty Zxcvb Ltd fell.")
    assert gen.generate(m) == []


def test_candidate_list_is_capped_at_ten():
    many = KnowledgeBase(
        company(
            id=f"K{i:02d}",
            legal_name=f"Shared Name {i} Ltd",
            aliases=("Shared",),
            country="X",
            industry="y",
        )
        for i in range(14)
    )
    (m,) = detect("Shared beat forecasts.", many)
    cands = CandidateGenerator(many).generate(m)
    assert len(cands) == 10
    assert [c.company_id for c in cands] == sorted(c.company_id for c in cands)
