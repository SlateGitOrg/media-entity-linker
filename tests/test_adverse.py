import pytest

from media_entity_linker.adverse import (
    attach_categories,
    sentence_triggers,
    split_sentences,
)
from media_entity_linker.alerts import build_alerts


def links_for(text, **named):
    """(start, end, id) for each name given as Name='C1' (or None for NIL), in offset order."""
    out = []
    for name, company_id in named.items():
        start = text.index(name.replace("_", " "))
        out.append((start, start + len(name), company_id))
    return sorted(out)


@pytest.mark.parametrize(
    ("sentence", "category"),
    [
        ("Prosecutors opened a fraud investigation.", "fraud"),
        ("Staff were accused of embezzlement.", "fraud"),
        ("It was charged with bribery.", "bribery"),
        ("Regulators found kickbacks.", "bribery"),
        ("It was designated under sanctions.", "sanctions"),
        ("It was fined for money laundering.", "money_laundering"),
        ("Launderers used its accounts.", "money_laundering"),
        ("A class action was filed.", "litigation"),
        ("It was sued by a supplier.", "litigation"),
    ],
)
def test_trigger_lexicons(sentence, category):
    assert [t.category for t in sentence_triggers(sentence)] == [category]


@pytest.mark.parametrize(
    "sentence",
    [
        "Acme was cleared of fraud charges.",
        "Acme was acquitted of bribery.",
        "Money laundering charges dropped against Acme.",
        "Acme was exonerated of all fraud allegations.",
        "Prosecutors dropped all charges of bribery against Acme.",
    ],
)
def test_exoneration_cancels_the_category(sentence):
    assert sentence_triggers(sentence) == []


def test_known_limits_of_the_exoneration_rule():
    # An exoneration phrase cancels every category in its sentence, including a second one.
    mixed = "Acme was cleared of fraud but sanctioned for bribery."
    assert sentence_triggers(mixed) == []
    # "was cleared" without "of" is not an exoneration phrase, so the trigger stays.
    assert [t.category for t in sentence_triggers("Acme was cleared in the fraud case.")] == [
        "fraud"
    ]


def test_trigger_offsets_slice_the_sentence():
    text = "Acme faces a lawsuit."
    (t,) = sentence_triggers(text)
    assert text[t.start : t.end] == "lawsuit"


def test_bribery_charge_attaches_to_the_mentioned_client():
    text = "Meridian was charged with bribery."
    (a,) = attach_categories(text, links_for(text, Meridian="C1"))
    assert (a.company_id, a.category, a.sentence, a.via_anaphora) == ("C1", "bribery", 0, False)


def test_cleared_of_fraud_is_not_adverse():
    text = "Meridian was cleared of fraud charges."
    assert attach_categories(text, links_for(text, Meridian="C1")) == []


def test_adverse_sentence_about_another_company_does_not_alert_the_previous_one():
    text = "Meridian reported record profit. Brevik was charged with bribery."
    attrs = attach_categories(text, links_for(text, Meridian="C1", Brevik="C2"))
    assert [(a.company_id, a.category) for a in attrs] == [("C2", "bribery")]


def test_the_company_takes_the_last_mention_of_the_previous_sentence():
    text = "Meridian faces a probe. The company was fined for money laundering."
    (a,) = attach_categories(text, links_for(text, Meridian="C1"))
    assert (a.company_id, a.category, a.via_anaphora) == ("C1", "money_laundering", True)


def test_the_company_after_two_mentions_means_the_last_one():
    text = "Meridian sold a unit to Brevik. The company faces a fraud inquiry."
    (a,) = attach_categories(text, links_for(text, Meridian="C1", Brevik="C2"))
    assert a.company_id == "C2"


def test_anaphora_to_a_nil_mention_attaches_to_nobody():
    text = "Brevik faces a probe. The company was fined for money laundering."
    assert attach_categories(text, links_for(text, Brevik=None)) == []


def test_anaphora_does_not_reach_back_over_a_mentionless_sentence():
    text = "Meridian reported profit. Shares rose. The company faces a fraud inquiry."
    assert attach_categories(text, links_for(text, Meridian="C1")) == []


def test_trigger_with_no_company_in_sight_attaches_to_nobody():
    assert attach_categories("Fraud is rising across the sector.", []) == []


def test_sentence_split_keeps_legal_form_periods_inside_a_sentence():
    text = "Acme Ltd. said profit rose. Next quarter looks fine."
    spans = split_sentences(text)
    assert [text[s.start : s.end] for s in spans] == [
        "Acme Ltd. said profit rose.",
        "Next quarter looks fine.",
    ]


def test_alerts_quote_the_article_exactly_and_merge_sentences():
    text = "Meridian was charged with bribery. The company could face penalties over bribery."
    links = links_for(text, Meridian="C1")
    alerts = build_alerts("A1", text, attach_categories(text, links))
    assert len(alerts) == 1
    alert = alerts[0]
    assert (alert.company_id, alert.category) == ("C1", "bribery")
    for e in alert.evidence:
        assert text[e.start : e.end] == e.text
    assert {e.kind for e in alert.evidence} == {"sentence", "mention", "trigger"}
    assert sum(1 for e in alert.evidence if e.kind == "sentence") == 2


def test_alerts_are_sorted_by_client_article_and_offset():
    text = "Zed was sued. Alpha faces a fraud inquiry."
    links = links_for(text, Zed="C9", Alpha="C2")
    alerts = build_alerts("A7", text, attach_categories(text, links))
    assert [a.company_id for a in alerts] == ["C2", "C9"]


def test_sentence_split_ends_a_sentence_after_a_company_legal_form():
    text = "A unit was sold to Brevik Inc. Meridian was charged with bribery."
    assert [text[s.start : s.end] for s in split_sentences(text)] == [
        "A unit was sold to Brevik Inc.",
        "Meridian was charged with bribery.",
    ]


def test_sentence_split_keeps_stacked_legal_forms_and_titles_together():
    text = "Acme Co. Ltd. rose. Dr. Brandt spoke."
    assert [text[s.start : s.end] for s in split_sentences(text)] == [
        "Acme Co. Ltd. rose.",
        "Dr. Brandt spoke.",
    ]


def test_trigger_after_a_company_ending_a_sentence_attaches_to_the_right_company():
    text = "A unit was sold to Brevik Inc. Meridian was charged with bribery."
    links = links_for(text, Brevik="C7", Meridian="C1")
    attributions = attach_categories(text, links)
    assert [(a.company_id, a.category) for a in attributions] == [("C1", "bribery")]
