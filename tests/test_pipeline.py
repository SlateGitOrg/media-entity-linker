import re

import numpy as np
import pytest

from media_entity_linker.alerts import Alert
from media_entity_linker.evaluate import evaluate, format_report
from media_entity_linker.pipeline import screen_articles


@pytest.fixture(scope="module")
def test_eval(linker, dataset):
    return evaluate(linker, dataset.test)


def test_candidate_recall_and_detection_on_test(test_eval):
    assert test_eval.candidate_recall >= 0.98
    assert test_eval.detection_recall >= 0.99


def test_hard_ambiguous_mentions_need_context_not_the_prior(test_eval, linker, dataset):
    assert test_eval.n_hard == 12
    assert test_eval.prior.hard_accuracy <= 0.5
    assert test_eval.full.hard_accuracy >= 0.85
    # ranking alone, before any NIL decision
    right = total = 0
    for article in dataset.test.articles:
        analysis = linker.analyse(article.text)
        for gold in article.mentions:
            if gold.hard:
                i = analysis.index_of(gold.start, gold.end)
                best = int(np.argmax(linker.probabilities(analysis, i)))
                right += analysis.candidates[i][best].company_id == gold.entity
                total += 1
    assert right / total >= 0.85


def test_nil_threshold_holds_on_the_untouched_test_split(test_eval):
    assert test_eval.full.false_attribution_rate <= 0.03
    assert test_eval.full.in_kb_accuracy >= 0.90
    assert test_eval.prior.false_attribution_rate > 0.5  # the baseline force-matches everything


def test_full_model_beats_the_prior_on_ambiguous_aliases(test_eval):
    assert test_eval.full.ambiguous_accuracy > test_eval.prior.ambiguous_accuracy + 0.2


def test_executive_comention_links_to_the_exec_s_company_against_the_prior(linker, dataset):
    kb, log = dataset.kb, dataset.link_log
    checked = 0
    for key in sorted(kb.alias_index):
        if len(key.split()) != 1 or not kb.is_ambiguous(key):
            continue
        dominant = log.dominant(key)
        target = next(kb.by_id[o] for o in kb.owners(key) if o != dominant)
        text = (
            f"{key.title()} said on Monday that results were stable. "
            f"Chief executive {target.executives[0]} told reporters the outlook was good."
        )
        analysis = linker.analyse(text)
        assert linker.prior_choice(analysis, 0) == dominant
        best = int(np.argmax(linker.probabilities(analysis, 0)))
        assert analysis.candidates[0][best].company_id == target.id, key
        # and the link that survives the tau threshold is the executive's company too
        first = linker.link(text)[0]
        assert (first.mention.start, first.company_id) == (0, target.id), key
        checked += 1
    assert checked == 40


def test_report_is_identical_across_runs(linker, dataset):
    first = format_report(evaluate(linker, dataset.test))
    second = format_report(evaluate(linker, dataset.test))
    assert first == second
    assert "prior-only" in first and "full model" in first


def test_alerts_are_identical_across_runs_and_sorted(linker, dataset):
    articles = list(dataset.test.articles)
    first = screen_articles(linker, articles)
    second = screen_articles(linker, list(reversed(articles)))
    assert [a.to_dict() for a in first] == [a.to_dict() for a in second]
    keys = [(a.company_id, a.article_id, a.evidence[0].start) for a in first]
    assert keys == sorted(keys)
    assert len(first) > 40


def test_every_evidence_span_slices_the_article_exactly(linker, dataset):
    by_id = {a.id: a for a in dataset.test.articles}
    alerts = screen_articles(linker, list(by_id.values()))
    assert alerts
    for alert in alerts:
        text = by_id[alert.article_id].text
        for e in alert.evidence:
            assert text[e.start : e.end] == e.text and e.text
        trigger = next(e for e in alert.evidence if e.kind == "trigger")
        sentence = next(e for e in alert.evidence if e.kind == "sentence")
        assert sentence.start <= trigger.start < trigger.end <= sentence.end


def test_exoneration_articles_raise_no_alert(linker, dataset):
    articles = [
        a for s in (dataset.dev, dataset.test) for a in s.articles if a.kind == "exoneration"
    ]
    assert len(articles) == 12
    assert screen_articles(linker, articles) == []


def test_adverse_sentence_about_another_company_alerts_only_that_company(linker, dataset):
    articles = [
        a for s in (dataset.dev, dataset.test) for a in s.articles if a.kind == "other-company"
    ]
    assert len(articles) == 8
    for article in articles:
        gold = {(a.entity, a.category) for a in article.adverse}
        got = {(a.company_id, a.category) for a in linker.screen(article.id, article.text)}
        assert got <= gold


def test_alert_precision_and_recall_on_test(test_eval):
    assert test_eval.alert_precision >= 0.95
    assert test_eval.alert_recall >= 0.9


def test_alert_dict_is_json_ready(linker, dataset):
    alert = screen_articles(linker, list(dataset.test.articles))[0]
    assert isinstance(alert, Alert)
    d = alert.to_dict()
    assert set(d) == {"company_id", "article_id", "category", "evidence"}
    assert re.fullmatch(r"C\d{4}", d["company_id"])


def test_tau_is_passed_through_and_never_mutates_the_linker(linker, dataset):
    before = linker.tau
    article = next(a for a in dataset.test.articles if a.adverse)
    assert linker.screen(article.id, article.text, 0.0)  # tau 0 links every candidate
    assert linker.screen(article.id, article.text, 1.1) == []  # nothing reaches tau 1.1
    evaluate(linker, dataset.dev, tau=0.9)
    assert linker.tau == before


def test_the_analysis_cache_is_bounded(dataset, monkeypatch):
    from media_entity_linker import pipeline

    monkeypatch.setattr(pipeline, "CACHE_SIZE", 3)
    small = pipeline.Linker(dataset.kb, dataset.link_log)
    texts = [a.text for a in dataset.train.articles[:6]]
    for text in texts:
        small.analyse(text)
    assert len(small._cache) == 3
    assert list(small._cache) == texts[-3:]
    small.analyse(texts[3])  # a hit moves to the most recent end
    assert list(small._cache)[-1] == texts[3]
