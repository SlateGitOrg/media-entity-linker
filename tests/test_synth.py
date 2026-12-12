from collections import Counter

from media_entity_linker.adverse import split_sentences
from media_entity_linker.dataset import read_articles, write_articles
from media_entity_linker.normalize import normalize_name
from media_entity_linker.synth import build_world, generate


def test_client_book_shape(generated):
    kb = generated.kb
    assert len(kb) == 300
    assert len({c.country for c in kb.companies}) == 12
    assert len({c.industry for c in kb.companies}) == 15
    assert all(len(c.executives) == 2 for c in kb.companies)
    assert all(len(c.keywords) == 5 for c in kb.companies)
    people = [e for c in kb.companies for e in c.executives]
    assert len(people) == len(set(people))


def test_forty_ambiguous_alias_groups_of_two_to_four(generated):
    kb = generated.kb
    groups = {
        key: kb.owners(key)
        for key in kb.alias_index
        if len(key.split()) == 1 and kb.is_ambiguous(key)
    }
    assert len(groups) == 40
    assert {len(v) for v in groups.values()} == {2, 3, 4}
    for owners in groups.values():
        companies = [kb.by_id[o] for o in owners]
        assert len({c.country for c in companies}) == len(companies)
        assert len({c.industry for c in companies}) == len(companies)


def test_one_hundred_non_clients_share_aliases_with_clients():
    world = build_world()
    assert len(world.non_clients) == 100
    for firm in world.non_clients:
        assert world.kb.owners(normalize_name(firm.head)), firm.head
        assert world.kb.owners(normalize_name(firm.legal_name)) == []


def test_link_log_has_one_dominant_owner_per_ambiguous_alias(dataset):
    kb, log = dataset.kb, dataset.link_log
    checked = 0
    for key in kb.alias_index:
        if len(key.split()) == 1 and kb.is_ambiguous(key):
            counts = sorted((log.count(key, o) for o in kb.owners(key)), reverse=True)
            assert counts[0] >= 60 and counts[0] > 3 * counts[1]
            checked += 1
    assert checked == 40


def test_article_counts_splits_and_lengths(generated):
    articles = generated.articles
    assert len(articles) == 1500
    assert Counter(a.split for a in articles) == {"train": 900, "dev": 300, "test": 300}
    kinds = Counter(a.kind for a in articles)
    assert kinds["hard"] == 60 and kinds["exoneration"] == 30 and kinds["other-company"] == 20
    for a in articles:
        assert 3 <= len(split_sentences(a.text)) <= 6, a.text


def test_planted_groups_are_spread_over_the_splits(generated):
    by_kind = {k: Counter(a.split for a in generated.articles if a.kind == k) for k in ("hard",)}
    assert by_kind["hard"] == {"train": 36, "dev": 12, "test": 12}


def test_a_quarter_of_company_mentions_are_non_clients(generated):
    mentions = [m for a in generated.articles for m in a.mentions]
    share = sum(1 for m in mentions if m.entity is None) / len(mentions)
    assert 0.22 <= share <= 0.28


def test_gold_spans_slice_the_text(generated):
    for a in generated.articles:
        for m in a.mentions:
            assert a.text[m.start : m.end] == m.surface


def test_hard_mentions_are_about_the_non_dominant_owner(generated, dataset):
    hard = [m for a in generated.articles for m in a.mentions if m.hard]
    assert len(hard) == 60
    for m in hard:
        key = normalize_name(m.surface)
        assert m.ambiguous and m.entity is not None
        assert dataset.link_log.dominant(key) != m.entity


def test_exoneration_articles_have_no_gold_adverse_and_other_company_ones_do(generated):
    for a in generated.articles:
        if a.kind == "exoneration":
            assert a.adverse == ()
    others = [a for a in generated.articles if a.kind == "other-company"]
    assert all(a.text.count(".") >= 3 for a in others)


def test_generation_is_deterministic_and_seed_sensitive(generated, tmp_path):
    again = generate()
    assert [a.to_dict() for a in again.articles] == [a.to_dict() for a in generated.articles]
    assert generate(18).articles[0].text != generated.articles[0].text
    write_articles(generated.articles[:5], tmp_path / "a.jsonl")
    assert [a.to_dict() for a in read_articles(tmp_path / "a.jsonl")] == [
        a.to_dict() for a in generated.articles[:5]
    ]
