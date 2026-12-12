from hypothesis import given, settings
from hypothesis import strategies as st

from media_entity_linker.normalize import (
    jaro_winkler,
    name_similarity,
    normalize_name,
    split_legal_suffix,
    token_set_similarity,
    tokenize,
)


def test_spellings_of_one_name_share_a_key():
    keys = {
        normalize_name(n) for n in ("Apex Holdings Ltd.", "APEX HOLDINGS LIMITED", "Apex Hldgs")
    }
    assert keys == {"apex holdings"}


def test_legal_forms_are_canonicalised_and_split_off():
    assert split_legal_suffix("Acme Pvt. Ltd.") == ("acme", "pvt ltd")
    assert split_legal_suffix("Banque Lumière S.A.") == ("banque lumiere", "sa")
    assert split_legal_suffix("Nord Werke GmbH") == ("nord werke", "gmbh")
    assert split_legal_suffix("Tolle Incorporated") == ("tolle", "inc")


def test_ampersand_accents_and_punctuation():
    assert normalize_name("Müller & Söhne, Inc.") == "muller and sohne"
    assert normalize_name("Smith-Jones Intl") == "smith jones international"


def test_name_of_only_legal_forms_keeps_one_token():
    assert normalize_name("Ltd") == "ltd"


def test_tokens_carry_offsets_into_the_source():
    text = "Zeta S.A. and O'Neil's Corp."
    for tok in tokenize(text):
        assert text[tok.start : tok.end] == tok.text
    assert [t.norm for t in tokenize(text)] == ["zeta", "sa", "and", "oneil", "corp"]


def test_jaro_winkler_known_values():
    assert round(jaro_winkler("MARTHA", "MARHTA"), 3) == 0.961
    assert round(jaro_winkler("DIXON", "DICKSONX"), 3) == 0.813
    assert jaro_winkler("same", "same") == 1.0
    assert jaro_winkler("abc", "xyz") == 0.0
    assert jaro_winkler("", "abc") == 0.0


def test_token_set_similarity_ignores_order():
    assert token_set_similarity("apex holdings", "holdings apex") == 1.0
    assert token_set_similarity("apex holdings", "apex") == 0.5
    assert name_similarity("holdings apex", "apex holdings") == 1.0


@settings(max_examples=60, deadline=None, derandomize=True)
@given(st.text(alphabet="abcdefghij .&-", min_size=1, max_size=24))
def test_normalisation_is_idempotent(name):
    once = normalize_name(name)
    assert normalize_name(once) == once


@settings(max_examples=60, deadline=None, derandomize=True)
@given(st.text(alphabet="abcdefg", max_size=12), st.text(alphabet="abcdefg", max_size=12))
def test_jaro_winkler_is_symmetric_and_bounded(a, b):
    score = jaro_winkler(a, b)
    assert 0.0 <= score <= 1.0
    assert abs(score - jaro_winkler(b, a)) < 1e-12
