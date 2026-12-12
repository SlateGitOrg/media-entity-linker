import math

from helpers import tiny_kb, tiny_log

from media_entity_linker.kb import LinkLog, dump_kb, dump_link_log, load_kb, load_link_log


def test_name_forms_cover_legal_alias_former_and_acronym():
    forms = dict(tiny_kb().by_id["C3"].name_forms())
    assert forms == {"apex holdings": "legal", "apex": "alias", "zenith works": "former"}
    assert dict(tiny_kb().by_id["C1"].name_forms())["mfh"] == "acronym"


def test_alias_index_marks_shared_aliases_as_ambiguous():
    kb = tiny_kb()
    assert kb.owners("meridian") == ["C1", "C2"]
    assert kb.is_ambiguous("meridian")
    assert not kb.is_ambiguous("apex")
    assert kb.owners("unknown") == []


def test_log_prior_is_smoothed_over_the_candidate_set():
    log = tiny_log()
    assert math.isclose(log.log_prior("meridian", "C1", 2), math.log(80.5 / 101))
    assert math.isclose(log.log_prior("meridian", "C2", 2), math.log(20.5 / 101))
    assert math.isclose(log.log_prior("never seen", "C1", 4), math.log(0.25))
    assert log.dominant("meridian") == "C1"
    assert log.dominant("never seen") is None


def test_link_log_normalises_alias_spelling_and_sums_counts():
    log = LinkLog([("Apex Hldgs Ltd.", "C3", 4), ("APEX HOLDINGS", "C3", 6)])
    assert log.count("apex holdings", "C3") == 10
    assert log.total("apex holdings") == 10


def test_files_round_trip(tmp_path):
    kb = tiny_kb()
    dump_kb(kb, tmp_path / "kb.jsonl")
    again = load_kb(tmp_path / "kb.jsonl")
    assert [c.to_dict() for c in again.companies] == [c.to_dict() for c in kb.companies]
    dump_link_log(tiny_log().rows(), tmp_path / "log.jsonl")
    assert load_link_log(tmp_path / "log.jsonl").rows() == tiny_log().rows()
