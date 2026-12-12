"""Small hand-built fixtures shared by the unit tests."""

from __future__ import annotations

from media_entity_linker.kb import Company, KnowledgeBase, LinkLog


def company(**kw) -> Company:
    base = {
        "aliases": (),
        "former_names": (),
        "acronym": None,
        "executives": (),
        "keywords": (),
    }
    return Company(**{**base, **kw})


def tiny_kb() -> KnowledgeBase:
    return KnowledgeBase(
        [
            company(
                id="C1",
                legal_name="Meridian Freight Holdings Ltd",
                aliases=("Meridian",),
                acronym="MFH",
                country="United Kingdom",
                industry="shipping",
                executives=("Anna Brandt", "Omar Haddad"),
                keywords=("vessels", "freight", "ports"),
            ),
            company(
                id="C2",
                legal_name="Meridian Biotech GmbH",
                aliases=("Meridian",),
                country="Germany",
                industry="pharmaceuticals",
                executives=("Lena Moreau", "Paulo Ferreira"),
                keywords=("drugs", "trials", "clinical"),
            ),
            company(
                id="C3",
                legal_name="Apex Holdings Ltd",
                aliases=("Apex",),
                former_names=("Zenith Works Ltd",),
                country="France",
                industry="steel",
                executives=("Ines Laurent", "Karl Novak"),
                keywords=("alloys", "furnaces", "billets"),
            ),
        ]
    )


def tiny_log() -> LinkLog:
    return LinkLog([("Meridian", "C1", 80), ("Meridian", "C2", 20), ("Apex", "C3", 30)])
