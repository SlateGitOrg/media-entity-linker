"""Client knowledge base and the historical confirmed-link log (alias priors)."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .normalize import normalize_name

KIND_ORDER = {"legal": 0, "alias": 1, "former": 2, "acronym": 3}


@dataclass(frozen=True, slots=True)
class Company:
    id: str
    legal_name: str
    aliases: tuple[str, ...]
    former_names: tuple[str, ...]
    acronym: str | None
    country: str
    industry: str
    executives: tuple[str, ...]
    keywords: tuple[str, ...]

    def name_forms(self) -> list[tuple[str, str]]:
        """Every (normalised key, kind) this company can be called, first kind wins per key."""
        raw: list[tuple[str, str]] = [(self.legal_name, "legal")]
        raw += [(a, "alias") for a in self.aliases]
        raw += [(f, "former") for f in self.former_names]
        if self.acronym:
            raw.append((self.acronym, "acronym"))
        seen: dict[str, str] = {}
        for name, kind in raw:
            seen.setdefault(normalize_name(name), kind)
        return sorted(seen.items())

    def profile_text(self) -> str:
        """Text the context scorer compares article windows against."""
        return " ".join([*self.keywords, self.industry, self.country])

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "legal_name": self.legal_name,
            "aliases": list(self.aliases),
            "former_names": list(self.former_names),
            "acronym": self.acronym,
            "country": self.country,
            "industry": self.industry,
            "executives": list(self.executives),
            "keywords": list(self.keywords),
        }

    @classmethod
    def from_dict(cls, d: dict) -> Company:
        return cls(
            id=d["id"],
            legal_name=d["legal_name"],
            aliases=tuple(d["aliases"]),
            former_names=tuple(d["former_names"]),
            acronym=d.get("acronym"),
            country=d["country"],
            industry=d["industry"],
            executives=tuple(d["executives"]),
            keywords=tuple(d["keywords"]),
        )


class KnowledgeBase:
    """The client book with an index from normalised name key to companies."""

    def __init__(self, companies: Iterable[Company]):
        self.companies: tuple[Company, ...] = tuple(sorted(companies, key=lambda c: c.id))
        self.by_id: dict[str, Company] = {c.id: c for c in self.companies}
        index: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for company in self.companies:
            for key, kind in company.name_forms():
                index[key].append((company.id, kind))
        self.alias_index: dict[str, list[tuple[str, str]]] = {
            k: sorted(v) for k, v in index.items()
        }

    def __len__(self) -> int:
        return len(self.companies)

    def owners(self, key: str) -> list[str]:
        return sorted({cid for cid, _ in self.alias_index.get(key, [])})

    def is_ambiguous(self, key: str) -> bool:
        return len(self.owners(key)) >= 2


def load_kb(path: str | Path) -> KnowledgeBase:
    with open(path, encoding="utf-8") as fh:
        return KnowledgeBase(Company.from_dict(json.loads(line)) for line in fh if line.strip())


def dump_kb(kb: KnowledgeBase, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for company in kb.companies:
            fh.write(json.dumps(company.to_dict(), sort_keys=True) + "\n")


class LinkLog:
    """Confirmed historical links: how often each alias was resolved to each company."""

    def __init__(self, rows: Iterable[tuple[str, str, int]] = ()):
        self.counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for alias, company_id, count in rows:
            self.counts[normalize_name(alias)][company_id] += count

    def rows(self) -> list[tuple[str, str, int]]:
        return sorted((key, cid, n) for key, per in self.counts.items() for cid, n in per.items())

    def count(self, key: str, company_id: str) -> int:
        return self.counts.get(key, {}).get(company_id, 0)

    def total(self, key: str) -> int:
        return sum(self.counts.get(key, {}).values())

    def log_prior(self, key: str, company_id: str, n_candidates: int) -> float:
        """log P(company | alias), add-half smoothed over the mention's candidate set."""
        k = max(n_candidates, 1)
        return math.log((self.count(key, company_id) + 0.5) / (self.total(key) + 0.5 * k))

    def dominant(self, key: str) -> str | None:
        per = self.counts.get(key)
        if not per:
            return None
        return sorted(per.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def load_link_log(path: str | Path) -> LinkLog:
    rows: list[tuple[str, str, int]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                rows.append((d["alias"], d["company_id"], int(d["count"])))
    return LinkLog(rows)


def dump_link_log(rows: Sequence[tuple[str, str, int]], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for alias, company_id, count in sorted(rows):
            fh.write(json.dumps({"alias": alias, "company_id": company_id, "count": count}) + "\n")
