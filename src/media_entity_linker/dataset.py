"""Articles with gold annotations, the train/dev/test split and dataset files."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .kb import KnowledgeBase, LinkLog, dump_kb, dump_link_log, load_kb, load_link_log

SPLITS = ("train", "dev", "test")


@dataclass(frozen=True, slots=True)
class GoldMention:
    start: int
    end: int
    surface: str
    entity: str | None  # client id, or None for a company outside the client book
    ambiguous: bool = False  # the surface is an alias shared by two or more clients
    hard: bool = False  # planted: about the non-dominant owner of an ambiguous alias


@dataclass(frozen=True, slots=True)
class GoldAdverse:
    entity: str
    category: str
    sentence: int


@dataclass(frozen=True, slots=True)
class Article:
    id: str
    text: str
    split: str = ""
    kind: str = ""
    mentions: tuple[GoldMention, ...] = field(default=())
    adverse: tuple[GoldAdverse, ...] = field(default=())

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "split": self.split,
            "kind": self.kind,
            "text": self.text,
            "mentions": [
                {
                    "start": m.start,
                    "end": m.end,
                    "surface": m.surface,
                    "entity": m.entity,
                    "ambiguous": m.ambiguous,
                    "hard": m.hard,
                }
                for m in self.mentions
            ],
            "adverse": [
                {"entity": a.entity, "category": a.category, "sentence": a.sentence}
                for a in self.adverse
            ],
        }

    @classmethod
    def from_dict(cls, d: dict) -> Article:
        return cls(
            id=d["id"],
            text=d["text"],
            split=d.get("split", ""),
            kind=d.get("kind", ""),
            mentions=tuple(
                GoldMention(
                    m["start"],
                    m["end"],
                    m["surface"],
                    m["entity"],
                    m.get("ambiguous", False),
                    m.get("hard", False),
                )
                for m in d.get("mentions", [])
            ),
            adverse=tuple(
                GoldAdverse(a["entity"], a["category"], a["sentence"]) for a in d.get("adverse", [])
            ),
        )


@dataclass(frozen=True, slots=True)
class Split:
    name: str
    articles: tuple[Article, ...]

    def __len__(self) -> int:
        return len(self.articles)


class Dataset:
    """Knowledge base, link log and articles grouped into the three splits."""

    def __init__(self, kb: KnowledgeBase, link_log: LinkLog, articles: Iterable[Article]):
        self.kb = kb
        self.link_log = link_log
        by_split: dict[str, list[Article]] = {name: [] for name in SPLITS}
        for article in sorted(articles, key=lambda a: a.id):
            by_split[article.split].append(article)
        self._splits = {name: Split(name, tuple(items)) for name, items in by_split.items()}

    @property
    def train(self) -> Split:
        return self._splits["train"]

    @property
    def dev(self) -> Split:
        return self._splits["dev"]

    @property
    def test(self) -> Split:
        return self._splits["test"]


def write_articles(articles: Iterable[Article], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for article in sorted(articles, key=lambda a: a.id):
            fh.write(json.dumps(article.to_dict(), sort_keys=True) + "\n")


def read_articles(path: str | Path) -> list[Article]:
    with open(path, encoding="utf-8") as fh:
        return [Article.from_dict(json.loads(line)) for line in fh if line.strip()]


def write_dataset(
    directory: str | Path,
    kb: KnowledgeBase,
    link_rows: list[tuple[str, str, int]],
    articles: list[Article],
) -> None:
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    dump_kb(kb, out / "kb.jsonl")
    dump_link_log(link_rows, out / "link_log.jsonl")
    write_articles(articles, out / "articles.jsonl")


def load_dataset(directory: str | Path) -> Dataset:
    src = Path(directory)
    return Dataset(
        load_kb(src / "kb.jsonl"),
        load_link_log(src / "link_log.jsonl"),
        read_articles(src / "articles.jsonl"),
    )
