"""Seeded generator for the client book, the confirmed-link log and the news articles.

Properties, all deterministic for a seed:

* 300 fictional clients with morpheme-built names, 12 countries, 15 industries and two
  executives each. 40 alias groups (a short name shared by 2-4 clients) cover 110 of them.
* 100 non-client companies that share a short alias with a client. Their country and
  industry differ from those of the clients that share the alias.
* A link log in which each ambiguous alias has one dominant client.
* 1,500 articles of 3-6 sentences. 25% of company mentions are non-clients. Planted: 60 hard
  ambiguous mentions about the non-dominant owner of an alias, 30 exoneration articles and
  20 articles whose adverse sentence concerns another company than the one just before it.
* A 60/20/20 split by article, stratified over the planted groups.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from .dataset import SPLITS, Article, GoldAdverse, GoldMention
from .kb import Company, KnowledgeBase
from .normalize import normalize_name
from .synth_vocab import (
    ANAPHORIC_TRIGGERS,
    CATEGORY_OF_KIND,
    CLUES,
    COUNTRIES,
    ENDINGS,
    FILLERS,
    FIRST_NAMES,
    HEADLINES,
    INDUSTRIES,
    LAST_NAMES,
    MA_FOLLOWUP,
    MIDDLES,
    NEUTRAL_FOLLOWUPS,
    ONSETS,
    QUARTERS,
    SECOND_COMPANY,
    WEEKDAYS,
)

SEED = 17
N_CLIENTS = 300
GROUP_SIZES = [2] * 18 + [3] * 14 + [4] * 8  # 40 groups, 110 clients
N_NON_CLIENTS = 100
N_ARTICLES = 1500
N_HARD = 60
N_EXONERATION = 30
N_OTHER_COMPANY = 20
NON_CLIENT_SHARE = 0.25
NON_DOMINANT_WEIGHT = 0.3
EXEC_ONLY_SHARE = 0.1  # mentions whose only evidence is an executive's name
COUNTRY_LEGAL = dict(COUNTRIES)
ADVERSE_KINDS = ("fraud", "bribery", "sanctions", "laundering", "lawsuit")
REGULAR_KINDS = ("earnings", "ma", "launch", *ADVERSE_KINDS)
KIND_WEIGHTS = (12, 10, 10, 9, 9, 9, 9, 9)


@dataclass
class Firm:
    """A company in the generated world, client or not."""

    id: str
    head: str
    sector_word: str
    country: str
    industry: str
    executives: tuple[str, ...]
    is_client: bool
    keywords: tuple[str, ...] = ()
    legal_name: str = ""
    former: str | None = None
    acronym: str | None = None
    group: int | None = None
    dominant: bool = False


@dataclass
class World:
    clients: list[Firm]
    non_clients: list[Firm]
    kb: KnowledgeBase
    link_rows: list[tuple[str, str, int]]
    groups: dict[int, list[Firm]] = field(default_factory=dict)


@dataclass
class Generated:
    kb: KnowledgeBase
    link_rows: list[tuple[str, str, int]]
    articles: list[Article]


class _Names:
    """Unique heads and executive names."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.heads: set[str] = set()
        self.people: set[str] = set()

    def head(self) -> str:
        while True:
            h = self.rng.choice(ONSETS) + self.rng.choice(MIDDLES) + self.rng.choice(ENDINGS)
            if h not in self.heads:
                self.heads.add(h)
                return h

    def person(self) -> str:
        while True:
            n = f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}"
            if n not in self.people:
                self.people.add(n)
                return n


def build_world(seed: int = SEED) -> World:
    rng = random.Random(seed)
    names = _Names(rng)
    industries = sorted(INDUSTRIES)
    country_names = [c for c, _ in COUNTRIES]

    def make(head, country, industry, group=None, client=True) -> Firm:
        sector = INDUSTRIES[industry][0]
        return Firm(
            id="",
            head=head,
            sector_word=sector,
            country=country,
            industry=industry,
            executives=(names.person(), names.person()),
            keywords=tuple(sorted(rng.sample(INDUSTRIES[industry][1], 5))),
            is_client=client,
            group=group,
        )

    clients: list[Firm] = []
    groups: dict[int, list[Firm]] = {}
    for g, size in enumerate(GROUP_SIZES):
        head = names.head()
        members = [
            make(head, c, i, g)
            for c, i in zip(
                rng.sample(country_names, size), rng.sample(industries, size), strict=True
            )
        ]
        members[0].dominant = True
        groups[g] = members
        clients.extend(members)
    while len(clients) < N_CLIENTS:
        clients.append(make(names.head(), rng.choice(country_names), rng.choice(industries)))
    rng.shuffle(clients)
    for n, firm in enumerate(clients, start=1):
        firm.id = f"C{n:04d}"
        firm.legal_name = f"{firm.head} {firm.sector_word} {COUNTRY_LEGAL[firm.country]}"

    taken_alias_keys = {normalize_name(f.head) for f in clients} | {
        normalize_name(f"{f.head} {f.sector_word}") for f in clients
    }
    acronyms: set[str] = set()
    for firm in clients:
        if rng.random() < 0.25:
            old = f"{names.head()} {firm.sector_word}"
            firm.former = f"{old} {COUNTRY_LEGAL[firm.country]}"
            taken_alias_keys.add(normalize_name(old))
        if rng.random() < 0.4:
            acr = (firm.head[:2] + firm.sector_word[0]).upper()
            if acr not in acronyms and normalize_name(acr) not in taken_alias_keys:
                acronyms.add(acr)
                firm.acronym = acr

    # Non-clients: one per alias group head, the rest sharing an ordinary client's head.
    heads_by_client: dict[str, list[Firm]] = {}
    for firm in clients:
        heads_by_client.setdefault(firm.head, []).append(firm)
    group_heads = [members[0].head for members in groups.values()]
    ordinary_heads = sorted(h for h, fs in heads_by_client.items() if len(fs) == 1)
    shared_heads = group_heads + rng.sample(ordinary_heads, N_NON_CLIENTS - len(group_heads))
    non_clients: list[Firm] = []
    for n, head in enumerate(shared_heads, start=1):
        twins = heads_by_client[head]
        twin_industries = {t.industry for t in twins}
        twin_countries = {t.country for t in twins}
        industry = rng.choice([i for i in industries if i not in twin_industries])
        word = INDUSTRIES[industry][0]
        country = rng.choice([c for c in country_names if c not in twin_countries])
        firm = make(head, country, industry, client=False)
        firm.id = f"N{n:04d}"
        firm.sector_word = word
        firm.legal_name = f"{head} {word} {COUNTRY_LEGAL[country]}"
        non_clients.append(firm)
    rng.shuffle(non_clients)

    companies: list[Company] = []
    link_rows: list[tuple[str, str, int]] = []
    for firm in clients:
        core = f"{firm.head} {firm.sector_word}"
        aliases = (firm.head, core)
        companies.append(
            Company(
                id=firm.id,
                legal_name=firm.legal_name,
                aliases=aliases,
                former_names=(firm.former,) if firm.former else (),
                acronym=firm.acronym,
                country=firm.country,
                industry=firm.industry,
                executives=firm.executives,
                keywords=firm.keywords,
            )
        )
        shared = firm.group is not None
        head_count = (
            rng.randint(60, 90)
            if firm.dominant
            else rng.randint(3, 12)
            if shared
            else rng.randint(5, 40)
        )
        link_rows.append((firm.head, firm.id, head_count))
        for alias in (core, firm.legal_name, firm.former, firm.acronym):
            if alias:
                link_rows.append((alias, firm.id, rng.randint(5, 40)))
    return World(clients, non_clients, KnowledgeBase(companies), link_rows, groups)


# -- articles ---------------------------------------------------------------------------


@dataclass
class Actor:
    firm: Firm
    surface: str
    hard: bool = False
    clues: tuple[str, ...] = ("industry",)

    @property
    def entity(self) -> str | None:
        return self.firm.id if self.firm.is_client else None


class _Composer:
    """Builds article text sentence by sentence while tracking mention offsets."""

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.text = ""
        self.sentence_count = 0
        self.mentions: list[GoldMention] = []
        self.adverse: list[GoldAdverse] = []
        self._hard: set[str] = set()

    def add(
        self,
        template: str,
        actors: dict[str, Actor],
        extras: dict[str, str] | None = None,
        adverse: tuple[tuple[str, str], ...] = (),
    ) -> None:
        extras = extras or {}
        if self.text:
            self.text += " "
        for part in re.split(r"(\{\w+\})", template):
            name = part[1:-1] if part.startswith("{") and part.endswith("}") else None
            if name in actors:
                actor = actors[name]
                start = len(self.text)
                self.text += actor.surface
                key = normalize_name(actor.surface)
                self.mentions.append(
                    GoldMention(
                        start,
                        len(self.text),
                        actor.surface,
                        actor.entity,
                        ambiguous=self.kb.is_ambiguous(key),
                        hard=actor.hard,
                    )
                )
            elif name in extras:
                self.text += extras[name]
            else:
                self.text += part
        for slot, category in adverse:
            entity = actors[slot].entity
            if entity is not None:
                self.adverse.append(GoldAdverse(entity, category, self.sentence_count))
        self.sentence_count += 1


class _ArticleFactory:
    def __init__(self, world: World, rng: random.Random):
        self.world = world
        self.rng = rng
        self.twins: dict[str, list[Firm]] = {}
        for firm in world.clients:
            self.twins.setdefault(firm.head, []).append(firm)
        self.client_weights = [
            1.0 if (f.group is None or f.dominant) else NON_DOMINANT_WEIGHT for f in world.clients
        ]

    def _surface(self, firm: Firm) -> str:
        rng = self.rng
        legal = firm.legal_name
        if not firm.is_client:
            return firm.head if rng.random() < 0.7 else self._variant(legal)
        roll = rng.random()
        if roll < 0.5:
            return firm.head
        if roll < 0.65:
            return f"{firm.head} {firm.sector_word}"
        if roll < 0.90:
            return self._variant(legal)
        if roll < 0.95 and firm.acronym:
            return firm.acronym
        if firm.former and roll >= 0.95:
            return firm.former
        return firm.head

    def _variant(self, legal: str) -> str:
        rng = self.rng
        roll = rng.random()
        if roll < 0.03:
            return legal.upper()
        if roll < 0.06:
            head, word, *rest = legal.split(" ")
            if len(word) >= 5:
                i = rng.randrange(1, len(word) - 2)
                word = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
            return " ".join([head, word, *rest])
        if legal.endswith(" Ltd") and roll < 0.3:
            return legal[: -len("Ltd")] + "Limited"
        return legal

    def actor(
        self, *, client: bool | None = None, hard: bool = False, exclude: tuple[str, ...] = ()
    ) -> Actor:
        rng = self.rng
        if hard:
            group = rng.choice(sorted(self.world.groups))
            firm = rng.choice([f for f in self.world.groups[group] if not f.dominant])
            clues = ("industry", *_pick_subset(rng, ("country", "executive")))
            return Actor(firm, firm.head, hard=True, clues=clues)
        is_client = rng.random() >= NON_CLIENT_SHARE if client is None else client
        if is_client:
            while True:
                firm = rng.choices(self.world.clients, self.client_weights)[0]
                if firm.id not in exclude:
                    break
        else:
            firm = rng.choice(self.world.non_clients)
        if rng.random() < EXEC_ONLY_SHARE:
            return Actor(firm, self._surface(firm), clues=("executive",))
        clues = ["industry"]
        if rng.random() < 0.5:
            clues.append("country")
        if rng.random() < 0.3:
            clues.append("executive")
        return Actor(firm, self._surface(firm), clues=tuple(clues))

    def partner(self, a: Actor, **kwargs) -> Actor:
        """A second company for the article that does not accidentally describe a twin of a.

        A twin is another client with the same short alias. If the second company's industry
        or country matched a twin's, the article would carry real evidence for the wrong
        company. Name look-alikes (similar heads in one industry) are left in on purpose.
        """
        for _ in range(50):
            b = self.actor(exclude=(a.firm.id,), **kwargs)
            if not (self._clashes(a.firm, b.firm) or self._clashes(b.firm, a.firm)):
                return b
        return self.actor(client=False)

    def _clashes(self, x: Firm, y: Firm) -> bool:
        twins = [t for t in self.twins.get(x.head, []) if t.id != x.id]
        return any(t.industry == y.industry or t.country == y.country for t in twins)

    def clue_sentences(self, actor: Actor, composer: _Composer, *, brief: bool = False) -> None:
        """Sentences that describe the actor without naming it (one sentence when brief)."""
        rng = self.rng
        firm = actor.firm
        terms = rng.sample(firm.keywords, 3)
        extras = {
            "country": firm.country,
            "t1": terms[0],
            "t2": terms[1],
            "t3": terms[2],
            "exec": rng.choice(firm.executives),
        }
        clues = set(actor.clues)
        if brief and clues == {"executive"}:
            clues = {"industry"}  # a one-sentence description needs something to say
        if "industry" in clues and "country" in clues:
            composer.add(CLUES["country+industry"], {}, extras)
        elif "industry" in clues:
            composer.add(CLUES["industry"], {}, extras)
        elif "country" in clues:
            composer.add(CLUES["country"], {}, extras)
        if "executive" in clues and not brief:
            composer.add(CLUES["executive"], {}, extras)

    def _terms(self, firm: Firm) -> dict[str, str]:
        t = self.rng.sample(firm.keywords, 3)
        return {"t1": t[0], "t2": t[1], "t3": t[2], "country": firm.country}

    def _numbers(self) -> dict[str, str]:
        rng = self.rng
        return {
            "n": str(rng.randint(12, 950)),
            "p": str(rng.randint(2, 38)),
            "day": rng.choice(WEEKDAYS),
            "q": rng.choice(QUARTERS),
        }

    def article(self, kind: str, *, hard: bool = False, tag: str = "") -> Article:
        rng = self.rng
        kb = self.world.kb
        composer = _Composer(kb)
        nums = self._numbers()
        if kind == "ma":
            a = self.actor()
            b = self.partner(a)
            extras = {**nums, **self._terms(a.firm)}
            composer.add(rng.choice(HEADLINES["ma"]), {"A": a, "B": b}, extras)
            composer.add(MA_FOLLOWUP, {}, nums)
            self.clue_sentences(a, composer, brief=True)
            self.clue_sentences(b, composer, brief=True)
            return self._finish(composer, tag or kind)
        if kind == "other-company":
            a = self.actor()
            b = self.partner(a)
            category = CATEGORY_OF_KIND[rng.choice(ADVERSE_KINDS)]
            adverse_kind = next(k for k, v in CATEGORY_OF_KIND.items() if v == category)
            composer.add(rng.choice(HEADLINES["earnings"]), {"A": a}, nums)
            composer.add(
                rng.choice(HEADLINES[adverse_kind]), {"A": b}, nums, adverse=(("A", category),)
            )
            composer.add(ANAPHORIC_TRIGGERS[adverse_kind], {"A": b}, adverse=(("A", category),))
            self.clue_sentences(a, composer, brief=True)
            self.clue_sentences(b, composer, brief=True)
            return self._finish(composer, tag or kind)
        a = self.actor(
            hard=hard, client=True if kind == "exoneration" and rng.random() < 0.8 else None
        )
        extras = {**nums, **self._terms(a.firm)}
        category = CATEGORY_OF_KIND.get(kind)
        adverse = (("A", category),) if category else ()
        composer.add(rng.choice(HEADLINES[kind]), {"A": a}, extras, adverse=adverse)
        if category and rng.random() < 0.35:
            composer.add(ANAPHORIC_TRIGGERS[kind], {"A": a}, adverse=(("A", category),))
        else:
            composer.add(rng.choice(NEUTRAL_FOLLOWUPS), {})
        self.clue_sentences(a, composer)
        if kind != "exoneration" and not hard and rng.random() < 0.2:
            b = self.partner(a)
            b.clues = ("country", "industry")
            terms = self._terms(b.firm)
            composer.add(SECOND_COMPANY, {"B": b}, terms)
        while composer.sentence_count < 3:
            composer.add(rng.choice(FILLERS), {})
        return self._finish(composer, tag or kind)

    def _finish(self, composer: _Composer, kind: str) -> Article:
        return Article(
            id="",
            text=composer.text,
            kind=kind,
            mentions=tuple(composer.mentions),
            adverse=tuple(composer.adverse),
        )


def _pick_subset(rng: random.Random, items: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(i for i in items if rng.random() < 0.5)


def generate(seed: int = SEED) -> Generated:
    world = build_world(seed)
    rng = random.Random(seed + 1)
    factory = _ArticleFactory(world, rng)
    groups: dict[str, list[Article]] = {"hard": [], "exoneration": [], "other": [], "regular": []}
    for _ in range(N_HARD):
        kind = rng.choice(("earnings", "launch", *ADVERSE_KINDS))
        groups["hard"].append(factory.article(kind, hard=True, tag="hard"))
    for _ in range(N_EXONERATION):
        groups["exoneration"].append(factory.article("exoneration"))
    for _ in range(N_OTHER_COMPANY):
        groups["other"].append(factory.article("other-company"))
    for _ in range(N_ARTICLES - N_HARD - N_EXONERATION - N_OTHER_COMPANY):
        kind = rng.choices(REGULAR_KINDS, KIND_WEIGHTS)[0]
        groups["regular"].append(factory.article(kind))

    assigned: list[Article] = []
    for items in groups.values():
        rng.shuffle(items)
        n_train = round(len(items) * 0.6)
        n_dev = round(len(items) * 0.2)
        bounds = [0, n_train, n_train + n_dev, len(items)]
        for split, lo, hi in zip(SPLITS, bounds[:-1], bounds[1:], strict=True):
            assigned.extend(_with_split(a, split) for a in items[lo:hi])
    rng.shuffle(assigned)
    articles = [_with_id(a, n) for n, a in enumerate(assigned, start=1)]
    return Generated(world.kb, world.link_rows, articles)


def _with_split(article: Article, split: str) -> Article:
    return Article(article.id, article.text, split, article.kind, article.mentions, article.adverse)


def _with_id(article: Article, n: int) -> Article:
    return Article(
        f"A{n:04d}", article.text, article.split, article.kind, article.mentions, article.adverse
    )
