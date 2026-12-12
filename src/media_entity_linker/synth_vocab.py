"""Vocabulary and templates for the synthetic generator (fictional names and news text)."""

from __future__ import annotations

# (country, legal form used by companies registered there)
COUNTRIES = [
    ("United Kingdom", "Ltd"),
    ("United States", "Inc"),
    ("Germany", "GmbH"),
    ("France", "S.A."),
    ("India", "Pvt Ltd"),
    ("Spain", "S.A."),
    ("Ireland", "Limited"),
    ("Canada", "Inc"),
    ("Singapore", "Pte Ltd"),
    ("Australia", "Pty Ltd"),
    ("Brazil", "Ltd"),
    ("South Africa", "Pty Ltd"),
]

# industry -> (word used in company names, vocabulary of ten terms)
INDUSTRIES: dict[str, tuple[str, list[str]]] = {
    "shipping": (
        "Shipping",
        "vessels freight ports tankers containers cargo charter fleet docks maritime".split(),
    ),
    "banking": (
        "Capital",
        "lending deposits mortgages loans credit savings treasury debentures bonds branches".split(),
    ),
    "pharmaceuticals": (
        "Pharma",
        "drugs trials clinical dosage vaccines compounds therapies approvals patients generics".split(),
    ),
    "software": (
        "Software",
        "cloud platform users apps code developers saas licences encryption analytics".split(),
    ),
    "steel": (
        "Steel",
        "alloys smelters furnaces rolling billets ingots coils foundry scrap tonnage".split(),
    ),
    "energy": (
        "Energy",
        "turbines grid solar wind megawatts refinery pipelines crude barrels storage".split(),
    ),
    "mining": (
        "Mining",
        "ore copper lithium shafts drilling tailings gold concentrate quarry mines".split(),
    ),
    "retail": (
        "Retail",
        "stores shoppers outlets checkout merchandise footfall apparel groceries franchise loyalty".split(),
    ),
    "telecoms": (
        "Telecom",
        "spectrum subscribers towers broadband roaming handsets fibre carriers bandwidth networks".split(),
    ),
    "aerospace": (
        "Aerospace",
        "aircraft engines airframes avionics satellites launches fuselage jets orbit propulsion".split(),
    ),
    "food": (
        "Foods",
        "crops dairy packaging harvest snacks beverages ingredients farms bakery flour".split(),
    ),
    "textiles": (
        "Textiles",
        "fabrics yarn looms cotton garments weaving dyeing spinning denim threads".split(),
    ),
    "media": (
        "Media",
        "broadcast viewers streaming publishing advertising studios films channels audiences newsroom".split(),
    ),
    "insurance": (
        "Insurance",
        "policies premiums claims actuarial reinsurance coverage brokers annuities risk adjusters".split(),
    ),
    "construction": (
        "Construction",
        "cement bridges contractors scaffolding tenders highways concrete housing cranes excavation".split(),
    ),
}

ONSETS = (
    "Mer Cor Vel Zan Bri Tal Nor Ava Kes Lum Orv Dra Pel Sav Tor Ulm Yar Hal Fen Gar Hex Isk Jor "
    "Kal Lor Mav Nex Ost Pra Qua Ryl Sil Tev Umb Vor Wen Xan Yel Zor Bal"
).split()
MIDDLES = ["", "", "i", "a", "o", "e", "an", "en", "or", "ar"]
ENDINGS = ("dian vane mark lis dyne ton wick ra vex nal tis gard ford sen phor lune").split()

FIRST_NAMES = (
    "Adaeze Bram Carla Dmitri Elena Farid Greta Hiro Ingrid Jamal Katya Lucas Mirela Nikhil Olga "
    "Pavel Quinn Rosa Soren Tamsin Umar Vera Wei Xavier Yusuf Zainab Anders Beatriz Cormac Dalia "
    "Emeka Freya Gustavo Helga Imran Jovana Kenji Leila Matteo Noor"
).split()
LAST_NAMES = (
    "Okafor Lindqvist Moreau Tanaka Rahman Kowalski Haddad Ferreira Novak Abara Brandt Castellan "
    "Delacroix Eriksen Fontaine Grewal Holloway Ivanova Jankowski Kaplan Laurent Mbeki Nakamura "
    "Oyelaran Petrov Quispe Ramanathan Sorensen Teixeira Umeh Valdes Whitlock Xiang Yilmaz Zielinski "
    "Albrecht Bianchi Carvalho Dumont Espinoza Fitzgerald Gallagher Hosseini Iyer Jovanovic Khalil "
    "Lombardi Machado Nwosu Ostrowski Pereira Quigley Rosales Silvestri Thorsen Ugwu Varga Winther"
).split()

WEEKDAYS = "Monday Tuesday Wednesday Thursday Friday".split()
QUARTERS = "first second third fourth".split()

HEADLINES: dict[str, list[str]] = {
    "earnings": [
        "{A} reported quarterly revenue of ${n} million, up {p} percent from a year earlier.",
        "{A} posted a quarterly profit of ${n} million, beating forecasts by {p} percent.",
    ],
    "ma": [
        "{A} agreed to acquire {B} in a deal valued at ${n} million.",
        "{A} and {B} announced a merger worth ${n} million on {day}.",
    ],
    "launch": [
        "{A} unveiled a new {t1} platform aimed at {t2} customers.",
        "{A} launched a {t1} service for {t2} buyers on {day}.",
    ],
    "fraud": [
        "Prosecutors opened a fraud investigation into {A} over accounting irregularities.",
        "{A} is under investigation for suspected fraud, according to court filings.",
    ],
    "bribery": [
        "{A} was charged with bribery of public officials, prosecutors said.",
        "Officials accused {A} of paying kickbacks to win a government contract.",
    ],
    "sanctions": [
        "Regulators placed {A} on a sanctions list on {day}.",
        "{A} was designated under sanctions for dealings with a blacklisted entity.",
    ],
    "laundering": [
        "{A} was fined ${n} million for money laundering failures.",
        "Authorities said {A} had processed laundering transactions worth ${n} million.",
    ],
    "lawsuit": [
        "{A} is facing a lawsuit filed by shareholders over its disclosures.",
        "A class action was filed against {A} over product claims.",
    ],
    "exoneration": [
        "{A} was cleared of fraud charges after a two-year investigation.",
        "{A} was acquitted of bribery charges by a court on {day}.",
        "Money laundering charges dropped against {A}, its lawyers said.",
        "{A} was cleared of sanctions violations, regulators said on {day}.",
    ],
}
CATEGORY_OF_KIND = {
    "fraud": "fraud",
    "bribery": "bribery",
    "sanctions": "sanctions",
    "laundering": "money_laundering",
    "lawsuit": "litigation",
}
NEUTRAL_FOLLOWUPS = [
    "The company said demand remained strong and it expected growth to continue.",
    "The company said it was reviewing the matter with its advisers.",
    "The company declined to give further details on Monday.",
]
ANAPHORIC_TRIGGERS = {
    "fraud": "The company also faces a separate fraud inquiry into its overseas unit.",
    "bribery": "The company could face penalties over the alleged bribery of officials.",
    "sanctions": "The company risks further sanctions if it fails to comply.",
    "laundering": "The company must also review its money laundering controls, the regulator said.",
    "lawsuit": "The company is also a defendant in a second lawsuit over a supply contract.",
}
MA_FOLLOWUP = "The transaction is expected to close in the {q} quarter, subject to approvals."
FILLERS = [
    "Shares were little changed in early trading.",
    "Analysts said the news was largely expected by the market.",
    "A spokesperson said further updates would follow.",
    "Investors will watch for comment later in the week.",
]
CLUES = {
    "country+industry": "The {country}-based group supplies {t1}, {t2} and {t3} to customers worldwide.",
    "country": "The group has expanded its operations across {country} this year.",
    "industry": "The group specialises in {t1}, {t2} and {t3} for customers worldwide.",
    "executive": "Chief executive {exec} told reporters the outlook was stable.",
}
SECOND_COMPANY = "Rival {B}, a {country}-based supplier of {t1} and {t2}, declined to comment."
