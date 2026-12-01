"""Resolve the details needed by each F1 intent from the supplied data."""

import csv
import html
import re
from collections import defaultdict
from dataclasses import dataclass

from .intent_classifier import FOLLOW_UP, OUT_OF_SCOPE, ROOT, classify_rules, normalize


PODIUM_INTENT = "Driver season podiums"
TEAMMATES = "Teammate head-to-head"
CIRCUIT_WINS = "Driver wins at a circuit"
PREDICTION = "Podium prediction"
REQUIRED = {
    PODIUM_INTENT: ("drivers", "season"),
    "Constructor season points": ("constructor", "season"),
    TEAMMATES: ("drivers", "constructor"),
    "Race podium finishers": ("race", "season"),
    "Driver season Q3 times": ("drivers", "season"),
    "Fastest pit stop at a race": ("race", "season"),
    "Season driver entries": ("season",),
    CIRCUIT_WINS: ("drivers", "circuit", "year_to"),
    PREDICTION: ("drivers", "race", "season"),
}
ASK = {
    "drivers": "Which driver do you mean? Give their full name or surname.",
    "constructor": "Which constructor do you mean?",
    "circuit": "Which circuit or city do you mean?",
    "race": "Which Grand Prix or circuit do you mean?",
    "season": "Which season do you mean?",
    "year_to": "What is the cutoff? For example, 'before 2020' or 'through 2019'.",
}
CONSTRUCTOR_ALIASES = {
    "red_bull": ("Red Bull Racing",),
    "mercedes": ("Mercedes AMG", "Mercedes-AMG Petronas", "Mercedes AMG F1"),
    "ferrari": ("Scuderia Ferrari",),
    "mclaren": ("McLaren Racing", "McLaren F1 Team"),
}
YEAR = re.compile(r"\b[12]\d{3}\b")
CUTOFF = re.compile(r"\b(?:before|going into|by the start of)\b")
INCLUSIVE = re.compile(r"\b(?:through|until the end of|up to|by the end of)\b")
RANGE = re.compile(r"[-–—]|\b(?:to|through)\b", re.I)
REFERENCE = re.compile(r"\b(?:he|him|his|she|her|they|them|their|that race|that circuit)\b")
NAME_FOLLOW_UP = re.compile(r"(?:what about|how about|same for|and for) (.+)")
NAME_CONNECTOR = re.compile(r"\b(?:at|for|with) $")
ORDINALS = {
    word: rank for rank, word in enumerate(
        ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"), 1)
}
RANK_TOKEN = r"p?([+-]?\d+(?:\.\d+)?)(?:st|nd|rd|th)?|(" + "|".join(ORDINALS) + ")"
RANK_CUES = {
    "grid": r"(?:start(?:s|ing|ed)?|lines up|grid(?: position)?)",
    "qualifying_position": r"(?:qualif(?:ies|ied)|qualifying(?: position| rank)?)",
}


def matching_text(text):
    return normalize(html.unescape(text).replace("_", " "))


@dataclass(frozen=True)
class NamedEntity:
    id: int | str
    name: str


@dataclass(frozen=True)
class Race:
    id: int
    name: str
    season: int
    circuit_id: int


@dataclass(frozen=True)
class Extraction:
    values: dict
    issues: dict


@dataclass(frozen=True)
class Turn:
    intent: str | None
    status: str
    entities: dict
    cache: dict
    message: str = ""


def rows(data_folder, name):
    with (data_folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


class Aliases:
    def __init__(self, entries, compact=False):
        self.lookup = defaultdict(set)
        for entity, names in entries:
            for name in names:
                alias = matching_text(name)
                if alias:
                    self.lookup[alias].add(entity)
                    if compact and " " in alias:
                        self.lookup[alias.replace(" ", "")].add(entity)
        variants = "|".join(map(re.escape, sorted(self.lookup, key=lambda s: (-len(s), s))))
        self.pattern = re.compile(r"\b(?:" + variants + r")\b") if variants else None

    def hits(self, text):
        """Match whole words, preferring a full name to a shorter overlapping alias."""
        return list(self.pattern.finditer(text)) if self.pattern else []

    def mentions(self, text, hits=None):
        matches = self.hits(text) if hits is None else hits
        options = (tuple(sorted(self.lookup[m.group()], key=lambda item: item.name)) for m in matches)
        return list(dict.fromkeys(options))


class EntityCatalog:
    def __init__(self, data_folder=ROOT / "Data"):
        drivers = []
        for row in rows(data_folder, "drivers"):
            full_name = f"{row['forename']} {row['surname']}"
            drivers.append((NamedEntity(int(row["driverId"]), full_name),
                            (full_name, row["surname"], row["driverRef"])))
        self.drivers = Aliases(drivers)
        self.constructors = Aliases((
            (NamedEntity(int(row["constructorId"]), html.unescape(row["name"])),
             (row["name"], row["constructorRef"], *CONSTRUCTOR_ALIASES.get(row["constructorRef"], ())))
            for row in rows(data_folder, "constructors")
        ), compact=True)
        self.circuits = Aliases((
            (NamedEntity(int(row["circuitId"]), row["name"]),
             (row["name"], row["circuitRef"], row["location"]))
            for row in rows(data_folder, "circuits")
        ), compact=True)
        self.races_by_name = defaultdict(list)
        self.races_by_circuit = defaultdict(list)
        titles = set()
        for row in rows(data_folder, "races"):
            race = Race(int(row["raceId"]), row["name"], int(row["year"]), int(row["circuitId"]))
            self.races_by_name[race.name, race.season].append(race)
            self.races_by_circuit[race.circuit_id, race.season].append(race)
            titles.add(race.name)
        self.events = Aliases(
            (NamedEntity(title, title), (title, title.replace("Grand Prix", "GP"))) for title in titles
        )

    def resolve_race(self, values, issues):
        values.pop("race_id", None)
        values.pop("resolved_race_name", None)
        if "season" not in values:
            return
        if "race" in values:
            matches = self.races_by_name.get((values["race"].name, values["season"]), ())
        elif "circuit" in values:
            matches = self.races_by_circuit.get((values["circuit"].id, values["season"]), ())
        else:
            return
        issues.pop("race", None)
        if len(matches) > 1:
            names = ", ".join(race.name for race in matches)
            issues["race"] = f"More than one race matches. Which Grand Prix do you mean: {names}?"
        elif matches:
            values["race_id"] = matches[0].id
            values["resolved_race_name"] = matches[0].name


def set_named(slot, matches, values, issues, expected=1):
    if not matches:
        return
    issues.pop(slot, None)
    previous = values.pop(slot, ())
    known = tuple(dict.fromkeys(mention[0] for mention in matches if len(mention) == 1))
    ambiguous = {option.name for mention in matches if len(mention) > 1 for option in mention}
    if slot == "drivers":
        if expected == 2 and len(previous) == 1 and len(known) == 1 and not ambiguous:
            known = tuple(dict.fromkeys((*previous, *known)))
        if len(known) <= expected and known:
            values[slot] = known
    elif len(known) == 1 and not ambiguous:
        values[slot] = known[0]
    if ambiguous or len(known) > expected:
        options = ", ".join(sorted(ambiguous or {entity.name for entity in known}))
        field = "drivers" if expected == 2 else slot.rstrip("s")
        issues[slot] = f"Which {field} do you mean? I found {options}. Please use the full name."


def set_years(question, text, intent, values, issues):
    years = list(dict.fromkeys(map(int, YEAR.findall(text))))
    if not years:
        return
    for key in ("season", "year_from", "year_to"):
        values.pop(key, None)
        issues.pop(key, None)
    if len(years) == 1:
        year = years[0]
        if intent == CIRCUIT_WINS:
            # Circuit-win questions use a cutoff. A bare year is interpreted as "before that year".
            values["year_to"] = year if INCLUSIVE.search(text) else year - 1
        else:
            values["season"] = year
        return
    if (intent not in (TEAMMATES, CIRCUIT_WINS) or len(years) != 2):
        issues["season"] = "Please specify one season." if intent not in (TEAMMATES, CIRCUIT_WINS) else "Please give two years for the range."
    elif years[0] > years[1]:
        issues["season"] = "The start year must come before the end year."
    else:
        first = re.search(rf"\b{years[0]}\b", question)
        last = re.search(rf"\b{years[1]}\b", question)
        marked_range = re.search(rf"\b(?:between|from) {years[0]}\b", text)
        separator = question[first.end():last.start()] if first and last else ""
        if not marked_range and not RANGE.search(separator) and years[1] != years[0] + 1:
            issues["season"] = "Please give a range using 'from [year] to [year]'."
        else:
            values["year_from"] = years[0]
            values["year_to"] = years[1] - int(bool(CUTOFF.search(text)))


def extract(catalog, intent, question, previous=None, pending_issues=None):
    text = matching_text(question)
    values, issues = dict(previous or {}), dict(pending_issues or {})
    required = REQUIRED[intent]
    driver_count = 2 if intent == TEAMMATES else 1
    resolved_spans = []
    name_request = NAME_FOLLOW_UP.fullmatch(text)
    requested_name = YEAR.sub("", name_request[1]).strip() if name_request else ""
    unknown_name = bool(requested_name and requested_name not in {"in", "for", "the season"})
    if "constructor" in required:
        constructors = catalog.constructors.hits(text)
        # "Norris and Ricciardo at McLaren" uses McLaren as a team. A driver's
        # full name, such as Bruce McLaren, remains a separate driver match.
        team_context = [hit for hit in constructors if NAME_CONNECTOR.search(text[:hit.start()])]
        constructors = team_context or constructors
        resolved_spans.extend(hit.span() for hit in constructors)
        if unknown_name and not constructors and intent != TEAMMATES:
            values.pop("constructor", None)
        set_named("constructor", catalog.constructors.mentions(text, constructors), values, issues)
    if "circuit" in required:
        venues = catalog.circuits.hits(text)
        resolved_spans.extend(hit.span() for hit in venues)
        set_named("circuit", catalog.circuits.mentions(text, venues), values, issues)
    if "race" in required:
        events = catalog.events.hits(text)
        if events:
            resolved_spans.extend(hit.span() for hit in events)
            values.pop("circuit", None)
            set_named("race", catalog.events.mentions(text, events), values, issues)
        elif venues := catalog.circuits.hits(text):
            resolved_spans.extend(hit.span() for hit in venues)
            values.pop("race", None)
            values.pop("circuit", None)
            set_named("race", catalog.circuits.mentions(text, venues), values, issues)
            if isinstance(values.get("race"), NamedEntity):
                values["circuit"] = values.pop("race")
        elif unknown_name and "drivers" not in required:
            values.pop("race", None)
            values.pop("circuit", None)
    if "drivers" in required:
        mentions = [
            hit for hit in catalog.drivers.hits(text)
            if not any(start <= hit.start() and hit.end() <= end for start, end in resolved_spans)
        ]
        if unknown_name and not mentions and not resolved_spans:
            values.pop("drivers", None)
        set_named("drivers", catalog.drivers.mentions(text, mentions), values, issues, driver_count)

    set_years(question, text, intent, values, issues)
    if "race" in required:
        catalog.resolve_race(values, issues)
    if intent == PREDICTION:
        for slot, cue in RANK_CUES.items():
            # A new driver or race should not inherit a hypothetical position.
            if previous and not pending_issues and any(
                key in previous and previous[key] != values.get(key)
                for key in ("season", "race", "circuit", "race_id", "drivers")
            ):
                values.pop(slot, None)
                issues.pop(slot, None)
            match = re.search(
                r"\b" + cue + r"\s*(?:(?:of|in|on|from)\s+|[:=]\s*)?(?:" + RANK_TOKEN + r")(?!\w|\.\d)",
                question, re.IGNORECASE)
            if match:
                values[slot] = float(match[1]) if match[1] is not None else ORDINALS[match[2].lower()]

    for slot in required:
        present = slot in values
        if slot == "drivers":
            present = len(values.get("drivers", ())) == driver_count
        elif slot == "race":
            present = present or "circuit" in values
        if present:
            if issues.get(slot) in (ASK.get(slot), "Please name both drivers."):
                issues.pop(slot)
        else:
            ask = "Please name both drivers." if slot == "drivers" and driver_count == 2 else ASK[slot]
            issues.setdefault(slot, ask)
    return Extraction(values, issues)


def display_entities(values):
    output = {}
    for key, value in values.items():
        if key == "drivers":
            output[key] = [{"id": item.id, "name": item.name} for item in value]
        elif isinstance(value, NamedEntity):
            output[key] = {"id": value.id, "name": value.name}
        else:
            output[key] = value
    return output


class EntitySession:
    """Remember resolved details within a conversation and resume clarifications."""

    def __init__(self, catalog=None, classifier=classify_rules):
        self.catalog = catalog if catalog is not None else EntityCatalog()
        self.classifier = classifier
        self.intent = None
        self.values = {}
        self.pending = None

    def turn(self, question):
        route = self.classifier(question, self.pending[0] if self.pending else self.intent)
        if route.intent == OUT_OF_SCOPE:
            return Turn(OUT_OF_SCOPE, "out_of_scope", {}, display_entities(self.values),
                        "That question is outside the available F1 data.")
        text = matching_text(question)
        if not text:
            return Turn(None, "clarify", {}, display_entities(self.values), "Please enter an F1 question.")
        if self.pending and (route.intent is None or route.reason == "follow_up"):
            intent, prior = self.pending
            result = extract(self.catalog, intent, question, prior.values, prior.issues)
        elif route.intent in REQUIRED:
            intent = route.intent
            # A new explicit question starts fresh. References may reuse compatible details.
            if route.reason == "follow_up":
                previous = self.values
            elif REFERENCE.search(text) or FOLLOW_UP.fullmatch(text):
                keys = set(REQUIRED[intent])
                if "race" in keys:
                    keys.add("circuit")
                previous = {key: value for key, value in self.values.items() if key in keys}
            else:
                previous = {}
            result = extract(self.catalog, intent, question, previous)
        else:
            return Turn(None, "clarify", {}, display_entities(self.values),
                        "Please rephrase your F1 question or provide a little more detail.")

        entities = display_entities(result.values)
        if result.issues:
            self.pending = intent, result
            return Turn(intent, "clarify", entities, display_entities(self.values),
                        " ".join(dict.fromkeys(result.issues.values())))
        self.pending = None
        self.intent, self.values = intent, result.values
        return Turn(intent, "ready", entities, entities.copy())
