"""Compare live Aura answers with independent counts and lookups from the source CSVs."""

import json
from collections import defaultdict
from dataclasses import dataclass
from unittest.mock import patch

from neo4j import READ_ACCESS

from graph.Create_kg import config
from src.ask_f1 import ask
from src.entities import CIRCUIT_WINS, TEAMMATES, EntityCatalog, EntitySession, rows
from src.graph_retrieval import (
    CONSTRUCTOR_POINTS, DRIVER_ENTRIES, PIT_STOP, Q3_TIMES, RACE_PODIUM, open_driver, run_query,
)
from src.intent_classifier import ROOT


@dataclass(frozen=True)
class Case:
    question: str
    intent: str
    params: dict
    status: str = "answered"
    previous: str | None = None


HAMILTON_WINS = "How many times did Hamilton win at Silverstone before 2020?"
CASES = (
    Case("Who finished in the top three at the 2021 Monaco GP?", RACE_PODIUM, {"race_id": 1056}),
    Case("How many Grand Prix points did Ferrari score in 2023?", CONSTRUCTOR_POINTS,
         {"constructor_id": 6, "season": 2023}),
    Case("Which drivers appear in the 2021 race results?", DRIVER_ENTRIES, {"season": 2021}),
    Case("How many times did Leclerc record a Q3 time in 2023?", Q3_TIMES, {"driver_id": 844, "season": 2023}),
    Case("Who had the quickest stop at the 2023 Qatar GP?", PIT_STOP, {"race_id": 1115}),
    Case("At McLaren in 2022, how often did Norris beat Ricciardo and vice versa?", TEAMMATES,
         {"first_driver_id": 846, "second_driver_id": 817, "constructor_id": 1, "year_from": 2022, "year_to": 2022}),
    Case("Lewis Hamilton", CIRCUIT_WINS, {"driver_id": 1, "circuit_id": 9, "year_from": None, "year_to": 2019},
         previous=HAMILTON_WINS),
    Case("Who made the podium at the French Grand Prix in 2023?", RACE_PODIUM, {"race_id": None}, "no_data"),
    Case("How many Grand Prix points did Ferrari score in 1949?", CONSTRUCTOR_POINTS,
         {"constructor_id": 6, "season": 1949}, "no_data"),
    Case("Which drivers appear in the 1949 race results?", DRIVER_ENTRIES, {"season": 1949}, "no_data"),
    Case("How many times did Leclerc record a Q3 time in 1950?", Q3_TIMES,
         {"driver_id": 844, "season": 1950}, "no_data"),
    Case("What was the fastest pit stop at the 2005 Monaco GP?", PIT_STOP, {"race_id": 76}, "no_data"),
    Case("At Mercedes in 2021, who finished ahead more often, Lewis Hamilton or Max Verstappen, as teammates?",
         TEAMMATES, {"first_driver_id": 1, "second_driver_id": 830, "constructor_id": 131,
                     "year_from": 2021, "year_to": 2021}, "no_data"),
    Case("How many times did Lewis Hamilton win at Silverstone before 2000?", CIRCUIT_WINS,
         {"driver_id": 1, "circuit_id": 9, "year_from": None, "year_to": 1999}, "no_data"),
    Case("Who finished in the top three at the 1956 Argentine Grand Prix?", RACE_PODIUM, {"race_id": 784}),
    Case("What was the fastest pit stop at the 2016 Italian GP?", PIT_STOP, {"race_id": 961}),
    Case("How many Grand Prix points did Williams score in 2020?", CONSTRUCTOR_POINTS,
         {"constructor_id": 3, "season": 2020}),
    Case("How many times did Nicholas Latifi record a Q3 time in 2020?", Q3_TIMES,
         {"driver_id": 849, "season": 2020}),
    Case("How many wins did Charles Leclerc have at Silverstone before 2020?", CIRCUIT_WINS,
         {"driver_id": 844, "circuit_id": 9, "year_from": None, "year_to": 2019}),
    Case("At Ferrari from 2010 through 2013, did Massa or Alonso finish in front more often?", TEAMMATES,
         {"first_driver_id": 13, "second_driver_id": 4, "constructor_id": 6, "year_from": 2010, "year_to": 2013}),
    Case("Who finished ahead more often when Lewis Hamilton and Bottas drove for Mercedes?", TEAMMATES,
         {"first_driver_id": 1, "second_driver_id": 822, "constructor_id": 131, "year_from": None, "year_to": None}),
    Case("Which drivers appear in the 1953 race results?", DRIVER_ENTRIES, {"season": 1953}),
)


class CsvReference:
    def __init__(self):
        data = ROOT / "Data"
        self.races = {int(row["raceId"]): row for row in rows(data, "races")}
        self.drivers = {int(row["driverId"]): f"{row['forename']} {row['surname']}"
                        for row in rows(data, "drivers")}
        self.constructors = {int(row["constructorId"]): row["name"] for row in rows(data, "constructors")}
        self.circuits = {int(row["circuitId"]): row["name"] for row in rows(data, "circuits")}
        self.results = list(rows(data, "results"))
        self.qualifying = list(rows(data, "qualifying"))
        self.stops = list(rows(data, "pit_stops"))

    def season(self, row):
        return int(self.races[int(row["raceId"])]["year"])

    def driver_detail(self, driver_id):
        return {"driver": self.drivers[driver_id], "driver_id": driver_id}

    def expected(self, case):
        p = case.params
        if case.intent in (RACE_PODIUM, PIT_STOP):
            race_id = p["race_id"]
            if race_id is None:
                return []
            race = self.races[race_id]
            row = {"race": race["name"], "season": int(race["year"])}
            if case.intent == RACE_PODIUM:
                places = {(int(item["position"]), int(item["driverId"])) for item in self.results
                          if item["raceId"] == str(race_id) and item["position"] in ("1", "2", "3")}
                podium = [{"position": position, **self.driver_detail(driver)} for position, driver
                          in sorted(places, key=lambda item: (item[0], self.drivers[item[1]], item[1]))]
                return [{**row, "podium": podium}] if podium else []
            stops = [item for item in self.stops if item["raceId"] == str(race_id) and int(item["milliseconds"]) > 0]
            if not stops:
                return []
            fastest = min(int(item["milliseconds"]) for item in stops)
            matching = [{**self.driver_detail(int(item["driverId"])), "lap": int(item["lap"]), "stop": int(item["stop"])}
                        for item in stops if int(item["milliseconds"]) == fastest]
            matching.sort(key=lambda item: (item["driver"], item["driver_id"], item["lap"], item["stop"]))
            return [{**row, "fastest_ms": fastest, "stops": matching}]

        if case.intent == CONSTRUCTOR_POINTS:
            matching = [row for row in self.results
                        if int(row["constructorId"]) == p["constructor_id"] and self.season(row) == p["season"]]
            return [{"constructor": self.constructors[p["constructor_id"]], "season": p["season"],
                     "grand_prix_points": sum(float(row["points"]) for row in matching)}] if matching else []
        if case.intent == DRIVER_ENTRIES:
            ids = {int(row["driverId"]) for row in self.results if self.season(row) == p["season"]}
            names = [self.driver_detail(driver) for driver in sorted(ids, key=lambda i: (self.drivers[i], i))]
            return [{"season": p["season"], "driver_count": len(ids), "drivers": names}] if ids else []
        if case.intent == Q3_TIMES:
            matching = [r for r in self.qualifying if int(r["driverId"]) == p["driver_id"] and self.season(r) == p["season"]]
            q3_races = {row["raceId"] for row in matching if row["q3"].strip() not in ("", r"\N")}
            return [{"driver": self.drivers[p["driver_id"]], "season": p["season"],
                     "q3_appearances": len(q3_races)}] if matching else []

        start, end = p["year_from"], p["year_to"]
        selected = [row for row in self.results
                    if (start is None or self.season(row) >= start) and (end is None or self.season(row) <= end)]
        if case.intent == CIRCUIT_WINS:
            matching = [r for r in selected if int(r["driverId"]) == p["driver_id"]
                        and int(self.races[int(r["raceId"])]["circuitId"]) == p["circuit_id"]]
            wins = len({r["raceId"] for r in matching if r["position"] == "1"})
            return [{"driver": self.drivers[p["driver_id"]], "circuit": self.circuits[p["circuit_id"]],
                     "year_from": start, "year_to": end, "wins": wins}] if matching else []

        first, second = p["first_driver_id"], p["second_driver_id"]
        places = defaultdict(list)
        for row in selected:
            driver = int(row["driverId"])
            if driver in (first, second) and int(row["constructorId"]) == p["constructor_id"]:
                places[row["raceId"], driver].append(int(row["positionOrder"]))
        shared = {race for race, driver in places if driver == first and (race, second) in places}
        if not shared:
            return []
        comparisons = [min(places[race, first]) - min(places[race, second]) for race in shared]
        return [{
            "first_driver": self.drivers[first], "second_driver": self.drivers[second],
            "constructor": self.constructors[p["constructor_id"]], "year_from": start, "year_to": end,
            "shared_races": len(shared), "first_ahead": sum(diff < 0 for diff in comparisons),
            "second_ahead": sum(diff > 0 for diff in comparisons), "tied": comparisons.count(0),
        }]


def main():
    reference = CsvReference()
    catalog = EntityCatalog()
    settings = config()
    report = []
    with open_driver(settings) as driver:
        with driver.session(database=settings.get("DATABASE") or None, default_access_mode=READ_ACCESS) as db:
            # Use the normal CLI routing with one shared Aura session for the batch.
            with patch("src.ask_f1.read_rows", side_effect=lambda intent, params, _: run_query(db, intent, params)):
                for case in CASES:
                    session = EntitySession(catalog)
                    if case.previous:
                        clarification = ask(session, case.previous, use_chat=False)
                        assert clarification["status"] == "clarify" and "query_parameters" not in clarification
                        report.append({"question": case.previous, **clarification})
                    result = ask(session, case.question, use_chat=False)
                    assert result["intent"] == case.intent, (case, result)
                    assert result["query_parameters"] == case.params, (case, result)
                    assert result["status"] == case.status, (case, result)
                    gold = reference.expected(case)
                    assert result["rows"] == gold, (case, result["rows"], gold)
                    report.append({"question": case.question, "csv_reference": gold, **result})
                    print(f"{case.intent}: {case.status} ({case.question})", flush=True)
    output = ROOT / "reports" / "graph_retrieval_verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"passed": len(report), "checks": report}, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(f"Passed {len(report)} checks. Evidence saved to {output.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
