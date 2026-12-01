"""Route resolved F1 entities to fixed, parameterized Neo4j reads."""

import os

import certifi
from neo4j import GraphDatabase, Query, READ_ACCESS

from graph.Create_kg import config

from .entities import CIRCUIT_WINS, PODIUM_INTENT, TEAMMATES
from .intent_classifier import ROOT


RACE_PODIUM = "Race podium finishers"
CONSTRUCTOR_POINTS = "Constructor season points"
DRIVER_ENTRIES = "Season driver entries"
Q3_TIMES = "Driver season Q3 times"
PIT_STOP = "Fastest pit stop at a race"

TEMPLATES = {
    PODIUM_INTENT: "driver_season_podiums.cypher",
    RACE_PODIUM: "race_podium_finishers.cypher",
    CONSTRUCTOR_POINTS: "constructor_season_points.cypher",
    DRIVER_ENTRIES: "season_driver_entries.cypher",
    Q3_TIMES: "driver_season_q3_times.cypher",
    PIT_STOP: "fastest_pit_stop.cypher",
    TEAMMATES: "teammate_head_to_head.cypher",
    CIRCUIT_WINS: "driver_circuit_wins.cypher",
}


def query_parameters(intent, entities):
    if intent in (RACE_PODIUM, PIT_STOP):
        # An understood event with no match in that season has no race ID.
        return {"race_id": entities.get("race_id")}
    if intent == CONSTRUCTOR_POINTS:
        return {"constructor_id": entities["constructor"]["id"], "season": entities["season"]}
    if intent == DRIVER_ENTRIES:
        return {"season": entities["season"]}
    if intent == TEAMMATES:
        first, second = entities["drivers"]
        return {
            "first_driver_id": first["id"], "second_driver_id": second["id"],
            "constructor_id": entities["constructor"]["id"],
            "year_from": entities.get("season", entities.get("year_from")),
            "year_to": entities.get("season", entities.get("year_to")),
        }
    driver_id = entities["drivers"][0]["id"]
    if intent == CIRCUIT_WINS:
        return {
            "driver_id": driver_id, "circuit_id": entities["circuit"]["id"],
            "year_from": entities.get("year_from"), "year_to": entities["year_to"],
        }
    return {"driver_id": driver_id, "season": entities["season"]}


def run_query(session, intent, parameters):
    return run_template(session, TEMPLATES[intent], parameters)


def run_template(session, filename, parameters):
    template = ROOT / "graph" / filename
    return session.run(Query(template.read_text(encoding="utf-8"), timeout=12), parameters).data()


def open_driver(settings):
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    return GraphDatabase.driver(
        settings["URI"], auth=(settings["USERNAME"], settings["PASSWORD"]), connection_timeout=10,
    )


def read_rows(intent, parameters, config_path):
    settings = config(config_path)
    with open_driver(settings) as driver:
        with driver.session(database=settings.get("DATABASE") or None, default_access_mode=READ_ACCESS) as session:
            return run_query(session, intent, parameters)


def no_data_message(intent, entities):
    if intent in (RACE_PODIUM, PIT_STOP):
        if entities.get("race"):
            location = entities["race"]["name"]
        else:
            location = entities["circuit"]["name"]
        topic = "podium results" if intent == RACE_PODIUM else "recorded pit stops"
        return f"The graph has no matching {topic} for {location} in {entities['season']}."
    if intent == TEAMMATES:
        first, second = (driver["name"] for driver in entities["drivers"])
        return f"The graph has no comparable shared Grand Prix results for {first} and {second} with {entities['constructor']['name']} in the requested period."
    if intent == CIRCUIT_WINS:
        return f"The graph has no Grand Prix results for {entities['drivers'][0]['name']} at {entities['circuit']['name']} in the requested period."
    if intent == CONSTRUCTOR_POINTS:
        return f"The graph has no Grand Prix results for {entities['constructor']['name']} in {entities['season']}."
    if intent == DRIVER_ENTRIES:
        return f"The graph has no driver entries for the {entities['season']} season."
    topic = "qualifying results" if intent == Q3_TIMES else "Grand Prix results"
    return f"The graph has no {topic} for {entities['drivers'][0]['name']} in {entities['season']}."
