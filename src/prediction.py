"""Prepare an editable podium scenario and run the saved Milestone 1 model."""

from dataclasses import dataclass

from neo4j import READ_ACCESS
from neo4j.exceptions import DriverError, Neo4jError

from graph.Create_kg import config

from .graph_retrieval import open_driver, run_template
from .inference import INPUT_RANGES, INTEGER_INPUTS, predict_manual_podium
from .intent_classifier import ROOT
from .prediction_features import MODEL_YEARS, feature_history, prediction_defaults


LABELS = {
    "grid_for_analysis": "Starting grid",
    "qualifying_position": "Qualifying position",
    "recent_podium_rate": "Recent podium rate",
    "recent_avg_finish": "Recent average finish",
    "past_races_used": "Previous races used",
    "driver_points_before_race": "Driver championship points",
    "driver_standing_before_race": "Driver championship position",
    "constructor_points_before_race": "Constructor championship points",
    "constructor_standing_before_race": "Constructor championship position",
}


@dataclass(frozen=True)
class Scenario:
    title: str
    values: dict
    sources: dict
    actual_finish: dict | None
    graph_facts: dict | None
    notices: tuple[str, ...]
    trace: dict


def prediction_graph(driver_id, race_id, race_date, circuit_id, config_path):
    """Read only pre-race inputs and strictly earlier circuit history."""
    queries = {
        "entry": ("prediction_race_entry.cypher", {"driver_id": driver_id, "race_id": race_id}),
        "history": ("prediction_circuit_history.cypher",
                    {"driver_id": driver_id, "race_date": race_date, "circuit_id": circuit_id}),
    }
    trace = {}
    settings = config(config_path)
    with open_driver(settings) as driver:
        with driver.session(database=settings.get("DATABASE") or None, default_access_mode=READ_ACCESS) as session:
            for key, (template, parameters) in queries.items():
                rows = run_template(session, template, parameters)
                trace[key] = {"template": template, "parameters": parameters, "rows": rows}
    entry = next(iter(trace["entry"]["rows"]), None)
    facts = next(iter(trace["history"]["rows"]), None)
    if facts and not facts["appearances"]:
        facts = None
    return entry, facts, trace


def prepare_prediction(entities, config_path=ROOT / "config.txt", *, use_graph=True):
    """Apply chat overrides, verified archive inputs, and then training medians."""
    driver = entities["drivers"][0]
    race_name = entities.get("resolved_race_name") or (entities.get("race") or entities.get("circuit"))["name"]
    season = entities["season"]
    race_id = entities.get("race_id")
    history = feature_history()
    local = history.race_inputs(driver["id"], race_id)
    base, graph_entry, facts, trace = local, None, None, {}
    notices = []
    if local.race_date and use_graph:
        try:
            graph_entry, facts, trace = prediction_graph(
                driver["id"], race_id, local.race_date, local.circuit_id, config_path)
            base = history.race_inputs(driver["id"], race_id, graph_entry)
        except (DriverError, Neo4jError, OSError, ValueError):
            notices.append("Neo4j is unavailable. The form uses the local race archive.")
    if local.race_date is None:
        notices.append("This race is absent from the archive. Review the hypothetical inputs before predicting.")
    elif not base.recorded_entry:
        notices.append("There is no recorded entry for this driver at this race. The inputs describe a hypothetical entry.")
    if not MODEL_YEARS[0] <= season <= MODEL_YEARS[1]:
        notices.append("This season is outside the model's 2003–2024 study period.")
    if (race_id, driver["id"]) in history.repeated:
        notices.append("The archive has multiple entries for this driver at this race. Review the defaults for this scenario.")

    overrides = {feature: entities[slot] for feature, slot in (
        ("grid_for_analysis", "grid"), ("qualifying_position", "qualifying_position")) if slot in entities}
    graph_fields = {"grid_for_analysis": "grid", "qualifying_position": "qualifying_position"}
    values, sources = {}, {}
    for feature, default in prediction_defaults().items():
        value = base.values[feature]
        lower, upper = INPUT_RANGES[feature]
        if feature in overrides:
            values[feature], sources[feature] = overrides[feature], "Chat"
        elif value is not None and lower <= value <= upper:
            values[feature] = int(value) if feature in INTEGER_INPUTS else value
            if (graph_entry or {}).get(graph_fields.get(feature)) == value:
                sources[feature] = "Neo4j"
            else:
                sources[feature] = "Milestone 1 CSVs"
        else:
            values[feature], sources[feature] = default, "Default · training median"
            if value is not None:
                notices.append(f"{LABELS[feature]} is outside the model's input range. Review its default.")
    return Scenario(f"{driver['name']} · {season} {race_name}", values, sources,
                    base.actual_finish, facts, tuple(notices), trace)


def score_prediction(values):
    try:
        return predict_manual_podium(values)
    except ValueError as error:
        message = str(error)
        field, _, detail = message.partition(" ")
        if field in LABELS:
            message = f"{LABELS[field]} {detail}"
        raise ValueError(message) from None
