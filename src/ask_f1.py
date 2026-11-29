"""Inspect F1 entities and answer graph questions using fixed Neo4j queries."""

import argparse
import json
import os
import re
from dataclasses import asdict
from pathlib import Path

import requests
from dotenv import load_dotenv
from neo4j.exceptions import Neo4jError, DriverError

from .check_openrouter import CHAT_MODEL, request_model
from .entities import PODIUM_INTENT, EntitySession
from .graph_retrieval import TEMPLATES, format_result, no_data_message, query_parameters, read_rows
from .intent_classifier import ROOT, EmbeddingClassifier


def podium_row(driver_id, season, config_path):
    rows = read_rows(PODIUM_INTENT, {"driver_id": driver_id, "season": season}, config_path)
    return rows[0] if rows else None


def write_podium_answer(question, row):
    driver, season, count = row["driver"], row["season"], row["podiums"]
    noun = "podium" if count == 1 else "podiums"
    fallback = f"{driver} recorded {count} Grand Prix {noun} in {season}."
    load_dotenv(ROOT / ".env", interpolate=False)
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        return fallback, "retrieved_rows"
    try:
        response = request_model(key, "chat/completions", {
            "model": CHAT_MODEL,
            "temperature": 0,
            "max_tokens": 512,
            "messages": [
                {"role": "system", "content": (
                    "You are a Formula 1 assistant. Answer using only the supplied Neo4j row. "
                    "Write one plain sentence in the form '[driver] earned [count] Grand Prix "
                    f"{noun} in [season].' Use digits for the count and season."
                )},
                {"role": "user", "content": json.dumps({"question": question, "row": row}, ensure_ascii=False)},
            ],
        })
        answer = " ".join(response["choices"][0]["message"]["content"].split())
    except (requests.RequestException, KeyError, IndexError, TypeError, AttributeError, ValueError):
        return fallback, "retrieved_rows"
    pattern = rf"{re.escape(driver)} (?:earned|recorded|had|achieved|secured) {count} Grand Prix {noun} in {season}\."
    if not re.fullmatch(pattern, answer):
        return fallback, "retrieved_rows"
    return answer, CHAT_MODEL


def ask(session, question, config_path=ROOT / "config.txt", entities_only=False):
    turn = session.turn(question)
    trace = asdict(turn)
    if turn.status != "ready" or entities_only:
        return trace
    if turn.intent not in TEMPLATES:
        trace.update(status="entities_ready", message="The entities are ready for the separate prediction path.")
        return trace

    params = query_parameters(turn.intent, turn.entities)
    trace["query_template"] = TEMPLATES[turn.intent]
    trace["query_parameters"] = params
    try:
        if turn.intent == PODIUM_INTENT:
            row = podium_row(**params, config_path=config_path)
            rows = [row] if row is not None else []
        else:
            rows = read_rows(turn.intent, params, config_path)
    except (DriverError, Neo4jError, OSError, ValueError):
        trace.update(status="graph_unavailable", message="Could not read the configured Neo4j database.")
        return trace
    trace["rows"] = rows
    if not rows:
        trace.update(status="no_data", message=no_data_message(turn.intent, turn.entities))
        return trace
    if turn.intent == PODIUM_INTENT:
        answer, source = write_podium_answer(question, rows[0])
    else:
        answer, source = format_result(turn.intent, rows[0]), "retrieved_rows"
    trace.update(status="answered", answer=answer, answer_source=source)
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", nargs="+", help="Consecutive user turns in one session.")
    parser.add_argument("--entities-only", action="store_true")
    parser.add_argument("--method", choices=("rules", "embedding"), default="rules")
    parser.add_argument("--neo4j-config", type=Path, default=ROOT / "config.txt")
    args = parser.parse_args()
    session = EntitySession() if args.method == "rules" else EntitySession(classifier=EmbeddingClassifier().classify)
    failed = False
    for question in args.questions:
        result = ask(session, question, args.neo4j_config, args.entities_only)
        print(json.dumps({"question": question, **result}, ensure_ascii=False, indent=2))
        failed |= result["status"] == "graph_unavailable"
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
