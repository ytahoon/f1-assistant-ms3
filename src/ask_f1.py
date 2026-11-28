"""Inspect F1 entities and run the driver-season podium question end to end."""

import argparse
import json
import os
import re
from dataclasses import asdict
from pathlib import Path

import certifi
import requests
from dotenv import load_dotenv
from neo4j import GraphDatabase, Query, READ_ACCESS
from neo4j.exceptions import Neo4jError, DriverError

from graph.Create_kg import config

from .check_openrouter import CHAT_MODEL, request_model
from .entities import PODIUM_INTENT, EntitySession
from .intent_classifier import ROOT, EmbeddingClassifier


QUERY_PATH = ROOT / "graph" / "driver_season_podiums.cypher"


def podium_row(driver_id, season, config_path):
    settings = config(config_path)
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    query = Query(QUERY_PATH.read_text(encoding="utf-8"), timeout=12)
    with GraphDatabase.driver(
        settings["URI"], auth=(settings["USERNAME"], settings["PASSWORD"]), connection_timeout=10,
    ) as driver:
        with driver.session(database=settings.get("DATABASE") or None, default_access_mode=READ_ACCESS) as session:
            row = session.run(query, driver_id=driver_id, season=season).single(strict=False)
            return row.data() if row else None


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
    if turn.intent != PODIUM_INTENT:
        trace.update(status="entities_ready", message="This question's entities are ready for its retrieval template.")
        return trace

    # Only resolved ID and year reach the fixed read-only Cypher query.
    params = {"driver_id": turn.entities["drivers"][0]["id"], "season": turn.entities["season"]}
    trace["query_parameters"] = params
    try:
        row = podium_row(**params, config_path=config_path)
    except (DriverError, Neo4jError, OSError, ValueError):
        trace.update(status="graph_unavailable", message="Could not read the configured Neo4j database.")
        return trace
    trace["rows"] = [row] if row is not None else []
    if row is None:
        driver = turn.entities["drivers"][0]["name"]
        trace.update(status="no_data", message=f"The graph has no Grand Prix results for {driver} in {params['season']}.")
        return trace
    answer, source = write_podium_answer(question, row)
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
