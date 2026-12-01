"""Inspect F1 entities and answer graph questions using fixed Neo4j queries."""

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from neo4j.exceptions import Neo4jError, DriverError

from .check_openrouter import CHAT_MODEL
from .entities import EntitySession
from .graph_retrieval import TEMPLATES, no_data_message, query_parameters, read_rows
from .grounded_answer import CHAT_MODELS, PROMPT_STYLES, answer_plan, generate_answer, get_api_key, prompt
from .intent_classifier import ROOT, EmbeddingClassifier


def ask(session, question, config_path=ROOT / "config.txt", entities_only=False, *,
        use_chat=True, chat_model=CHAT_MODEL, prompt_style="zero-shot", compare_model=None):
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
        trace["cypher"] = (ROOT / "graph" / TEMPLATES[turn.intent]).read_text(encoding="utf-8")
        rows = read_rows(turn.intent, params, config_path)
    except (DriverError, Neo4jError, OSError, ValueError):
        trace.update(status="graph_unavailable", message="Could not read the configured Neo4j database.")
        return trace
    trace["rows"] = rows
    if not rows:
        trace.update(status="no_data", message=no_data_message(turn.intent, turn.entities))
        return trace
    plan = answer_plan(question, turn.intent, turn.entities, rows)
    trace["status"] = "answered"
    if not use_chat:
        trace.update(answer=plan.accepted[0], answer_source="retrieved_rows")
        return trace
    messages = prompt(plan, prompt_style)
    key = get_api_key()
    reply = generate_answer(plan, messages, chat_model, key)
    trace.update(asdict(reply), model=chat_model, prompt_style=prompt_style, prompt=messages)
    if reply.fallback_reason == "api_error":
        trace["message"] = "API connection error"
    if compare_model is not None:
        other = generate_answer(plan, messages, compare_model, key)
        trace["comparison"] = {"model": compare_model, **asdict(other)}
    return trace


def log_turn(question, trace):
    path = ROOT / "reports" / "chat_turns.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {"timestamp": datetime.now(timezone.utc).isoformat(), "question": question, **trace}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", nargs="+", help="Consecutive user turns in one session.")
    parser.add_argument("--entities-only", action="store_true")
    parser.add_argument("--graph-only", action="store_true", help="Answer directly from Neo4j rows.")
    parser.add_argument("--chat-model", choices=CHAT_MODELS, default=CHAT_MODEL)
    parser.add_argument("--prompt-style", choices=PROMPT_STYLES, default="zero-shot")
    parser.add_argument("--method", choices=("rules", "embedding"), default="rules")
    parser.add_argument("--neo4j-config", type=Path, default=ROOT / "config.txt")
    args = parser.parse_args()
    session = EntitySession() if args.method == "rules" else EntitySession(classifier=EmbeddingClassifier().classify)
    failed = False
    for question in args.questions:
        result = ask(session, question, args.neo4j_config, args.entities_only,
                     use_chat=not args.graph_only, chat_model=args.chat_model, prompt_style=args.prompt_style)
        log_turn(question, result)
        visible = {k: v for k, v in result.items() if k not in {"prompt", "raw_answer", "cypher", "api_status"}}
        print(json.dumps({"question": question, **visible}, ensure_ascii=False, indent=2))
        failed |= result["status"] == "graph_unavailable"
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
