"""Run three fixed models on eight identical live Neo4j contexts in two prompt styles."""

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from statistics import mean
from unittest.mock import patch

import requests
from neo4j import READ_ACCESS

from graph.Create_kg import config
from src.ask_f1 import ask
from src.entities import EntityCatalog, EntitySession
from src.evaluate_intents import TEST_CASES
from src.graph_retrieval import open_driver, run_query
from src.grounded_answer import CHAT_MODELS, PROMPT_STYLES, answer_plan, generate_answer, get_api_key, prompt
from src.intent_classifier import ROOT, Question, read_questions


OUT = ROOT / "reports" / "chat_model_evaluation"
WORKBOOK_IDS = ("T04", "T07", "T32", "T25", "T28", "T12", "T38")
MONACO = Question("monaco-demo", "Who finished in the top three at the 2021 Monaco GP?",
                  "Race podium finishers", ())


def collect_cases():
    """Read each context once, replaying prior user turns from the question bank."""
    indexed = {case.id: case for case in read_questions(TEST_CASES)}
    evaluation = [MONACO, *(indexed[case_id] for case_id in WORKBOOK_IDS)]
    settings = config()
    catalog = EntityCatalog()
    contexts = {}
    with open_driver(settings) as driver:
        with driver.session(database=settings.get("DATABASE") or None, default_access_mode=READ_ACCESS) as db:
            with patch("src.ask_f1.read_rows", side_effect=lambda intent, params, _: run_query(db, intent, params)):
                for case in evaluation:
                    session = EntitySession(catalog)
                    for previous in case.prior_turns:
                        session.turn(indexed[previous].question)
                    trace = ask(session, case.question, use_chat=False)
                    if trace["status"] != "answered" or trace["intent"] != case.intent:
                        raise RuntimeError(f"{case.id} did not resolve to its expected graph answer.")
                    contexts[case.id] = {
                        "question": case.question, "prior_turns": case.prior_turns, **trace,
                    }
    return contexts


def available_requests(key):
    reply = requests.get("https://openrouter.ai/api/v1/key",
                         headers={"Authorization": f"Bearer {key}"}, timeout=15)
    reply.raise_for_status()
    return reply.json()["data"].get("free_model_daily_requests") or {}


def summarize(contexts, records):
    models = {}
    for model in CHAT_MODELS:
        models[model] = {}
        for style in PROMPT_STYLES:
            cases = [r for r in records if r["model"] == model and r["prompt_style"] == style]
            completed = [r for r in cases if r["raw_answer"] is not None]
            api_errors = sum(r["fallback_reason"] == "api_error" for r in cases)
            verified = sum(r["answer_source"] == model for r in cases)
            input_tokens = [r["usage"]["prompt_tokens"] for r in completed if "prompt_tokens" in r["usage"]]
            output_tokens = [r["usage"]["completion_tokens"] for r in completed if "completion_tokens" in r["usage"]]
            models[model][style] = {
                "attempts": len(cases), "api_errors": api_errors,
                "responses": len(completed), "verified": verified,
                "verification_rate": verified / len(cases) if cases else None,
                "verified_given_response": verified / len(completed) if completed else None,
                "mean_latency_seconds": round(mean(r["latency_seconds"] for r in completed), 3) if completed else None,
                "mean_input_tokens": round(mean(input_tokens), 2) if input_tokens else None,
                "mean_output_tokens": round(mean(output_tokens), 2) if output_tokens else None,
            }
    returned = {(r["case_id"], r["prompt_style"], r["model"]) for r in records if r["raw_answer"] is not None}
    common_cases = {
        style: [case for case in contexts if all((case, style, model) in returned for model in CHAT_MODELS)]
        for style in PROMPT_STYLES
    }
    return {"graph_questions": len(contexts), "models": models, "cases_with_three_responses": common_cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-api-errors", action="store_true",
                        help="Retry transient failures once while preserving the first-attempt results.")
    args = parser.parse_args()
    key = get_api_key()
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY in the local .env file.")
    contexts = collect_cases()
    print(f"Fetched {len(contexts)} live Aura contexts.", flush=True)
    plans = {i: answer_plan(t["question"], t["intent"], t["entities"], t["rows"]) for i, t in contexts.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "contexts.json").write_text(json.dumps(contexts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    checkpoint = OUT / "responses.jsonl"
    previous = [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines()] if checkpoint.exists() else []
    existing = {row["request_id"]: row for row in previous}
    first_attempts = {row["request_id"]: row for row in reversed(previous)}
    attempt_count = Counter(row["request_id"] for row in previous)
    jobs = {}
    for case_id, plan in plans.items():
        for style in PROMPT_STYLES:
            messages = prompt(plan, style)
            for model in CHAT_MODELS:
                request_id = hashlib.sha256(json.dumps([model, messages]).encode()).hexdigest()
                jobs[request_id] = (case_id, style, model, messages)
    pending = {i: job for i, job in jobs.items() if i not in existing}
    if args.retry_api_errors:
        for request_id, entry in existing.items():
            if (request_id in jobs and attempt_count[request_id] == 1
                    and entry["fallback_reason"] == "api_error"
                    and entry["api_status"] in (None, 429, 500, 502, 503, 504)):
                pending[request_id] = jobs[request_id]
    allowance = available_requests(key).get("remaining")
    if allowance is not None and len(pending) > allowance:
        raise SystemExit(f"This matched run needs {len(pending)} free requests. OpenRouter currently reports {allowance} remaining.")

    def execute(request_id, job):
        case_id, style, model, messages = job
        reply = generate_answer(plans[case_id], messages, model, key)
        return {
            "request_id": request_id, "case_id": case_id, "prompt_style": style, "model": model,
            "prompt": messages, "reference_answer": plans[case_id].accepted[0], **asdict(reply),
        }

    def save(future, handle):
        entry = future.result()
        existing[entry["request_id"]] = entry
        first_attempts.setdefault(entry["request_id"], entry)
        attempt_count[entry["request_id"]] += 1
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        handle.flush()
        state = entry["fallback_reason"] or "verified"
        print(entry["case_id"], entry["prompt_style"], entry["model"], state,
              entry["api_status"] or "", flush=True)

    with checkpoint.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=3) as pool:
        active = set()
        start = time.monotonic()
        for index, (request_id, job) in enumerate(pending.items()):
            # Pace new requests across all models to respect the shared free allowance.
            delay = start + 3.2 * index - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            finished = {future for future in active if future.done()}
            for future in finished:
                save(future, handle)
            active -= finished
            active.add(pool.submit(execute, request_id, job))
        for future in as_completed(active):
            save(future, handle)
    records = [existing[i] for i in jobs]
    summary = summarize(contexts, records)
    summary["retries"] = sum(attempt_count[i] - 1 for i in jobs)
    summary["first_attempts"] = summarize(contexts, [first_attempts[i] for i in jobs])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
