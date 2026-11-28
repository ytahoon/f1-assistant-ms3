"""Compare the two classifiers on the reserved F1 questions."""

import csv
import json
from collections import Counter
from pathlib import Path

import requests

from .intent_classifier import (
    EMBEDDING_MODEL, EXAMPLES, RESULTS, EmbeddingClassifier, cached_embeddings,
    classify_rules, normalize, read_questions, remember,
)


CLARIFY = "Needs clarification"
TEST_CASES = EXAMPLES.with_name("intent_test.csv")


def evaluate(cases, classifier):
    by_id = {case.id: case for case in cases}
    decisions = []
    for case in cases:
        previous = None
        for turn in case.prior_turns:
            previous = remember(previous, classifier(by_id[turn], previous))
        decisions.append(classifier(case, previous))
    return decisions


def summarize(cases, decisions, labels):
    matrix = {label: dict.fromkeys([*labels, CLARIFY], 0) for label in labels}
    for case, decision in zip(cases, decisions, strict=True):
        matrix[case.intent][decision.intent or CLARIFY] += 1
    correct = sum(matrix[label][label] for label in labels)
    clarified = sum(matrix[label][CLARIFY] for label in labels)
    return {
        "correct": correct,
        "wrong_routes": len(cases) - correct - clarified,
        "clarifications": clarified,
        "accuracy": correct / len(cases),
        "coverage": (len(cases) - clarified) / len(cases),
        "confusion_matrix": matrix,
    }


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    examples = read_questions(EXAMPLES)
    cases = read_questions(TEST_CASES)
    labels = list(dict.fromkeys(row.intent for row in examples))
    test_counts = Counter(case.intent for case in cases)
    if len(cases) < 50 or set(test_counts) != set(labels) or min(test_counts.values()) < 4:
        raise ValueError("Expected at least 50 test items and four questions per development intent.")
    if {normalize(row.question) for row in examples} & {normalize(row.question) for row in cases}:
        raise ValueError("Identical questions appear in both development and test.")

    neural = EmbeddingClassifier()
    # Only question text is sent to OpenRouter. Gold labels are used locally for scoring.
    test_vectors = dict(zip(
        (case.id for case in cases),
        cached_embeddings([case.question for case in cases], "test"),
        strict=True,
    ))
    rules = evaluate(cases, lambda case, previous: classify_rules(case.question, previous))
    embeddings = evaluate(cases, lambda case, previous: neural.classify(
        case.question, previous, vector=test_vectors[case.id]))
    report = {
        "test_questions": len(cases),
        "test_questions_by_intent": dict(test_counts),
        "development_rows": len(examples),
        "embedding_references": len(neural.references),
        "embedding_model": EMBEDDING_MODEL,
        "minimum_cosine": neural.min_score,
        "minimum_margin": neural.min_margin,
        "rule_based": summarize(cases, rules, labels),
        "embedding": summarize(cases, embeddings, labels),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name in ("rule_based", "embedding"):
        metrics = report[name]
        matrix = metrics["confusion_matrix"]
        columns = [*labels, CLARIFY]
        write_csv(RESULTS / f"confusion_{name}.csv", ["expected / predicted", *columns],
                  ([label, *(matrix[label][column] for column in columns)] for label in labels))
        print(f"{name}: {metrics['correct']}/{len(cases)} correct ({metrics['accuracy']:.1%}), "
              f"{metrics['wrong_routes']} wrong, {metrics['clarifications']} clarifications")
    write_csv(RESULTS / "predictions.csv", [
        "id", "question", "prior_turns", "expected_intent", "rule_intent", "rule_reason",
        "embedding_intent", "embedding_reason", "cosine", "margin",
    ], ([case.id, case.question, ", ".join(case.prior_turns), case.intent, rule.intent or CLARIFY,
         rule.reason, embedding.intent or CLARIFY, embedding.reason, embedding.score, embedding.margin]
        for case, rule, embedding in zip(cases, rules, embeddings, strict=True)))
    print(f"Results saved to {RESULTS.relative_to(Path.cwd()) if RESULTS.is_relative_to(Path.cwd()) else RESULTS}")


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, ValueError) as error:
        raise SystemExit(f"Intent evaluation failed: {error}") from None
