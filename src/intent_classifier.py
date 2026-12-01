"""Route F1 questions to the intent labels used in the question bank."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import requests
from dotenv import load_dotenv

from .check_openrouter import EMBEDDING_MODEL, request_model


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "evaluation" / "intent_examples.csv"
RESULTS = ROOT / "reports" / "intent_classification"
OUT_OF_SCOPE = "Out of scope"
EMBEDDING_MODELS = {
    "nemotron-1b": "nvidia/nemotron-3.5-embed-1b:free",
    "nemotron-8b": EMBEDDING_MODEL,
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small": "BAAI/bge-small-en-v1.5",
}
LOCAL_EMBEDDING_REVISIONS = {
    "minilm": "c9745ed1d9f207416be6d2e6f8de32d1f16199bf",
    "bge-small": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
}
DEFAULT_EMBEDDING_MODEL = "nemotron-8b"

PODIUM = r"\b(?:podiums?|rostrum|top three|top 3|first three|first second (?:and |or )?third|p1 .*p3|winner and the next two)\b"
PREDICTION = r"\b(?:predict\w*|probabilit\w*|chances?|odds|estimat\w*|how likely|pre race|forecast)\b"
RACE = r"\b(?:grands? prix|gp|races?)\b"
COUNT = r"\b(?:how many|how often|tally|count|total(?:ed)?|number of)\b"
SCOPE = re.compile(
    r"\b(?:weather|salary|salaries|wages|contracts?|tickets?|grandstand prices?|hotels?|"
    r"football|nba|nfl|tennis|cricket|radio messages?|team radio|fuel|telemetry)\b"
)
FOLLOW_UP = re.compile(
    r"(?:(?:and |what about |how about |same (?:for|in) )?(?:in |for )?\d{4}(?: too)?"
    r"|(?:and (?:in|for) |what about |how about |same (?:for|in) )(?:[\w]+ ){0,3}[\w]+"
    r"|sticking with\b.*"
    r"|(?:and |so )?(?:what|who|how)\b.*\b(?:they|them|their|he|she|his|her|that list)\b.*)"
)


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    intent: str
    prior_turns: tuple[str, ...]


@dataclass(frozen=True)
class Decision:
    intent: str | None
    reason: str
    score: float | None = None
    margin: float | None = None


def read_questions(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [
            Question(row["id"], row["question"], row["intent"],
                     tuple(turn.strip() for turn in row["prior_turns"].split(",") if turn.strip()))
            for row in csv.DictReader(handle)
        ]
    known = {row.id for row in rows}
    if len(known) != len(rows):
        raise ValueError(f"Duplicate question IDs in {path.name}.")
    for row in rows:
        if (not row.question.strip() or row.id in row.prior_turns
                or not set(row.prior_turns) <= known):
            raise ValueError(f"Invalid question or prior turns in {path.name}, row {row.id}.")
    return rows


def normalize(question):
    text = unicodedata.normalize("NFKD", question.casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(re.findall(r"\w+", text))


def rule_candidates(text):
    """Collect every matching intent so competing patterns can ask for clarification."""
    def has(pattern):
        return re.search(pattern, text) is not None

    candidates = []
    race_prediction = has(r"\b(?:predict|forecast)\b") and has(RACE)
    if has(PREDICTION) and (has(PODIUM) or race_prediction):
        candidates.append("Podium prediction")
    elif has(PODIUM):
        if has(COUNT):
            candidates.append("Driver season podiums")
        elif has(RACE):
            candidates.append("Race podium finishers")
    if has(r"\bpoints?\b") and has(RACE + r"|\bconstructors?\b"):
        candidates.append("Constructor season points")
    if (has(r"\b(?:teammates?|head to head|vice versa|versus|shared races|pairing)\b")
            or has(r"\b(?:finish(?:ed|es)?|came|coming|drove)\b.*\b(?:ahead|in front)\b"
                   r"|\b(?:ahead|in front)\b.*\b(?:drove|team|teammates?)\b")):
        candidates.append("Teammate head-to-head")
    if has(r"\b(?:q3|final session|last qualifying session)\b") and has(r"\b(?:time|times|lap|qualifying)\b"):
        candidates.append("Driver season Q3 times")
    if (has(r"\b(?:pit|stops?)\b")
            and has(r"\b(?:fastest|quickest|shortest|least|minimum|smallest)\b")):
        candidates.append("Fastest pit stop at a race")
    if (has(r"\b(?:who|drivers?|everyone|roster|names)\b") and has(RACE)
            and has(r"\b(?:results?|classifications?|entries|entry)\b") and not has(PODIUM + "|" + COUNT)):
        candidates.append("Season driver entries")
    if (has(r"\b(?:wins?|won|victor(?:y|ies))\b")
            and has(r"\b(?:before|cutoff|going into|by the start|through the end|up to)\b"
                    r"|\bthrough \d{4}\b")):
        candidates.append("Driver wins at a circuit")
    return candidates


def contextual_decision(text, candidates, previous_intent):
    # Explicit scope rules apply to both approaches. A low cosine score alone never refuses a question.
    if SCOPE.search(text) or (re.search(PREDICTION, text) and not re.search(PODIUM, text)
                              and re.search(r"\b(?:pole|winner|lap time|race result)\b", text)):
        return Decision(OUT_OF_SCOPE, "unsupported_topic")
    if not candidates and FOLLOW_UP.fullmatch(text):
        return Decision(previous_intent, "follow_up" if previous_intent else "missing_context")
    return None


def classify_rules(question, previous_intent=None):
    text = normalize(question)
    candidates = rule_candidates(text)
    context = contextual_decision(text, candidates, previous_intent)
    if context is not None:
        return context
    if len(candidates) == 1:
        return Decision(candidates[0], "rule_match")
    return Decision(None, "multiple_rules" if candidates else "no_rule_match")


def unit_vector(vector):
    if (not isinstance(vector, list) or not vector
            or not all(type(value) in (int, float) and math.isfinite(value) for value in vector)):
        raise ValueError("OpenRouter returned an invalid embedding.")
    length = math.hypot(*vector)
    if not length:
        raise ValueError("OpenRouter returned a zero embedding.")
    return [value / length for value in vector]


@lru_cache(maxsize=len(LOCAL_EMBEDDING_REVISIONS))
def load_local_embedder(model):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise ValueError("Install requirements-embeddings.txt to run a local embedding model.") from error
    # Reuse the weights offline when this exact revision is already installed.
    model_id = EMBEDDING_MODELS[model]
    settings = {"revision": LOCAL_EMBEDDING_REVISIONS[model], "device": "cpu"}
    try:
        return SentenceTransformer(model_id, local_files_only=True, **settings)
    except OSError:
        return SentenceTransformer(model_id, **settings)


def embed_questions(questions, model=DEFAULT_EMBEDDING_MODEL):
    if model in LOCAL_EMBEDDING_REVISIONS:
        # Inputs are short questions on both sides of the similarity comparison.
        matrix = load_local_embedder(model).encode(
            questions, normalize_embeddings=True, show_progress_bar=False)
        return matrix.tolist()

    model_id = EMBEDDING_MODELS[model]
    load_dotenv(ROOT / ".env", interpolate=False)
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise ValueError("Set OPENROUTER_API_KEY in the project .env file.")
    vectors = []
    for start in range(0, len(questions), 16):
        batch = questions[start:start + 16]
        result = request_model(key, "embeddings", {
            "model": model_id, "input": batch, "encoding_format": "float",
        })
        try:
            entries = sorted(result["data"], key=lambda item: item["index"])
            if [item["index"] for item in entries] != list(range(len(batch))):
                raise ValueError("OpenRouter returned an unexpected number of embeddings.")
            vectors.extend(unit_vector(entry["embedding"]) for entry in entries)
        except (KeyError, TypeError) as error:
            raise ValueError("OpenRouter returned an unexpected embedding response.") from error
    return vectors


def cached_embeddings(questions, name, model=DEFAULT_EMBEDDING_MODEL):
    model_id = EMBEDDING_MODELS[model]
    if model in LOCAL_EMBEDDING_REVISIONS:
        model_id += "@" + LOCAL_EMBEDDING_REVISIONS[model]
    fingerprint = hashlib.sha256(json.dumps([model_id, questions]).encode()).hexdigest()
    path = RESULTS / "cache" / f"{name}-{fingerprint}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    vectors = embed_questions(questions, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        json.dump(vectors, file, separators=(",", ":"))
    Path(file.name).replace(path)
    return vectors


def rank_intents(vector, references, exclude=None):
    """Find the two best distinct intents by their closest example."""
    best_by_intent = {}
    for row, reference in references:
        if row.id == exclude:
            continue
        score = math.fsum(a * b for a, b in zip(vector, reference, strict=True))
        best_by_intent[row.intent] = max(score, best_by_intent.get(row.intent, -1.0))
    (intent, score), (_, runner_up) = sorted(best_by_intent.items(), key=lambda item: -item[1])[:2]
    return intent, score, score - runner_up


def apply_thresholds(ranked, min_score, min_margin):
    intent, score, margin = ranked
    if score < min_score:
        return Decision(None, "low_similarity", score, margin)
    if margin < min_margin:
        return Decision(None, "close_intents", score, margin)
    if intent == OUT_OF_SCOPE:
        return Decision(None, "uncertain_scope", score, margin)
    return Decision(intent, "embedding_match", score, margin)


class EmbeddingClassifier:
    def __init__(self, model=DEFAULT_EMBEDDING_MODEL):
        self.model = model
        # Short follow-ups belong to the context logic, where their meaning is available.
        standalone = [item for item in read_questions(EXAMPLES) if not item.prior_turns]
        vectors = cached_embeddings([item.question for item in standalone], "examples", model)
        self.references = list(zip(standalone, vectors, strict=True))
        self.min_score, self.min_margin = self.calibrate()

    def calibrate(self):
        # Leave out the example being scored. Only development questions tune the thresholds.
        development = [(row.intent, rank_intents(vector, self.references, exclude=row.id))
                       for row, vector in self.references if row.intent != OUT_OF_SCOPE]

        def utility(pair):
            predictions = [apply_thresholds(ranked, *pair).intent for _, ranked in development]
            correct = sum(p == expected for p, (expected, _) in zip(predictions, development))
            wrong = sum(p is not None and p != expected for p, (expected, _) in zip(predictions, development))
            # Reward correct routes, penalize wrong routes, and prefer stricter thresholds in a tie.
            return correct - wrong, correct, sum(pair)

        return max(((score / 100, margin / 100)
                    for score in range(40, 86, 5) for margin in (2, 4, 6, 8, 10)), key=utility)

    def classify(self, question, previous_intent=None, vector=None):
        text = normalize(question)
        context = contextual_decision(text, rule_candidates(text), previous_intent)
        if context is not None:
            return context
        if not text:
            return Decision(None, "empty_question")
        if vector is None:
            vector = embed_questions([question], self.model)[0]
        return apply_thresholds(rank_intents(vector, self.references), self.min_score, self.min_margin)


def remember(previous_intent, decision):
    """Keep the latest supported intent across unclear or out-of-scope turns."""
    return decision.intent if decision.intent not in (None, OUT_OF_SCOPE) else previous_intent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--method", choices=("rules", "embedding"), default="rules")
    parser.add_argument("--embedding-model", choices=EMBEDDING_MODELS, default=DEFAULT_EMBEDDING_MODEL,
                        help="Select the model used with --method embedding.")
    parser.add_argument("--previous-question", action="append", default=[],
                        help="Repeat to replay earlier user messages in order.")
    args = parser.parse_args()
    try:
        classify = classify_rules if args.method == "rules" else EmbeddingClassifier(args.embedding_model).classify
        previous = None
        for question in args.previous_question:
            previous = remember(previous, classify(question, previous))
        decision = classify(args.question, previous)
    except (requests.RequestException, OSError, ValueError) as error:
        parser.exit(1, f"Intent check failed: {error}\n")
    print(json.dumps(asdict(decision), indent=2))
    if decision.intent is None:
        print("Please rephrase your F1 question or provide a little more detail.")


if __name__ == "__main__":
    main()
