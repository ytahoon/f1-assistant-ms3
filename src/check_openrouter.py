"""Check the two OpenRouter model connections with one fictional F1 question."""

import math
import os
from pathlib import Path

import requests
from dotenv import load_dotenv


EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"
CHAT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
QUESTION = "How many podiums did Driver A earn in the sample season?"


def request_model(key, endpoint, payload):
    response = requests.post(
        f"https://openrouter.ai/api/v1/{endpoint}",
        headers={"Authorization": f"Bearer {key}"},
        json=payload,
        timeout=(10, 90),
    )
    response.raise_for_status()
    return response.json()


def main():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", interpolate=False)
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise SystemExit("Add your OpenRouter key to the local .env file and run again.")

    print(f"Testing embeddings with {EMBEDDING_MODEL}", flush=True)
    result = request_model(key, "embeddings", {
        "model": EMBEDDING_MODEL,
        "input": QUESTION,
        "encoding_format": "float",
    })
    vector = result["data"][0]["embedding"]
    if not isinstance(vector, list) or not vector or not all(
        type(x) in (int, float) and math.isfinite(x) for x in vector
    ):
        raise SystemExit("Embedding check failed. Expected a nonempty list of finite numbers.")
    print(f"Embedding OK — received {len(vector)} numbers.")

    # A fictional row gives us a known answer without querying the team's database.
    print(f"Testing chat with {CHAT_MODEL}", flush=True)
    result = request_model(key, "chat/completions", {
        "model": CHAT_MODEL,
        "messages": [
            {"role": "system", "content": "Use only the supplied row. Reply with the count as a single digit."},
            {"role": "user", "content": f"{QUESTION}\nSample row: driver = Driver A, podiums = 3"},
        ],
    })
    answer = result["choices"][0]["message"]["content"]
    if not isinstance(answer, str) or answer.strip() != "3":
        raise SystemExit(f"Chat returned an unexpected answer. Expected '3', received {answer!r}.")
    print(f"Chat OK — the model answered {answer.strip()}, matching the sample row.")


if __name__ == "__main__":
    try:
        main()
    except requests.HTTPError as error:
        status = error.response.status_code
        hint = {
            401: "Check the API key.",
            402: "Check account access for this free endpoint.",
            403: "Check account and provider privacy settings.",
            404: "Check whether the named model has an available provider.",
            429: "The free endpoint is rate limited. Retry later.",
        }.get(status, "Check provider availability and retry.")
        raise SystemExit(f"OpenRouter returned HTTP {status}. {hint}") from None
    except requests.RequestException as error:
        raise SystemExit(f"OpenRouter connection failed: {error}") from None
    except (KeyError, IndexError, TypeError):
        raise SystemExit("OpenRouter returned an unexpected response. Check the model and retry.") from None
