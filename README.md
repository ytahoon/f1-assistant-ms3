# Formula 1 Podium Prediction Companion

## Milestone 3 · Step 1

Run a connection check for the two online models from the `Milestone3` branch.

| Task | OpenRouter model |
| --- | --- |
| Represent a question as numbers | `nvidia/nemotron-3.5-embed-1b:free` |
| Answer a question using a supplied fact | `google/gemma-4-31b-it:free` |

### Run locally

From the repository folder on macOS or Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create a file named `.env` beside `check_openrouter.py`. Add one line, replacing the placeholder with your own [OpenRouter key](https://openrouter.ai/settings/keys).

```dotenv
OPENROUTER_API_KEY=your_key_here
```

The script also accepts an exported `OPENROUTER_API_KEY`. Git ignores `.env` and the local Python environment.

```bash
python check_openrouter.py
```

The first check prints how many numbers the embedding model returned. The second gives Gemma a fictional row where Driver A earned three podiums and checks that it answers `3`. Both checks must print `OK`. This setup test uses one request per model and runs independently of Neo4j.
