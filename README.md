# Formula 1 Podium Prediction Companion

## Project layout

| Location | Contents |
| --- | --- |
| `Data/` | The 14 source CSVs and their SHA-256 checksum manifest |
| `Notebook0_Enhanced_Recovered.ipynb` | Milestone 1 analysis notebook |
| `graph/` | Neo4j loader, Milestone 2 verification queries, and Milestone 3 retrieval templates |
| `app.py` | Streamlit chat and podium prediction views |
| `src/` | Intent classifiers, notebook runner, report builder, audit, prediction helper and OpenRouter check |
| `evaluation/` | Development examples and reserved intent evaluation questions from the Milestone 3 workbook |
| `reports/` | Local report PDF, analysis outputs, figures and saved model |
| `.env` and `config.txt` | Local OpenRouter and Neo4j credentials at the project root |

Run the commands below from the project root.

## Milestone 3 · Step 1

Run a connection check for the two online models from the `Milestone3` branch.

| Task | OpenRouter model |
| --- | --- |
| Represent a question as numbers | `nvidia/nemotron-3.5-embed-8b:free` |
| Answer a question using a supplied fact | `nvidia/nemotron-3-ultra-550b-a55b:free` |

### Run locally

From the repository folder on macOS or Linux, run

```bash
python3 -m venv .venv-ms3
source .venv-ms3/bin/activate
python -m pip install -r requirements.txt
```

Create a file named `.env` at the project root, beside this README. Add one line, replacing the placeholder with your own [OpenRouter key](https://openrouter.ai/settings/keys).

```dotenv
OPENROUTER_API_KEY=your_key_here
```

The script also accepts an exported `OPENROUTER_API_KEY`. Git ignores `.env` and the local Python environment.

```bash
python src/check_openrouter.py
```

The first check prints how many numbers the embedding model returned. The second gives Nemotron 3 Ultra a fictional row where Driver A earned three podiums and checks that it answers `3`. Both checks must print `OK`. This setup test uses one request per model and runs independently of Neo4j.

## Milestone 3 · Intent recognition

The intent classifier decides which F1 question type the user is asking about. It returns the intent and the reason for the decision. The default uses keyword and phrase patterns. Add `--method embedding` to compare the same question with the development examples using Nemotron 3.5 Embed 8B through OpenRouter. Use `--embedding-model nemotron-1b`, `--embedding-model minilm`, or `--embedding-model bge-small` to select a comparison model.

```bash
python -m src.intent_classifier "How often did Leclerc finish in the top three in 2022?"
python -m src.intent_classifier "Who stood on the podium at the 2021 Monaco GP?" --method embedding
python -m src.intent_classifier "And in 2023?" --previous-question "How many podiums did Leclerc earn in 2022?"
```

Both approaches reuse the last supported intent for a follow-up without a new intent. Explicit unsupported topics are routed to the out-of-scope response. An unclear question asks for clarification. In the embedding approach, the best cosine similarity and its lead over the next distinct intent must both meet the cutoffs.

The workbook's 40 development questions informed the rules and the embedding approach. The 38 standalone questions form the embedding reference set. The other two illustrate follow-up behavior. For each embedding model, leave-one-out checks on development questions select the minimum cosine similarity and the minimum lead over the next distinct intent.

| Method | Correct out of 50 | Wrong intents | Clarifications | Minimum cosine / margin |
| --- | ---: | ---: | ---: | --- |
| Keyword and phrase rules | 48 (96%) | 0 | 2 | — |
| Nemotron 3.5 Embed 1B | 22 (44%) | 2 | 26 | 0.45 / 0.04 |
| Nemotron 3.5 Embed 8B | 37 (74%) | 4 | 9 | 0.40 / 0.02 |
| BGE Small v1.5 | 26 (52%) | 3 | 21 | 0.65 / 0.04 |
| MiniLM `all-MiniLM-L6-v2` | 11 (22%) | 0 | 39 | 0.70 / 0.10 |

All rows use the same 50 evaluation questions for comparison. Clarifications count as incorrect for intent accuracy. The rules are the default because they handled the most questions correctly without an API request. Nemotron 8B made 11 more correct decisions than BGE and one additional wrong route. BGE asked for clarification 21 times, including 17 cases where the two best intents scored too close together.

Run the OpenRouter comparisons with your key configured. MiniLM and BGE run locally and download their pinned model weights the first time they are needed. BGE encodes user questions and short example questions with the same settings.

```bash
python -m src.evaluate_intents --embedding-model nemotron-8b
python -m src.evaluate_intents --embedding-model nemotron-1b
python -m pip install -r requirements-embeddings.txt
python -m src.evaluate_intents --embedding-model bge-small
python -m src.evaluate_intents --embedding-model minilm
```

The output in `reports/intent_classification/` includes the per-question predictions, accuracy, and confusion matrices. The 1B results are at that location. Other embedding models have their own named subfolders. The evidence files and cached vectors stay local. The evaluation replays earlier user turns in order, using each classifier's own decisions for the cached intent.

### Entity extraction and Neo4j retrieval

The extractor uses the supplied CSVs to resolve driver names, constructor aliases, circuit names or cities, and Grand Prix names by season. It also extracts single seasons, year ranges, and the optional starting or qualifying positions in prediction questions. The same session keeps the last resolved entities for follow-ups and asks for clarification when details are missing or ambiguous.

```bash
python -m src.ask_f1 --entities-only \
  "How many podiums did Leclerc get in 2022?" "And in 2023?" "What about Norris?"
python -m src.ask_f1 --entities-only \
  "How many podiums did Schumacher get in 2004?" "Michael Schumacher"
python -m unittest discover -s tests -v
```

Each turn shows the current entities and the session cache. Add `--method embedding` to use the configured embedding classifier.

With a reachable Neo4j instance in `config.txt`, run any of the eight graph questions. Each answer includes the template, resolved query parameters, and returned rows.

```bash
python -m src.ask_f1 "How many podiums did Leclerc get in 2022?" "And in 2023?"
python -m src.ask_f1 "Who finished in the top three at the 2021 Monaco GP?"
python -m evaluation.verify_graph_retrieval
```

| Question type | What Neo4j returns |
| --- | --- |
| Driver season podiums | Number of distinct races with a classified finish in positions 1 to 3 |
| Race podium finishers | Ordered list of drivers in positions 1 to 3, including shared historical positions |
| Constructor season points | Sum of the constructor's recorded Grand Prix result points |
| Season driver entries | Each driver with at least one result entry, once per driver ID |
| Driver season Q3 times | Number of distinct qualifying races with a recorded Q3 time |
| Fastest pit stop at a race | Lowest positive recorded milliseconds, with all stops tied at that time |
| Teammate head-to-head | Shared races at the specified constructor and each driver's ahead count, using the best recorded `positionOrder` per driver per race |
| Driver wins at a circuit | Distinct races with a classified first place in the requested period |

Each fixed template receives bound parameters and returns named, aggregated data. The retrieval layer distinguishes an existing result set with a zero count from a missing result set. The verification script compares the live Aura results with independent calculations from the supplied CSVs and writes `reports/graph_retrieval_verification.json`.

### Grounded answers and chat-model comparison

All eight graph question types share one prompt. The model receives the user question, intent, resolved entities, and Neo4j rows. It chooses from two short phrasings and fills them with the graph values. The app checks the names, numbers, and ordering by comparing the full response with those two phrasings. If the response fails that check or the API fails, the app builds the answer directly from the same rows. For API failures it shows `API connection error`. Empty results, refusals, and clarification turns are handled directly.

```bash
python -m src.ask_f1 "Who finished in the top three at the 2021 Monaco GP?"
python -m src.ask_f1 "Who finished in the top three at the 2021 Monaco GP?" --prompt-style few-shot
python -m evaluation.compare_chat_models
python -m evaluation.compare_chat_models --retry-api-errors
```

The CLI defaults to Nemotron 3 Ultra and zero-shot prompting. Use `--chat-model` to select another compared model or `--graph-only` to see the direct Neo4j answer. The local turn log at `reports/chat_turns.jsonl` records the intent, entities, query, rows, prompt, answer, model, latency, and token counts where available.

The live comparison used one question per graph intent, the same eight Aura contexts for each model, and identical prompts per style. Few-shot added two worked examples. Each cell below shows verified responses out of eight, with first attempts followed by totals after one permitted retry of transient failures.

| Free OpenRouter model | Zero-shot first → after retry | Few-shot first → after retry | Mean zero-shot response time after retry |
| --- | ---: | ---: | ---: |
| Nemotron 3 Ultra | 8 → 8 | 8 → 8 | 8.00 s |
| Liquid LFM3 1.7B | 4 → 4 | 5 → 6 | 2.87 s |
| Baidu ERNIE 5.5 Flash Preview | 5 → 8 | 6 → 8 | 2.00 s |

All responses that came back passed the fact-and-format check. The remaining six cases had API failures. The observed difference in completions between prompt styles reflects API availability in this run. The examples increased input tokens without an observed gain in verification among returned answers. Ultra answered every case on the first attempt, so it is the default. This comparison covers the eight graph intents. Prediction explanations and the larger two-rater study are separate evaluation work.

The evaluator saves the exact Aura contexts, each request and response, and a summary under `reports/chat_model_evaluation/`. First attempts remain visible after retries. The script checks the available free allowance before submitting a batch.

## Prediction environment and manual input validation

Install the pinned dependencies in the Milestone 3 environment.

```bash
source .venv-ms3/bin/activate
python -m pip install -r requirements-prediction.txt
python -m pip check
python -m unittest discover -s tests -v
```

The requirements reuse the verified Milestone 1 package versions, including scikit-learn 1.8.0 and joblib 1.5.3. The saved bundle loads from `reports/models/podium_companion.joblib`.

Use `predict_manual_podium(record)` from `src.inference` for the manual prediction form. All nine fields must have a finite numeric value within the following limits. Positions and race counts must be whole numbers. The limits are the observed feature ranges in the supplied 2003–2024 modeling data.

| Feature | Allowed range | Type |
| --- | --- | --- |
| Starting grid | 1–24 | Whole number |
| Qualifying position | 1–24 | Whole number |
| Recent podium rate | 0–100% | Number |
| Recent average finish | 1–24 | Number |
| Past races used | 0–5 | Whole number |
| Driver points before race | 0–549 | Number |
| Driver championship position | 1–27 | Whole number |
| Constructor points before race | 0–822 | Number |
| Constructor championship position | 1–12 | Whole number |

Missing fields, invalid ranges, fractional positions or race counts, and post-race fields raise a descriptive error before model scoring. The existing `predict_podium(record)` entry point supports partial records using the fitted imputer, as in Milestone 1. The notebook prediction cell also provides `predict_manual_podium` with the same checks.

## Milestone 3 · Run the podium prediction app

Use the existing Python environment from the project root.

```bash
.venv-ms3/bin/python -m pip install -r requirements-app.txt
.venv-ms3/bin/python -m streamlit run app.py
```

Keep the original Milestone 1 outputs at `reports/models/podium_companion.joblib` and
`reports/grouped_SHAP.csv`. The app loads both from disk. On another machine, copy
these two files from your team's saved Milestone 1 run. Use the existing
`config.txt` for Neo4j and `.env` for OpenRouter.

- In **Chat**, try “Predict Norris at the 2024 Miami Grand Prix.” Naming a driver
  and a race is enough to fill the form for a recorded entry. You can also include
  a hypothetical value such as “starting fifth.”
- In **Prediction**, review the nine editable fields and press **Predict**.
  To enter a scenario directly, open the Prediction view or choose **Start a manual prediction**.
  Missing or invalid manual values stop scoring and show an error.
- The saved model returns a probability and class at the Milestone 1 threshold
  of 0.43. The archive finish appears separately for a known entry. Live SHAP
  shows which inputs moved the probability, in percentage points.

The form gets grid, qualifying rank, and constructor information through
parameterized Neo4j reads using the existing graph schema. Local source CSVs
supply those values when Neo4j data is unavailable. Recent form uses up to the
five earlier appearances, including prior seasons. Both championship standings
come from the previous completed Grand Prix in the same season. At the season
opener, points start at zero and championship ranks are unavailable. The form
shows training medians in gray for unavailable values, including unknown races.
These editable defaults are scenario assumptions. Values outside the supported
archive period should be treated as hypothetical.

Live SHAP uses the same 50 training rows and Kernel SHAP settings as Milestone 1.
The explanation includes the strongest positive and negative contributions,
saved global SHAP findings, and available circuit facts from dates strictly
before the race. If OpenRouter fails or changes a supplied fact, the app uses
verified wording directly from those same inputs. The chat model never scores
the prediction.

Run the tests and the five historical cases with:

```bash
.venv-ms3/bin/python -m unittest discover -s tests
.venv-ms3/bin/python -m evaluation.verify_prediction --graph --chat
```

The second command checks all 8,970 modeling rows against the saved notebook
export, verifies the original SHAP background, and runs five live Neo4j and
OpenRouter cases. It uses `reports/modeling_table.csv` as its comparison
reference and writes the evidence to `reports/prediction_path_verification.json`.
Omit `--graph --chat` to verify with local CSVs and SHAP only.

## Milestone 2 · Knowledge graph

Use the Python environment that has the `neo4j` driver installed. The loader reads its inputs from `Data/` and reads the connection settings from the local `config.txt` at the project root.

```bash
python graph/Create_kg.py
```

Open `graph/queries.txt` for the Cypher queries. Running the loader writes to the database specified in your local configuration.

## Team 112 · Milestone 1, supplied dataset only

Use `Notebook0_Enhanced_Recovered.ipynb` and its matching `reports/ACL_MS1_Enhanced_Report.pdf` from the local project together. All analyses use only the 14 supplied Formula 1 World Championship (1950-2024) CSV tables. The Milestone 1 analysis uses no external-season evaluation or API data. The report PDF and saved bundle are local files. A fresh clone needs the bundle for podium inference.

The original package recorded that fresh execution on 2 November 2026 passed all 182 code cells in 66.92 seconds with no errors or warnings. The matching report has 41 pages and all 43 notebook figures, verified to contain the exact notebook image pixels.

## What changed from the uploaded enhanced notebook

The original package documented four revised Markdown cells (2, 173, 244 and 266). The folder reorganization changes the default data location in cell 5 and the setup paths in cell 2. Cell 3 now uses the correct `pd` alias for pandas. Cell 250 adds the strict manual prediction entry point. The historical verification records apply to the original run.

A fresh-kernel check of the corrected notebook passed all 182 code cells with zero warnings, using a temporary notebook and output folder. The selected model, features, thresholds, and epoch budgets matched the saved selection. Neural and logistic scores reproduced exactly, and the largest random forest score difference was 0.000171. The verification is recorded locally in `reports/prediction_setup_verification.json`.

The chronological split, cleaning decisions, three analytical questions, nine final numeric features, model families, eight model configurations, neural architecture, epoch budget, experiments, thresholds, XAI and inference function are preserved. The report includes every notebook figure, a deliverable evidence map and an evaluation walkthrough.

The selected model remains the 32-16 shallow neural network, using 9 numeric inputs plus 8 missing-value flags. Validation selects fill-then-scale preprocessing, the reduced feature representation and decision threshold 0.43. No model or threshold is selected using test results.

## Files

- `Notebook0_Enhanced_Recovered.ipynb`: executed notebook; main computational deliverable.
- `reports/ACL_MS1_Enhanced_Report.pdf`: matching structured report, all 43 notebook figures, limitations and evaluation questions.
- `Data/`: all 14 original supplied CSVs and their checksums.
- `reports/`: model comparisons, analytical result tables, unique modeling table, feature trials, ablations, inference examples, exact notebook figure images and verification records.
- `reports/models/podium_companion.joblib`: saved fitted preprocessing/model bundle for inference.
- `requirements-tested.txt`: direct dependencies for the verified Python 3.12 environment.
- `src/run_notebook.py`: execute all notebook code in a fresh process/kernel.
- `src/build_report.py`: regenerate the matching report after a successful run.
- `src/verify_package.py`: verify execution, source/code integrity, dataset scope, model results, inference and figure coverage.
- `src/inference.py`: reload the saved fitted bundle and expose `predict_podium`.

## Run locally

Work inside the `f1_ms1_dataset_only` project folder. Keep `Data/` beside the notebook. The verified interpreter is Python 3.12.14.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-tested.txt
python src/run_notebook.py
```

macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
python src/run_notebook.py
```

Alternatively, open the notebook in a Python/Jupyter environment with the listed packages, restart the kernel and choose **Run All**. The execution script uses a fresh in-process IPython/Jupyter kernel to avoid requiring a local TCP port. It executes the same notebook code in order without inherited variables.

The notebook accepts `F1_DATA_DIR` and `F1_OUTPUT_DIR` environment variables. Report-building and verification scripts expect the default package layout (`Data/` and `reports`).

After a successful run, rebuild and verify the report with:

```bash
python src/build_report.py
python src/verify_package.py
```

## Kaggle and submission

Import the notebook into Kaggle and attach the supplied 1950-2024 dataset. The loader searches `/kaggle/input` if the default data folder is absent. Ensure the required packages, including `shap` and `lime`, are available before Run All. This run was verified in the supplied Python environment, not in your signed-in Kaggle session.

The first-cell Kaggle link points to an earlier published version. Publish this revision, keep the same code in an accessible GitHub repository and submit the matching PDF. Preparing these files does not update those online links or the course submission.

## Understand the evaluation

The last markdown section in the notebook and Section 16 of the report contain an evaluation walkthrough. Section 15 maps the deliverables to their evidence. Every member should explain the grain/target/cutoff, historical duplicate rule, joined analytical rates, safe history, split roles, training-only preprocessing, model selection, metric definitions, controlled experiments, XAI limitations and inference behavior.

The split is unchanged: training 2003-2018 (6,411 appearances), validation 2019-2021 (1,200), test 2022-2024 (1,359). Earlier notebook versions also reported these test years. Reproducing fixed scores does not itself constitute test-guided tuning. This implementation uses validation-only selection; if earlier test results influenced later decisions, that would affect independence. The files retain this history honestly and do not claim a newly first-view holdout.

Retrospective questions describe completed races, including the required 2022-2024 constructor-reliability comparison. Their outcomes are not current-race predictors. Later test races may use history from earlier completed races while preprocessing and weights stay fixed.

Mechanical-failure classifications, estimated starts, historical coverage, correlated inputs, validation reuse and temporal drift remain limitations. SHAP/LIME explain model reliance, not causality. Weak LIME fit stays visible, and missing-value filling does not recover unknown truth. Predicted labels are per driver and do not enforce exactly three podium labels per race.
