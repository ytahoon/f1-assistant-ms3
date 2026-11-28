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
python3 -m venv .venv-ms3
source .venv-ms3/bin/activate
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

## Existing project files

This working folder holds the 14 supplied CSVs at its root, beside the Milestone 1 notebook and the Milestone 2 graph loader. The original Milestone 1 notes below describe the ZIP layout. The report PDF and the entire `reports/` directory, including the saved model bundle, are local-only. A fresh clone will need that bundle for the later podium prediction stage.

# Team 112 - Formula 1 Milestone 1, supplied dataset only

Use `Notebook0_Enhanced_Recovered.ipynb` and its matching `ACL_MS1_Enhanced_Report.pdf` from this package together. All analyses use only the 14 supplied Formula 1 World Championship (1950-2024) CSV tables. The package contains no external-season evaluation or API data.

Fresh execution on 2 November 2026 passed all 182 code cells in 66.92 seconds with no errors or warnings. The matching report has 41 pages and all 43 notebook figures, verified to contain the exact notebook image pixels.

## What changed from the uploaded enhanced notebook

All **182 analysis/model code cells are unchanged**. The notebook still has 267 cells and 43 figures. Four markdown cells (2, 173, 244 and 266, counting all cells from 1) clarify the dataset/setup, explain the split and test protocol, and add an evaluation walkthrough. Outputs and execution metadata were regenerated from a fresh kernel.

The chronological split, cleaning decisions, three analytical questions, nine final numeric features, model families, eight model configurations, neural architecture, epoch budget, experiments, thresholds, XAI and inference function are preserved. The report includes every notebook figure, a deliverable evidence map and an evaluation walkthrough.

The selected model remains the 32-16 shallow neural network, using 9 numeric inputs plus 8 missing-value flags. Validation selects fill-then-scale preprocessing, the reduced feature representation and decision threshold 0.43. No model or threshold is selected using test results.

## Files

- `Notebook0_Enhanced_Recovered.ipynb`: executed notebook; main computational deliverable.
- `ACL_MS1_Enhanced_Report.pdf`: matching structured report, all 43 notebook figures, limitations and evaluation questions.
- `F1 Data/`: all 14 original supplied CSVs and their checksums.
- `reports/`: model comparisons, analytical result tables, unique modeling table, feature trials, ablations, inference examples, exact notebook figure images and verification records.
- `reports/models/podium_companion.joblib`: saved fitted preprocessing/model bundle for inference.
- `requirements-tested.txt`: direct dependencies for the verified Python 3.12 environment.
- `src/run_notebook.py`: execute all notebook code in a fresh process/kernel.
- `src/build_report.py`: regenerate the matching report after a successful run.
- `src/verify_package.py`: verify execution, source/code integrity, dataset scope, model results, inference and figure coverage.
- `src/inference.py`: reload the saved fitted bundle and expose `predict_podium`.

## Run locally

Extract the full ZIP and work inside its `f1_ms1_dataset_only` folder. Keep `F1 Data` beside the notebook. The verified interpreter is Python 3.12.14.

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

The notebook accepts `F1_DATA_DIR` and `F1_OUTPUT_DIR` environment variables. Report-building and verification scripts expect the default package layout (`F1 Data` and `reports`).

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
