"""Verify the five prediction cases against the notebook and source CSVs."""

import argparse
import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from src.ask_f1 import ask
from src.entities import EntitySession
from src.intent_classifier import ROOT
from src.prediction import prepare_prediction, score_prediction
from src.prediction_explanation import explain_prediction
from src.prediction_features import DATA, FEATURES, feature_history


CASES = ROOT / "evaluation" / "prediction_cases.json"


def verify(use_graph=False, use_chat=False):
    notebook_rows = pd.read_csv(ROOT / "reports" / "modeling_table.csv").set_index(["raceId", "driverId"])
    results = pd.read_csv(DATA / "results.csv", na_values=[r"\N"])
    races = pd.read_csv(DATA / "races.csv")
    source = results.merge(races[["raceId", "circuitId", "date"]], on="raceId", validate="many_to_one")
    evaluated = []
    for case in json.loads(CASES.read_text()):
        turn = ask(EntitySession(), case["question"], use_chat=False)
        assert turn["status"] == "entities_ready", turn
        entities = turn["entities"]
        race_id, driver_id = case["race_id"], case["driver_id"]
        assert (entities["race_id"], entities["drivers"][0]["id"]) == (race_id, driver_id), turn
        scenario = prepare_prediction(entities, use_graph=use_graph)
        gold_row = notebook_rows.loc[(race_id, driver_id), list(FEATURES)]
        np.testing.assert_allclose([scenario.values[name] for name in FEATURES], gold_row.astype(float))
        actual = source.loc[source["raceId"].eq(race_id) & source["driverId"].eq(driver_id)].iloc[0]
        expected_finish = None if pd.isna(actual["position"]) else int(actual["position"])
        assert scenario.actual_finish["position"] == expected_finish, scenario
        if use_graph:
            assert scenario.sources["grid_for_analysis"] == scenario.sources["qualifying_position"] == "Neo4j", scenario
            prior = source.loc[source["driverId"].eq(driver_id) & source["circuitId"].eq(actual["circuitId"])
                               & source["date"].lt(actual["date"])]
            expected = {"appearances": prior["raceId"].nunique(),
                        "podiums": prior.loc[prior["position"].between(1, 3), "raceId"].nunique(),
                        "latest_race_date": prior["date"].max()}
            if expected["appearances"]:
                assert all(scenario.graph_facts[key] == value for key, value in expected.items()), scenario
            else:
                assert scenario.graph_facts is None
        result = score_prediction(scenario.values)
        local, reply, prompt = explain_prediction(
            scenario.values, scenario.sources, result, scenario.graph_facts, use_chat=use_chat)
        assert "actual_finish" not in json.loads(prompt[-1]["content"])
        evaluated.append({**case, "scenario": asdict(scenario), "prediction": result,
                          "shap": local, "reply": asdict(reply), "prompt": prompt})
        print(f"{case['id']}  {scenario.title}  {result['podium_probability']:.2%}  "
              f"{result['prediction']}  {reply.answer_source}  {reply.fallback_reason or 'OK'}", flush=True)

    assert {row["prediction"]["prediction"] for row in evaluated} == {"Podium", "No podium"}
    return evaluated


def check_parity():
    saved = pd.read_csv(ROOT / "reports" / "modeling_table.csv")
    history = feature_history()
    rebuilt = [history.race_inputs(driver, race).values
               for race, driver in saved[["raceId", "driverId"]].itertuples(index=False, name=None)]
    ordered = list(FEATURES)
    np.testing.assert_allclose(pd.DataFrame(rebuilt)[ordered], saved[ordered], equal_nan=True, rtol=1e-12)
    training_sample = saved.loc[saved["split"].eq("Training"), ordered].sample(n=50, random_state=42)
    np.testing.assert_allclose(history.shap_training_sample(), training_sample, equal_nan=True, rtol=1e-12)
    print(f"Verified {len(saved):,} notebook rows and the original 50 SHAP background rows.", flush=True)
    return len(saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", action="store_true", help="Check live Neo4j inputs and earlier race facts.")
    parser.add_argument("--chat", action="store_true", help="Use five live OpenRouter calls.")
    args = parser.parse_args()
    rows_verified = check_parity()
    cases = verify(args.graph, args.chat)
    output = ROOT / "reports" / "prediction_path_verification.json"
    output.write_text(json.dumps({"notebook_rows": rows_verified, "live_graph": args.graph,
                                  "live_chat": args.chat, "cases": cases}, indent=2), encoding="utf-8")
    print(f"Verified {len(cases)} cases. Evidence: {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
