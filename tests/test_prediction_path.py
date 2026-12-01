import tempfile
import unittest
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import pandas as pd
from neo4j.exceptions import ServiceUnavailable
from streamlit.testing.v1 import AppTest

from src.ask_f1 import ask
from src.entities import EntitySession
from src.inference import INPUT_RANGES
from src.intent_classifier import ROOT
from src.prediction import prepare_prediction, score_prediction
from src.prediction_features import DATA, FeatureHistory, feature_history, prediction_defaults

QUESTION = "Predict Lando Norris at the 2024 Miami Grand Prix"


class PredictionPathTests(unittest.TestCase):
    def test_short_request_routes_to_prediction_and_ambiguous_driver_stops(self):
        result = ask(EntitySession(), QUESTION)
        self.assertEqual((result["status"], result["entities"]["race_id"]), ("entities_ready", 1126))
        ambiguous = ask(EntitySession(), "Predict Hamilton at the 2023 Monaco GP")
        self.assertEqual(ambiguous["status"], "clarify")
        self.assertIn("Lewis Hamilton", ambiguous["message"])
        missing_year = ask(EntitySession(), "Predict Norris at the Miami GP")
        self.assertEqual(missing_year["status"], "clarify")
        self.assertIn("Which season", missing_year["message"])

    def test_chat_overrides_are_editable_and_invalid_ranks_are_rejected(self):
        turn = EntitySession().turn(QUESTION + ", starting fifth and qualifying P8.")
        scenario = prepare_prediction(turn.entities, use_graph=False)
        self.assertEqual(scenario.values["grid_for_analysis"], 5)
        self.assertEqual(scenario.values["qualifying_position"], 8)
        self.assertEqual(scenario.sources["grid_for_analysis"], "Chat")
        for rank in ("-2", "2.5", "30", "0"):
            with self.subTest(rank=rank):
                turn = EntitySession().turn(QUESTION + f", starting {rank}.")
                scenario = prepare_prediction(turn.entities, use_graph=False)
                with self.assertRaisesRegex(ValueError, "Starting grid"):
                    score_prediction(scenario.values)

    def test_changing_race_clears_hypothetical_inputs(self):
        session = EntitySession()
        original = session.turn(QUESTION + ", starting fifth.")
        self.assertEqual(original.entities["grid"], 5)
        followup = session.turn("And in 2023?")
        self.assertEqual(followup.status, "ready")
        self.assertNotIn("grid", followup.entities)

    def test_unknown_race_defaults_and_graph_outage_fallback(self):
        turn = EntitySession().turn("Predict Norris at the 2027 Miami GP starting fifth")
        scenario = prepare_prediction(turn.entities, use_graph=False)
        self.assertIsNone(scenario.actual_finish)
        self.assertIsNone(scenario.graph_facts)
        self.assertEqual(scenario.values, {**prediction_defaults(), "grid_for_analysis": 5})
        self.assertTrue(scenario.sources["qualifying_position"].startswith("Default"))
        known = EntitySession().turn(QUESTION)
        with patch("src.prediction.prediction_graph", side_effect=ServiceUnavailable):
            offline = prepare_prediction(known.entities)
        self.assertIn("Neo4j is unavailable", offline.notices[0])
        self.assertEqual(offline.values, prepare_prediction(known.entities, use_graph=False).values)

    def test_current_and_later_outcomes_and_standings_do_not_change_inputs(self):
        race, driver = 1104, 844
        original = feature_history().race_inputs(driver, race)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name in ("races", "results", "qualifying", "status", "driver_standings", "constructor_standings"):
                copyfile(DATA / f"{name}.csv", folder / f"{name}.csv")
            races = pd.read_csv(folder / "races.csv")
            current_or_future = races.loc[races["date"].ge(original.race_date), "raceId"]
            for name, changed in (("results", {"position": 1, "positionOrder": 1}),
                                  ("driver_standings", {"points": 999, "position": 1}),
                                  ("constructor_standings", {"points": 999, "position": 1})):
                path = folder / f"{name}.csv"
                frame = pd.read_csv(path, dtype=str)
                for column, value in changed.items():
                    frame.loc[frame["raceId"].astype(int).isin(current_or_future), column] = str(value)
                frame.to_csv(path, index=False)
            mutated = FeatureHistory(folder).race_inputs(driver, race)
        self.assertNotEqual(mutated.actual_finish, original.actual_finish)
        self.assertEqual(mutated.values, original.values)


class PredictionFormTests(unittest.TestCase):
    def test_chat_prefill_manual_edit_and_invalid_input_through_streamlit(self):
        with (patch("src.prediction.prediction_graph", return_value=(None, None, {})),
              patch("src.prediction_explanation.get_api_key", return_value=""),
              patch("src.ask_f1.log_turn")):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            app.chat_input[0].set_value(QUESTION + " starting fifth").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.sidebar.radio[0].value, "Prediction")
            self.assertEqual(len(app.number_input), len(INPUT_RANGES))
            self.assertEqual(app.number_input[0].value, 5)
            prepare_submit = next(button for button in app.button if button.label == "Predict")
            app.number_input[0].set_value(3)
            prepare_submit.click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].label, "Podium probability")
            self.assertEqual(app.metric[2].value, "P1")
            self.assertIn("API connection error", [caption.value for caption in app.caption])
            app.number_input[0].set_value(30)
            next(button for button in app.button if button.label == "Predict").click().run()
            self.assertEqual(len(app.metric), 0)
            self.assertIn("Starting grid must be between", app.error[0].value)
            next(button for button in app.button if button.label == "Start a manual prediction").click().run()
            next(button for button in app.button if button.label == "Predict").click().run()
            self.assertEqual(len(app.metric), 0)
            self.assertIn("Starting grid is required", app.error[0].value)

    def test_independent_manual_scenario_scores_without_archive_finish(self):
        with (patch("src.prediction_explanation.get_api_key", return_value=""),
              patch("src.ask_f1.log_turn")):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            app.sidebar.radio[0].set_value("Prediction").run()
            for control, value in zip(app.number_input, prediction_defaults().values(), strict=True):
                control.set_value(value)
            next(button for button in app.button if button.label == "Predict").click().run()
            self.assertFalse(app.exception)
            self.assertEqual([metric.label for metric in app.metric], ["Podium probability", "Predicted class"])


if __name__ == "__main__":
    unittest.main()
