import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.inference import INPUT_RANGES, INTEGER_INPUTS, bundle, predict_manual_podium, predict_podium


ROOT = Path(__file__).resolve().parents[1]


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = pd.read_csv(ROOT / "reports" / "modeling_table.csv")
        cls.numeric = bundle["numeric_features"]
        cls.record = cls.table.loc[cls.table.split.eq("Validation"), cls.numeric].dropna().iloc[0].to_dict()
        cls.examples = pd.read_csv(ROOT / "reports" / "inference_examples.csv", index_col=0)

    def test_complete_record_matches_saved_example_and_existing_inference(self):
        result = predict_manual_podium(self.record)
        expected = float(self.examples.loc["Complete record", "podium_probability"])
        self.assertAlmostEqual(result["podium_probability"], expected, places=12)
        self.assertEqual(result, predict_podium(self.record))
        self.assertEqual(result["threshold"], 0.43)
        self.assertEqual(result["prediction"], "Podium")

    def test_partial_inference_still_matches_its_saved_example(self):
        record = dict(self.record)
        record.pop("qualifying_position")
        record.pop("recent_avg_finish")
        result = predict_podium(record)
        expected = float(self.examples.loc["Partially missing record", "podium_probability"])
        self.assertAlmostEqual(result["podium_probability"], expected, places=12)
        with self.assertRaisesRegex(ValueError, "qualifying_position is required"):
            predict_manual_podium(record)

    def test_invalid_manual_inputs_stop_before_the_model_is_called(self):
        bad_records = [{}]
        for feature in self.numeric:
            for missing in (None, np.nan, pd.NA, "", " ", r"\N"):
                bad_records.append({**self.record, feature: missing})
            lower, upper = INPUT_RANGES[feature]
            for invalid in (lower - 1, upper + 1, float("inf"), float("-inf"), "NaN", "text", True, [2]):
                bad_records.append({**self.record, feature: invalid})
        for feature in INTEGER_INPUTS:
            bad_records.append({**self.record, feature: 2.5})
        bad_records.append({**self.record, "positionOrder": 1})
        fitted = {**bundle, "pipeline": Mock()}
        for record in bad_records:
            with self.subTest(record=record), self.assertRaises(ValueError):
                predict_manual_podium(record, fitted_bundle=fitted)
        fitted["pipeline"].predict_proba.assert_not_called()

    def test_boundaries_fractional_points_and_string_numbers(self):
        for feature, (lower, upper) in INPUT_RANGES.items():
            for valid in (lower, upper):
                with self.subTest(feature=feature, valid=valid):
                    result = predict_manual_podium({**self.record, feature: valid})
                    self.assertTrue(0 <= result["podium_probability"] <= 1)
        for feature in ("driver_points_before_race", "constructor_points_before_race"):
            predict_manual_podium({**self.record, feature: 0.5})
        text_record = {feature: str(value) for feature, value in self.record.items()}
        self.assertEqual(predict_manual_podium(text_record), predict_manual_podium(self.record))

    def test_ranges_cover_the_supplied_modeling_data(self):
        self.assertEqual(set(INPUT_RANGES), set(self.numeric))
        for feature, (lower, upper) in INPUT_RANGES.items():
            series = self.table[feature].dropna()
            with self.subTest(feature=feature):
                self.assertEqual(float(series.min()), lower)
                self.assertEqual(float(series.max()), upper)

    def test_notebook_pandas_import_and_saved_bundle_metadata(self):
        notebook = json.loads((ROOT / "Notebook0_Enhanced_Recovered.ipynb").read_text())
        imports = "".join(notebook["cells"][2]["source"])
        self.assertIn("import pandas as pd\n", imports)
        self.assertNotIn("import pandas as pdF", imports)
        selection = json.loads((ROOT / "reports" / "frozen_selection.json").read_text())
        self.assertEqual(bundle["numeric_features"], selection["numeric_features"])
        self.assertEqual(bundle["threshold"], selection["thresholds"]["Neural network"])

    def test_notebook_manual_function_matches_the_prediction_module(self):
        import ast
        import inspect
        from src import inference
        notebook = json.loads((ROOT / "Notebook0_Enhanced_Recovered.ipynb").read_text())
        source = "".join(notebook["cells"][249]["source"])
        function = next(node for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef) and node.name == "predict_manual_podium")
        self.assertEqual(ast.get_source_segment(source, function),
                         inspect.getsource(inference.predict_manual_podium).strip())


if __name__ == "__main__":
    unittest.main()
