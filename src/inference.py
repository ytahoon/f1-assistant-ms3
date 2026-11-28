"""Inference function from the verified notebook, using its persisted fitted bundle."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

bundle = joblib.load(Path(__file__).resolve().parents[1] / "reports" / "models" / "podium_companion.joblib")

def predict_podium(record, fitted_bundle=None):
    fitted = bundle if fitted_bundle is None else fitted_bundle
    if not isinstance(record, dict):
        raise TypeError("Provide a dictionary of pre-race features.")
    numeric = fitted["numeric_features"]
    columns = numeric + (["constructorId"] if fitted["include_constructor"] else [])
    unexpected = set(record) - set(columns)
    if unexpected:
        raise ValueError("Unexpected or post-race fields: " + ", ".join(sorted(unexpected)))
    values = {}
    for feature in numeric:
        value = record.get(feature, np.nan)
        if isinstance(value, (list, tuple, dict, np.ndarray)):
            raise ValueError(feature + " must be a scalar.")
        if value is None or (isinstance(value, str) and value in ["", r"\N"]):
            value = np.nan
        try:
            value = float(value) if not pd.isna(value) else np.nan
        except (TypeError, ValueError):
            raise ValueError(feature + " must be numeric or missing.")
        if np.isinf(value):
            raise ValueError(feature + " cannot be infinite.")
        values[feature] = value
    if pd.notna(values["grid_for_analysis"]) and values["grid_for_analysis"] <= 0:
        values["grid_for_analysis"] = np.nan
    for feature in ["recent_podium_rate", "constructor_recent_podium_rate"]:
        if feature in values and pd.notna(values[feature]) and not 0 <= values[feature] <= 100:
            raise ValueError(feature + " must be a percentage in [0, 100].")
    for feature in ["past_races_used", "constructor_past_races_used"]:
        if feature in values and pd.notna(values[feature]) and not 0 <= values[feature] <= 5:
            raise ValueError(feature + " must be in [0, 5].")
    if fitted["include_constructor"]:
        category = record.get("constructorId")
        if category is None or pd.isna(category) or str(category) in ["", r"\N"]:
            category = "Unknown"
        elif isinstance(category, (int, float, np.integer, np.floating)):
            category = str(int(category)) if float(category).is_integer() else str(category)
        values["constructorId"] = str(category)
    missing = [feature for feature in numeric if pd.isna(values[feature])]
    if fitted["include_constructor"] and values["constructorId"] == "Unknown":
        missing.append("constructorId")
    inputs = pd.DataFrame([values], columns=columns)
    probability = float(fitted["pipeline"].predict_proba(inputs)[0, 1])
    return {
        "podium_probability": probability,
        "prediction": "Podium" if probability >= fitted["threshold"] else "No podium",
        "threshold": float(fitted["threshold"]),
        "filled_features": ", ".join(missing) or "None"
    }
